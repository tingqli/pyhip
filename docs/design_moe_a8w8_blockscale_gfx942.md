# gfx942 FP8 block-scale MoE GEMM 设计：256 行 sort / 任务，kernel 内按 block 选 BM256 / BM128

本文说明 gfx942（MI300X）上两段式 FP8 block-scale MoE（GateUp + Down）的 kernel 设计：tile 怎么切、每个 wave / lane
算什么、数据从哪里搬到哪里、K 循环每个 stage 做什么、每个 workgroup 怎样按 block 的第 128 行在 256 行流水线（BM256）
和 route ≤ 128 的 block 的流水线（BM128）之间切换。
目标是读完本文就能重新实现这些 kernel；本文与代码不一致时以代码为准。

| 文件 | 内容 |
|---|---|
| [moe_gateup_a8w8_blockscale_gfx942_lds.py](../src/contrib/flydsl/moe_gateup_a8w8_blockscale_gfx942_lds.py) | GateUp（BM256 流水线、切换），公共常量，`_lds_dwords` |
| [moe_down_a8w8_blockscale_gfx942_lds.py](../src/contrib/flydsl/moe_down_a8w8_blockscale_gfx942_lds.py) | Down（BM256 流水线、切换，single_store），`moe_route_counts`，`moe_zero_rows` |
| [moe_bm128_a8w8_blockscale_gfx942.py](../src/contrib/flydsl/moe_bm128_a8w8_blockscale_gfx942.py) | BM128 流水线（GateUp、Down 各编译一份，§5.1–§5.2） |
| [moe_a8w8_blockscale_gfx942.py](../src/contrib/flydsl/moe_a8w8_blockscale_gfx942.py) | 入口 `fused_moe_a8w8_blockscale_gfx942`（aiter 调用） |

- 图由 [design_moe_a8w8_blockscale_gfx942/make_figures.py](design_moe_a8w8_blockscale_gfx942/make_figures.py) 生成
  （`python docs/design_moe_a8w8_blockscale_gfx942/make_figures.py`）。
- 按最终机器码画的 K 循环时间线见 §3.5。
- 性能数据和优化过程不在本文范围，见 [moe_a8w8_blockscale_gfx942.md](moe_a8w8_blockscale_gfx942.md) 和
  [record/moe_small_m_gfx942.md](record/moe_small_m_gfx942.md)。
- 文中的 "MiMo 形状" 指 MiMo-V2.6-Flash 的一个 EP8 rank：H = 4096、I = 2048、本卡 32 个 expert、top-8。

## 1. 计算、接口与路径

### 1.1 计算

记 T 为 token 数，H 为 hidden，I 为 moe_inter，E 为本卡 expert 数。对每个本卡 route（token t、第 slot 个 route、
expert e、路由权重 w）：

- **GateUp**：gate = a1[t] · W1[e, 0:I]ᵀ，up = a1[t] · W1[e, I:2I]ᵀ（FP8 × FP8，FP32 累加，块缩放见 §2.3），
  h = SiLU(gate) · up。h 每 128 列量化一次：scale = max|h| / 240，h_fp8 = h · 240 / max|h|（舍入到 FP8 E4M3FNUZ）。
- **Down**：out[t] += w · (h_fp8 · scale) · W2[e]ᵀ（W2 也是块缩放 FP8），FP32 累加完整的 K = I，每个 route 只在最后
  舍入一次到 BF16，再加进 out。

### 1.2 张量

| 张量 | 形状 / 类型 | 说明 |
|---|---|---|
| a1 | [T, H] FP8 | 激活 |
| a1_scale_t | [H/128, T] FP32 | 每 (token, 128 列) 一个，按 K block 转置存放 |
| W1 | [E, 2I, H] FP8 | 前 I 行 gate，后 I 行 up；aiter `shuffle_weight(16,16)`（§2.2） |
| w1_scale | [E, 2I/128, H/128] FP32 | 每 128 × 128 一个 |
| W2 | [E, H, I] FP8 | `shuffle_weight(16,16)` |
| w2_scale | [E, H/128, I/128] FP32 | |
| sorted_ids / sorted_weights / expert_ids / num_valid_ids | aiter `moe_sorting(block_m=256)` | §2.1 |
| A2 | [blocks·256, I] FP8 | GateUp 的输出、Down 的输入，按 sorted 行排列 |
| a2_scale_t | [I/128, blocks·256] FP32 | A2 每 (行, 128 列) 的 scale |
| out | [T, H] BF16 | |

### 1.3 路径

![数据流](design_moe_a8w8_blockscale_gfx942/dataflow.png)

只有一条路径，`fused_moe_a8w8_blockscale_gfx942`：

- aiter `_fused_moe_impl` 在 `AITER_FMOE_FP8_BLOCKSCALE_FLYDSL=1` 时调用它。
- sort 以 256 行为一个 block，不清零 out（传空的 moe_buf）。
- out 的清零（§4.4、§6）：
  - T > 2048（`ATOMIC_TOKENS`）或给了 num_rows：`moe_route_counts` 统计每个 token 的本卡 route 数，`moe_zero_rows`
    只清零 route 数 ≠ 1 的行，Down 用 single_store。
  - T ≤ 2048：`out.zero_()`，Down 对所有 route 用 atomic（少两次 launch）。
- GateUp → Down。两个 kernel 的 grid 都是每个（256 行 block，N tile）一个 workgroup；workgroup 在 kernel 内读 block
  的第 128 行，是 route 就跑 BM256 流水线，是 padding 就跑 BM128 流水线（§5）。

### 1.4 参数约束

| | GateUp | Down |
|---|---|---|
| N | I 是 128 的倍数 | H 是 256 的倍数 |
| K | H 是 128 的倍数，H ≤ 4096（2·H/128 个 W scale 放进一个 VGPR） | I 是 128 的倍数，I ≤ 8192 |
| 其他 | 所有 buffer 的字节数 < 0x7FFF0000（§2.4） | 同左 |

另外 0 < topk < 256、T < 2²⁴（sorted ID 的编码）。MiMo 形状满足全部约束。

## 2. 公共约定

### 2.1 sort 表与 block 分类

![sort 表](design_moe_a8w8_blockscale_gfx942/sort_table.png)

- `moe_sorting(block_m=256)` 把每个 expert 的 route 按 token 排序，补齐到 256 行的整数倍。
  - `sorted_ids[p] = slot << 24 | token`；token ≥ T 或 slot ≥ topk 的是 padding。
  - `expert_ids[b]`：block b 的 expert；`sorted_weights[p]`：行 p 的路由权重。
  - `num_valid_ids[0]`：有效行数。kernel 用 `valid_blocks = min(⌈num_valid/256⌉, blocks)`，之后的 block 是 sort 的
    空余容量，kernel 不读。
- 一个 block 的 route 是它 256 行的前缀，所以只读第 128 行就能分类：
  - 是 route：block 有 > 128 个 route，称**大 block**。
  - 是 padding：block 至多 128 个 route，称**小 block**，走 BM128 流水线。BM128 流水线内部再分两种（同一个 expert
    的 block 相邻，比较 `expert_ids[b-1]` 与 `expert_ids[b]`）：
    - expert 唯一的 block（该 expert 的 route ≤ 128）：只算有 route 的 16 行 slice，权重 non-temporal 读入；
    - expert 的最后一个 block（前面还有它的大 block）：算 0–127 行，权重用默认 cache 策略。
  - GateUp 与 Down 读同一张表、用同样的判断（§5），分类一致。
- A2 的行就是 sorted 行：GateUp 把 sorted 行 p 的结果写到 A2[p]、a2_scale_t[:, p]，Down 直接读这一行。一个 block 的
  A2 行是连续的，不用按 [T, topk, I] gather。

### 2.2 W 的 shuffle_weight(16,16) 布局

![shuffle_weight(16,16)](design_moe_a8w8_blockscale_gfx942/weight_layout.png)

- 每 16 行一组。组内 K 方向每 16 字节一个 chunk，chunk 在外、行在内：K block k（每行 128 B）占 2 KiB，chunk c、
  行 r 的 16 字节在组内偏移 2048·k + 256·c + 16·r。
- 64 个 lane 各读 16 B（voffset = 16·lane + 1024·j，j ∈ {0, 1}）正好是 16 行 × 64 B，完全合并：
  - lane l 拿到行 l%16、K 字节 64j + 16(l//16) 起的 16 B；
  - 这 16 B 就是两个 MFMA 操作数（§2.3），不用重排。
- 第 g 组（行 n0 + 16g 起）的 K block k 在字节 (n0 + 16g)·K + 2048·k。K 是该矩阵的 reduction 长度：W1 为 H，W2 为 I。

### 2.3 MFMA 与块缩放

![MFMA 与块缩放](design_moe_a8w8_blockscale_gfx942/mfma.png)

- **指令**：`v_mfma_f32_16x16x32_fp8_fp8`。srcA 放权重（16 个输出列 × 32 K），srcB 放激活（32 K × 16 个 token 行）。
  - 结果每 lane 4 个 FP32：token 行 m = l%16，输出列 n = 4(l//16) + e。
  - 所以 epilogue 里每个 lane 拿的是一行的 4 个连续输出列。
- **K 映射**：
  - MFMA (j, h)（j, h ∈ {0, 1}）中，lane l 提供 K 字节 64j + 16(l//16) + 8h 起的 8 个。
  - A 和 B 用同一个映射，4 个 MFMA 覆盖一个 K block 的 128 个 K。
  - A 从 LDS 读时按同样的方式取：行 l%16、16 B chunk 4j + l//16，一次 `ds_read_b128` 给两个 MFMA（h = 0, 1）。
- **块缩放**：每个 16×16 输出块、每个 K block 是一条 4 个 MFMA 的链。
  - 链的第一个 MFMA 用 0 作累加器，链的结果是 K 128 的部分和 P（FP32）。
  - 然后 acc += P × (sa × sb)：sa 是该 lane 所在 token 行在 K block k 的 A scale（每 lane 不同），sb 是这 16 列所属
    128 列组在 K block k 的 W scale（wave 内一致）。
  - acc 全程 FP32，到 epilogue 才舍入。
- **退休与 MFMA 交错**：P 的 4 个 FMA 与下一条链的 MFMA 交错发射。
  - 每发一个 MFMA，就退休一个上一条链的元素。FMA 读 P 时，产生 P 的 MFMA 已经算完（XDL 延迟），MFMA 管线也不停。
  - 代价是 P 要两份：当前链写一份，上一条链的另一份还在被退休。
  - 每个 MFMA→FMA 对前后用 `sched_barrier(0)` 固定顺序。

### 2.4 buffer descriptor 与越界偏移

- 每个张量（或 tile）一个 raw buffer descriptor，num_records 是有效字节数。地址由 32 位 voffset（每 lane）和 soffset
  （uniform）组成。
- 无效行的 voffset 取 `OOB_OFFSET = 0x7FFF0000`：加上 tile 内偏移后仍在 descriptor 之外。
  - 越界的 load 返回 0、不访存，越界的 store 被丢弃。
  - 所以 padding 行不需要分支：它们的 A 是 0，MFMA 结果是 0，GateUp 写出 FP8 0 和 scale 0，Down 跳过它们的 atomic。
- 前提是所有 extent < 0x7FFF0000（`validate_parameters` 检查）。2 GiB 也限制了 sort 容量：MiMo 形状（I = 2048）时
  A2 最多约 104 万行，对应约 13 万个 token（top-8）。
- W descriptor 从当前 expert、当前 N tile 开始：基址在标量寄存器里加（W + e·N·K + n·TILE_N·K），voffset
  只表示 tile 内偏移，soffset 表示 K block。GateUp 的这个 descriptor 覆盖 I + 128 行（gate 行和 I 行之后的 up 行）。
- A 的 voffset（各行的 token 偏移）每个任务算一次，K block 只改 soffset（128·k）。

### 2.5 LDS 与 XOR swizzle

![LDS 布局与 swizzle](design_moe_a8w8_blockscale_gfx942/lds_layout.png)

- 每个 workgroup 用 64 KiB LDS（两条流水线共用），所以每个 CU 只驻留一个 512 线程的 workgroup
  （每个 SIMD 两个 wave）。
- 一行 128 B（K block 的 128 个 FP8）。16 B chunk c 放在物理槽 (row ^ c) & 7，即
  `_lds_dwords(row, chunk) = 32·row + 4·((row ^ chunk) & 7)`。
- 连续 8 行读同一个逻辑 chunk 时，8 个物理槽互不相同，正好铺满 32 个 bank。MFMA 的读法（lane l 读行 l%16）就是这种
  访问。global → LDS 的写也走同一个函数，行内 K 字节顺序不变。

| 用途 | 位置（字节） | 内容 |
|---|---|---|
| K 循环 | [0, 32K) | A 的 4 个 packet，每个 64 行 × 128 B |
| | [32K, 64K) | B 的 4 个 packet，每个 64 行 × 128 B |
| GateUp epilogue | [0, 32K) | FP8 输出 tile 256 行 × 128 B（同样的 swizzle） |
| | [32K, 36K) | 行最大值 rowmax[256][4]（4 个 wave_n） |
| Down epilogue | [0, 17K) | 每个 wave 一块 16 行 × 34 dword 的转置区 |
| BM128 K 循环 | [0, 16K)、[16K, 32K) | 两个 A tile，各 128 行 × 128 B，K block 交替使用（wave 4–7 写，wave 0–3 读） |
| | [32K, 33K) | 两个 tile 的 A scale，各 128 个 FP32 |
| BM128 GateUp epilogue | [0, 16K)、[16K, 18K) | FP8 输出 tile 128 行 × 128 B；rowmax[128][4]（4 个计算 wave） |
| BM128 Down epilogue | [0, 4.5K) | 每个计算 wave 一块 16 行 × 18 dword 的转置区 |

### 2.6 workgroup 到任务的映射

![XCD 映射](design_moe_a8w8_blockscale_gfx942/xcd_bm256.png)

- gfx942 有 8 个 XCD，workgroup pid 按 pid % 8 轮流派发。
- **grid**：按 sort 容量算，8·⌈blocks·n_tiles / 8⌉。host 不读 num_valid，没有同步。
- **任务**：task = (pid & 7)·chunk + (pid >> 3)，chunk = ⌈valid_blocks·n_tiles / 8⌉；block = task // n_tiles，
  n = task % n_tiles。
  - slot（pid >> 3）≥ chunk 或 task ≥ 任务数的 workgroup 直接退出。
- sort、grid、任务都以 256 行 block 为单位，与 block 里有多少 route 无关；流水线的选择在任务内部（§5）。
- 效果：每个 XCD 拿一段连续的任务，同一个 block 的各 N tile（读相同的 A 行）落在同一个 L2。

## 3. BM256 GateUp（2x4_pf1）

### 3.1 任务与 tile

![GateUp tile](design_moe_a8w8_blockscale_gfx942/gateup_tile.png)

- 任务 = (sorted block b, N tile n)，n_tiles = I/128。
  - 输出：256 个 sorted 行 × 128 个输出列。
  - 权重：W1[e] 的 gate 行 n·128 .. +127 和 up 行 I + n·128 .. +127，共 256 行。
- 8 个 wave 排成 2（M）× 4（N）：wave = tid // 64，wave_m = tid // 256，wave_n = wave % 4。
- 每个 wave：
  - 8 个 M slice（每个 16 行），4 个 N slice（每个 16 列：s0、s1 是 gate 列 32·wave_n + 16s，s2、s3 是对应的 up）。
  - accum 是 8 × 4 个 16×16 块，128 VGPR。输出列 c 的结果 = SiLU(acc[s]) · acc[s+2]。
- M slice j 的行是 64(j//2) + 32(j%2) + 16·wave_m + [0, 16)。A packet p（行 64p .. 64p+63）正好是两个 wave_m 的
  M slice 2p、2p+1。

### 3.2 A、B 从 global 到 LDS

![GateUp 的 B packet 与 A packet](design_moe_a8w8_blockscale_gfx942/gateup_b_lds.png)

- **B（每个 K block 4 个 packet，每个 64 行 × 128 B）**：
  - packet q 的第 L 个 16 行槽（LDS 行 16L .. 16L+15）放 side q//2（q < 2 为 gate）的第 2L + q%2 个 16 行组。
  - wave_n 读每个 packet 的第 wave_n 个槽：s0 = gate 组 2·wave_n，s1 = gate 组 2·wave_n+1，s2、s3 = 同样的 up 组，
    所以一个 wave 的列在 tile 里是连续的。
  - 装载：wave w 每个 K block 发 4 条 `buffer_load_dwordx4`（每个 packet 一条），装 packet q 的槽 w//2 中 K 的一半
    （w%2 = 0：K 0–63，1：K 64–127）。
    - voffset = (side(q)·I + 16·(2·(w//2) + q%2))·H + 1024·(w%2) + 16·lane，soffset = 2048·k。
    - LDS 位置：packet q 的行 16·(w//2) + lane%16，chunk 4·(w%2) + lane//16。
- **A（每个 K block 4 个 packet，每个 64 个 sorted 行 × 128 B）**：
  - 512 个线程各读 16 B：线程 tid 负责行 tid//8、chunk tid%8。G0 写行 0–31，G1 写行 32–63。
  - global 字节偏移 = token(行)·H + 128·k + 16·chunk。token 在任务开始时从 `sorted_ids[256b + 64p + 行]` 取一次；
    padding 行用 OOB_OFFSET。
- **A scale**：每个 M slice 一条 `buffer_load_dword`，读该 lane 所在行的 token 在 K block k 的 scale
  （a1_scale_t[k][token]，soffset = 4·T·k）。
- **W scale**：任务开始时一个 lane 读一个：lane = side·KB + k，值为 w1_scale[e][n + side·I/128][k]。用时
  `v_readlane(.., side·KB + k)`。这要求 2·KB ≤ 64，即 H ≤ 4096。

### 3.3 K 循环：每个 K block 4 个 stage

![每个 packet 在各 stage 的生命周期](design_moe_a8w8_blockscale_gfx942/kloop_packets.png)

上图 (a) 是 GateUp。每个 stage 是一个 memory phase（M）加一个 compute phase（C），两者之后各一个 `s_barrier`。

- **B 驻留（held）**：stage 0 把本 K block 的 4 个 N slice 全部从 LDS 读进寄存器（4 × 2 × `ds_read_b128` = 32 VGPR），
  四个 stage 共用。
- **A 流式（streamed）**：stage s 只读 A packet s 的两个 M slice。
- **下一个 K block 的预取**：packet 在 stage p 从 global 读进寄存器暂存（s_stage / h_stage），下一个 stage 写进 LDS。
  这时本 K block 的这份 packet 刚被两组 wave 读完（§3.4）。global 读比 LDS 写早 1 个 stage，即名字里的 "pf1"。

K block k 内各 stage 的操作：

| stage | LDS 写 | LDS 读（本 stage 的 MFMA 用） | global → 寄存器（K block k+1） | A scale | MFMA |
|---|---|---|---|---|---|
| 0 | A pkt 3（K block k 的，上一个 K block 的 stage 3 读入） | B 全部 4 个 N slice；A 的 M0、M1 | A pkt 0；B pkt 0 → h[0] | 本 K block 的 M2、M3 | M0、M1 |
| 1 | A pkt 0、B pkt 0（k+1） | A 的 M2、M3 | A pkt 1；B pkt 1 → h[1] | 本 K block 的 M4、M5 | M2、M3 |
| 2 | A pkt 1、B pkt 1（k+1） | A 的 M4、M5 | A pkt 2；B pkt 2 → h[0]，B pkt 3 → h[1] | 本 K block 的 M6、M7 | M4、M5 |
| 3 | A pkt 2、B pkt 2、3（k+1） | A 的 M6、M7 | A pkt 3 | K block k+1 的 M0、M1 | M6、M7 |

伪代码（每个 wave；K 循环按两个 K block 展开）：

```text
for k in 0 .. KB-1:
  kn = min(k + 1, KB - 1)                      # 最后一个 K block 重复读一次 KB-1，循环体不用特判
  for s in 0 .. 3:
    # ---- memory phase ----
    ds_write  s == 0 ? A[3] : (A[s-1], B[s-1], and B[3] when s == 3)       # 寄存器暂存 -> LDS
    if s == 0: held = ds_read B (4 N slices x 2 K halves)
    a = ds_read A slices 2s, 2s+1 (x 2 K halves)
    load scale_a: s < 3 ? (k, M slices 2s+2, 2s+3) : (kn, M0, M1)
    buffer_load A[s] of kn -> s_stage[s];  B[s] of kn -> h_stage[s%2] (s <= 2);  B[3] of kn -> h_stage[1] (s == 2)
    s_waitcnt lgkmcnt(0); s_barrier
    # ---- compute phase ----
    s_setprio 3
    for i in 0 .. 3:                             # pair: M slice 2s + i%2, side i//2 (0 gate, 1 up)
      for kstep in 0 .. 3, for n in (2 side, 2 side + 1):        # 8 MFMA
        P[i%2][n] = mfma(B word, A word, kstep == 0 ? 0 : P[i%2][n])
        if first MFMA of the pair: ps[i%2] = scale_a(M slice) * readlane(sb, side * KB + k)
        retire one element of the previous pair: acc += P[(i+1)%2] * ps[(i+1)%2]
    s_setprio 0; s_barrier
```

- stage 0 的"上一个 pair"是上一个 K block stage 3 的最后一个 pair。第一个 K block 的上一个 pair 是 prologue 填的 0。
- **prologue**：
  - 读 K block 0 的 A 4 个 packet。
  - B packet 0、1 读入并写进 LDS，再读写 packet 2、3。
  - 读 M0、M1 的 A scale，写 A 的 4 个 packet。
  - accum、partial 清零；`s_waitcnt lgkmcnt(0)`；barrier。
  - G1 多执行一个 barrier（§3.4）。
- **循环后**：退休最后一个 pair；G0 多执行一个 barrier。

### 3.4 两组 wave 错开一个 barrier

![G0 / G1 错开](design_moe_a8w8_blockscale_gfx942/stagger.png)

- G0 = waves 0–3（wave_m 0），G1 = waves 4–7（wave_m 1）。SIMD s 上是 wave s 和 wave s+4。
- prologue 之后 G1 多执行一个 `s_barrier`：两组执行的 barrier 次数相同、按序配对，但 G1 在程序里落后一个 phase。
  - G0 在 C phase（MFMA）时，G1 在 M phase（LDS、VMEM），反之亦然。
  - 每个 SIMD 的 MFMA 管线交替服务两个 wave，一个 wave 的访存和等待由另一个 wave 的 MFMA 盖住。
- C phase 用 `s_setprio 3`，结束时 `s_setprio 0`。
- 循环结束后 G0 多执行一个 barrier，两组重新对齐，epilogue 才开始改写 LDS。
- **LDS 安全**：一组在自己的 M phase 读某个 packet，读之后、barrier 之前有 `s_waitcnt lgkmcnt(0)`。另一组改写这个
  槽发生在更晚的 M phase，中间至少隔一个两组共同的 barrier。上表的"读后一个 stage 再写"保证了这一点。

### 3.5 机器码上的时间线与审计

`tests/contrib/moe/audit_moe_pipeline_gfx942.py` 在最终 ISA 上检查：

- 每个 packet 的 RAW / WAR；
- barrier 配对（G0、G1 的执行次数、谁多执行一个）；
- vmcnt / lgkmcnt 覆盖、暂存寄存器的生命周期。

两个 kernel 的 BM256 流水线都 PASS；BM128 流水线不在审计范围内（§8）。它画出的 BM256 流水线的 G0 时间线
（prologue + 前两个 K block，最终 ISA）：

![GateUp swimlane](moe_pipeline/moe_gateup_2x4_pf1_swimlane.png)

Down 的同类图：[moe_down_4x2_pf1_swimlane.png](moe_pipeline/moe_down_4x2_pf1_swimlane.png)，文本报告：
[audit_report.txt](moe_pipeline/audit_report.txt)。

### 3.6 寄存器（每 lane）

| 内容 | 大小 | VGPR |
|---|---|---|
| accum | 8 M slice × 4 N slice × 4 f32 | 128 |
| held B | 4 N slice × 2 K 半 × 4 dword | 32 |
| A 暂存 s_stage | 4 packet × 4 dword | 16 |
| B 暂存 h_stage | 2 × 4 dword | 8 |
| 本 stage 的 A | 2 M slice × 2 K 半 × 4 dword | 16 |
| partial | 2 组 × 2 N slice × 4 f32 | 16 |
| scale_a、partial_scale、W scale | 4 + 2 + 1 | 7 |
| 合计（ISA，含地址、偏移；kernel 内各流水线取大） | | 250，无 spill |

### 3.7 epilogue：SiLU、FP8 量化、经 LDS 写出

![epilogue](design_moe_a8w8_blockscale_gfx942/epilogues.png)

1. **退休**最后一个 pair；G0 多执行一个 barrier（两组对齐，之后才能改写 LDS）。
2. **SiLU**：每个 M slice j、s ∈ {0, 1}：v = SiLU(acc[j][s]) · acc[j][s+2]，每 lane 每 M slice 8 个值。
   SiLU(x) = x · rcp(1 + exp2(−x·log2 e))。
3. **行最大值**：
   - 每个 M slice 取 8 个值的 max|v|，再用 `ds_bpermute` 取 lane l^16、l^32 的值求 max，得到本 wave 32 列的最大值；
   - lane 0–15 写 rowmax[行][wave_n]；`s_waitcnt lgkmcnt(0)`，barrier。
4. **量化**：
   - amax = 4 个 wave_n 的最大值；inverse = 240 / amax（amax = 0 时为 0）。|x| ≤ amax 保证 x·240/amax 舍入后不超出
     FP8 范围。
   - 两条 `v_cvt_pk_fp8_f32` 把 4 个值打包成一个 dword。
   - 写进 LDS 的 FP8 tile：行、chunk 2·wave_n + s、dword l//16（与 K 循环同样的 swizzle，占 A 区）。
   - `s_waitcnt lgkmcnt(0)`，barrier。
5. **写出**：
   - part = 0..3：行 = 64·part + tid//8，chunk = tid%8；`ds_read_b128` 后 `buffer_store_dwordx4` 到
     A2[(256b + 行)·I + 128n + 16·chunk]。
   - 一个 wave 的一条 store 写 8 个完整的 128 B 行。
6. **scale**：线程 tid < 256 写 a2_scale_t[n][256b + tid] = rowmax(tid) / 240。

padding 行同样写出：FP8 0、scale 0。

## 4. BM256 Down（4x2_pf1）

### 4.1 任务与 tile

![Down tile](design_moe_a8w8_blockscale_gfx942/down_tile.png)

- 任务 = (sorted block b, N tile n)，n_tiles = H/256。
  - 输出：256 个 sorted 行 × 256 个 hidden 列。
  - 权重：W2[e] 的行 n·256 .. +255，K = I。
- 8 个 wave 排成 4（M）× 2（N）：wave_m = wave // 2，wave_n = wave % 2。
- 每个 wave：
  - 4 个 M slice：M slice j = A packet j，行 64j + 16·wave_m + [0,16)。
  - 8 个 N slice：列 128·wave_n + 16s。
  - accum 128 VGPR。
- **B packet** q 的第 L 个槽放 W2 的第 (L//2)·8 + 2q + L%2 个 16 行组（相对 N tile），由 waves 2L、2L+1 各装一半 K。
  wave_n 从 packet s//2 的行 32·wave_n + 16(s%2) 读 N slice s，对应 W2 行 128·wave_n + 16s。
- **W scale**：一个 wave 的 128 列在同一个 scale 组 n·2 + wave_n 里，lane k 放 K block k 的 scale（I ≤ 8192）。

### 4.2 K 循环

与 GateUp 同一个模板，角色互换：A 驻留、B 流式（§3.3 的图 (b)）。

| stage | LDS 写 | LDS 读 | global → 寄存器（K block k+1） | A scale | MFMA |
|---|---|---|---|---|---|
| 0 | B pkt 3（K block k 的） | A 全部 4 个 M slice；B 的 N0、N1 | B pkt 0；A pkt 0 → h[0] | K block k+1 的全部 M slice | M0–M3 × N0、N1 |
| 1 | B pkt 0、A pkt 0（k+1） | B 的 N2、N3 | B pkt 1；A pkt 1 → h[1] | | M0–M3 × N2、N3 |
| 2 | B pkt 1、A pkt 1（k+1） | B 的 N4、N5 | B pkt 2；A pkt 2 → h[0]，A pkt 3 → h[1] | | M0–M3 × N4、N5 |
| 3 | B pkt 2、A pkt 2、3（k+1） | B 的 N6、N7 | B pkt 3 | | M0–M3 × N6、N7 |

- stage s 的 pair i = M slice i × N slice 2s、2s+1，每个 pair 8 个 MFMA。
- A scale 提前一整个 K block 读：存进 scale_a[8] 的另一半，用 (K block 奇偶)·4 + M slice 索引。K 循环按两个 K block
  展开，所以这个奇偶是编译期常数。
- 寄存器：accum 128、held A 32、B 暂存 16、A 暂存 8、本 stage 的 B 16、partial 16、scale_a 8。ISA 合计 246 VGPR，
  SGPR 65（single_store 69）。

### 4.3 epilogue：LDS 转置 + BF16 atomic

见 §3.7 的图 (b)。

1. K 循环之后重新读该 lane 各行的 sorted ID 和路由权重（不在 K 循环里占寄存器，这些 load 与收尾重叠）。
2. 计算 token_offset = route 有效 ? token·2H : −1。single_store 时，若该 token 的本卡 route 数为 1，置位 bit 0。
3. 退休最后一个 pair；G0 多执行一个 barrier；`s_waitcnt vmcnt(0)`。LLVM 不知道后面 inline asm 的 atomic 也计入
   vmcnt，这里先把前面的 load 等完。
4. 对每个 M slice j：
   - 用 `ds_bpermute` 取 8 个行偏移：atomic i 覆盖本 slice 的行 2i、2i+1，偏移从持有该行的 lane 取（lane r 持有行 r）。
   - 对每个 64 列组 c（每个 wave 两个）：
     - v = acc × 路由权重 → BF16（RNE），两个一个 dword。
     - 4 条 `ds_write_b64` 写进本 wave 的 16 × 32 dword 转置区：lane l → 行 l%16，dword 2(l//16) + 8·nl。
       行距 34 dword，写读都无 bank 冲突。
     - 8 条 `ds_read_b32`：lane l → 行 2i + l//32，dword l%32。8 个读包在一个不透明的 inline asm 拷贝里：只等一次，
       LLVM 也不会把读下沉到 atomic 的分支里。
     - 8 条 `global_atomic_pk_add_bf16`：地址 = out + token_offset + 512n + 256·wave_n + 128c + 4(l%32)，lane 0–31
       写行 2i 的 128 B，lane 32–63 写行 2i+1。偏移为 −1 的行跳过。
     - single_store 的行（bit 0 置位）改用 `global_store_dword`。

### 4.4 single_store 与 out 的清零

- `moe_route_counts` 统计每个 token 的本卡 route 数。`moe_zero_rows` 把 route 数 ≠ 1 的行清零，可用 num_rows 限定只清
  EP 接收 buffer 的有效行。
- route 数 = 1 的行由 Down 的 n_tiles 个 N tile 各 store 一段，整行被完整覆盖，不需要清零。
- 前提：out 是本 rank 私有的（多个生产者往同一个 buffer 累加时不能用 store）。
- 代价是 3 次小 launch（清零 counts、统计、清零行，路径上约 10 µs）。T ≤ 2048 时入口改为清零整个 out、Down 对所有
  route 用 atomic（`single_store=False`）：MiMo 形状的路径快 0–4%；T ≥ 3072 时 single_store 快 2–3%（§6）。

## 5. kernel 内的切换：BM256 与 BM128

![切换与 BM128 任务](design_moe_a8w8_blockscale_gfx942/bm128.png)

sort、grid、workgroup 到任务的映射（§2.6）都以 256 行 block 为单位，不看 block 里有多少 route。切换只在 kernel 末尾，
GateUp 和 Down 写法相同：

```python
if active:
    # route 从第 0 行起连续排列：第 128 行不是 route，128..255 行就都是 padding
    _, has_row_128 = decode(uniform(load_i32(sorted_rsrc, (block * 256 + 128) * 4)))
    if has_row_128:
        run_task()                          # BM256 流水线（§3、§4）
        inline_asm("; bm256 task")
    else:
        bm128_task(ctx)                     # BM128 流水线（§5.1、§5.2）
        inline_asm("; bm128 task")
```

- **判断**：每个 workgroup 一次 uniform load 读 `sorted_ids[256b + 128]`，用与其他行相同的 `decode`
  （token < T 且 slot < topk）判断是不是 route。host 不参与，grid、workgroup 形状、任务顺序都不变。
- **BM128 只有一条流水线**，8 个 wave 全程参与（§5.1）。流水线内部再按 sort 表定两个编译期参数（同一份 K 循环
  代码的不同版本，在循环外分支）：

  | block | slice 数 S（每个 16 行） | B 的 cache 策略 |
  |---|---|---|
  | expert 唯一的 block（b = 0 或 `expert_ids[b-1] != expert_ids[b]`） | 盖住 route 的最少个数，1..8 | non-temporal |
  | 延续前一个 block 的 expert（该 expert 的最后一个 block） | 8（0–127 行） | 默认 |

  - expert 唯一的 block：这个 N tile 的权重只有这个任务读，任务时间由权重流量决定。non-temporal 的 load 不占 cache
    （默认策略下 MiMo 形状的 GateUp 慢 5–20%、Down 慢 3–14%，T = 256 时最多）；MFMA、A 的流量、输出都只到有 route
    的 slice。
  - 延续 expert 的 block：同一个 expert 的 BM256 任务读同样的权重。默认策略加上算满 8 个 slice，使它与那些任务
    的推进速度相近，权重只取一次。改成 non-temporal，或只算有 route 的 slice，在时间由 BM256 任务决定的负载上慢
    2–5%（[record §14.1、§14.5](record/moe_small_m_gfx942.md)）。与原来这类 block 走的 128 行 LDS 流水线相比，路径
    时间多次测量的中位数在 0.99–1.01 之间；每个 expert 都有一个满 block 加一个尾 block 的 ep_uniform 负载
    （T = 9216 .. 12288）上 Down 段慢 1–4%、GateUp 段快约 1%（record §14.6）。
- **两份代码的结尾**各放一条内容不同的空 inline asm（`"; bm256 task"` / `"; bm128 task"`；BM128 内部各版本也各有
  一条 `"; bm128 done, ..."`）。
  - 没有它们时，LLVM SimplifyCFG 会把几份 Down epilogue 相同的尾部合并到一个 block。
  - atomic 的 SGPR 基址（`"s"` 操作数）因此变成存在 VGPR 里的 phi，`v_readfirstlane` 读到被覆盖的值，GPU 访存错误。
  - 审计工具（§3.5）也用这些注释在 ISA 里切出 BM256 流水线。
- 机器码（MiMo 形状）：先是公共入口和分支，然后 BM128 流水线（expert 唯一的 block S = 1..8 各一份，延续 expert 的
  block 一份；每份有计算 wave 和搬 A 的 wave 两段循环）、BM256 流水线。BM256 的 K 循环与只有 LDS 流水线的 kernel
  相同（寄存器编号除外）。

### 5.1 BM128 流水线：8 个 wave 的分工

`compile_moe_bm128(mode, ...)` 返回 `emit(ctx)`，GateUp、Down 各在自己的分支里展开一份。它只用 kernel 64 KiB LDS 的
前 33 KiB（§2.5）。

- **任务的性质**：block 至多 128 个 route，但 N tile 的权重（GateUp 1 MiB、Down 0.5 MiB）与 route 数无关。持续
  运行时功率在上限（实测 750 W），每个权重字节花的指令和数据搬运越少越快（record §13.1）。所以 B 不经 LDS、直接
  进寄存器，计算按 16 行的 slice 进行。
- **wave 0–3 计算**：
  - 每个 wave 持有 N tile 的 4 组权重行（每组 16 行）。GateUp：2 组 gate + 对应的 2 组 up；Down：连续 64 行。
  - 每个 wave 算任务的全部 S 个 slice：accumulator 4 组 × S × 4 VGPR（S = 8：128）。
  - 一次 LDS 读到的 A slice 喂 4 条 MFMA 链。
- **wave 4–7 搬 A**：
  - 把 S 个 slice 的 A 行（GateUp：按 token gather；Down：GateUp 写的 sorted 行）和每行的 A scale 从 global 读进
    暂存寄存器，再写进 LDS。每行 8 个线程（8 × 16 B），256 个线程一条 load 读 32 行，每个 K block ⌈S/2⌉ 条。
  - K 循环结束后就结束；之后 epilogue 的 `s_barrier` 只等还在运行的 wave。
- **为什么这样分工**（[record §14](record/moe_small_m_gfx942.md)）：
  - 8 个 wave 都计算（每个 2 组权重行）时，每个 wave 都要读 A 的 slice、跑自己的循环。MiMo 形状的 GateUp 在
    1–2 个 slice 的任务上慢 8–11%（路径上 4–8%）；把 A 的拷贝和 LDS 读都去掉之后仍慢 4.6%。
  - 只陪跑 barrier 的 wave 测不出开销；搬 A 的 wave 每个 K block 只有几条指令。
  - A 的暂存寄存器不在计算 wave 里，8 个 slice × 4 组才放得进 256 VGPR：所有 S 用同一种布局。
- **用到的行**（expert 唯一的 block）：每个 wave 读 block 第 0–127 行的 sorted ID（每 lane 2 个），两次 `ballot`
  得到 64 位掩码，`used_rows` = 最高的 route 行 + 1。S 是盖住 used_rows 的 slice 数，用 if 链选最小的 S。
- **每个 lane**：B 的一条 load 取 16 B，权重行 l % 16、K 列 64·j + 16·(l // 16) 起的 16 个；A 的 LDS 读取相同的 K
  （slice 内的行 l % 16）。这正是 `mfma_f32_16x16x32_fp8_fp8` 的两个操作数。

### 5.2 BM128 流水线：K 循环与 epilogue

![BM128 的一个 K block](design_moe_a8w8_blockscale_gfx942/bm128_kblock.png)

- **B 直接进寄存器（计算 wave）**：
  - `shuffle_weight(16,16)` 里一组 16 行的一个 K block 是连续的 2048 B，每 lane 16 B 的 load 读出来就是 MFMA 的
    操作数：每个 wave 每个 K block 发 8 条 `buffer_load_dwordx4`（4 组 × 2）。
  - descriptor 是任务的 N tile（与 BM256 相同），组的行偏移放在 soffset。
  - 提前一个 K block 发（两个 K block 的寄存器轮换）。不经 LDS，B 的路径上没有 barrier。cache 策略见 §5 的表。
- **A 经 LDS，双缓冲（wave 4–7 写，wave 0–3 读）**：
  - A 和 A scale 有两个 LDS tile，K block k 用 tile k % 2。
  - 搬 A 的 wave 在 K block k：发 A(k+2) 的 global load（进暂存寄存器），把上次暂存的 A(k+1) 写进计算 wave 这个
    block 不读的那个 tile，然后等在 barrier 上。
  - 计算 wave 在 slice s 的 MFMA 之前读 slice s+1（MFMA 盖住 LDS 的延迟）。
  - K block 结尾 8 个 wave 各 `s_waitcnt lgkmcnt(0)` 加一个 `s_barrier`：下一个 block 的 tile 在这之前写完，本
    block 读过的 tile 在这之后才会被改写。每个 K block 只有这一个 barrier。
  - padding 行用 OOB 偏移，不访存。
- **MFMA 与块缩放**：
  - slice s、权重组 g 的 4 条 MFMA（K128 = 4 × K32）串成一条链，得到这个 K block 的 partial。
  - 一个 slice 的 4 组分成两个 pair（GateUp：gate 的两组、up 的两组）。一个 pair 的两条链交替发，前一个 pair 的
    `acc += partial · (scale_a[行] · scale_b)` 放在它们下面（8 条 FMA 对 8 条 MFMA），用 `sched_barrier` 固定这个
    交错。partial 因此只占 2 个 pair × 2 组 × 4 = 16 VGPR。
  - 每个元素的运算和顺序与 BM256 相同，所以 GateUp 的输出逐字节相同，Down 每个 route 的值相同。
- **循环结构**：
  - 循环体是 2 个 K block（两组 B 寄存器、两个 tile）；K/128 为奇数时第一个 block 提到循环前。计算 wave 和搬 A 的
    wave 各有一个这样的循环，执行的 barrier 次数相同（prologue 1 个，每个 K block 1 个）。
  - prologue：搬 A 的 wave 发 A(0)、A(1)，把 A(0) 写进 tile；计算 wave 发 B(0)；一个 barrier。
  - 循环次数经一条 inline asm 变成不透明的 SGPR：只有一次迭代时 LLVM 会把循环展平，直线代码 spill。
  - K 循环里没有分支（有分支时 LLVM 的 vmcnt 等待变保守，retire 的 FMA 被挪到 block 之间）。
- **寄存器**（计算 wave，S = 8）：accumulator 128、两个 K block 的 B 64、partial 16、本 slice 和下一个 slice 的 A
  16，加上 scale 和地址。ISA 上 GateUp 250（kernel 内各流水线取大）、Down 246 VGPR，无 spill。
- **GateUp epilogue**（计算 wave）：
  1. SiLU(gate)·up；每个 wave 求每行在自己那些列上的 |x| 最大值（`ds_bpermute` 在 wave 内合并），lane < 16 写进
     LDS 的 rowmax[行][wave]；barrier。
  2. 每行取 4 个计算 wave 的最大值，量化成 FP8（规则同 §3.7），写进 LDS 的 FP8 tile（同样的 XOR swizzle）；barrier。
  3. 每线程一条 16 B 的 store 写出 A2 的前 16·S 行（其余行偏移越界，不写）和每行的 scale。
- **Down epilogue**（计算 wave）：路由权重 × 行，舍入到 BF16，经每个 wave 自己的 LDS 转置区（pitch 18 dword）转成
  按行连续；每个（slice，pair）4 条 store / atomic，每条 4 行 × 64 B。`single_store` 时 route count = 1 的行用
  `global_store_dword`，其余用 `global_atomic_pk_add_bf16`。
- **搬 A 的各份代码的下标**取自带注释的不透明 `v_mov`（`"; bm128 feed, N slices"`；epilogue 用
  `"; bm128 epilogue, N slices"`）：否则 LLVM 把各版本相同的 prologue load 提到分支之前，寄存器跨所有版本的 K 循环
  存活。
- GateUp 与 Down 对同一个 block 的判断相同，所以 Down 在每个 block 上只读 GateUp 写过的行。

## 6. 入口函数

| 函数 | 做什么 |
|---|---|
| `fused_moe_a8w8_blockscale_gfx942(..., num_rows=None, single_store=None, out_cleared=False)` | aiter 调用的入口：route counts → zero rows（single_store）或 `out.zero_()` → GateUp → Down。single_store 缺省：T > `ATOMIC_TOKENS`（2048）或给了 num_rows 时为 True。`out_cleared=True`：out 已由调用方清零（aiter `moe_sorting` 拿到 out 作 moe_buf 时在 sort 的 launch 里清零），入口不再清零，Down 对所有 route 用 atomic。A2 和 scale 每次从 torch 分配，sort block 数取 min(sort 容量, `max_sorted_blocks`)。 |
| `unsupported_reason(tokens, H, I, topk, local_experts)` | aiter hook 判断能否接管：H ≤ 4096，以及 GateUp / Down 的 `validate_parameters`（含 sort 容量下 A2 的 2 GiB 上限）。 |
| `moe_gateup_a8w8_blockscale_gfx942_lds(a, w1, a_scale_t, w1_scale, sorted_ids, expert_ids, num_valid_ids, out, out_scale_t, topk)` | GateUp（每个 block 选流水线，§5） |
| `moe_down_a8w8_blockscale_gfx942_lds(a2, w2, a2_scale_t, w2_scale, sorted_ids, sorted_weights, expert_ids, num_valid_ids, out, topk, zero_out=True, single_store=False, route_counts=None)` | Down（每个 block 选流水线，§5） |

- 所有 launch 走 `helpers.run_compiled`：第一次调用之后用缓存的 `CompiledFunction`，每个 kernel 的 host 开销 11–23 µs。
- kernel 带 target feature `-packed-fp32-ops` 编译（不生成 packed FP32 指令）。

## 7. 实现要点（容易出错的地方）

1. **寄存器**：8 个 wave、每 SIMD 两个 wave，每个 wave 最多 256 VGPR。accum 已占 128，K 循环里的暂存、A / B 操作数、
   partial 要精打细算。每次改动都看 ISA 的 `.vgpr_count` 和有没有 scratch；这些 launch 没有分配 scratch，spill 会直接
   访存错误。
2. **一个 kernel 里有多份大代码**（BM256、BM128 的 9 个版本）：每条分支以一条不同的空 inline asm 结尾，防止公共
   尾部被下沉（§5）；BM128 各版本的下标取自各自的不透明 tid，防止公共的 load 被提到分支前。
3. **inline asm 的访存**（atomic、store）不计入 LLVM 的 vmcnt：发之前 `s_waitcnt vmcnt(0)`。LDS 读结果用一个不透明拷贝
   集中，只等一次。
4. **LDS 的 WAR**：改写一个 LDS 区之前，所有读者的读必须已返回。读者在 barrier 前 `s_waitcnt lgkmcnt(0)`，不要依赖
   "MFMA 在 barrier 前"。
5. **prologue 的 VMEM 发射顺序**与循环体相同，否则循环里的 vmcnt 等待会覆盖不该等的 load。
6. **MFMA → FMA 的交错**用 `sched_barrier(0)` 固定，否则调度器会把 FMA 挪到依赖的 MFMA 旁边，等 XDL 延迟。
7. **两组 wave 的错开**靠"G1 在 prologue 后多一个 barrier、G0 在循环后多一个 barrier"。改 stage 结构时，两组执行的
   barrier 总数必须相同；用审计工具检查。
8. **越界偏移**：所有无效行用 OOB_OFFSET，而不是分支；extent 要留在 0x7FFF0000 以内。
9. **wave 内一致的值**（expert、block、计数）用 `readfirstlane` 放进 SGPR，buffer 基址也放在 SGPR。
10. **FlyDSL**：buffer 接口的 voffset / soffset 是字节；`fx.copy` 的 soffset 是元素。kernel 内动态 `if` 里赋值的名字
    不能与外层同名（AST 改写的限制）。kernel 之外定义、含动态 `if` 的函数（`compile_moe_bm128` 的 `emit`）要经
    `ASTRewriter.transform`。
11. **K 循环里不要有分支**：LLVM 会把分支后的 vmcnt 等待算得保守（等到刚发出的 load），并把 retire 的 FMA 挪走。
    需要按条件变化的东西做成编译期的版本，在循环外分支。
12. **执行不同代码的 wave**（BM128 的计算 wave 和搬 A 的 wave）在一起运行期间执行的 `s_barrier` 次数必须相同。
    一个 wave 走到 kernel 末尾之后，`s_barrier` 只等剩下的 wave（搬 A 的 wave 在 K 循环后结束，epilogue 的 barrier
    只有计算 wave 参与）。

## 8. 验证

- **正确性**（gfx942）：

  ```bash
  python -m pytest -q tests/contrib/moe/test_gateup_a8w8_blockscale_gfx942.py   # GateUp FP8 输出，BM128 与 BM256 逐位比较
  python -m pytest -q tests/contrib/moe/test_down_a8w8_blockscale_gfx942.py     # Down、single_store、GateUp→Down、aiter 入口
  ```

  - 参考实现按同样的方式量化中间结果。测试形状覆盖只有小 block、恰好 128 / 129 个 route、大小混合、只有大 block，
    以及 "ladder"：各 expert 的 route 数取遍 1..8 个 slice 的边界（BM128 的每个 S 版本）。
  - 小 block 上 GateUp 写的行与 BM256 逐位相同：把每个小 block 的第 128 行改成一个 route（复制第 0 行），整张表
    就都走 BM256，两次运行里 BM128 流水线写过的行必须相同；不写的行保持哨兵值。Down 用同样的办法比较
    （single_store 的行逐位，atomic 的行按误差）。
  - Down 的多 route token 用 BF16 atomic，累加顺序不固定，按误差范围比较；单 route 的行逐位可复现。
- **机器码**：`FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<dir> FLYDSL_RUNTIME_ENABLE_CACHE=0` 运行任一测试，得到
  `<dir>/<kernel>_0/22_final_isa.s`。看 VGPR（GateUp 250、Down 246）、SGPR、LDS、spill（必须为 0），以及 K 循环的指令
  （每 2 个 K block：BM256 GateUp 743 条、Down 708 条；BM128 的计算 wave S = 8 时 707 / 687 条）。
- **流水线审计**：`python tests/contrib/moe/audit_moe_pipeline_gfx942.py --dump <dir>`，编译两个 kernel，对各自的
  BM256 流水线检查 barrier 配对、LDS 的 RAW / WAR、waitcnt 覆盖；`--plot <dir>` 画 §3.5 的时间线，
  `--self-test` 检查故意改坏的 kernel 会被发现。BM128 流水线没有接入审计：它每个 K block 只有一个 barrier，一个
  tile 在一个 K block 里只被写（wave 4–7）或只被读（wave 0–3），正确性由逐位比较的测试覆盖。
- **性能**：`tests/contrib/moe/bench_moe_a8w8_blockscale_gfx942_vs_asm.py`（与 aiter asm 比）、
  `tests/contrib/moe/bench_moe_small_m_gfx942.py`（asm / flydsl，带空闲 GPU 门限）。

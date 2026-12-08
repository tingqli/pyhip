# GR read 优化记录

这里持续记录每轮优化的证据、实现、失败尝试和验收结果。保留旧记录及其基线版本，避免把不同 kernel、reference 或计时协议的数字混在一起。

后续每次优化完成时追加：基线 commit、设备/软件版本、shape 与权重工作集、发现的热点、候选改动、精度与边界检查、同环境 A/B、剩余瓶颈。实验结果进入实现后，同步更新接入说明和测试范围。

## 固定约束

- 保持现有 N16/K32 weight preshuffle 和 Up 交错布局；可以改变加载、寄存器交换和片上消费方式。
- Qwen4 prefill 以独立 FP64 oracle 验收，保留 BF16 D/P/Y 舍入边界及当前容差。
- Qwen3.8 继续兼容；Qwen4 decode 与 prefill 分别验证。
- 每次先过精度、尾行、guard、Graph 和设备检查，再解释性能收益。
- ATT stall 比例用于定位，速度比来自不带 profiler 的计时。资源上限不等于实际 occupancy。

## 2026-12-08：向量化 Qwen4 FP64 Down 读取

基线是 `d39523b`：Qwen4 prefill Down 已修复累加、直接 BF16 舍入和 SiLU 精度，采用 M16/N64、四个 wave、BK32。该版数值正确，但逐次标量读取较慢。此次只修改 [down_r256.py](../../src/pyhip/ops/gr_read/flydsl/down_r256.py) 的读取方式，FP64 MFMA 的 K 顺序、RNE/SiLU、Up、公共接口和权重字节布局保持不变。

环境：MI308X / gfx942 / 80 CU，FlyDSL 0.5.5，PyTorch 2.10.0 / ROCm 7.2.4。输入使用 Qwen4-35B-A3B 主干 81 对真实 HC 权重，每对 packed 权重 8 MiB，配独立随机 BF16 X。它是 standalone 算子测量，不是整模型吞吐。

### 如何找到瓶颈

T4096 的提交版 Down，ATT 显示 VMEM-wait 占 stall 的 69.0%～76.3%，VMEM-load 为 21.8%～29.1%。X 读取所在行占全部 stall 的 81.4%～85.5%，主要等待指令为 `s_waitcnt vmcnt(0)`。资源仅 56 VGPR、32 SGPR，LDS/Scratch 都为 0；PMC 的 L2 hit 为 93.1%，32B partial 为 0%。

因此优先改请求组织及等待链。高 L2 命中没有解决逐次读取的延迟，也没有证据把 spill、寄存器数量或 32B 碎片浪费当作首要问题。

### 哪些尝试有效、哪些无效

| 实验 | 结果与经验 |
|---|---|
| 集中读取 W/X、合并 X 的边界分支 | T128 Down 约 660→429 µs；T4096 仅约 0.5% 变化。小 T 的收益不能外推到大 T |
| 改为带边界的 buffer 标量读取 | 与集中读取接近，单改寻址方式不足以解决大 T 问题 |
| 源码中提前加载下一 K tile | 三对权重 smoke 中 T513 没有改善。写了预取不代表生成代码已形成有效重叠 |
| 每 lane 连续 K8 的 16-byte 读取 | T128、T4096 都有明确收益，已接入正式 kernel |

### 当前实现与边界

原实现每个 K32 tile 做 8 次 W、8 次 X 的标量读取。当前每个 lane 对 W/X 各做一次 16-byte 读取，再用 `ds_bpermute` 恢复原先 FP64 MFMA 的输入顺序。

lane group `g=lane//16` 加载 K 的 `[8g,8g+8)`。MFMA step `j` 需要 `K[4j+g]`，因此从 group `j//2` 取得元素 `4*(j%2)+g`。这是寄存器之间的数据交换，内存中的 preshuffle 不变。

X 的基地址先按 M tile 用 64 位元素偏移重设，buffer descriptor 只覆盖当前 tile 的有效行。局部 byte offset 使用 32 位，越界行读零；每个 K8 packet 都在 K8192 行内且 16-byte 对齐。最终 P store 仍检查有效行。Graph 的 `rows` 取捕获时 tensor 行数，不替换成 replay 时的 live token 数。

### 验收

- 完整 GR read pytest：201 项通过，包括新增的 8 个向量访问用例。
- 稀疏逻辑权重独立验证 K4/K8 映射、K 尾部、M 尾行，以及 X/packed W/P 的非零且 16-byte 对齐的 storage offset；同时检查 guard 和输入/权重不变。
- Qwen4 BF16：81 对权重 × T65/128/512/1024/4096/8192/16384，共 567 个组合。
- Qwen4 FP8 checkpoint 的 BF16 HC：81 对权重 × T128/4096/16384，共 243 个组合。
- 上述 810 个组合的 P 与 FP64 oracle 逐位一致，Y 满足原容差，公共入口与分阶段输出逐位一致。
- Qwen3.8 原测试、双 shape 缓存隔离、非默认 stream、双卡与 Graph 回归通过。

测试入口：

```bash
HIP_VISIBLE_DEVICES=0,1 PYTHONPATH=src python3 -m pytest -q tests/ops/gr_read
```

### 接入后的计时

与 `d39523b` 的 scalar Down 在同一 MI308X 上交错 A/B。两边均保留旧 Up、相同输入/权重/输出，并在每次调用申请 P；当前侧调用公共 `gr_read()`。每张 Graph 两轮 81 对权重，每个样本 replay 三次，两轮各三个样本，第二轮反转顺序。打包、编译、检查均在计时外。

| T | d39523b Total（µs） | 当前公共入口（µs） | 加速比 |
|---:|---:|---:|---:|
| 128 | 674.688 | 234.735 | 2.87× |
| 4096 | 5853.108 | 1737.576 | 3.37× |
| 16384 | 23471.332 | 6824.370 | 3.44× |

三档各 81 对权重的最终输出都与基线逐位一致。这是 Graph 中算子调用的收益，不等于服务端端到端收益。

### 剩余热点

向量读取实验的 ATT 显示，资源仍为 56 VGPR、32 SGPR、LDS/Scratch=0。主要热点转到 `ds_bpermute_b32` 及随后选择/转换；分析器将这类交换指令归为 `other`，不能把这一栏解读为未知开销。

后续优先比较更低成本的 lane 交换、合适的 LDS 暂存/转置，以及在 workgroup 内共享四个 wave 重复读取的 X。需要同时核对 bank conflict、同步和新增 LDS 对驻留量的影响。继续保留 FP64 精度与原 packed 布局。

## 可复用的测量经验

1. Graph 计时必须使用 capture 时的当前 stream。曾出现 stage Graph 为空、耗时只有约 0.035 µs，而 warmup 输出仍通过精度检查；现在检查空 Graph，并污染输出后 replay，确认真正执行。
2. 阶段中位数相加不能代替 Total。公共调用的工作区和阶段间缓存状态可能不同，Total 必须直接测。
3. 单个热权重的结论不能代表多层轮换。本轮使用 81 对真实权重，并记录工作集与分配方式。
4. 确认 reference 自身的边界。FP32 dot 的累加顺序、近似 reciprocal、FP64→FP32→BF16 的两次舍入都会影响中点，不能靠放宽容差解决。
5. 保留负结果。此次标量重排和简单预取的大 T 结果，解释了为什么最终选择合并读取，而不是只调整语句顺序。

## 2026-12-08：减少 lane 重排、比较共享 X（独立实验）

基线 `eaa1a19`。本节保留接入前的独立实验记录；正式接入与验收见下一节。实验继续保持 FP64 MFMA 的 K 顺序、直接 BF16 RNE、FP64 SiLU 和原 preshuffle。

### 实验结果

沿用 MI308X/gfx942、FlyDSL 0.5.5、81 对主干真实权重和交错 Graph A/B。T128/T4096 的各候选 P/Y 均与基线逐位一致，每档另选三对权重直接检查 FP64 reference。

| 方案 | T128 pair（µs） | 相对基线 | T4096 pair（µs） | 相对基线 |
|---|---:|---:|---:|---:|
| 一次 bpermute / 操作数 | 218.094 | 1.08× | 1485.583 | 1.16× |
| 各 wave 独立 LDS，读 word 再提取 BF16 | 198.191 | 1.18× | 1137.403 | 1.52× |
| workgroup 共享 X，读 word | 228.843 | 1.03× | 1156.812 | 1.49× |
| 各 wave 独立 LDS，直接读 BF16 | 183.013 | 1.28× | 1132.799 | 1.53× |
| workgroup 共享 X，直接读 BF16 | 228.772 | 1.03× | 1158.297 | 1.49× |

pair 是实验 Down 接未修改的 Up，使用预分配 P；加速比按各自同一次 A/B 的基线计算。它不是已接入公共 API 或整模型的收益。直接 BF16 组的基线为 T128=234.679 µs、T4096=1728.083 µs。

### 从结果中学到什么

- 少一次 bpermute 需要调整 lane 的加载分工。本次让两个 group 加载相同 packet，交换前选 word，把每个 K32 tile 的 bpermute 减半，但向量 load 指令从 2 增到 4；ATT 的热点回到 VMEM，因此收益有限。
- 每个 wave 使用独立 LDS 区域可以替代重排。数据行距取 36 个 BF16（72 B），用于改善 bank 映射；此处没有采专门的 bank-conflict counter。
- 共享 X 需要连同同步一起判断。wave0 读取并写入双 buffer，其他 wave 等一次 block barrier；ATT 中 barrier 占 stall 约 10.2%～11.5%，抵消了部分减少读取的收益。
- 更高资源上限不保证更快。private LDS 为 72 VGPR、9 KiB LDS、7 waves/SIMD 上限；shared X 为 32 VGPR、实际 7168 B LDS、8 waves/SIMD 上限，但实测较慢。
- 直接 BF16 LDS 读出减少了显式动态 half-word 提取，小 T 有进一步收益；大 T 与 word 版本接近。生成代码仍需位对齐和 FP64 扩展，下一热点就在这些操作附近。
- 首个 opaque inline-ASM LDS 原型未通过逐位检查，已排除。采用编译器可见的 LDS memory operations 后重新验证；没有用错误输出对应的性能数字做结论。

五个候选额外通过 450 次 Graph replay，覆盖 T1/15/17/65/129/513、输入变化、live-prefix、NaN padding 和 guard。后续优先验证各 wave 独立 LDS / BF16 读出的正式接入，再研究提取和转换调度；共享 X 暂不作为默认选择。

## 2026-12-08：各 wave 独立 LDS / BF16 读取正式接入

接入基线为 `eaa1a19`，选择上述 private/BF16 候选。每个 K32 tile 仍按原 N16/K32 preshuffle 做 16-byte 全局读取；随后写入各 wave 独立的 W/X LDS 区域，以 BF16 类型按 K4 次序读出并扩展到 FP64。无需在 workgroup 内共享 X，也无需 block barrier。

每条 LDS 行为 36 个 BF16（32 个数据加 4 个 padding），四个 wave 的 W/X 总共 9 KiB。使用编译器可见的 LDS load/store；两阶段之间用带 memory clobber 的 `s_waitcnt lgkmcnt(0)`，保持编译器和 wave 内访问顺序。K 循环内所有 lane 均保持活动，物理尾行由 X buffer descriptor 返回零，P store 在循环结束后检查有效行。

FP64 MFMA 的 K 累加顺序、直接 BF16 RNE、FP64 SiLU、Up、Qwen3.8 和 decode 路径保持不变；外部 packed 权重字节排列不变。

接入后完整 201 项回归和 810 个真实 checkpoint/shape 组合通过，P 与独立 FP64 oracle 逐位一致，Y 满足原容差，公共入口与分阶段输出逐位一致。Qwen3.8 的 14 档保存基线仍逐位一致；现有回归同时覆盖尾行、storage offset、guard、Graph、非默认 stream 和双卡。

### 公共入口同设备 A/B

同一 MI308X、81 对真实主干权重、相同 X/W/Y，两侧均逐调用申请 P；当前侧调用公共 `gr_read()`。Graph 两轮权重/图、三次 replay/样本、两轮各三个样本，第二轮反转顺序。编译、packing、检查在计时外，三档的所有输出与基线逐位一致。

| T | eaa1a19 Total（µs） | LDS 公共入口（µs） | 加速比 |
|---:|---:|---:|---:|
| 128 | 234.811 | 188.043 | 1.25× |
| 4096 | 1726.863 | 1118.336 | 1.54× |
| 16384 | 6830.328 | 4363.611 | 1.57× |

仍是 standalone Graph 算子时间，不是整模型吞吐。后续热点继续看 BF16 位对齐、FP64 转换和加载到 LDS 的等待；保留独立 FP64 oracle，不因提速改变精度门槛。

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

## 2026-12-08：将全量性能和精度验收固定为两个入口

入口基线 `f1ecd4a`。新增 `scripts/test_gr_read_perf.sh` 和 `scripts/test_gr_read_accuracy.sh`，只修改测试、benchmark 编排与文档，kernel、权重 preshuffle、Up 交错方式及精度阈值均未改动。

查阅 [PR #56](https://github.com/tingqli/pyhip/pull/56)：当时 benchmark 无参数默认测两个阶段，但只有 Qwen3.8 尺寸；该 PR 的精度命令仅指向 `test_gr_read.py`，不会自动发现后来新增的 Qwen4/FP64 测试文件。当前 Python 旧入口继续默认 Qwen3.8，新的 shell 入口默认覆盖两种 shape。完整 pytest 与完整 CLI batch 矩阵的覆盖不同，因此精度脚本同时运行它们，再追加原实验的 567+243 个真实权重扩展检查。

两种 shape 的性能测量在同一进程顺序执行，整次只做一次启动空闲检查。若用两个独立进程直接串接旧命令，第二次启动可能读到上一轮测试滞后的 SMI 利用率。这是测试自身造成的误判，不能通过删除启动检查或修改 GPU 设置来规避。

性能默认测随机 BF16 权重，decode 用 Graph、prefill 用 eager；它是沿用 PR #56 口径的完整性能矩阵。前面各节优化收益来自 81 对真实权重的同设备 Graph A/B，比较数字时必须同时对齐工作集、采样方式和运行版本。报告按 shape 分开保存，包含硬件入口快照、源码哈希、原始样本及 Markdown 表格。

精度扩展脚本已迁到 `tests/ops/gr_read/check_model_weights.py`。要求恰有 81 对主干 HC，避免空索引或不完整 checkpoint 被当作验收成功；报告记录计划与完成例数，失败时保留 `complete=false` 和出错组合。所有 shell 管道启用 `pipefail`，日志经 `tee` 保存后仍向调用方返回失败状态。

### 入口验收

环境仍为 MI308X/gfx942、FlyDSL 0.5.5、PyTorch 2.10.0 / ROCm 7.2.4。从 `/app` 用绝对路径执行脚本，验证其不依赖当前工作目录。

- 默认精度脚本完整通过，退出码 0：212 项 pytest，0 failed / 0 skipped；其中新增 11 项覆盖默认矩阵、唯一硬件检查、报告冲突、错误中止和 shell 参数转发。
- 两种 shape 各 64 档 decode、21 档 prefill 精度矩阵通过；每种 shape 验证 25,344 次 prepared/public Graph replay，合计 50,688 次。
- 567+243 个真实权重组合完整通过；P 全部与独立 FP64 oracle 逐位一致，Y 满足原容差，public/stage 逐位一致。报告：`/tmp/pyhip-gr-read-accuracy.CtMc9M/`。
- 性能仅做入口 smoke：两种 shape × decode T1/17 + prefill T65/128，保留固定对照，GPU2。每档 Down/Up/Total/对照和 JSONL/Markdown 输出通过，整次只查询一次启动硬件状态。报告：`/tmp/pyhip-gr-read-perf.Kt9GTu/`。本轮没有重跑完整 170 档默认性能采样，也不使用单样本 smoke 数字判断优化收益。

性能 smoke 命令：

```bash
./scripts/test_gr_read_perf.sh --gpu 2 \
  --decode-rows 1 17 --prefill-rows 65 128 \
  --decode-weights 2 --decode-rounds 1 --decode-samples 1 \
  --prefill-buffers 2 --prefill-warmup 1 --prefill-iters 1
```

## 2026-12-08：在 LDS 读取时完成 BF16 位对齐

基线 `f1ecd4a`，实验和验收仅使用用户指定的 GPU4–7；当前 FlyDSL 0.5.5、MI308X/gfx942/80 CU。正式改动只在 Qwen4 prefill Down，保持原 N16/K32 preshuffle、Up 交错布局、FP64 MFMA K 顺序、BF16 D/P/Y 边界及独立 FP64 oracle。

### 哪些尝试没有形成稳定收益

- 每 2/4 个操作数一组提前转换基本不变。整组提前转换在 81 对真实权重的 T4096 pair 只提升约 0.6%，T128 反而从 188.52 增至 200.13 µs，未采用。
- 将 LDS 元素扩大为 FP32，暂存由 9 KiB 增至 18 KiB；三对权重 T4096 pair 从 1122.38 增至 1385.97 µs。减少消费者侧的 shift 要同时考虑 LDS 容量、访存及寄存器代价。
- 强制提前做全部 FP32 位对齐、用整数构造 FP64，以及每 wave 增加独立 M/N 累加块，均没有胜过当前基线。保持数学等价并不能保证生成代码更快。
- 无 padding 的 LDS XOR 布局，以及两 wave workgroup，只在部分小 T 略有收益，大 T 没有稳定改善。T512 的两 wave/swizzle 版本虽然 Down 略快，pair 却从 232.53 增至 274.02 µs，说明不能用单阶段时间替代公共串联时间。

### 采用的实现

保留 9 KiB、每 wave 独立的 BF16 LDS 布局。每个 K32 tile 用 `ds_read_u16_d16_hi` 读出八组 W/X，直接将 BF16 放入寄存器的高 16 位；先清零目标寄存器低半字，因此结果就是精确的 FP32 编码，再用 `v_cvt_f64_f32` 扩展。这里没有增加数值舍入，也没有用 FP32 做 dot 累加。

一次 inline-ASM 返回 16 个标量，只传 W/X 两个 LDS 基地址，各 K4 step 用立即数 offset。输出使用 early-clobber 约束，避免清零覆盖地址；memory clobber 与原 native LDS stores 保持顺序，ASM 内部的 `s_waitcnt lgkmcnt(0)` 在结果被 LLVM 消费前完成全部读取。

首个多指令原型曾因用分号连接 AMD 汇编而失败：后续指令被当成注释，独立读取测试也失败。改成换行后，通过完整位模式验证。这个失败版本未进入正式 kernel，相关源码和日志保留在实验目录。

该方案在小 T 会退化，所以在 host launcher 中以 T1024 为阈值选择独立 GPU kernel；小 T 保留原 native BF16 load。没有在 K 循环中加入动态分支。公共 trace 验证 T128 和 T1024 的三次稳态调用各是三组 Down/Up，仍为每次两个 kernel；两个 Down 均为 9216 B LDS、0 Scratch。仅预热 T1023 后，在一张 Graph 中捕获 T1023/1024/1025 并改变输入 replay，也通过了独立 FP64 校验。

### ATT 证据与剩余热点

按用户的 kernel-trace-analysis skill 使用原分析器；T4096 公共 host 入口的基线和当前版本各取两个稳态 dispatch。基线 `other` 占 stall 的 70.2%–70.6%，高位读取后为 59.1%–59.3%；原先显著的 BF16 位对齐 shift 从消费链上移除，主要热点变为 `v_cvt_f64_f32`。VMEM-wait 占比从 11.0%–11.3% 上升到 23.3%–23.4%。这说明下一步应同时检查转换调度和全局读取到 LDS 的等待，不能只看 `other` 一栏。

分析器将 ISA 与匹配的 kernel-trace metadata 合并后，两侧均报告 72 VGPR、96 SGPR、9 KiB LDS，资源上限 7 waves/SIMD。不能直接把 CSV 中偏低的 VGPR 字段当成最终寄存器分配，也不能将资源上限当实测驻留量。ATT 的 stall 占比用于解释热点；以下速度比来自独立、无 profiler 的同设备 A/B。

### 公共入口 A/B

GPU7，81 对真实主干权重，相同 X/W/Y，双方每次调用均申请 P。Graph 每图两轮权重、每样本三次 replay、两轮各三个样本，第二轮反转顺序。七档的所有最终输出都与冻结基线逐位一致。

| T | f1ecd4a Total（µs） | 当前公共入口（µs） | 加速比 |
|---:|---:|---:|---:|
| 128 | 188.040 | 188.122 | 1.000× |
| 512 | 232.126 | 232.084 | 1.000× |
| 1023 | 366.840 | 366.906 | 1.000× |
| 1024 | 366.767 | 353.808 | 1.037× |
| 1025 | 375.128 | 359.721 | 1.043× |
| 4096 | 1118.145 | 1047.503 | 1.067× |
| 16384 | 4358.706 | 4076.275 | 1.069× |

原始样本、冻结基线、失败原型及 ATT 输入位于 `/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_conversion_20261208/`。这是 standalone Graph 算子时间，未测整模型吞吐；不能与默认性能脚本的 prefill eager 数字直接比较。

### 接入后的完整验收

使用 `./scripts/test_gr_read_accuracy.sh --gpus 4,5`，退出码 0：223 项 pytest 通过，0 failed / 0 skipped；两种 shape 各 64 档 decode 和 21 档 prefill 完整矩阵通过，共 50,688 次 prepared/public Graph replay。810 个真实 checkpoint/shape 组合全部通过：P 与独立 FP64 oracle 逐位一致，Y 满足原容差，public/stage 逐位一致。

新增 11 项 pytest 覆盖全部 BF16 编码的高位读取及 FP64 扩展、中点抵消、T1023/1024/1025 的双 shape/cache/Graph/guard、非零 storage offset、跨设备和非默认 stream。全量日志及 JSON/XML 保存在上述实验目录的 `accuracy/`，`verification.json` 汇总范围、结果和当前源码哈希；preshuffle、Up、precision、decode 所在文件均与 `f1ecd4a` 保持一致。

## 2026-12-08：跨迭代预取与 FP64 转换分组

本轮基线是上一节高半字工作区版本，冻结为 `prefill_pipeline_20261208/baseline_high_half.py`；git HEAD 仍为 `f1ecd4a`，本轮对照按冻结源码区分。继续使用 GPU4–7、当前 FlyDSL 0.5.5、MI308X/gfx942/80 CU。preshuffle、Up、Qwen3.8、decode、FP64 K 累加顺序和数值边界保持不变。

### 先看实际 issue/use 距离

基线的 LLVM 已经提前发出部分下一块全局读取，但很快将它们写入 LDS，在第一条或前几条 MFMA 前就出现 `s_waitcnt vmcnt(...)`。源码中较早写一个 load 还不足以保持足够的预取距离。

当前方案在循环前加载 K0，循环携带下一块的两个 `vector<4xi32>` packet；每次先发出 K+1 的 load，再处理当前块。最后 K255 从 loop result 单独计算，不发出越过 packed 行的 K256 load。W/X 继续使用原 16-byte load，LDS 仍是按 wave 分区的 9 KiB。

每四步 FP64 转换用空 inline-ASM 的输入约束延长操作数生存期，减少紧接 MFMA 后复用同一输入寄存器的压力。它是生存期锚点，最终 ISA 仍会把部分转换与 MFMA 交错。块尾 `rocdl.sched_barrier(0)` 约束编译器排指令，避免下一块 LDS store 过早消费预取值；没有增加硬件 `s_barrier` 或跨 wave 同步。

最终 ISA 确认：下一块 VMEM 请求跨过当前块计算，下一轮 LDS stores 位于这些 MFMA 之后；FP64 转换更多使用独立寄存器对。仍为完整 K8192、每个输出原顺序的 2048 个 K4 MFMA step，没有拆分累加或少算。

### 候选对照与资源代价

先用三对真实权重作 smoke，再将选定方案扩展到全部 81 对。下表是各候选自己所在同一次 A/B 的 T4096 pair 时间，单位 µs；每一项均通过 P/Y 位级对照和三对独立 FP64 抽查。

| 候选 | 上轮高半字基线 | 候选 | 结论 |
|---|---:|---:|---|
| 单块预取 | 1047.80 | 1011.53 | 有收益，但部分未来 LDS stores 仍提前 |
| 四步转换分组，无预取 | 1045.00 | 992.28 | 在高半字路径上有效，小 T 不佳 |
| 单块预取＋四步分组，无尾部调度屏障 | 1047.94 | 1011.06 | 简单叠加没有保留两者收益 |
| 单块预取＋四步分组＋调度屏障 | 1044.30 | 986.95 | 选定方案；小 T 也明显改善 |
| 单块预取＋八步分组＋调度屏障 | 1050.51 | 993.15 | 与四步接近，本轮选择四步 |
| 两块预取＋四步分组 | 1048.00 | 1030.26 | 更多预取没有更快 |
| 三块预取＋四步分组 | 1043.84 | 1049.63 | 退化，未采用 |
| 单块预取，恢复 native BF16 LDS 读取 | 1048.98 | 1128.09 | 保留高半字读取更好 |

使用 `isa-resource-diff` 原工具对相同 T4096、gfx942 的单一 kernel dump 比较：编译态 VGPR metadata 为 44→58，SGPR 25→24，VGPR/SGPR spill 都为 0，Scratch 为 0，LDS 仍为 9216 B。工具因 VGPR 增加返回资源回归，实测性能仍改善；不能把资源回归直接等同于速度回归。编译态 metadata 与 ATT dispatch 的资源估计分别保存，不将其混作实测驻留量。

### ATT 验证

按 kernel-trace-analysis、prefetch-data-load、isa-resource-diff skills 使用原分析器。T4096、四对真实权重的 Down 对照中，两个 dispatch 的全局等待已显著减少：例如 dispatch 20 的 VMEM-wait 占 stall 从 26.3% 降至 1.8%，总采样 stall 从 110.48M 降至 96.49M。正式公共入口的两个额外 dispatch，VMEM-wait 为 1.4%–1.6%。这些是采样的 issue-stall 指标，性能加速比仍只来自无 profiler A/B。

等待被隐藏后，转换、预取地址计算和寄存器移动仍占主要 stall。`other` 占比上升到约 73%，不能据此判断整体更慢，也不能宣称 FP64 转换已经消失。下一轮应围绕这些具体指令分析，并保持本次已验证的 issue/use 距离。

### 正式公共入口 A/B

GPU7，81 对 Qwen4 主干真实权重；相同 X/W/Y，两侧每次调用都申请 P，Graph 两轮权重、每样本三次 replay、两轮各三个样本，第二轮反转顺序。八档各 81 对输出均与上一轮逐位一致。

| T | 上轮高半字版 Total（µs） | 当前公共入口（µs） | 加速比 |
|---:|---:|---:|---:|
| 65 | 185.575 | 120.729 | 1.537× |
| 128 | 188.290 | 124.428 | 1.513× |
| 512 | 232.233 | 198.876 | 1.168× |
| 1023 | 366.911 | 310.827 | 1.180× |
| 1024 | 353.991 | 310.888 | 1.139× |
| 1025 | 359.326 | 313.928 | 1.145× |
| 4096 | 1047.852 | 988.908 | 1.060× |
| 16384 | 4078.060 | 3892.258 | 1.048× |

小 batch 也有稳定收益，因此新 pipeline 统一用于 Qwen4 prefill，取消上一轮 T1024 的 host 分流。仍是单 Down＋单 Up，preshuffle 方式和接口不变。上述数据是 standalone Graph 算子时间，不能直接与默认性能脚本的 prefill eager 时间或整模型吞吐比较。

原始样本、所有候选、冻结基线、ISA dump/资源差异、ATT 报告和可重读输入均保存在 `/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_pipeline_20261208/`。

### 接入后的验收

`./scripts/test_gr_read_accuracy.sh --gpus 4,5` 完整通过，退出码 0：226 项 pytest，0 failed / 0 skipped；两种 shape 各 64 档 decode、21 档 prefill 完整矩阵，共 50,688 次 prepared/public Graph replay；810 个真实 checkpoint/shape 组合全部通过，P 相对独立 FP64 oracle 的最大绝对误差为 0，Y 满足原容差，public/stage 一致。

本轮新增 K8096/8128/8160 的三项中点抵消检查，与原 K0/32/64 检查一起覆盖 prologue、loop-carried 传递和最后一块 epilogue；原向量坐标、K 尾部、storage offset、guard、NaN padding、Graph、stream/双卡和全部 BF16 编码检查继续通过。最终公共 trace 验证每次仍只有 Down/Up 两个 kernel，Down LDS=9216 B、Scratch=0。完整 JSON/XML/日志在上述实验目录的 `accuracy/`，`verification.json` 和 `manifest.json` 保存结果、冻结基线身份及当前源码哈希。

## 2026-12-08：消除 packet 拷贝、复用转换结果低字

基线为上一节统一 pipeline 的工作区版本，冻结在 `prefill_registers_20261208/baseline_pipeline.py`，按源码哈希与上一轮 `verification.json` 对应。仍使用 GPU4–7、FlyDSL 0.5.5、MI308X/gfx942/80 CU；preshuffle、Up、Qwen3.8、decode、FP64 K 顺序及 BF16 D/P/Y 边界不变。

### 先纠正源码行归因

基线 ATT 将部分热点映射到 `next_tile` 源码行，但其中最大的指令是 `v_mov_b64`，用于把当前 packet 拷贝到临时寄存器，给下一次 load 腾出目标寄存器。真正的地址递增 `v_add_u32` 是另一个热点。不能把该源码行的全部 stall 当成整数地址计算成本。

采用的第一项改动是把当前 packet 写入 LDS、完成 LDS wait 后再发出下一次 load，直接复用 packet 寄存器，消除循环中的四条 `v_mov_b64`。下一块仍在当前块的 LDS 读取、转换和 MFMA 期间加载。

第二项改动是复用 FP64 **操作数**的低字，减少高半字 LDS 读前的清零。有限 FP32 精确扩展成 FP64 时低 29 个尾数位为零，而 `ds_read_u16_d16_hi` 只要求保留的低 16 位为零。初次设零后，将转换结果 bitcast/truncate 得到的低 32 位作为下一轮 inline-ASM 的匹配输入；高 16 位由新 BF16 数据覆盖。FP64 转换仍使用相同指令，累加器和数学公式不变。

四轮变化输入的全部 65,536 种 BF16 编码检查通过，包括正负零、无穷、NaN。ISA 中 16 次清零只在循环前出现，大 batch 路径的 packet 拷贝也消失，转换可在同一偶数寄存器对内完成。

### 工作集决定 load/store 顺序

三对权重 smoke 中，组合方案的 T128/1024/4096 均有收益；扩大到 81 对权重后，T65/T128 的“先写 LDS”版本却退化约 2%。保留提前发 load 的顺序、仅复用转换低字，小 T 改善约 3%。因此最终两条路径都复用低字，T≤320 提前发 load，T≥321 先写 LDS，由 host 选择，仍是一个 Down 和一个 Up。

81 对权重的边界对照：T320 的提前发 load 版本为 132.596 µs，先写 LDS 版本为 138.215 µs；T321 则分别为 181.727/140.878 µs。阈值 321 来自当前 80 CU 环境；未将这一切换点外推为其他硬件的最优配置。

其他尝试：scalar offset 没有形成稳定收益；双 tile 手工展开可略减部分开销，但不及组合方案；跨迭代保留原 FP32 值也能省清零，但比复用 FP64 低字需要更多寄存器。编译态 ISA diff：基线 VGPR metadata=58，最终小 T 路径=66、大 T 路径=57；两者 spill/Scratch=0，LDS=9216 B。小 T 路径接受了寄存器增长，以实测时间和正确性验收；不由这些数字直接推断实际驻留量。

### 公共入口 A/B

GPU7、81 对真实主干权重、相同 X/W/Y，两侧逐调用申请 P。Graph 每图两轮权重、每样本三次 replay、两轮各三个样本，第二轮反转顺序。九档各 81 对输出与冻结基线一致。

| T | 上轮 pipeline Total（µs） | 当前公共入口（µs） | 加速比 |
|---:|---:|---:|---:|
| 65 | 120.591 | 116.372 | 1.036× |
| 128 | 124.909 | 121.383 | 1.029× |
| 256 | 137.114 | 132.500 | 1.035× |
| 320 | 136.803 | 132.780 | 1.030× |
| 321 | 185.410 | 140.453 | 1.320× |
| 512 | 198.672 | 156.222 | 1.272× |
| 1024 | 310.886 | 292.723 | 1.062× |
| 4096 | 987.940 | 935.748 | 1.056× |
| 16384 | 3894.018 | 3735.749 | 1.042× |

这仍是 standalone Graph 算子时间，不与 eager 或整模型吞吐直接比较。新 ATT 中 packet 拷贝和每轮清零热点已移除，FP64 转换仍是主要热点；调整发射顺序也会改变 VMEM wait，不能仅按一个 stall 占比判断好坏。所有 ATT 指标继续由原 skill 分析器计算，速度比取上述无 profiler A/B。

### 验收与复现

完整精度入口 `./scripts/test_gr_read_accuracy.sh --gpus 4,5` 通过：229 项 pytest，0 failed / 0 skipped；两种 shape 的完整 decode/prefill 矩阵，共 50,688 次 prepared/public Graph replay；810 个真实权重组合，P 对独立 FP64 oracle 最大绝对误差为 0，Y 满足原容差，public/stage 一致。

本轮强化全部 BF16 编码检查为四轮变化输入，并增加 T319/320/321 的 Graph/guard 用例；仅预热 T319 后，在同一张 Graph 捕获 T319/320/321、改变输入再 replay，也通过独立 FP64 校验。两条候选另经 300 次 live-prefix/NaN-padding/guard replay 检查。

源码、负结果、边界 A/B、ISA/ATT、完整精度日志和 JSON/XML 保存于 `/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_registers_20261208/`；`manifest.json` 标明冻结基线和当前源码哈希，`verification.json` 汇总验收。

## 2026-12-10：按 PR126 报告优化 Qwen4 decode conc 1–32

用户提供 `/tmp/hc_mix_pr126_comparison_7u_qh01t.json`，PyHIP 基线为 `4e545169`，Triton 为 [apinge/sglang#126](https://github.com/apinge/sglang/pull/126) 的 `f99cce2403b648f12222c44036f0bd1a7d408f6b`。已冻结该 commit 的 `hc_mix_decode.py`，SHA256 与报告中的 `a8d8e7e969d8d7b3fc3b3d7353d614df85954a4cca7cd6b34bc99c25f852d0d0` 一致。

范围是 token 并发 T1–32，不是 tensor-parallel 度；只使用 GPU6、7。按用户要求，没有重跑整套旧 PyHIP/PR126 对照，已有报告保留为基线，本轮测候选策略和更新后的公共入口。因此下表是与给定报告的比较，不是新一轮旧/新交错 A/B。输入仍为 81 对主干真实 HC 权重、seed=7300+T，双方调用各自分配输出/工作区；新 API 使用每图两轮权重、每样本三次 replay、两轮各五个样本。

报告的主要 decode 差距在 T1；T2/4/8 原本接近，T17/32 原 PyHIP 已快于 PR126。T65/96/128 走 PyHIP prefill，而且中间 BF16 舍入合同不同，本轮保持不变。

### rocprof 找到的瓶颈

使用用户的 kernel-trace-analysis skill 原分析器，T1/T16/T32 各取两份 Down/Up ATT，并保留匹配的 kernel trace CSV。

- T1 Down 的 VMEM-wait 占采样 stall 83.5%，T16 为 84.6%。原 grid 只有 64 个 workgroup，设备为 80 CU；这是源码推导的并行规模，不能当作实测 occupancy。
- T1 Up 的 VMEM-load/VMEM-wait/LDS-wait 为 46.8%/18.0%/16.7%，还承担了完整 M16 tile 的无效物理行处理。
- T32 Up 的 VMEM-wait 为 68.3%，第一次 GEMM 前的操作数等待占全部 stall 55.85%。Up 的寄存器与约 24.5 KiB LDS 同时限制资源上限。

### 最终配置

| T | Down split / waves / BK | Up | 目的 |
|---|---|---|---|
| 1–8 | 8 / 8 / 128 | M16/N128，8 waves，预载 W；跳过无效物理行的激活 | Down grid 64→128 workgroups，缩短每 wave 的 K 路径 |
| 9–16 | 4 / 4 / 128 | 8 waves，保留 W 预载；有尾行时跳过无效激活 | 避免继续增加 split 带来的 Up 归约成本 |
| 17–18 | 原 Down 配置 | 8 waves，保留无 EXEC 分支的 masked-P 读取 | 保持权重加载调度空间 |
| 19–32 | 4 / 4 / 512 | 同上 | 每 wave 一片 K，减少 Down 迭代/等待链 |

T33–64 和 Qwen3.8 保留原配置；prefill kernel 与精度函数未改。Down/Up 仍为两个 kernel，权重继续读取同一份 N16/K32 与 H64 交错 packed 数据。

内部 FP32 P 改为 `[S,T,R]`，只有 Qwen4 T1–8 为 S=8，其余为 S=4。`decode_split_k()` 统一选择分片数，准备对象记录 `split_k`；分配、地址观察器、guard 和 FP64 partial 检查均同步。无效行必须映射到**整个 S 分片缓冲之外**，不能继续硬编码原来的四分片终点。外部 `gr_read`/`prepare_weights` 调用参数不变。

### 没有采用的方案

- SIMT GEMV、协作计算 hidden 的 GEMV、多个 N/wave 组合均验证过。部分 T1 版本有收益，但不覆盖 1–32，也没有胜过最终组合，未修改权重布局去迁就这些方案。
- 单独增大 Up BK、全部预载 W 或显式 W prefetch 没有形成稳定收益。不能把源码前移 load 直接当成延迟已经隐藏。
- 更大的 M/N tile、16-wave Up、复用 hidden/logits LDS 也没有稳定胜出，保留为负结果。
- Split16 在 T1 接近 Split8，但其他小 T 较慢；Split32 增加了 Up partial 归约开销，Total 更差。最终只在 T1–8 使用 Split8。
- 小 batch 可跳过无效行激活，因为 W 已经提前加载；T17+ 引入同样的 EXEC 分支会限制编译器移动读取，因此保留原 masked-address 路径。

### 新公共入口结果

| T | 报告中旧 PyHIP（µs） | 本轮新 PyHIP（µs） | 报告中 PR126（µs） | 相对旧 PyHIP |
|---:|---:|---:|---:|---:|
| 1 | 10.545 | 8.070 | 7.577 | 1.307× |
| 2 | 10.718 | 8.363 | 10.834 | 1.282× |
| 4 | 10.831 | 8.668 | 10.947 | 1.249× |
| 8 | 11.049 | 10.159 | 11.170 | 1.088× |
| 16 | 11.758 | 11.200 | 11.520 | 1.050× |
| 17 | 14.340 | 13.749 | 16.568 | 1.043× |
| 32 | 15.271 | 13.438 | 17.863 | 1.136× |

全部 T1–32 的新耗时和样本均已保存；表中只列原报告有对照的档位。T1 仍比该报告中的 Triton 慢约 6.5%，未宣称全档超过 Triton；其余已有对照的 T≤32 档位更快。原报告没有给出的中间档位，不虚构旧值或加速比。

更新后的 ATT：T1 Down 的 VMEM-wait 为 57.9%，Up 资源估计从 176 VGPR / 2 waves-per-SIMD 上限变为 104 / 4；T32 Up 的 VMEM-wait 从 68.3% 降到 53.8%。T1 Up 的 barrier 占比升到 38.7%，仍值得后续研究。改变了 wave/grid 数量后不能直接比较跨 wave 汇总周期，更不能把这些比例当作延迟降幅。

### 验收和证据

- 完整 GR read pytest：242 项通过；包含 Qwen3.8、Qwen4、prefill、Graph/guard/stream/双卡、真实 checkpoint 抽样和已有 FP64 舍入回归。
- 更新后的公共 API：32 档 × 81 对真实权重 × 初始/改变 X，共 5184 次最终 Y 对独立 pure-FP64 检查，保持原 `rtol=0.01, atol=0.005`。
- Qwen4 T1–32 的完整 decode CLI：6528 次 prepared/public Graph replay；Qwen3.8 T1–64：25344 次。各 Down partial 继续以对应 K 段的 FP64 dot 和原更严格阈值验收。
- 验证 P 的实际分配/导出 metadata：T1/8 为 8 分片，T9/32/33 为 4 分片；测试与 benchmark 没有保留错误的四分片长度假设。

报告、精确版本的 PR126 源码、全部候选与负结果、原/新 ATT 和原始样本保存在 `/app/ai-framework-labs-private/hyperconnection/qwen4/decode_pr126_20261210/`。`public_updated.json` / `.md` 记录全部 32 档，`manifest.json`、`verification.json` 记录身份和验收。当前只优化指定的 decode 范围，不据此声称 prefill 或整模型吞吐改善。

## 2026-12-10：评估 T33–64、T64→65 和 MTP verify

本轮基线 `e0b2f9f`，只使用 GPU6、7、当前 FlyDSL 0.5.5。评估脚本没有修改生产 kernel、preshuffle、公共阈值或数值基准。旧 PyHIP/PR126 性能继续复用用户给定报告，没有重跑旧比较。完整分析及命令在 `/app/ai-framework-labs-private/hyperconnection/qwen4/gr_read_decode_boundary_assessment.md`，原始结果在同目录的 `decode_boundary_20261210/`。

### 小 batch 配置不能机械推广

将 Qwen4 Up 的 8 waves 延伸到 T33–64，保持 Down M16/N64、4 waves、BK128、split4，是本轮最佳候选。T33/48/64 分别为 18.861/19.441/20.585 µs，用户报告中的相同生产实现为 19.573/20.125/21.928 µs，约减少 3.6%/3.4%/6.1%。这是新候选与历史结果的比较，不是同轮旧/新交错 A/B。

把 T19–32 的 Down N32/BK512 一起推广则退化：T64 为 22.866 µs；N64/BK512 也以 21.069 µs 落后于保留 BK128。T64 Up8 的独立 Down/Up 为 8.88/12.34 µs；N32/BK512 的 Down 增至 11.20 µs。后续应针对 T33/48/64 分析 Up 和 grid/split-K，不把此前 T32 ATT 的占比当作新尺寸的测量。本轮没有采集新 ATT。

### 64 是 host 限制，扩展快但有数值前提

私有脚本直接组合 decode factories，可以运行 T65–128。Up8 候选的 T65/68/80/96/128 为 21.047/21.156/21.383/29.206/33.987 µs；原报告 prefill 的 T65/96/128 为 116.406/118.959/121.122 µs。性能空间明显，但 T128 仍比 PR126 历史结果 31.276 µs 慢约 8.7%。未据此改 `DECODE_MAX_ROWS`。

81 对真实主干权重，Graph 每图两轮权重、每样本三次 replay、两个反转顺序的 round × 五个样本。所有候选共 5184 次 pair/input 的 pure-FP64 decode 检查通过；Up8 候选本身为九档 × 81 对 × 两个输入状态，共 1458 次。

同一候选对现有 BF16 D/P/Y 边界的独立 FP64 prefill oracle **未通过**：T65/96/128 初始输入各有 3/12/13 个超差元素，改变 X 后各有 7/8/12 个。两套 oracle 自身也会超差，说明这里同时存在数值约定切换。仍使用原 `rtol=0.01, atol=0.005`；少数超差不能视为通过，也不能靠补一个 BF16 cast 就认定已有 Down 中点/抵消回归被满足。

### Verify 的物理行数和路由建议

核对 PR126 精确 commit 的启动脚本：默认 MTP 3 steps、topk1、draft tokens=4、最多 32 requests。固定 stride verify 的行数是 `padded_batch_size × 4`，所以并发 16/17/24/32 在无额外 padding 时对应 T64/68/96/128。MTP 层数不是 verify token 数。其 Graph verify 不启用 sequence-parallel 行拆分；eager 的一般配置应另看实际输入张量。

当前 HC/PyHIP 路由没有 phase 参数，仅按物理 T 选择 decode/prefill。GR read 逐行独立，verify 在算法结构上适合小 batch decode 风格实现；但这不意味着可以隐式更改其数值约定。建议先接入 T33–64 Up8 并完整回归，再开发保留既有独立 FP64/BF16 边界约定的 T65–128 verify 快路径。将来若显式选择 pure-FP64 decode 约定，应将其作为单独的数值策略、缓存身份和整模型验收事项，不通过阈值调整暗中完成。

### Graph 测量的生命周期经验

首轮私有脚本同时保留多个候选的 Graph，却释放了早先候选的 FlyDSL compiled artifact，导致 HIP module 生命周期短于 Graph，重放时 fault。修正后显式保留所有 compiled artifact 与 stage buffers 直至 replay 完成并同步。三对 smoke 和全部 81 对正式评估均成功；失败尝试没有 timing report，不计入结果。原始日志、成功报告、冻结源码和哈希均已保存。

## 2026-12-10：Up8 验收、FP64 小 batch 中间状态与后续约束

本节对应用户要求先保存的中间状态，随后按 BF16 MFMA / FP32 累加方案重新开发；**FP64 MFMA 小 batch 版本不是最终生产方案**。证据目录为 `/app/ai-framework-labs-private/hyperconnection/qwen4/verify_fastpath_20261210/`。

Qwen4 T33–64 Up8 已接入公共入口。完整精度脚本 `scripts/test_gr_read_accuracy.sh --gpus 6,7` 通过：247 项 pytest、Qwen3.8/Qwen4 全部 decode/prefill 矩阵、合计 50,688 次 prepared/public Graph replay，以及两份 Qwen4 checkpoint 的 810 个真实权重组合；P 全部逐位等于独立 FP64 oracle。公共 API 的 T33–64 全 32 档、81 对权重、两个输入状态共 5184 次检查也通过；T33/48/64 分别为 18.821/19.391/20.616 µs。原始数据在 `up8_accuracy/` 和 `up8_public.json`。

中间候选将 T65–128 的 Down 改为 workgroup 内的 FP64 K 分段归约，仍输出 BF16 P，配合原 prefill Up；N16 tile，T65–80 为 8 waves，其余为 4 waves。全部 81 对权重的六档私有实验通过，P 位级一致；公共入口只完成了 T65–68，用户要求暂停后停止了剩余验收，`verify_public.json` 保留 `complete=false`。新增分片边界、中点、Graph/guard 定向回归为 49 passed。**未完成该候选的最终完整验收**，不将 Up8 的完整验收混作这份新 Down 的验收。

按 kernel-trace-analysis 原分析器检查全部 81 对权重循环中的两个 dispatch：正式 T64 decode 的 Down VMEM-load/wait 合计约 80%，Up 为 57%–59%，支持访存主导的判断。PMC 的 L2 hit 为 Down 16.9%、Up 49.6%，32B partial 接近 0%。FP64 T65 候选的 Down 则有约 20% MFMA、13% VMEM wait，以及明显的 FP64 转换、LDS 和同步成本。占比是采样 stall 分类，不是延迟分解，也不足以断言 HBM 带宽饱和。原始 ATT/PMC、YAML、分析器报告保存在上述目录；rocprof 用 ROCR_VISIBLE_DEVICES=7 限定单卡，性能数字来自无 profiler Graph。

用户明确要求后续生产矩阵计算以 **BF16 MFMA / FP32 累加**为基础，保留独立 FP64 oracle、原容差、D/P 舍入节点和已知失败案例，并分别分析 Down 累加、D/P 舍入和 SiLU 误差，再验证分段、补偿或不确定舍入校正。此前全部 Qwen4 prefill Down 都使用 FP64 MFMA，从 `d39523b` 开始；这是一项实现选择，不能由 FP64 验收要求推导为必须使用 FP64 MFMA。Qwen3.8 和权重 preshuffle 必须保持原样。

`fp32_boundary_probe.json` 保存了 BF16 MFMA / FP32 partial 后用 FP64 合并仍失败的负例：精确 `-18.5625 ± 2^-24` 在 FP32 partial 内已经变为相同的 `-18.5625`，导致 P 的一个邻值错误并超过原容差。覆盖 K0/32/64、同一 K4 的 K0/1/2，以及末尾 K8096/8128/8160。该结果排除了直接切回普通 FP32 的做法；后续必须验证更准确的累加/校正，不能放宽基准。

## 2026-12-10：BF16 MFMA / FP32 补偿与选择性舍入校正

用户要求先提交中间状态，已保存为 `aacace1`，随后重新实现全部 Qwen4 prefill Down，移除 FP64 MFMA。新矩阵路径为 BF16 MFMA / FP32 K16 分段与 TwoSum 补偿；利用绝对值点积界定误差，只校正不确定的 BF16 D 舍入。校正优先用补偿 FP32 标量点积，仍不确定或指数异常时逐点使用标量 FP64。分片最终合并、直接 RNE 和区间判断仍有标量 FP64，不能将“无 FP64 MFMA”写成“生产完全没有 FP64”。

误差按层拆分：T128/W4、81 对真实主干权重中，长段 FP32 / K16 普通合并 / TwoSum 的 raw-D 最大误差分别为 3.918e-5 / 1.939e-5 / 1.223e-6；D 舍入差异为 837 / 629 / 97，P 差异为 805 / 602 / 93。加入校正后 D/P 差异为 0。该批次未校正的 Y 也没有超差，因此不能只看最终 Y 抽查；保留的中点反例仍会令普通 FP32 失败。

SiLU 穷举 65,536 个 BF16 输入：原 approximate reciprocal 有 21 个有限结果不同；改用 FP32 exp/div 后剩余 17 个负值下溢尾部；正常范围 FP32 exp/div 加范围极端处的标量 FP64 后全部通过，没有硬编码 23.75 的输出。

独立绝对值点积检查抓出了实现错误：FlyDSL 0.5.5 将未显式定宽的整数掩码运算提升为 i32，直接 bitcast BF16 后插入零半字，导致误差界约低估一半。即使 P/Y 抽查通过，也不能接受这一界。修复先转回 Uint16 再 bitcast，并将旧结果隔离到 `before_bound_fix/`。最终 absolute-dot 相对独立 FP64 的最大相对差约 7.23e-7，满足界限。加入队列坐标/绝对值点积、满容量重放、Int32 guard、subnormal 与 FP32 溢出抵消检查。

生产预取保持算术顺序；BF16 P 和原 Up 保留。Qwen4 prefill 现在为 Down、校正、Up 三个 kernel，校正队列由调用独占，每次覆盖计数，不需要清零 launch。公开 API 参数不变，`run_down()` 包含两个 kernel。T1–64 decode、Qwen3.8 kernel/配置、N16/K32 preshuffle 和 Up H64 交错布局不变。

修复后的验收：271 项 pytest 全通过；两种 shape 的默认完整矩阵通过，50,688 次 prepared/public decode Graph replay；两份 Qwen4 checkpoint 的 810 个真实权重组合全部通过，P 与 FP64 oracle 一致。T65–128 的 64 档 × 81 对 × 两组输入，共 10,368 次公共/准备对象检查通过；T512/4096 的额外 324 次也通过。原容差、oracle 与已知失败案例保留。

无 profiler、81 对权重、API 每次分配 P/Y/queue、两轮权重/Graph、每样本三次 replay、两轮各五样本：T65/96/128 为 71.553/100.333/110.723 µs，用户历史报告中的 FP64 版本为 116.406/118.959/121.122 µs。**大 prefill 有明显退化**：T512/4096 当前为 330.704/2333.197 µs，12-08 历史公共记录为 156.222/935.748 µs；历史协议各轮三样本、每次分配 P，不能当作新一轮严格 A/B。此版本是数值正确的 BF16 基础，未完成性能优化。

最终 ATT：主 Down 的 other/barrier/VMEM-wait 约 43%/30%/22%；校正 kernel 的 VMEM-wait 为 89%–91%；Up 仍以访存 stall 为主。`functools.py` 的热点是 debug 聚合，应按具体 ISA 判读。校正单包预取候选只获得小幅局部收益，未纳入本轮已验收版本。ISA 复核两种 Down 配置均无 FP64 MFMA，FP32 round mode=0，TwoSum 无 reassociation，spill/scratch=0。243 次公共 trace 调用均按三个 kernel 的顺序提交；检查必须按 Dispatch_Id 排序，CSV 原始行顺序并非提交顺序。

完整分析：`/app/ai-framework-labs-private/hyperconnection/qwen4/gr_read_bf16_precision_rework.md`。全部实验、负结果、重跑记录、源代码快照和原始样本位于 `bf16_accuracy_20261210/`，最终验收见 `verification.json`，版本/文件身份见 `manifest.json`。只使用 GPU6、7，FlyDSL 保持 0.5.5。

## 2026-12-10：恢复原 Qwen3.8 标准并按档重新优化

本节取代前文将独立 FP64 prefill oracle 作为 Qwen4 交付标准的要求；前文是历史记录。用户要求这是 Qwen3.8 的 Qwen4 尺寸适配，参考函数、容差、Graph/eager 方法必须对齐原版。

Prefill 的默认参考恢复为两种尺寸共用的 `reference_bf16`，P/Y 容差仍为 `rtol=0.015625, atol=2e-5` / `rtol=0.01, atol=0.005`。Decode 的原 FP64 reference、partial 的对应 K 段 FP64 dot 和容差不变。原参考/断言函数 AST 未修改。FP64 prefill oracle 仍独立保留；后来增加的 13 个中点、K 分段微小项和极端指数位级探针改为显式诊断，默认 pytest 清楚列出 skipped 原因，使用 `--fp64-prefill-diagnostics` 可运行。真实 checkpoint 已知超差坐标继续按原 reference 和原容差检查；public/stage 和同一输入重放仍逐位一致。

计时继续使用原交付入口：decode/verify Graph（100 对合成权重、每图两轮、每样本三次 replay、3×7 样本）；prefill eager `cudaPerf`（10 buffers、2 warmups、10 samples）。T65–128 的 Graph 场景调用真实 prefill 路由，不改数值语义，原 21 个 eager prefill 尺寸保留。对照目标为同卡原协议 Qwen3.8 的耗时 ×64%。`compare_shape_scaling.py` 可显式选档复用完整基线；代码版本不同必须显式允许并导出全部源码哈希差异，不放宽 GPU/协议/行数匹配。

顺序为 T1–32、T33–64、T65–128、T256–512、T1024–4096、T8192–65536，只用 GPU6、7，FlyDSL 0.5.5。

- T1–32：原配置相对 64% 折算目标为 1.12–1.37×。T16 加大 Down BK、增加 split 均退化；Up BK 和偶数尾部两步预取只变化约 0.3%–0.4%，未当作收益合入。
- T33–64：相对折算目标为 1.21–1.25×。T64 当前 Total 20.515 µs；Up M32 初筛 22.343 µs，全部预载 20.582 µs，Down split2/W8/BK256 为 25.310 µs，LDS 复用 20.550 µs，均未采用。GPU7 初筛不用于宣称对 GPU6 的微小收益。复用用户 skill 的 ATT 分析器复查已有 T64 trace：Up VMEM load/wait 合计约 58% stall，并不是 HBM 饱和率。
- T65–128：Qwen3.8 Down 尺寸适配和 K256 FP32 分段/补偿候选，用原 Graph 协议测得 T65/96/128 Total 为 31.786/33.145/34.241 µs。原始 T128 的两个 P 超差点已修复，但扩大验收后仍失败，不能只凭基准点通过合入。
- K64 分段候选完成全部 T65–128 ×81 对真实权重 ×两个 X 状态，共 10,368 次检查：27 个 P、4 个 Y 超出原容差，明确为 FAIL。K64 未计时，不套用 K256 数字。换入 reference P 后四个 Y 都通过，问题来自 Down。27 个 P 中有 23 个候选与独立 FP64 一致而 Torch 不同，说明继续追求 FP64 位级一致不能替代原标准。

当前生产 kernel、配置、preshuffle 与 `30c2daf` 逐文件相同，所有本轮性能候选仍为私有实验，Qwen3.8 不受影响。当前生产实现使用恢复后的入口运行 GPU6 pytest：267 passed、13 个额外 FP64 诊断显式 skipped；最新 CPU runner/比较工具 16 passed。这些通过数不包含上述失败候选，也不是完整 810-case 新参考 sweep 的通过声明。

额外确认 GPU6/7 跨设备/stream 9 项通过，当前生产 T128 的 81 对真实权重按原 P/Y 容差通过，public/stage 逐位一致。该报告中 P 对 reference 的 `p_bitexact=false` 不影响通过，因为原标准使用数值容差。FP64 诊断单独记录，未替换通过条件。

详细逐档记录和命令：`/app/ai-framework-labs-private/hyperconnection/qwen4/gr_read_aligned_optimization.md`。全部候选、负结果、冻结标准、原始样本、逐点误差诊断和 `aligned_contract.json` 位于同目录的 `aligned_qwen38_20261210/`。暂不推进后续大 prefill 的生产修改，先解决本档原标准下的失败。

## 2026-12-17：Qwen4 prefill 超过原始 SGLang Torch compile

可复用的方法和迁移边界见 [优化与迁移经验](optimization_playbook.md)。完整交付表、测试环境和源码哈希已保存为仓库内的 [结果摘要](results/qwen4_prefill_20261217.json)，不依赖实验目录即可核对。

本轮目标是完整 Total 快于原始 SGLang `torch.compile`。对照 `_mix_compute` 与本地 SGLang 源函数 AST 完全一致，保持默认 compile 选项和完整 batch 一次调用；未更改冻结对照。

物理 GPU5、MI308X/gfx942/80CU，原 eager 协议（10 buffers、2 warmups、10 samples）。**21/21 默认 prefill 档位加速比大于 1，范围 1.322–2.004×，几何平均 1.646×。** Speedup = SGLang Torch Total / PyHIP Total。单位 µs。

| T | SGLang Torch compile | PyHIP Total | Speedup |
|---:|---:|---:|---:|
| 65 | 41.440 | 27.080 | 1.530× |
| 128 | 54.360 | 28.640 | 1.898× |
| 512 | 99.741 | 54.241 | 1.839× |
| 4096 | 392.823 | 256.481 | 1.532× |
| 16384 | 1725.609 | 988.605 | 1.745× |
| 28672 | 2185.552 | 1653.409 | 1.322× |
| 65536 | 6571.895 | 3797.421 | 1.731× |

Down 采用 BF16 MFMA / FP32 split-K，按原 Torch BF16 参考的分片和 token-tile K 遍历顺序归约；共享输入和双缓冲复用原流水线。1024 行组在一次 grid 中处理，尾组单独处理。此前的 TwoSum、绝对值点积、FP64 舍入校正和 Int32 队列被 FP32 partial 工作区替代。工作区、P/Y 均按调用独占，packing 不变。

SiLU 使用 FP32 exp/div，修复近似倒数在 D=23.75 附近的 BF16 舍入差异。小 batch 的 Up 使用寄存器混合；T≥257 的 Up 移植原 Qwen3.8 的预取流水线并适配 R256/H2048，保留四分支 FMA 顺序。T65–128 的统一入口在运行时选择三套数值策略，保留原有预热复用和 Graph 行为。

最终版本验证：

- 官方完整精度脚本 `scripts/test_gr_read_accuracy.sh --gpus 4,5` 退出码 0：270 项 pytest 通过、13 个既定 FP64 诊断 skipped；两种 shape 的完整 decode/prefill 矩阵通过，50,688 次 prepared/public decode Graph replay。
- 两份 Qwen4 checkpoint 共 810 个真实权重组合通过原 P/Y 容差；P 实测与原参考逐位一致，public/stage 一致。
- 额外 T65–128 ×81 对权重 ×初始/改变 X，共 10,368 次检查通过；包含 public Graph replay、prepared 对照与原 P/Y 容差。
- 原 reference、容差、权重 preshuffle、Qwen3.8 数值代码和 decode kernel 保持不变；AST/源码核对记录在实验目录。

原先的真实权重失败并非都来自“精度不足”：更精确的 FP64 结果也可能在 BF16 舍入边界处偏离原 Torch 归约。本轮对齐的是既定参考的 FP32 运算顺序，未提高或降低验收阈值。

完整 21 档结果、原始样本、基线公式核对、验证日志和失败实验保存在：

`/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_optimization_20261217`

[完整报告](/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_optimization_20261217/report.md) · [性能原始数据](/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_optimization_20261217/final_qwen4_vs_sglang/perf.jsonl) · [完整精度日志](/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_optimization_20261217/final_accuracy_v2/console.log) · [verify 扩展验证](/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_optimization_20261217/verify_full.json)

同一验证路径仍可用一条命令运行：

```bash
python3 /app/pyhip/tests/ops/gr_read/test_gr_read.py --gpu 5 --shape qwen4
```

## 2026-12-17：重点档位 rocprof 与 M80 物理 tile

按 chunk prefill 16384 / SP2、decode 并发 32 / MTP4，重点测量 T32/T128 Graph 和 T128–8192 eager，并回归全部 21 个默认 prefill 档位。最终目标仍为原始 SGLang `torch.compile` 完整 Total，保持原 reference、容差、权重布局和计时协议。

只合入 M80 Down：数值 M80 不再拆成两个带掩码的 M64，每个完整 1024 行组的物理行覆盖从 26×64 降为 13×80，K 顺序和 split-K 不变。rocprof 显示资源约束反而从 2 降为 1 wave/SIMD，L2 hit rate 从 71.1% 降为 52.8%，但重复读取与无效计算减少后，完整调用更快。这说明不能把 occupancy 或 cache hit rate 单独当作优化目标。

最终在 GPU5、原协议下，**21/21 个 prefill 档位快于 SGLang，1.537–2.372×，几何平均 1.866×**。重点 T1024/2048/4096/8192 的 Total 分别为 70.940/119.700/219.641/424.082 µs，对 SGLang 为 2.199/2.372/1.788/1.756×。T32/T128 Graph 分别为 13.512/24.261 µs，对同轮同卡 SGLang 为 1.765/2.028×；本轮没有合入 decode/verify 改动。

减少 Up barrier、提前加载/预取、MFMA32、加宽 Down、buffer-load 归约等候选没有稳定的完整 Total 收益，未合入。Up 的 barrier 参与流水线协调，直接删减会回退；T8192 的简化同步候选为 552.023 µs，旧版为 495.142 µs。

最终源码的官方双卡精度入口完整通过：284 项 pytest、13 项既有 FP64 诊断 skipped、两种 shape 的完整矩阵及 50,688 次 Graph replay、810 项 BF16/FP8 checkpoint 检查。额外等价候选完成 2,268 项真实权重边界/变化输入检查；新增 14 项 M80 分段边界和 Graph 工作区回归。没有修改验收标准。

完整的前后 ATT/PMC、资源解释、负结果和可迁移经验见 [rocprof 优化记录](rocprof_optimization_20261217.md)；所有正式结果、候选计时及源码/原始报告哈希见 [可迁移 JSON 摘要](results/qwen4_rocprof_20261217.json)。原始材料保存于 `/app/ai-framework-labs-private/hyperconnection/qwen4/focus_rocprof_20261217`。

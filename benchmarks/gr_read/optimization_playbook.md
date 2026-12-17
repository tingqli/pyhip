# GR read 优化与迁移经验

这份记录总结 Qwen3.8 → Qwen4 的 GR read 适配，供迁移到其他形状、GPU 或编译器版本时复用。最终目标是完整算子快于原始 SGLang `torch.compile`，同时满足既定精度和接口约定。

2026-12-17 的首轮 prefill 交付在 MI308X/gfx942/80CU 上完成：21 个默认 prefill 档位全部超过该对照，速度比为 **1.322–2.004×**，几何平均 **1.646×**。该轮完整表格、环境、协议和已测源码哈希见 [结果摘要](results/qwen4_prefill_20261217.json)；逐轮记录见 [优化记录](optimization_notes.md)。后续针对 SP2/MTP4 工作集的分析、M80 优化和验收见 [重点档位 rocprof 记录](rocprof_optimization_20261217.md)。这些结果描述本机已测矩阵，不代表所有可能的行数或其他平台。

## 1. 先固定验收对象

优化前把以下内容保存下来，后续调参时逐项核对。

| 项目 | 本轮固定的约定 | 迁移时要核对什么 |
|---|---|---|
| 竞争实现 | SGLang `_mix_compute`，默认 `torch.compile`，完整 batch 一次调用 | 函数公式、编译选项、输入输出范围是否相同 |
| 算子范围 | 已归一化 X 上的 Down → SiLU → Up → sigmoid → 四分支平均 | 是否额外包含 GR write、RMSNorm、inject 投影 |
| 精度参考 | 原 Qwen3.8 `reference_bf16` 和原 P/Y 容差 | 每一步的 dtype、舍入节点、reference 分块方式 |
| Prefill 计时 | eager `cudaPerf`，10 buffers、2 warmups、10 samples | 分配、packing、JIT、校验分别是否在计时内 |
| Decode/verify 计时 | 原 Graph replay 协议 | 捕获次数、调用数、重放数和工作集是否一致 |
| 交付指标 | `Speedup = SGLang Torch Total / PyHIP Total` | 看完整 Total 和每个交付档位，不用局部阶段替代 |

本轮将冻结对照的 `_mix_compute` 与本地 SGLang 源函数做了 AST 核对，公式一致。源文件的仓库 HEAD 不一定包含本地新增文件，因此需要同时保存函数/文件哈希；仅记录一个 checkout commit 不足以标识这种基线。

旧 PyHIP 的速度可用于定位退化，Qwen3.8 ×64% 可用于分析尺寸缩放，但它们都不是本轮的最终竞争基线。几何平均用于汇总，不能掩盖某个交付档位仍然 ≤1×。

## 2. 把“参考精度”和“实现精度”分清楚

本轮保留的 prefill 数值边界是 BF16 D、FP32 SiLU(D/4)、BF16 P、FP32 Up logits/混合及 BF16 Y。原验收容差为：

| 输出 | rtol | atol |
|---|---:|---:|
| P | 0.015625 | 2e-5 |
| Y | 0.01 | 0.005 |

独立 FP64 oracle 用来解释误差；它不能自动取代既定 Torch reference，也不能推导出生产必须使用 FP64 MFMA、位级修复或补偿队列。

此次旧实现花费大量时间做 TwoSum、绝对值点积和选择性重算，仍在原 Torch 标准下出现真实权重 P 超差。原因是 BF16 舍入具有离散边界：FP32 归约顺序产生的微小差异，可能让 D 落到中点两侧，再经 SiLU 传播到 P/Y。更接近 FP64 的结果，也可能偏离作为验收目标的 Torch 输出。

迁移时应先回答“需要逼近哪个结果”，再决定累加算法。如果新任务明确要求 FP64 数学参考或更严格的数值边界，这次的 FP32 顺序对齐方案需要重新评估。

## 3. 按计算阶段定位超差

保留能重现失败的形状、权重 key、随机种子、输入变换和坐标。检查顺序如下：

1. 比较 P 和最终 Y，判断误差是否已经出现在 Down/SiLU。
2. 将 reference P 输入同一个 Up，重新检查 Y。若 Y 恢复通过，优先修复上游。
3. 对失败坐标同时记录 raw D、BF16 D、SiLU 后 P；必要时增加独立 FP64 诊断。
4. 区分点积累加、BF16 舍入、激活近似和 Up 混合的影响；修复后重跑完整权重/输入状态矩阵。

本轮一个具体回归是 D=23.75 附近的 SiLU 舍入。近似 reciprocal 后乘 z 得到的 BF16 P 与原 Torch 结果不同，影响了 T8192 的真实权重 Y。将激活统一改为 FP32 `z / (1 + exp(-z))` 后解决，没有按该数值或失败坐标做生产特判。

可迁移的经验是检查激活的实际指令和舍入路径，不能因“都是 SiLU”就排除它。针对已定位边界加入小回归，再用完整模型权重验证传播到 Y 的结果。

## 4. 必要时调查 reference 的实际 GEMM 顺序

数学公式相同，不保证 BF16 中间结果相同。本轮调查发现 reference 使用了连续 split-K 分片，以及随 token tile 改变的 K 遍历起点。只调整 split 数、只改分段长度，或继续提高累加精度，都不足以复现它的舍入。

调查方法可以复用：

- 对代表形状做 kernel trace，先确定实际 GEMM、macro tile、MFMA 类型和 K block。
- 当 kernel 名称不足以解释行为时，在独立诊断进程中检查 launch 参数和对应 ISA；不改竞争实现的计算。
- 对小型确定性输入比较 partials。workspace 可能有内部布局，先恢复逻辑坐标，再比较数值；直接 reshape 原始内存可能造成假错误。
- 用不同 token tile 验证遍历起点。本轮最终确认起点由 token tile 决定，不能只检查第一个 tile，也不能混淆 token/channel 两个轴。
- 用真实权重、逐 T 和改变 X 后的重放验证结论。生产分流只依赖形状，诊断工具和 reference 不进入推理路径。

当前 [config_r256.py](../../src/pyhip/ops/gr_read/flydsl/config_r256.py) 保存的是 **gfx942/80CU、当前 Torch/hipBLASLt 环境下的固定数值策略**。80 CU、分片公式、1024 行分组、各区间的 tile/指令参数都不是通用常数。换硬件、库版本、dtype、K/R 或 reference 时，需要重新确认策略，而不是直接复制配置表。

其中 1024 来自原精度 reference 的行分组方式；性能竞争对照仍按完整 batch 一次调用。本轮没有把 SGLang 性能对照切成 1024 行来增加其耗时。

## 5. 数值通过后，再解决数据移动

采用 BF16 MFMA 本身不保证快。最初有序 split-K 候选已经通过完整权重检查，但逐 wave 从 global memory 重复读取 X，大 prefill 仍慢于 SGLang。此时“比旧 PyHIP 快”只能证明定位到了一部分成本。

Down 的有效步骤是：

1. 保留已验证的分片、归约和舍入顺序。
2. 复用原 Qwen3.8 的协作输入加载、LDS 布局和双缓冲流水线。
3. 扩大物理 tile 以提高复用，同时在数值 tile 边界截断有效行，避免改变归约顺序。
4. 分别测 Down、Up 和公共 Total，用完整 Total 决定是否合入。

这里应区分两类配置：**数值策略**决定哪些项按什么顺序累加；**物理 tile**决定如何分工和搬运。二者可以分别优化，但边界、workspace 索引和尾行必须同时正确。

两个重新编写的 shared-copy 原型出现了大量 P 错误或编译问题，没有通过验收，也没有作为性能结果使用。其编译器/布局细节没有完成根因归因。迁移复杂 layout 时，先保留已验证的 copy/retile/流水线结构，再逐项改变，比同时重写布局和算法更容易验证。

## 6. 小 batch 与大 batch 采用不同 Up 策略

小 batch 重点降低启动、同步和中间结果交换成本。本轮使用寄存器内的四分支混合，直接写 Y，省去完整 logits 的 LDS 往返。

大 batch 重点提高 P/权重复用和流水线吞吐。本轮移植了原 Qwen3.8 的预取 Up，适配 R256/H2048；当前固定选择是 M256，按行数使用 N32/16/8/4。具体阈值是本机测量结果，需要随平台重新校准。

R320 → R256 改变了每个权重 packet 的搬运量，原先的 in-flight load 数也随之改变。因此不能直接复制手工 `vmcnt` 门槛。当前实现采用保守等待，先验证正确性，再衡量进一步重叠的收益。保留的空第三状态槽不执行内存访问，是沿用原流水线状态布局的实现取舍。

没有采用的方向也需要记录：

| 尝试 | 本轮观察 | 可迁移的判断 |
|---|---|---|
| 单纯增加累加精度/校正 | 成本高，仍可能偏离原 Torch BF16 结果 | 先确认数值目标 |
| 有序 split-K，但重复 global 读取 | 精度通过，大 prefill 仍未超过竞争对照 | 指令类型不能替代访存分析 |
| 更大 M、更多 waves、共享整块权重 | 部分局部候选更慢 | 同时看寄存器、LDS、占用率和工作组数量 |
| 整块预载、较简单的共享权重 Up | 未胜过最后的预取流水线 | 复用收益可能被等待和资源占用抵消 |
| 只测少数 T 或少数权重 | 之前候选在扩展检查中再次失败 | 初筛通过后必须扩展覆盖 |

这些是本轮负结果，不是对其他平台的普遍否定。局部 microbenchmark 用于筛选，交付数字来自固定的完整协议。

## 7. 把缓存、workspace 和 Graph 当作算子的一部分

数值策略改变后，仅以物理 tile 为缓存键可能复用错误代码；每个 T 都单独编译又会破坏原有预热复用。本轮初次接入因此触发了原 small-prefill runtime-row 回归。

最终方案保留原测试要求：T65–128 的一个入口包含三套策略，按运行时行数选择。FP32 workspace 内部按 80/96/128 行容量准备，输入、P/Y 仍使用实际行数；producer 的输入边界与 workspace 写入边界分开，reducer 按实际输出边界写回。工作区每次覆盖，可以被 NaN 污染后安全重放。

完整 1024 行组通过运行时 group 数复用代码，非空尾组采用独立策略。与一个完整组/单独尾组的三个 kernel 相比，完整组加尾组可能需要五个 kernel；报告必须记录实际 launch 数和分配成本。

迁移时至少验证：

- 一个尺寸预热后，同一运行时分流覆盖的其他尺寸可直接 Graph capture。
- 改变 X、有效前缀和 padding 内容后，输出随重放更新。
- workspace、P/Y 的 guard 区不被越界写入；零输入和非零输入交替重放不依赖旧 scratch。
- public/prepared 路径一致，多权重调用不混用输出或工作区。
- device/stream 隔离正确，compiled artifact 和 buffers 的生命周期覆盖 Graph replay。

## 8. 用覆盖矩阵收敛，而不是反复跑同一 smoke

本轮最终验证包括：

- 270 项 pytest 通过；13 个既定额外 FP64 诊断显式 skipped。
- Qwen3.8/Qwen4 完整 CLI decode/prefill 矩阵通过，50,688 次 prepared/public decode Graph replay。
- 两份 Qwen4 checkpoint 的 810 个真实权重组合通过原容差。
- T65–128 的全部 64 档、81 对权重、初始/改变 X 两种状态，共 10,368 次扩展检查通过。
- 21 个默认 eager prefill 档位全部超过 SGLang Torch compile；另行记录 verify Graph 结果。

除了代表档位，还应覆盖分流边界、数值 tile 尾部和混合尾组，例如 80/81、96/97、128/129、256/257、512/513、1024/1025，以及 65537 等大尾行。保留已知失败点，不因增加诊断参考而取消原标准下的失败。

扩展验证曾因每个权重反复创建相同编译入口而耗时较长。改为每个 T 复用一个已编译模板，同时显式传入各自权重、逐个检查 P/Y 和 public Graph 输出；所有权重、输入状态和行数保持覆盖。完整官方验收仍单独执行构造、guard、双卡等回归。优化验证脚本时要说明减少了哪类重复工作，不能把减少覆盖当作加速。

## 9. 下一次迁移的执行顺序

1. 保存原对照、reference、容差、布局、环境和计时协议，定义逐档成功条件。
2. 用同一入口测完整 Total 和阶段时间，找出主要成本。
3. 复现数值失败，按 raw D / BF16 D / P / Y 分层定位；需要时核对 reference 的实际执行顺序。
4. 先得到满足原标准的候选，再保留数值顺序优化数据复用、tile 和流水线。
5. 将缓存键、工作区、尾行、Graph 和 device/stream 行为一起接入公共入口。
6. 跑相应回归及完整真实权重矩阵，再用原协议逐档比较竞争实现。
7. 保存原始样本、源码哈希、负结果和未验证范围；只将已通过的版本作为最终结果。

换平台时可直接复用以上流程、误差分层方法和回归设计。需要重测的是数值分段表、物理 tile、wave 数、缓存策略、等待门槛、预热覆盖和性能阈值。当前实现的源码入口见 [Down](../../src/pyhip/ops/gr_read/flydsl/down_r256.py)、[大 batch Up](../../src/pyhip/ops/gr_read/flydsl/up_scheduled_r256.py)、[配置](../../src/pyhip/ops/gr_read/flydsl/config_r256.py) 和 [公共调用/缓存](../../src/pyhip/ops/gr_read/flydsl/host.py)。

## 复现入口

在已安装对应 ROCm PyTorch/FlyDSL 的环境中，从仓库根目录运行。报告目录应使用新的路径。

```bash
# 原兼容入口：先精度，后完整性能，单一 shape。
python3 tests/ops/gr_read/test_gr_read.py --gpu 5 --shape qwen4

# 正式 prefill 性能：原 eager 协议和 SGLang Torch 对照。
./scripts/test_gr_read_perf.sh --gpu 5 --shape qwen4 --phase prefill \
  --output-dir /tmp/qwen4-prefill-new

# 完整精度：双卡回归、两种 shape 和真实 checkpoint。
./scripts/test_gr_read_accuracy.sh --gpus 4,5 \
  --output-dir /tmp/qwen4-accuracy-new
```

原始实验目录是 `/app/ai-framework-labs-private/hyperconnection/qwen4/prefill_optimization_20261217`。其中保留 `final_qwen4_vs_sglang/`、`final_accuracy_v2/`、`verify_full.json`、基线公式核对和失败候选。仓库内的结果摘要包含完整交付表和已测源码哈希；阅读本文、核对最终结果或运行以上正式入口不依赖该私有目录。

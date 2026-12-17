# Qwen4 GR read：重点档位 rocprof 优化

本轮围绕默认 chunk prefill 16384、SP2 后约 8192 行，以及并发 32、MTP4 对应约 128 行的工作集展开。主要测量 T32 decode Graph、T128 verify Graph，以及 T128/256/512/1024/2048/4096/8192 prefill eager。实际打包和尾块仍可能产生其他行数，因此同时保留完整默认矩阵和边界回归。

最终验收对象是原始 SGLang `_mix_compute` 的默认 `torch.compile` **完整 Total**。旧 PyHIP 用于判断改动收益；Down/Up 分阶段时间和 profiler 数据用于定位，不能代替直接测量 Total。

## 最终性能

最终代码的 **21/21 个默认 prefill 档位均快于原始 SGLang**，速度比 **1.537–2.372×**，几何平均 **1.866×**。重点档位如下；Graph 与 eager 分别使用各自原协议，不能交叉比较它们的绝对耗时。

| 场景 | T | PyHIP Total µs | SGLang Torch Total µs | 加速比 |
|---|---:|---:|---:|---:|
| Graph | 32 | 13.512 | 23.851 | 1.765× |
| Graph | 128 | 24.261 | 49.202 | 2.028× |
| eager | 128 | 28.380 | 54.301 | 1.913× |
| eager | 256 | 37.000 | 57.281 | 1.548× |
| eager | 512 | 54.440 | 100.660 | 1.849× |
| eager | 1024 | 70.940 | 156.020 | 2.199× |
| eager | 2048 | 119.700 | 283.962 | 2.372× |
| eager | 4096 | 219.641 | 392.682 | 1.788× |
| eager | 8192 | 424.082 | 744.864 | 1.756× |

本轮 T32/T128 候选没有稳定的额外收益，因此最终保留已有路径。M80 改动主要改善完整 1024 行分组及对应尾组；T8192 在同一 GPU5 上由旧 PyHIP 的 495.142 µs 降至 424.082 µs。上述加速比始终使用同轮 SGLang Total 作分子。

完整 21 档、Graph 结果、候选计时、协议、验证记录及源码 SHA256 见 [可迁移结果摘要](results/qwen4_rocprof_20261217.json)。

## 精度验收

最终源码运行 `scripts/test_gr_read_accuracy.sh --gpus 4,5`，未跳过模型权重，完整通过：

- **284 项 pytest 通过**；13 项既有的额外 FP64 prefill 诊断按原默认设置显式 skipped，零失败、零错误。新增 14 个 M80 分段边界、Graph 工作区及尾组用例。
- Qwen3.8 / Qwen4 各自完整 decode T1–64 和 21 个 prefill 档位通过，合计 **50,688 次 prepared/public Graph replay**。
- Qwen4 BF16 checkpoint：81 对权重 ×7 档，共 **567 项**；FP8 checkpoint 的 BF16 HC 权重：81 对 ×3 档，共 **243 项**。合计 **810 项**全部通过，P 实测与原参考逐位一致，public/stage 输出逐位一致。
- 额外真实权重检查 **2,268 项**全部通过：BF16 81 对 ×2 个输入状态 ×9 个边界/大尺寸，FP8 checkpoint 81 对 ×2 个输入状态 ×5 个边界/尾组尺寸。候选 Down 的计算 AST 与最终源码一致；正式入口另外在最终源码上完整复跑。

Prefill 继续使用原 `reference_bf16`，P 容差 `rtol=0.015625, atol=2e-5`，Y 容差 `rtol=0.01, atol=0.005`；decode 继续使用原 FP64 reference 和 partial 容差 `rtol=2e-5, atol=1e-5`。没有放宽容差，也没有把实测 P 逐位一致新增为验收门槛。Reference、基线、计时实现和最终已测源码哈希均已核对。

## 合入的改动

只改变 Qwen4 Down 的物理 M tile：当数值配置为 M80，且分组至少 129 行时，直接用 M80 计算，避免原来的两个带掩码 M64。每个完整 1024 行组从 `26×64` 物理行覆盖变为 `13×80`，减少 37.5% 的物理行覆盖量。这里统计的是源码中的 tile 覆盖，不能解读为硬件利用率。

数值 M80 分组、split-K 划分、K 旋转顺序、MFMA 类型、FP32 归约次序、BF16 舍入及 SiLU 保持一致。权重 packing、公共接口、工作区长度、Graph 缓存及 T32/T128 路径不变。大输入继续在一个 grid 中处理完整 1024 行组，尾组独立选择配置。

涉及数值 M80 的分组范围为 129–160、577–640、897–1024 行；所有完整 1024 行组都受益。代码位于 [Down](../../src/pyhip/ops/gr_read/flydsl/down_r256.py) 和 [配置元数据](../../src/pyhip/ops/gr_read/flydsl/config_r256.py)。

## 测量约定

- MI308X，gfx942，80 CU；PyTorch `2.10.0+rocm7.2.4.git3d3aa833`，HIP `7.2.53211`，FlyDSL `0.5.5`。
- 正式性能均不挂 profiler。Graph 使用原 100 对权重、3 轮、每轮 7 个样本、seed707；eager 使用原 10 组独立 buffer、2 次预热、10 个样本、seed131。
- ATT 使用 8 组独立 BF16 buffer、2 次预热 sweep、3 次采样 sweep，seed131；T32/T128 为 Graph，T8192 为 eager。只跟踪目标 kernel，不在 trace 内执行 reference。
- ATT 采样每个目标 kernel 的第 18–19 次 dispatch，CU1、SE mask `0xf`、96 MiB buffer。PMC 每组 3 个计数器、单 pass，采样第 17–24 次调用；L2 与 EA 分两次独立采集。
- ATT 分析使用 `/app/FlyDSL/.claude/skills/kernel-trace-analysis/scripts/hotspot_analyzer.py`，并用 `--kernel` 匹配 runtime CSV 的资源信息；PMC 使用同目录 `pmc_l2_analyzer.py`。ISA 资源比较使用 `isa-resource-diff/scripts/isa_resource_table.py`。
- T8192 前后 ATT 都在 GPU4，PMC 在 GPU5。最终 Graph/eager 计时都在 GPU5，每轮都与同卡、同协议的 SGLang 比较。候选使用 GPU4 或 GPU5，具体卡号保存在各自 JSONL；T32/T128 旧版 Graph 基线及其确认复测在 GPU4。中途被硬件空闲检查拒绝的运行没有有效性能样本，不进入结果。

## rocprof 定位

下表百分比均为**采样 stall 的分类占比**，不是完整算子墙钟时间占比。

| 档位 / kernel | 原实现的主要现象 | 实验方向 |
|---|---|---|
| T32 Down | VMEM-load 44.9%、VMEM-wait 39.9%；grid 64 个 workgroup | 改 N 分片、wave 数、K256 |
| T32 Up | VMEM-wait 53.3% | 预取下一 K 或预装权重 |
| T128 Down | VMEM-wait 44.7%、LDS/SMEM-wait 19.7% | N128、8 waves |
| T128 reduce | VMEM-wait 70.9%；顺序加载 20 个 FP32 partial plane | 有界 buffer-load 归约 |
| T128 Up | VMEM-load 52.3%、VMEM-wait 34.5%；无 LDS | 提前读 X、双缓冲、K64/K128、转置、MFMA32 |
| T8192 Down | MFMA 50.1%、VMEM-load 24.6%；数值 M80 拆为两块 M64 | 消除掩码物理 tile 的重复工作 |
| T8192 Up | barrier 36.6%、LDS 20.5%、LDS/SMEM-wait 15.9% | 去掉半 workgroup 错位和部分 barrier |

M80 的前后数据提供了一个有用的反例：资源占用指标变差，完整性能仍然改善。

| T8192 Down 指标 | 原 M64 | M80 |
|---|---:|---:|
| runtime CSV combined VGPR | 176 | 264 |
| LDS bytes/workgroup | 32768 | 40960 |
| 分析器资源约束上限，waves/SIMD | 2 | 1 |
| ATT dispatch105，MFMA stall 占比 | 50.1% | 53.4% |
| ATT dispatch105，VMEM-load stall 占比 | 24.6% | 5.8% |
| PMC L2 hit rate | 71.1% | 52.8% |
| PMC TCP→TCC read requests，8 dispatch 合计 | 71,510,741 | 44,040,192 |
| PMC 32B partial fraction | 0% | 0% |

两个采样 dispatch 的资源结论一致。L2 hit rate 降低并不等于有效工作变慢：原版本重复请求较多，直接观察命中率会误导。EA0×2 的字节估计未在本机校准，因此不据此报告绝对 HBM 带宽利用率。分析器附带的通用 KV streaming 文案不适用于 HC。

离线 ISA 工具没有报告候选 spill，但本机编译器的 `.vgpr_count` 与 runtime CSV/`.amdhsa_next_free_vgpr` 有时存在明显差异。这里使用匹配 kernel 的 runtime CSV 及 ATT 分析器报告资源约束；离线工具的 `OK` 不代表性能提升。

## 未合入的实验

下表均为通过常规正确性检查后、不挂 profiler 的原协议 Total，单位 µs。T32 旧版基线 13.514，复测 13.519；T128 旧版基线 24.235，复测 24.286。小于正常波动的差异不视为收益。

| 场景 | 候选 | Total µs | 结论 |
|---|---|---:|---|
| T32 Graph | Down N16 / 8 waves / 两者组合 | 17.415 / 15.648 / 17.533 | 变慢 |
| T32 Graph | Down K256 | 13.689 | 无收益 |
| T32 Graph | Up next-K 预取 / 全量预装 | 13.807 / 14.088 | 无收益 |
| T128 Graph | Up M16 | 26.912 | 变慢 |
| T128 Graph | 提前读 X / 加双缓冲 | 24.562 / 24.782 | 无收益 |
| T128 Graph | Up K64 / K128 / 转置 | 25.356 / 24.454 / 25.316 | 无收益 |
| T128 Graph | MFMA32 M32 / M64 | 25.487 / 24.420 | 无稳定 Total 收益 |
| T128 Graph | Down N128、8 waves | 24.193 | 与旧版基本持平 |
| T128 Graph | buffer-load 归约 / 加宽 Down＋归约 | 24.304 / 24.304 | 无收益 |
| T512 / 2048 / 8192 eager | Up 去掉半 workgroup 错位并减少 barrier | 57.420 / 155.980 / 552.023 | 全部回退，原值 54.020 / 142.461 / 495.142 |
| T1024 / 4096 / 8192 eager | M80＋buffer-load 归约 | 70.420 / 219.541 / 423.063 | 相对单独 M80 的 70.320 / 220.441 / 424.662 没有明确附加收益 |

Up 的 barrier 同时参与有效的流水线协调。降低 barrier 条数但破坏 wave 间错位，反而会增加总耗时。T128 改变布局或加载顺序也未稳定改善完整调用，因此保留原路径。

## 可迁移经验

1. 先核对数值 tile 与物理 tile 是否匹配。固定数值顺序后，减少掩码覆盖、重复加载和重复 MFMA，往往比先追求更多驻留 wave 更直接。
2. occupancy、L2 hit rate、stall 百分比都是解释指标，最终选择依据是相同工作集和原协议下的完整 Total。阶段中位数不能相加当作 Total。
3. barrier 热点要沿着 producer/consumer 和双缓冲生命周期分析。直接减少同步不保证流水线更好。
4. T32 Graph、T128 Graph、T128 eager 是不同场景。真实服务中的并发和 MTP 参数用于确定重点工作集，不能据此删除尾行、动态打包或大输入验证。
5. 每个候选保存独立源码、哈希、正确性与计时结果；硬件繁忙导致拒绝的文件不能混入有效样本。负结果同样记录，避免下一次重新尝试。
6. 改物理 tile 后同时检查受影响分段边界、完整组＋尾组、poisoned workspace、变化输入 Graph replay，以及 BF16/FP8 checkpoint 的真实 HC 权重。

## 复现

原“先精度、后性能”的兼容入口仍可一条命令运行，默认覆盖 decode T1–64 和 21 个 prefill 档位：

```bash
python3 /app/pyhip/tests/ops/gr_read/test_gr_read.py --gpu 5 --shape qwen4
```

重点场景（含 T128 verify Graph）使用正式性能入口；它保留逐档正确性检查和原计时参数，报告目录须为新路径：

```bash
/app/pyhip/scripts/test_gr_read_perf.sh --gpu 5 --shape qwen4 \
  --decode-rows 32 128 --prefill-rows 128 256 512 1024 2048 4096 8192 \
  --output-dir /tmp/qwen4-focus-new
```

完整双卡、两种 shape、checkpoint 验收单独运行：

```bash
/app/pyhip/scripts/test_gr_read_accuracy.sh --gpus 4,5 \
  --output-dir /tmp/qwen4-accuracy-new
```

本轮最终性能记录在 GPU5 依次运行 `--phase prefill`（全部 21 个默认档位）和 `--phase decode --rows 32 128`，完整 checkpoint 验收继续使用 GPU4。性能结果是 GR read 算子级测量，未包含服务调度、通信、GR write 或 RMSNorm。

## 原始材料

实验目录绝对路径：`/app/ai-framework-labs-private/hyperconnection/qwen4/focus_rocprof_20261217`。

其中 `baseline/` 冻结提交 `2355dfe` 的源码；`analysis_index.json` 对应原始 ATT，`analysis/down80_t8192_*.txt` 对应 M80 ATT；`pmc_*` 与 `analysis/pmc_*` 保存计数器和分析报告。各 `*_perf.jsonl` 保存原协议样本、验证信息和源码哈希。`down80_weights_full.json` 为 1,458 项 BF16 扩展检查，`down80_fp8_boundaries.json` 为 810 项 FP8 checkpoint 边界检查。

最终正式记录为 `final_prefill/`、`final_graph/`、`final_accuracy/`，均已完成。仓库内的 [JSON 摘要](results/qwen4_rocprof_20261217.json) 包含这些原始报告的 SHA256；读取最终表格和按正式入口复现不依赖私有实验目录。引用旧实验时使用其对应源码快照，不能把它们当作其他候选的测试结果。

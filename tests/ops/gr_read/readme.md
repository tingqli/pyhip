# GR read 正确性回归测试

性能入口、完整性能数据、公共接口接入示例和 MI308X/80CU 预热档位见 [benchmark README](../../../benchmarks/gr_read/readme.md)。正式性能脚本为 [bench_gr_read_compare.py](../../../benchmarks/gr_read/bench_gr_read_compare.py)，固定 Torch/Triton 对照集中在同目录的单文件 `baselines.py`。

`test_gr_read.py` 保留 Qwen3.8 回归与兼容 CLI；`test_gr_read_shapes.py` 增加 Qwen4 和双尺寸共存回归；`test_gr_read_precision.py` 覆盖直接 FP64→BF16 舍入、全部 BF16 输入的 SiLU、累加中点和真实权重精度回归。输入生成、参考计算、guard 和共用正确性检查位于 [pyhip.testing.gr_read](../../../src/pyhip/testing/gr_read.py)；benchmark 不加载本目录的测试脚本。

## 运行

默认完整精度入口：

```bash
./scripts/test_gr_read_accuracy.sh

# 可从任意目录执行；双卡检查使用物理 GPU2,3，其余检查使用 GPU2。
/app/pyhip/scripts/test_gr_read_accuracy.sh --gpus 2,3 --output-dir /tmp/gr-read-accuracy-run1

# 单 GPU 主机可以这样运行；跨设备分支不会执行。
./scripts/test_gr_read_accuracy.sh --gpu 0

# 模型目录不同，或者明确只检查随机权重和非 checkpoint 回归。
./scripts/test_gr_read_accuracy.sh --models-root /path/to/models
./scripts/test_gr_read_accuracy.sh --skip-model-weights
```

无参数默认依次运行：

1. 整个 `tests/ops/gr_read` pytest，包含两种 shape、数值边界、guard、Graph/stream/device、packing、三份 checkpoint 的主干/MTP 抽样及测试入口回归。默认 GPU0,1，跨设备分支也执行。
2. 两种 shape 各自完整的 `--phase all --scope all --check-only`：decode T1–64、每档 2 对权重，检查 Down/Up/Total 和 live-prefix/padding replay；prefill 为 [性能入口列出的 21 档 T](../../../benchmarks/gr_read/readme.md#运行-benchmark-与生成报告)，逐档检查 P/Y。这部分补足 pytest 的 batch 抽样，不做计时。
3. `Qwen4-35B-A3B` 主干全部 81 对 HC 权重 × T65/128/512/1024/4096/8192/16384，共 567 例。
4. `Qwen4-35B-A3B-FP8` 主干全部 81 对 BF16 HC 权重 × T128/4096/16384，共 243 例。

后两步共 **810 个真实权重/shape 组合**，X 为随机 BF16；P/Y 对照独立 FP64 oracle，并检查 public/stage 输出逐位一致。RNG 沿用 seed=`7300+T`，权重按 down key 排序。主干为 80 对 attention/MLP 加 final mixer，MTP 由 pytest 抽样覆盖。P/Y 保持原容差，报告额外记录 P 是否逐位一致。Qwen3.8 保留现有兼容性验收路径，Qwen4 的 FP64 舍入规则见下文。

默认模型根目录为 `PYHIP_GR_READ_MODELS` 或 `/models`，要求三份 checkpoint 都存在；缺失会报错。只有显式 `--skip-model-weights` 才排除 checkpoint pytest 和 810 例扩展检查，并在日志注明，不能算真实权重验收通过。普通 pytest 的 checkpoint 缺失 skip 行为仍保持。脚本不安装依赖，不更改 GPU 设置。

默认报告位于新建的 `/tmp/pyhip-gr-read-accuracy.*` 目录：`console.log`、`pytest.xml`、`accuracy.qwen38.jsonl`、`accuracy.qwen4.jsonl`、`weights.qwen4.json`、`weights.qwen4-fp8.json`。使用 `--output-dir` 时必须给新目录。出错立即停止并返回非零状态，保留日志；权重 JSON 的 `complete` 仅在全部通过后置为 true，并记录预期/完成例数、容差、环境和源码 SHA256。纯精度入口不检查 GPU 空闲，不做性能采样。

扩展检查已放入本仓库，不依赖私有实验目录，也可以单独复现：

```bash
python3 tests/ops/gr_read/check_model_weights.py --gpu 0 \
  --model /models/Qwen4-35B-A3B --output /tmp/qwen4-weights-new.json
python3 tests/ops/gr_read/check_model_weights.py --gpu 0 \
  --model /models/Qwen4-35B-A3B-FP8 --rows 128 4096 16384 \
  --output /tmp/qwen4-fp8-weights-new.json
```

在仓库根目录、已安装 ROCm PyTorch/FlyDSL 的环境中运行：

```bash
# 整个 GR read pytest：两种 shape，只检查正确性，不做性能采样。
HIP_VISIBLE_DEVICES=2,3 PYTHONPATH=src python3 -m pytest -q tests/ops/gr_read

# Qwen4 全部 decode T=1..64、prefill 尾行、大 T、双 shape/cache/Graph/真实权重。
HIP_VISIBLE_DEVICES=2,3 PYTHONPATH=src python3 -m pytest -q tests/ops/gr_read/test_gr_read_shapes.py

# Qwen4 CLI；默认不传 --shape 时仍是 Qwen3.8。
python3 tests/ops/gr_read/test_gr_read.py --gpu 2 --shape qwen4 \
  --phase decode --rows 1 17 24 33 64 --decode-weights 1 --check-only
python3 tests/ops/gr_read/test_gr_read.py --gpu 2 --shape qwen4 \
  --phase prefill --rows 65 129 513 4097 --check-only

# API、工作区和 Graph/stream/device 回归；两张可见 GPU 时包含跨设备检查。
HIP_VISIBLE_DEVICES=2,3 PYTHONPATH=src python3 -m pytest -q tests/ops/gr_read/test_gr_read.py -k test_api

# 固定对照的精度和 Graph replay。
HIP_VISIBLE_DEVICES=2 PYTHONPATH=src python3 -m pytest -q tests/ops/gr_read/test_gr_read.py -k baseline

# 实际 P 地址及报告生成的定向回归。
HIP_VISIBLE_DEVICES=2 PYTHONPATH=src python3 -m pytest -q tests/ops/gr_read/test_gr_read.py \
  -k 'addresses or partial_logging or benchmark_report or benchmark_markdown'

# 保留原 CLI：完整精度检查后，调用 benchmarks/gr_read 的采样实现。
python3 tests/ops/gr_read/test_gr_read.py --gpu 2

# 仅精度：decode 默认 2 对权重、T1–64；每档检查不同 live-prefix 和 padding 内容。
python3 tests/ops/gr_read/test_gr_read.py --gpu 2 --phase decode --check-only
python3 tests/ops/gr_read/test_gr_read.py --gpu 2 --phase prefill --check-only

# 单阶段核验；Up 检查会先生成并校验 Down 的 P。
python3 tests/ops/gr_read/test_gr_read.py --gpu 2 --phase decode --scope down --rows 1 16 17 32
python3 tests/ops/gr_read/test_gr_read.py --gpu 2 --phase prefill --scope up --rows 65 128 129 512 513

# 只测 T=16 的 decode 正确性 --check-only 表示只检查正确性，不跑性能采样。
python3 tests/ops/gr_read/test_gr_read.py --phase decode --rows 16 --check-only

# 只测 T=128 的 prefill 正确性，--rows 65 128 256 可以指定多个 batch。
python3 tests/ops/gr_read/test_gr_read.py --phase prefill --rows 128 --check-only
```

兼容 CLI 的 `--decode-weights` / `--decode-seed` 仅控制精度工作集，默认 2 对权重 / seed303；性能仍使用原 100 对权重 / seed707。调整性能采样参数应使用独立 benchmark。兼容 CLI 也支持 `--shape`、`--no-baselines`、`--output` 和 `--md`；单独 `--scope` 或 `--check-only` 不做性能测量。

真实权重测试默认从 `/models` 按 checkpoint index 读取选定的 HC 张量，可用 `PYHIP_GR_READ_MODELS` 指定根目录。覆盖 Qwen3.8、Qwen4 BF16、Qwen4 FP8 的 attention/MLP/final mixer/MTP；checkpoint 缺失时该项明确 skip，不加载完整模型。

## 覆盖范围

- 准备对象 `GRReadDecode`、`GRReadPrefill` 与函数式 `gr_read()` 的数值、shape、空输入和尾行。
- Decode 紧凑 FP32 P `[S,T,R]`：Qwen4 T1–8 为 S=8，其余为 S=4；Prefill BF16 P `[T,R]`，Qwen3.8 R320 / Qwen4 R256。P/Y 污染、两端 guard、输入/权重不变及改变输入后的 replay。
- 两种 shape 同进程交替调用、换权重、Graph/cache 隔离、跨设备 prepared/public 入口；CPU 整数索引验证 H64 交错和 preshuffle 逆变换。
- Qwen4 FP64 Down 的向量读取：用稀疏逻辑权重验证所有 K4/K8 lane group、K 尾部、M 尾行、16-byte 对齐的非零 storage offset，以及输入/packed 权重/partial 两端 guard。
- 编译缓存复用、输出生命周期、Graph 工作区、stream/device 和接口契约。
- 固定 Torch/Triton 对照的独立原始权重副本、无框架依赖和 counter replay。
- Decode capture / Prefill sample 的真实 P 地址、无 tensor 引用残留、纯打印禁用观察器和输出选项传递。
- Markdown 表格、对照关闭时的报告内容，以及已有文件/路径冲突的拒绝。

当前 GPU 正确性基线是 MI308X / gfx942 / 80CU。其他 ROCm 架构发出 warning 后继续执行，实际编译或精度错误正常失败；不能将本机通过推断为其他机器也通过。pytest 不要求空闲 GPU，不运行性能入口的硬件检查。新增 kernel 时可在此目录添加对应回归，现有测试保持原精度阈值。

Qwen4 decode 的分片数由 `decode_split_k()` 统一选择，准备对象记录 `split_k`，公开调用和阶段测试据此分配/观察 P。每个 Down partial 仍独立对照对应 K 段的 FP64 dot（原 `rtol=2e-5, atol=1e-5`）；Up 对照实际 P 的 FP64 SiLU/Up，最终 Y 保持原 `rtol=0.01, atol=0.005`。8/9、16/17、32/33 边界额外覆盖 Graph、guard 和跨设备。这里的 T 是捕获时的物理行数，变化的 live-prefix 不改变 split stride。

## 数值与历史验收说明

Qwen4 prefill 的验收基准是 `reference_fp64_prefill`：原始权重的 FP64 dot → 直接 RNE 为 BF16 D → FP64 SiLU(D/4) → 直接 RNE 为 BF16 P → FP64 Up/sigmoid/branch mean → 直接 RNE 为 BF16 Y。Up logits 不增加 BF16 舍入。Oracle 用二进制幂缩放和 `torch.round` 实现 RNE，与 kernel 的位运算实现独立；避免普通 FP64→BF16 cast 经 FP32 造成两次舍入。

Qwen4 Down kernel 现使用 FP64 MFMA 和 FP64 SiLU，P/Y 仍是 BF16，preshuffle 布局不变。`reference_bf16` 原函数保留用于 Torch 框架差异检查；`reference_prefill` 仅对 Qwen4 选择 FP64 oracle。原 P/Y 容差分别为 `rtol=0.015625, atol=2e-5` 和 `rtol=0.01, atol=0.005`，没有放宽。Decode 的 FP64 数学 reference 和 Qwen3.8 验收路径保持原样。

Qwen4 prefill Down 统一使用高半字 LDS 读取，将 BF16 的 16 个原始位放到 FP32 高半字，再由硬件精确扩展到 FP64；同时用单块 K32 loop-carried 预取和四步转换分组隐藏等待，末块单独处理。没有改变 FP64 的 K 累加顺序。

LDS 高半字读取的低 16 位现在由上一轮 FP64 操作数的低字提供，首次初始化为零。有限 FP32 精确扩展到 FP64 后至少有 29 个低尾数位为零，读取指令覆盖高 16 位后，仍得到新 BF16 的精确 FP32 位模式；没有引入额外浮点舍入。回归用全部 65,536 种 BF16 编码、四轮变化输入验证 FP32 位模式、有限值 FP64 位模式、正负零、无穷及 NaN，覆盖跨迭代复用。

T319/320/321 的 Graph/guard/NaN padding 检查覆盖当前 load/store 顺序切换；T1023/1024/1025、双 shape/cache、非零 storage offset 和跨设备/stream 检查继续保留。最初三块和最后三块 K32 的中点抵消检查验证 prologue/epilogue 不漏块、不重复块，并保留 sub-FP32-ulp 项。转换和 kernel 数值门槛均未放宽。

以下是 Qwen3.8 原数值路径及历史验收记录。

Down 保持完整 K 的 FP32 累加 → BF16 舍入 → 转回 FP32 除 4、SiLU → BF16 P。Up 保持原 FP32 logits、四路顺序 FMA 及最终 BF16 舍入。这次调整 tile、调度和准备接口，未删除 SiLU 之前的 BF16 舍入边界。

2026-09-21 的调优及正式目录迁移分别验证了 100 对真实 HC 权重 × 30 档 T（48,64,…,512）× 初始/改变 X，共 6000 例 P/Y 逐位相同。X 仍为随机 BF16，未作端到端模型质量评估。正式入口的 50 项 pytest 全部通过，包含空输入、尾块、配置边界、工作区、stream 和双 GPU。

“逐位相同”指保留同事原 prefill 的结果，不表示解决已有参考误差。之前真实权重 T33/T512 的 400 例检查中，原 prefill 有 16 例 P、1 例 Y 未通过原 BF16 Torch reference 容差；本次没有放宽容差，也没有宣称修复这些舍入边界案例。

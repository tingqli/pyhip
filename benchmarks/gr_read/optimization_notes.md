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

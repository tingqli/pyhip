# CDNA3 SDMA 基础：队列、门铃与 GPU 发起的拷贝

本文整理读《[CDNA3 SDMA 全解：从硬件引擎到 GPU 发起的拷贝（mori anvil 与 cco 精读）](https://tingqli.github.io/codebook/books/cdna3_sdma/cdna3_sdma_book.html)》时关于 SDMA 队列的问答：一条队列由什么组成，kernel 怎样往里提交一次拷贝，为什么既要写 wptr 又要敲门铃，门铃怎样找到队列，mori 怎样给一对 GPU 选引擎、能不能用满 14 个 xGMI 引擎，以及怎样用 POLL_REGMEM 让拷贝在数据就绪时自动开始。平台是 MI300X（gfx942），代码是 [ROCm/mori](https://github.com/ROCm/mori) 的 anvil 层、libhsakmt、ROCr 和 Linux amdgpu / amdkfd。本文与代码不一致时以代码为准。

| 代码 | 本文用到的内容 |
|---|---|
| mori `anvil.hpp`、`anvil.cpp` | 建队列（`hsaKmtCreateQueueExt`），`connect()` 选引擎，静态 OAM 表，`kMaxSdmaChannelsPerPair` |
| mori `anvil_device.hpp` | kernel 侧的提交：`ReserveQueueSpace`、`placePacket`、`submitPacket`，`put` / `putWithSignal` / `signal` / `waitOnMem` |
| mori `sdma_doorbell.hpp` | `KernelCanRingSdmaDoorbell`：kernel 能不能敲到这条队列的门铃 |
| mori `context.cpp` | `Context::EnsureSdmaTransport`：多进程时对同机的每个对端调用 `connect` |
| libhsakmt `queues.c` | `hsaKmtCreateQueueV2Ctx`：rptr / wptr 的分配，门铃页映射（`map_doorbell_dgpu`） |
| ROCr [amd_blit_sdma.cpp](https://github.com/ROCm/rocm-systems/blob/develop/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_blit_sdma.cpp) | 主机侧提交（`UpdateWriteAndDoorbellRegister`），`dep_signals` 变成 POLL_REGMEM |
| Linux [kfd_device_queue_manager.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_device_queue_manager.c) | SDMA 队列槽（`sdma_bitmap` / `xgmi_sdma_bitmap`），`allocate_doorbell` |
| Linux [kfd_topology.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_topology.c) | `recommended_sdma_engine_id_mask`，`kfd_set_recommended_sdma_engines`，`rec_sdma_eng_map` |
| Linux [amdgpu_amdkfd_gc_9_4_3.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gc_9_4_3.c) | `kgd_gfx_v9_4_3_hqd_sdma_load` / `kgd_gfx_v9_4_3_hqd_sdma_destroy`：把队列装到引擎上、换下来 |
| Linux [amdgpu_amdkfd.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd.c) | BIF 用门铃地址低 12 位路由的说明 |

## 0. 一页总结

- **引擎**：MI300X 每个 AID 有 4 个 SDMA，整卡 16 个。0、1 号是 PCIe 类（主机 ↔ 显存），2–15 号是 xGMI 类（卡间）。每条 xGMI 链路每个方向 64 GB/s，实测约 45–48 GB/s。
- **队列**：显存里的环形缓冲（mori 用 256 KiB）、主机内存里的 rptr / wptr、一个 8 B 的门铃和 KFD 的 MQD。gfx942 每个引擎 8 个队列槽，整卡所有进程共用，不超额订阅。
- **提交**：kernel 里一个 lane 在 `cachedWptr` 上 CAS 占位置、写包，等前面的提交者都提交完，再依次写 wptr、门铃、`committedWptr`。门铃把新的写指针送进引擎寄存器 `RB_WPTR`，引擎执行 [rptr, wptr) 里的包，把 rptr 写回主机内存。
- **为什么还要写 wptr**：门铃只是一次 MMIO 写，不存值。队列被换下再装回时，驱动从内存里的 wptr 恢复 `RB_WPTR`；先写 wptr 再敲门铃，包就不会丢。
- **门铃怎么找到队列**：BIF 按门铃地址的低 12 位选引擎，引擎再拿地址和每个槽的 `DOORBELL_OFFSET` 比。旧驱动下奇数引擎的前几个门铃和偶数引擎落在同一个 32 B 块里，kernel 敲不到，驱动提交 ee1379e6d7da 修好了。
- **通道和引擎**：mori 按 (src, dst) 建通道，队列建在 src 卡上，0→1 和 1→0 是两套队列。8 卡 SPX 下每对卡分到一个偶数引擎（KFD 推荐或 OAM 表），gfx942 再加上它的奇数兄弟；默认每对 2 个通道。
- **14 个 xGMI 引擎**：8 卡全互连、每对至少 2 个通道、奇数引擎能被 kernel 敲门铃、裸机 SPX，才会全部用上；两卡点对点只用 2 个。
- **依赖触发**：先提交 POLL_REGMEM（等 flag）再提交拷贝，数据就绪后一个轮询间隔内引擎就开工；代价是等待期间整条队列被堵住。

## 1. 引擎、队列和通道

### 1.1 引擎

MI300X 由 4 个 AID 和叠在上面的 8 个 XCD 组成，每个 AID 带 4 个 SDMA 实例，整卡 16 个。KFD 把它们分成两类：

| 引擎号 | 类型 | 用途 |
|---|---|---|
| 0、1 | PCIe 类 | 主机 ↔ 显存，ROCr 的主机拷贝用它们 |
| 2–15 | xGMI 类 | 卡间拷贝；8 卡 hive 里每张卡有 7 条 xGMI 链路 |

- MI325X 和 MI300X 是同一个硅片（gfx942），SDMA 相同。
- MI308X 是 4 XCD 的裁剪版：固件报 8 个引擎（2 + 6），实际只有偶数号 0 / 2 / 4 / 6，xGMI 引擎只有 2、4、6。在奇数号上建队列并敲门铃会挂住。
- 分区模式下引擎平分给各分区，每个分区仍留 2 个 PCIe 类：

| 计算分区 | 每分区引擎 | PCIe 类 + xGMI 类 |
|---|---|---|
| SPX（整卡 1 个） | 16 | 2 + 14 |
| DPX（2 个） | 8 | 2 + 6 |
| QPX（4 个） | 4 | 2 + 2 |
| CPX（8 个） | 2 | 2 + 0 |

SDMA 不占 CU：它从队列里按顺序取命令包，自己搬数据、写内存、做原子操作。ConCCL 测得它读 Infinity Cache、写 HBM，不经过 GPU 的 L1 / L2。

### 1.2 几个概念

| 概念 | 是什么 | 数量（MI300X） |
|---|---|---|
| 引擎 | 一个 DMA 硬件单元，有若干队列槽（寄存器名里的 RLC0–RLC7） | 每卡 16 个 |
| 队列 | 环形缓冲加上读写指针和门铃；装到引擎的一个槽上才会被执行 | 每个引擎 8 个槽 |
| 包 | 一条命令：COPY_LINEAR（拷贝）、ATOMIC（原子操作）、POLL_REGMEM（等内存）…… | 同一条队列里按顺序执行 |
| 通道 | mori 的概念：(src, dst) 一对卡之间的一条队列 | 每对默认 2 个，最多 8 个 |

- 队列槽由 KFD 在整卡范围内分配（`dqm->sdma_bitmap`，xGMI 类是 `xgmi_sdma_bitmap`），ROCr 自己的 SDMA 队列也占槽。按引擎号建队列（`HSA_QUEUE_SDMA_BY_ENG_ID`）时，这个引擎上第一个空槽的号就是 qid。
- SDMA 不支持超额订阅（驱动注释："SDMA doesn't support over-subscription"）：一个引擎的槽用完，就建不了新队列。

### 1.3 主机发起和 GPU 发起

| | 主机发起（ROCr / CLR，`hipMemcpy`） | GPU 发起（mori anvil） |
|---|---|---|
| 谁写包、敲门铃 | CPU（ROCr 的 BlitSdma） | kernel 里的一个 lane；门铃页由 libhsakmt 映射进 GPU 虚拟地址 |
| 队列 | ROCr 每设备几条：主机 ↔ 设备用 PCIe 类引擎，对端拷贝用 xGMI 类 | 用户自建：`hsaKmtCreateQueueExt(HSA_QUEUE_SDMA_BY_ENG_ID, 引擎号)` |
| 完成通知 | HSA 信号：ATOMIC 减 1，需要时加 TRAP 中断 | ATOMIC ADD64 给计数加 1，kernel 在 system scope 自旋 |
| 开关 | `HSA_ENABLE_SDMA`、`HSA_ENABLE_PEER_SDMA` 等 | `MORI_ENABLE_SDMA`、`MORI_SDMA_NUM_CHANNELS`、`MORI_SDMA_ALIGN_DEVICE_DOORBELL` |

GPU 发起的好处是通信留在 kernel 里：不用回到主机发 `hipMemcpy`，拷贝和计算在同一个 kernel 里交叠，发起只花一个 lane 写几十字节。ROCm 博客在 MI350X 上测得一个 CU 发起的 SDMA 就能跑满卡间带宽。代价是固定开销：DMA-Latte 把一次拷贝分成控制（写包）、调度（敲门铃到引擎开工）、拷贝、同步四段，拷贝越小，另外三段占的比例越大。

## 2. 一条队列由什么组成

![图 1 一条 SDMA 队列的组成与所在位置](images/fig1_queue_anatomy.svg)

图中 ①–⑥ 是一次提交的顺序：写包、写 wptr、敲门铃、门铃的值写进匹配槽的 `RB_WPTR`、引擎取包、rptr 写回主机内存。

| 部分 | 位置 | 谁分配 | 谁写 / 谁读 |
|---|---|---|---|
| 环形缓冲 | 显存，256 KiB（`SDMA_QUEUE_SIZE`），uncached | mori：`hsaKmtAllocMemory`（NonPaged、ExecuteAccess、Uncached）+ `hsaKmtMapMemoryToGPU` | kernel 写包，引擎读 |
| rptr | 主机内存（GTT），uncached | libhsakmt：`struct queue` 里的 8 B 字段 | 引擎写回；提交者读，判断还有没有空间 |
| wptr | 同上，和 rptr 相邻 | 同上 | 提交者写；驱动装队列时读 |
| 门铃 | MMIO 门铃页，每条队列 8 B | KFD 分配；libhsakmt 映射进 CPU 和 GPU 虚拟地址（`map_doorbell_dgpu`） | 提交者写，写入的值是新的写指针 |
| MQD | GTT | KFD（`allocate_hiq_sdma_mqd`） | 驱动：队列寄存器的内存镜像，换下时保存 rptr |
| `cachedWptr`、`committedWptr` | 显存，uncached | mori：`hipExtMallocWithFlags(hipDeviceMallocUncached)` | 多个提交者之间协调（第 3 节） |

建一条队列：

1. mori 在显存分配 256 KiB 的环形缓冲，映射给 GPU。
2. 调用：

   ```cpp
   hsaKmtCreateQueueExt(node, HSA_QUEUE_SDMA_BY_ENG_ID, 100, HSA_QUEUE_PRIORITY_MAXIMUM,
                        engineId, buffer, SDMA_QUEUE_SIZE, nullptr, &queue);
   ```

3. libhsakmt（`hsaKmtCreateQueueV2Ctx`）用 `allocate_exec_aligned_memory(..., nonPaged=true, DeviceLocal=false, Uncached=true)` 在主机内存分配 `struct queue`，rptr 和 wptr 是里面相邻的两个 8 B 字段；然后通过 ioctl 让 KFD 建队列。
4. KFD 在这个引擎上找第一个空槽作为 qid，按 qid 分配门铃（第 5 节），在 GTT 里建 MQD，把队列装到引擎上。
5. libhsakmt 把门铃页映射进 CPU 和 GPU 的虚拟地址，返回 `QueueRptrValue = &q->rptr`、`QueueWptrValue = &q->wptr` 和门铃地址。
6. mori 再分配 `cachedWptr`、`committedWptr`，把这些地址装进 `SdmaQueueDeviceHandle` 交给 kernel：

| 字段 | 内容 |
|---|---|
| `queueBuf` | 环形缓冲 |
| `rptr` | 引擎写回的读指针（主机内存） |
| `wptr` | 写指针在内存里的副本（主机内存） |
| `doorbell` | 门铃 |
| `cachedWptr` | 已经被占掉的位置（显存） |
| `committedWptr` | 已经提交给引擎的位置（显存） |
| `cachedHwReadIndex` | rptr 的缓存 |

rptr / wptr 在主机内存里。GPU 写它们就是一次普通的 global store：经 GPU 页表翻译后走 PCIe，是 posted write，不用等回应。读 rptr 却要走一次 PCIe 往返，所以 mori 把它缓存在 `cachedHwReadIndex` 里。

## 3. kernel 提交一个包

### 3.1 环形缓冲里的几个位置

![图 2 环形缓冲里的几个位置](images/fig2_ring_pointers.svg)

所有位置都是单调递增的 64 位字节偏移，在环里的位置是对 256 KiB 取模。任何时刻都有：

```text
rptr ≤ committedWptr（= wptr = 最后一次敲门铃的值）≤ cachedWptr
cachedWptr − rptr < 256 KiB
```

- [rptr, committedWptr)：已经提交，引擎还没执行完。
- [committedWptr, cachedWptr)：已经被提交者占下，包正在写，或者写完了在排队等提交。
- 其余是空闲的。

### 3.2 三步

`anvil_device.hpp` 里一次提交分三步：

1. **占位置**（`ReserveQueueSpace`）：在 `cachedWptr` 上 CAS，占下 [base, end)。包如果会跨过环尾，就把环尾剩下的部分填 0（引擎把全 0 当 NOP），包从环头开始放，这段填充也算在 [base, end) 里。占之前 `CanWriteUpto` 检查 `end − cachedHwReadIndex < 256 KiB`；只有缓存的 rptr 显示环满了，才在 SYSTEM scope 读一次真的 rptr 刷新缓存。
2. **写包**（`placePacket`）：把包的 dword 写进环形缓冲。
3. **提交**（`submitPacket(base, end)`）：自旋到 `committedWptr == base`（前面的提交者都提交完了），然后依次写 wptr、门铃、`committedWptr`，相邻两次写之间用 `PublishStores` / `s_waitcnt` 确认前一次写已经发出。

示意（不是原代码）：

```cpp
// 一个 lane 提交一个 COPY_LINEAR（28 B）
auto [base, end] = reserve(h, 28);         // ① CAS cachedWptr；跨环尾时 [base, end) 含填充
write_packet(h.queueBuf, end - 28, pkt);   // ② 7 个 dword
while (*h.committedWptr != base) {}        // ③ 按占位置的顺序提交
*h.wptr = end;          publish();         // ④ 内存里的 wptr
*h.doorbell = end;      publish();         // ⑤ 门铃：引擎这个槽的 RB_WPTR = end
*h.committedWptr = end;                    // ⑥ 放行下一个提交者
```

为什么要按顺序提交：门铃的值表示"这之前的包都写好了"。如果后占位置的 B 先敲了门铃，引擎会把 A 还没写完的字节当包执行。

### 3.3 例子

![图 3 一个 lane 提交一次 put](images/fig3_submit_sequence.svg)

**一次 put**。初始 rptr = wptr = `cachedWptr` = `committedWptr` = 4096：

1. ① 占位置：`cachedWptr` 4096 → 4124（COPY_LINEAR 28 B）。
2. ② 写包：7 个 dword 写到 [4096, 4124)。
3. ③ `committedWptr` 已经是 4096，不用等。
4. ④ 写 wptr = 4124（主机内存）。
5. ⑤ 写门铃 = 4124：引擎这个槽的 `RB_WPTR` 变成 4124。
6. ⑥ 写 `committedWptr` = 4124。
7. 引擎取 [4096, 4124) 的包，执行拷贝，把 rptr = 4124 写回主机内存。

**跨环尾**（图 2 (b)）：base = 262132，到环尾只剩 12 B，放不下 28 B 的包。[262132, 262144) 填 0，包放在 [262144, 262172)，也就是环里的 [0, 28)。这次占的是 [262132, 262172)，`cachedWptr` 和门铃的值都是 262172（环里的位置 28）。

**两个 wave 同时提交**：A 提交一个 put（28 B），B 提交一个 putWithSignal（COPY_LINEAR 28 B + ATOMIC 32 B = 60 B）。A 先占到位置，B 先写完包：

| 时刻 | 事件 | `cachedWptr` | `committedWptr` = wptr = 门铃的值 |
|---|---|---|---|
| t0 | 初始 | 4124 | 4124 |
| t1 | A 占 [4124, 4152) | 4152 | 4124 |
| t2 | B 占 [4152, 4212) | 4212 | 4124 |
| t3 | B 写完包，等 `committedWptr` == 4152 | 4212 | 4124 |
| t4 | A 写完包并提交 | 4212 | 4152 |
| t5 | B 等到了，提交 | 4212 | 4212 |

引擎先收到门铃 4152，执行 A 的拷贝；再收到 4212，执行 B 的拷贝和原子加。

### 3.4 mori 的 device 接口

| 函数 | 包 | 说明 |
|---|---|---|
| `put` | COPY_LINEAR，7 DW = 28 B | 线性拷贝 |
| `put2d` | | 二维拷贝，gfx1250 上没有 |
| `putBroadcast` | | 广播拷贝 |
| `signal` | ATOMIC ADD64，8 DW = 32 B | 给一个 64 位计数加 1 |
| `putWithSignal` | COPY_LINEAR + ATOMIC，60 B | 一次占位置、一次门铃 |
| `waitOnMem(handle, addr, value, mask = 0xFFFFFFFF, func = 3)` | POLL_REGMEM，6 DW = 24 B | 引擎反复读 `*addr & mask`，直到它和 `value` 满足 `func` |
| `waitForSignal` | | kernel 在 SYSTEM scope 自旋等计数 |

- POLL_REGMEM 的 `func`：0 总是满足，1 `<`，2 `<=`，3 `==`，4 `!=`，5 `>=`，6 `>`。mori 的 retryCount 是 0xFFF（一直等），轮询间隔字段是 10。
- 同一条队列里的包按顺序执行，`putWithSignal` 的原子加排在拷贝之后，mori 用它表示拷贝完成。

用法示意（device 函数的参数以 `anvil_device.hpp` 为准）：

```cpp
// host：建通道。节点号是 KFD sysfs 的节点号，不受 HIP_VISIBLE_DEVICES 影响
anvil.connect(srcNode, dstNode, numChannels);
SdmaQueue* q = anvil.getSdmaQueue(srcNode, dstNode, c);   // 把它的 device 句柄传给 kernel

// kernel：一个 lane 发起拷贝，需要结果的地方等计数
if (threadIdx.x == 0) putWithSignal(h, dst, src, bytes, sig);
waitForSignal(sig, expected);
```

## 4. wptr、门铃和队列的换下、装回

### 4.1 写指针的三份

| | 在哪 | 谁写 | 存不存值 |
|---|---|---|---|
| `RB_WPTR` | 引擎上这个槽的寄存器 | 门铃写入时硬件更新；装队列时驱动写 | 存，但只在队列装在引擎上时有意义 |
| 门铃 | MMIO 地址 | 提交者 | 不存：一次写，值转进匹配槽的 `RB_WPTR` |
| 内存里的 wptr | 主机内存（libhsakmt 的 `struct queue`） | 提交者 | 存：`RB_WPTR` 的持久副本 |

内存里的 wptr 是 `RB_WPTR` 的影子，不是门铃的影子：门铃没有存储，驱动装队列时从内存里的 wptr 恢复 `RB_WPTR`。

### 4.2 装上和换下

`amdgpu_amdkfd_gc_9_4_3.c` 里不用 HWS 时的流程（简化）：

```c
// kgd_gfx_v9_4_3_hqd_sdma_load：把队列装到槽上
DOORBELL_OFFSET = MQD 里的门铃偏移;          // 这个槽认哪个门铃
DOORBELL.ENABLE = 1;
RB_RPTR = MQD 里保存的 rptr;
RB_WPTR = read_user_wptr(内存里的 wptr) 成功 ? 读到的值 : RB_RPTR;
RB_BASE = ...; RB_RPTR_ADDR = ...;
RB_CNTL.RB_ENABLE = 1;

// kgd_gfx_v9_4_3_hqd_sdma_destroy：把队列换下
RB_CNTL.RB_ENABLE = 0;
等 CONTEXT_STATUS 变成 idle;
DOORBELL = 0;                                // 关掉门铃
MQD 里的 rptr = RB_RPTR;                     // 只存 rptr，不存 RB_WPTR
```

- 用 HWS（固件调度）时一样：MAP_QUEUES 包里带着 `wptr_addr`，装队列时从那里读写指针。
- 换下的时机：显存被驱逐或迁移、挂起 / 恢复、GPU reset、调试器、建 / 删队列时更新 runlist。SDMA 不超额订阅，不会为了轮转换下队列，只有 KFD 暂停队列时才换下。

### 4.3 为什么先写 wptr 再敲门铃

![图 4 队列被换下再装回](images/fig4_unmap_remap.svg)

- 队列被换下期间门铃是关着的（`DOORBELL = 0`），这时敲的门铃直接丢掉。
- 装回时 `RB_WPTR` 从内存里的 wptr 恢复。提交者先写了 wptr，不管门铃丢没丢，装回后引擎都会执行新的包。
- 只敲门铃、不写 wptr：门铃丢了，装回后 `RB_WPTR` 还是旧值，新包不会执行，等它的 kernel 挂住。
- 先敲门铃、后写 wptr：两次写之间队列被换下又装回，`RB_WPTR` 恢复成旧值，同样出错。
- ROCr 的 `UpdateWriteAndDoorbellRegister` 也是这个顺序：先写 `*queue_wptr_`，再写门铃。

代价很小：wptr 在主机内存，写它是一次 posted write，不用等 PCIe 往返，多出来的只是一次 store 和一次 `s_waitcnt`。

## 5. 门铃路由：引擎怎么知道是哪条队列

每条队列有自己的门铃。KFD 的 `allocate_doorbell` 给 SDMA 队列算门铃号（单位是 8 B 的门铃）：

```c
valid_id = engine_base + (qid & 1) * 512 + (qid >> 1);
```

- 引擎 g 在门铃页里的起点是 0x800 + 0x50·g 字节，每个引擎 10 个门铃（0x50 B）。
- `(qid & 1) * 512`：奇数 qid 放到 +0x1000 字节（512 × 8 B）的位置，低 12 位和偶数 qid 的那一半相同。
- gfx 9.4.3 / 9.4.4 / 9.5.0 上起点按 `KFD_SDMA_SHADER_DOORBELL_GRANULARITY` 对齐（第 5.2 节的修复）。

例：引擎 14 的起点是 0x800 + 0x50 × 14 = 0xC60：

| qid | 门铃偏移 | 低 12 位 |
|---|---|---|
| 0 | 0x0C60 | 0xC60 |
| 1 | 0x1C60 | 0xC60 |
| 2 | 0x0C68 | 0xC68 |
| 3 | 0x1C68 | 0xC68 |

### 5.1 两级匹配

1. **到引擎**：BIF 只看门铃地址的低 12 位，按 `SDMA0_DOORBELL_RANGE` 这类寄存器的设置把写送到对应的引擎。`amdgpu_amdkfd.c` 的注释："Since SOC15, BIF starts to statically use the lower 12 bits of doorbell addresses for routing based on settings in registers like SDMA0_DOORBELL_RANGE"。
2. **到槽**：引擎拿门铃地址和每个槽的 `DOORBELL_OFFSET`（装队列时写的）比，相等的那个槽更新 `RB_WPTR`。

![图 5 门铃按地址两级路由](images/fig5_doorbell_routing.svg)

同一个引擎上的多条队列靠门铃地址区分，写进去的值只是新的写指针。例如 mori 给一对卡建 6 个通道、引擎是 14 和 15 时，通道 0、2、4 落在引擎 14 的 qid 0、1、2 上，门铃分别是 0x0C60、0x1C60、0x0C68。

### 5.2 奇数引擎的老问题

![图 6 门铃页布局与奇数引擎的老问题](images/fig6_odd_engine_doorbell.svg)

- 0x50 不是 32 的倍数：偶数引擎的起点 32 B 对齐，奇数引擎的起点偏 16 B。引擎 15 从 0xCB0 开始，0xCB0 所在的 32 B 块是 0xCA0–0xCBF，前一半属于引擎 14。
- kernel 写门铃按 32 B 块路由，这个块被送到引擎 14。所以旧驱动上引擎 15 的 qid 0–3（0xCB0、0x1CB0、0xCB8、0x1CB8），kernel 敲不到。
- 驱动提交 ee1379e6d7da 在 gfx 9.4.3 / 9.4.4 / 9.5.0 上把起点按 `KFD_SDMA_SHADER_DOORBELL_GRANULARITY` 对齐，引擎 15 改从 0xCC0 开始。
- mori 用 `KernelCanRingSdmaDoorbell`（`sdma_doorbell.hpp`）检查每条队列。旧驱动上设 `MORI_SDMA_ALIGN_DEVICE_DOORBELL=1`，mori 把 kernel 敲不到的队列先占着（parked），让后面建的队列拿到能敲的门铃，等这条链路的通道都建好再释放；不设时奇数引擎就不用。

## 6. 通道与引擎的选择

![图 7 GPU0→GPU1 与 GPU1→GPU0 是两套独立的通道](images/fig7_bidirectional_channels.svg)

### 6.1 `connect(src, dst, n)`

- 通道表按 (src, dst) 存：`sdma_channels_[(src, dst)]`。队列建在 src 卡上（`hsakmtNodeForKfdNode(srcNode)`），用的是 src 卡的引擎。
- 只补差额：已经有 k 条就只建 n − k 条；同一个进程里共享。
- 谁调用：多进程时 `Context::EnsureSdmaTransport` 对同一台机器上的每个对端调用 `connect(localNode, peerNode, n)`，每个进程只建从自己出发的方向；单进程的例子两个方向都调用。
- dst 地址必须在 src 进程里能访问（IPC 映射或对称堆），因为引擎用 src 进程的 GPU 页表翻译地址。

### 6.2 选哪个引擎

1. 拷给自己（loopback）用引擎 0（gfx1250 上分散到多个引擎）。
2. 否则读 sysfs 里这条链路的 `recommended_sdma_engine_id_mask`：
   - KFD 推荐了一个引擎：用它。KFD 只在裸机、单分区、8 卡 hive、xGMI 引擎 ≥ 6、不是 APU 时为每条链路推荐一个引擎（`kfd_set_recommended_sdma_engines`）。
   - mask 是全部 14 个 xGMI 引擎（KFD 没推荐）：用 mori 的静态 OAM 表，引擎 = 2·T[oam_src][oam_dst]，OAM 号读 `xgmi_physical_id`。
   - 分区模式，或者读不到 OAM 号：保留 KFD 给的 mask，在里面轮流选。
3. gfx942 / gfx950（不是 MI308X，也不是 loopback）再加上奇数兄弟 e ^ 1。
4. 通道 c 用 engines[c % n]。
5. MI308X 把引擎号折到偶数，在 2 / 4 / 6 上按负载均衡。

每对卡的通道数是 `MORI_SDMA_NUM_CHANNELS`，默认 2，超过 8 截到 8（`kMaxSdmaChannelsPerPair`）。

### 6.3 OAM 表

值是源卡上的引擎对（2·T 和奇数兄弟 2·T + 1）：

| 源 \ 目的 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 0 | — | 14/15 | 12/13 | 2/3 | 4/5 | 8/9 | 10/11 | 6/7 |
| 1 | 14/15 | — | 2/3 | 10/11 | 8/9 | 4/5 | 6/7 | 12/13 |
| 2 | 10/11 | 2/3 | — | 12/13 | 14/15 | 6/7 | 4/5 | 8/9 |
| 3 | 2/3 | 12/13 | 10/11 | — | 6/7 | 14/15 | 8/9 | 4/5 |
| 4 | 4/5 | 8/9 | 14/15 | 6/7 | — | 10/11 | 12/13 | 2/3 |
| 5 | 8/9 | 4/5 | 6/7 | 14/15 | 12/13 | — | 2/3 | 10/11 |
| 6 | 10/11 | 6/7 | 4/5 | 8/9 | 12/13 | 2/3 | — | 14/15 |
| 7 | 6/7 | 12/13 | 8/9 | 4/5 | 2/3 | 10/11 | 14/15 | — |

- 行是源卡，列是目的卡，值是源卡自己的引擎号。
- 每一行是 7 对 xGMI 引擎的一个排列：一张卡发往 7 个对端，各用一对不同的引擎。
- 表不对称：0→2 用 GPU0 的 12/13，2→0 用 GPU2 的 10/11。两个方向本来就用两张卡上的引擎。
- Linux 的 `rec_sdma_eng_map` 每行等于 mori 的表乘 2，也就是 KFD 推荐的引擎；KFD 不推荐时 mori 用这张表顶上。

## 7. 一张卡的 14 个 xGMI 引擎能不能都用上

要同时满足：

- 用到全部 7 个对端（8 卡 all-to-all）；
- 每对卡至少 2 个通道（偶数引擎加奇数兄弟）；
- 奇数引擎能被 kernel 敲门铃（新驱动，或者旧驱动加 `MORI_SDMA_ALIGN_DEVICE_DOORBELL=1`）；
- 裸机 SPX（KFD 推荐了引擎，或者 OAM 表可用）；
- 完整的 MI300X / MI325X（不是 MI308X）。

| 场景 | 用到的 xGMI 引擎 |
|---|---|
| 8 卡 all-to-all，新驱动，每对 2 个通道 | 14 |
| 旧驱动没设 ALIGN，或者每对只有 1 个通道 | 7（只有偶数号） |
| 两卡点对点 | 2（旧驱动 1 个） |
| MI308X | 3 |
| DPX / QPX | 看通道数，所有链路共用分区里的 6 / 2 个 |
| CPX | 0，用的是分区里的 2 个 PCIe 类引擎 |

加上奇数引擎的收益（MORI-CCO-GUIDE 的测量）：小包最多快 1.85×；7 KB 以上约 1.1×，这时瓶颈是 xGMI 链路本身。

怎么查：

```bash
# 打开 mori 的日志，看 connect 给每条链路选的引擎
MORI_APP_LOG_LEVEL=info   # 或 debug
# 检查奇数引擎能不能被 kernel 敲门铃
build/examples/sdma_odd_engine
# KFD 看到的引擎数，每条链路推荐的引擎
grep num_sdma /sys/class/kfd/kfd/topology/nodes/*/properties
grep -E 'node_to|recommended_sdma' /sys/class/kfd/kfd/topology/nodes/*/io_links/*/properties
```

## 8. 依赖触发：用 POLL_REGMEM 提前提交

![图 8 用 POLL_REGMEM 提前提交](images/fig8_poll_prepost.svg)

要"src 一算好就拷走"，可以在数据就绪之前就把包写进队列、敲好门铃，让引擎自己等：

```cpp
// 提交者：kernel 开头的一个 lane
if (lane == 0) {
  waitOnMem(*h, flag, epoch, 0xFFFFFFFF, 5);   // POLL_REGMEM：等 (*flag & mask) >= epoch
  putWithSignal(*h, dst, src, bytes, sig);     // COPY_LINEAR + ATOMIC（参数示意）
}

// 生产者：src 写完以后
__threadfence_system();
__hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
```

- **好处**：写包、敲门铃（DMA-Latte 的控制、调度两段）挪到数据就绪之前；数据就绪后只剩一个轮询间隔加上拷贝本身。
- **可见性**：生产者先 `__threadfence_system()`，再做 system scope 的 release store；flag 放在 uncached 内存里。引擎直接读内存，看不到还留在 L2 里的写。
- **只比较 32 位**：用单调递增的 epoch，比较函数用 `>=`（5），上一轮留下的值不会被误认，生产者跑到下一轮也不会让引擎错过。
- **队头阻塞**：POLL 等待期间整条队列都停着，后面别人提交的包也得等。这种用法最好给单独的通道。
- **一直等**：retryCount 0xFFF 不会超时；如果生产者反过来在等这条队列上的东西，就是死锁。
- **地址和大小在提交时就定了**：运行时才知道的大小或地址不行（gfx1250 有间接拷贝）。

相关的做法：

| 做法 | 说明 |
|---|---|
| 晚敲门铃 | 先写包，数据好了再提交。提交按顺序（`committedWptr`），这期间别人也提交不了，只适合独占的队列 |
| ROCr 的 `dep_signals` | `hsa_amd_memory_async_copy` 给每个依赖信号插一个 POLL_REGMEM；64 位信号值的高、低两个 dword 分开等 |
| gfx1250 | COPY 包自带 WAIT / SIGNAL 字段，不用单独的 POLL 包 |

## 9. 参考资料

- 《[CDNA3 SDMA 全解：从硬件引擎到 GPU 发起的拷贝（mori anvil 与 cco 精读）](https://tingqli.github.io/codebook/books/cdna3_sdma/cdna3_sdma_book.html)》
- mori：[ROCm/mori](https://github.com/ROCm/mori)（`include/mori/application/transport/sdma/anvil.hpp`、`anvil.cpp`、`anvil_device.hpp`、`sdma_doorbell.hpp`、`context.cpp`），[MORI-CCO-GUIDE.md](https://github.com/ROCm/mori/blob/main/docs/MORI-CCO-GUIDE.md)（奇数引擎与通道数）
- libhsakmt：`queues.c`（`hsaKmtCreateQueueV2Ctx`、`map_doorbell_dgpu`）
- ROCr：[amd_blit_sdma.cpp](https://github.com/ROCm/rocm-systems/blob/develop/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_blit_sdma.cpp)
- Linux amdgpu / amdkfd：[kfd_device.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_device.c)、[kfd_device_queue_manager.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_device_queue_manager.c)、[kfd_topology.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_topology.c)、[amdgpu_amdkfd.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd.c)、[amdgpu_amdkfd_gc_9_4_3.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gc_9_4_3.c)、[sdma_v4_4_2.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/sdma_v4_4_2.c)、[vega10_sdma_pkt_open.h](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/vega10_sdma_pkt_open.h)（包格式）
- 论文：[ConCCL（arXiv 2412.14335）](https://arxiv.org/html/2412.14335)、[DMA-Latte（arXiv 2511.06605）](https://arxiv.org/html/2511.06605)
- ROCm 博客：[MI300X 上的 RCCL 与 xGMI](https://rocm.blogs.amd.com/software-tools-optimization/mi300x-rccl-xgmi/README.html)、[GPU 发起的 SDMA](https://rocm.blogs.amd.com/software-tools-optimization/gpu-initiated-sdma/README.html)

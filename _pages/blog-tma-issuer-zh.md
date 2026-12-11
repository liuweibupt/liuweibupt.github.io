---
layout: single
type: blog-translation
title: "谁来发射 TMA？从 CUTLASS 的 warp 选举读懂 Hopper 与 Blackwell 的机器码"
permalink: /blog/tma-issuer/zh/
lang: zh-CN
alternate:
  url: /blog/tma-issuer/
  lang: en-US
  label: English
excerpt: "用一个二维线程块和四个编译实验，解释 elect.sync、lane 0 与 warp 索引广播的区别。"
---

一块输入 tile 只需要搬一次。Hopper 上的 Tensor Memory Accelerator（TMA）允许一个线程提交整块传输，消费者稍后再等数据就绪。读 CUTLASS 的 GEMM 主循环时，很容易把这里的两个选择混在一起：**哪个 warp 负责搬这块 tile，以及这个 warp 里哪个 lane 发射指令？** 前者决定工作归属，后者决定一次传输有几个发起者。下面从 CUTLASS 的公开实现出发，再看 Hopper 和 Blackwell 两个编译目标的反汇编。对于 cuBLAS，判断某个内核用了哪条路径，需要看对应版本实际分派到的二进制。[NVIDIA TMA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-tma-to-transfer-one-dimensional-arrays)

## 先分配 tile，再从负责它的 warp 中选一个线程

假设线程块是一维的，warp 0 负责加载一块 tile，而且整个 warp 收敛地到达下面这段代码。这里省略了流水线初始化和等待，只保留发射者的选择：

```cpp
int warp = cutlass::canonical_warp_idx_sync();
if (warp == 0) {
    if (cute::elect_one_sync()) {
        // 每个 tile 发射一次。barrier 已由流水线准备好。
        cute::copy(tma_load.with(barrier), src_tile, dst_tile);
    }
}
```

只有 warp 内的选举时，每个参与的 warp 都会选出一个线程。若四个 warp 各负责一块不同的 tile，这正合适；若四个 warp 拿的是同一项任务，就会重复发射。CUTLASS 的 Hopper 教程给出了完整的例子：同一个发射者为一个流水级登记 A、B 两块 tile 的总字节数，再分别发起两次拷贝。在生产用的 SM90 GEMM 中，角色分配、流水级获取和 A、B 的加载分散在几层代码里。追踪数据传输要找到实际的 `copy` 调用；内核入口处还有一段相似的选举，用来预取 TensorMap 描述符。[CUTLASS v4.5.1 教程](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L149-L177) · [描述符预取](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L381-L414) · [主循环里的 tile 加载](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L370-L387)

Blackwell 的 SM100 GEMM 也有类似的分工。负责加载的 warp 调用主循环，主循环在 K 维的循环中选出一个线程来提交该流水级的 A、B 拷贝。把选举放在这里，工作范围是一对输入 tile。[SM100 的 A、B 加载路径](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L605-L625)

## 选举给出唯一发射者，掩码决定谁必须到场

PTX 指令 `elect.sync _|p, mask` 在参与选举的线程中恰好把一个线程的谓词 `p` 置真。下划线表示丢弃获选线程的 lane 编号。PTX 从 8.0 起在 SM90 及更高架构上支持它。给定相同的成员掩码，选举结果是确定的；规范把具体由哪个 lane 获选留给实现。因此，代码可以依赖“恰好一个”，不应依赖“编号最小”。[PTX 的 elect.sync 规范](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync)

这一区别在分支里很重要。假设只有奇数 lane 负责一项工作，物理 lane 0 根本不会进入分支，`lane_id == 0` 会漏掉这项工作。如果它是某个 barrier 阶段唯一应发起的传输，消费者可能一直等不到预期的完成事件。若要在这个子组里选举，可以在分支前用 ballot 得到参与者掩码，让这些成员使用同一个掩码执行同一条 `elect.sync`。CUTLASS v4.5.1 的无参 `cute::elect_one_sync()` 使用全掩码；把它移进只有奇数 lane 到达的分支，会违反参与条件。选举本身也不会登记事务字节数或等待 TMA 完成。全局到共享内存的加载仍须让预期字节数、实际拷贝及消费者等待的 barrier 阶段一致。[CuTe 的选举实现](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cute/arch/cluster_sm90.hpp#L179-L200) · [CUTLASS 流水线的事务登记](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/pipeline/sm90_pipeline.hpp#L508-L524)

## 为什么 warp 编号还要从 lane 0 广播？

CUTLASS v4.5.1 的 `canonical_warp_idx_sync()` 先取 `threadIdx.x / 32`，再用 `__shfl_sync` 从 lane 0 广播这个值。在常见的一维 GEMM 线程块里，同一 warp 的 32 个线程原本就会算出相同的商。广播把这一性质写进了操作本身：只要源 lane 0 参与，且掩码内的线程按约定执行 shuffle，每个参与者读到的都是同一份值。编译器可以据此为后续的角色分支选择 warp 一致的比较或跳转。寄存器分配和最终指令取决于整个内核。没有 shuffle 的 `canonical_warp_idx()` 则直接返回各线程算出的商。[CUTLASS 的两个 warp 索引函数](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/cutlass.h#L124-L143) · [PTX shuffle 的参与条件](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync)

用 `dim3(48, 2, 1)` 启动时，warp 1 横跨两行，这时差别就看得见了：

| warp 1 的物理 lane | 线程坐标 | 各自的 `threadIdx.x / 32` |
| --- | --- | ---: |
| 0–15 | x = 32–47，y = 0 | 1 |
| 16–31 | x = 0–15，y = 1 | 0 |

在这个 warp 里，`threadIdx.x % 32 == 0` 会同时选中物理 lane 0 和 16。广播 lane 0 的商会让 warp 1 都得到 1，但 warp 2 的 lane 0 位于 x = 16、y = 1，广播出去的值是 0。于是 warp 0 和 warp 2 都可能认领编号 0 的任务。**广播能让值一致，编号是否正确取决于它是怎么算出来的。** 对任意形状的线程块，应先按 CUDA 的 x 优先顺序算出线性线程编号，再求 warp 和 lane：

```cpp
unsigned tid = threadIdx.x + blockDim.x *
               (threadIdx.y + blockDim.y * threadIdx.z);
unsigned warp = tid / warpSize;
unsigned lane = tid % warpSize;
```

## 从 PTX 到 SASS：什么时候会出现剥离循环？

执行 `cp.async.bulk.tensor` 的每个线程都可能请求一次传输。对本文的全局到共享内存加载，反汇编里看到的是 `UTMALDG.1D`，它用一组 warp 共享的 uniform 操作数提交一次请求。反方向的张量存储对应 `UTMASTG`，使用 bulk async-group 跟踪完成；下文的发射实验和 barrier 讨论针对加载。假如多个 lane 都可能走到发射点，编译器必须保留它们各自发射的语义，即使本例中的参数恰好相同。生成代码的一种做法是在循环中选出一个尚待处理的 lane，发射，再检查是否还有剩余。这段围绕 TMA 指令的循环就是这里说的 *peeling loop*。[CUDA 指南对 peeling loop 的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-tma-to-transfer-one-dimensional-arrays) · [Hopper SASS 指令表](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#hopper-instruction-set)

我们用同一条一维 TMA 加载，只改变发射条件。分别用 CUDA 12.8.93 和 13.1.115 编译到 `sm_90` 和 `sm_100`，四种组合得到下表相同的结果。寄存器数是 `ptxas -v` 对**整个内核每线程**的报告。

| 发射条件 | TMA 发射循环 | 通用寄存器数 |
| --- | --- | ---: |
| `elect.sync` 获选 | 无 | 4 |
| 物理 `%laneid == 0` | 无 | 4 |
| `(threadIdx.x & 31) == 0` | 有 | 4 |
| 从内存读取的逐线程标志 | 有 | 8 |

选举版本里，`ELECT` 生成谓词，其他 lane 提前退出，随后就是直接发射的 `UTMALDG.1D`。物理 lane 0 版本确实多了读取 `SR_LANEID` 的 `S2R` 和一次比较，但编译器同样消除了循环。按 x 坐标筛选的版本则能看到 `BRA.U.ANY` 从发射点之后跳回 `ELECT`。读 SASS 时，**看回跳是否包住 TMA 指令**；单凭一个 `ELECT` 无法判断是否有循环。运行时实际有几个 lane 命中，又决定了这个循环会发起几次传输。

下面是 x 坐标版本在 `sm_90` 上的循环节选。中间更新谓词的指令已省略，末行跳回地址 0xb0，正好把加载指令包在循环内。

```text
0x00b0  @P0 ELECT P1, URZ, PT
0x00c0      UTMALDG.1D [UR4], [UR8]
            ... 更新待处理 lane 的谓词 P0 ...
0x00f0  @P0 BRA.U.ANY 0xb0
```

### 选出了一个 lane，坐标还需要搬进 UR 吗？

这组实验中的描述符、目的地址、barrier 地址和坐标在 warp 内一致。四个版本都没有 `R2UR`，也都没有寄存器溢出。再做一个小改动：让坐标从内核参数 `x` 变成 `x + threadIdx.x`。在 CUDA 12.8.93 的 `sm_90` 选举版本中，发射循环仍然消失，但出现了 `R2UR`，把线程算出的坐标送入 uniform 寄存器。**谁发射**与**操作数从哪里来**是两个分别影响机器码的问题。

这种区别对 warp-specialized GEMM 尤其有用。生产者 warpgroup 可以用 `setmaxnreg.dec` 调低寄存器配额，消费者用 `setmaxnreg.inc` 申请更多寄存器存放累加结果。CUTLASS 的一个 Hopper cooperative 内核会根据配置，为生产者和消费者选择每线程 40/232 或 24/240 个寄存器的目标上限。生产者侧确实值得节省通用寄存器，至于某次改写是否减少活跃寄存器、spill 或发射延迟，需要在对应内核上检查。这次实验测的是生成代码，表里的 4、4、4、8 也不能换算成运行时间。[CUTLASS 的寄存器配额](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L147-L151)

## 自己检查一次

下载下面的源码，用同一套 CUDA Toolkit 的工具生成并反汇编 cubin；将目标改为 `sm_100` 即可检查 Blackwell。这个文件专供离线编译，省略了 TensorMap 设置、barrier 初始化和等待，没有可启动的测试流程。[下载编译实验源码](/assets/code/tma-issuer-probe.cu)

```bash
nvcc -std=c++17 -O3 -arch=sm_90 -cubin -Xptxas=-v \
  tma-issuer-probe.cu -o probe.cubin
cuobjdump --dump-sass probe.cubin
```

读自己的 GEMM 内核时，可以先沿主循环查清每块 tile 归哪个 warp、谁为它登记事务字节数，再回到 SASS，检查真正的加载指令、包住它的回跳，以及把坐标送进 uniform 寄存器的指令。这样才能解释一行选举代码究竟改变了什么。

[所有博客文章](/blog/)

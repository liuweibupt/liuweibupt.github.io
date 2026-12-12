---
layout: single
gpu_article: tma
type: blog-translation
title: "谁来发射 TMA？CUTLASS 的 warp 内选举"
permalink: /blog/tma-issuer/zh/
lang: zh-CN
alternate:
  url: /blog/tma-issuer/
  lang: en-US
  label: English
excerpt: "同样想选出一个线程，为什么有的写法会生成循环？用二维线程块和 Hopper、Blackwell 的反汇编对比 elect.sync、lane 0 与 threadIdx.x。"
---

一个线程就能向 Tensor Memory Accelerator（TMA）提交请求，把整块 tile 从全局内存搬到共享内存。其他 warp 可以同时处理上一块 tile。CUTLASS 先指定一个负责加载的 warp，再用 `elect.sync` 从中选一个线程发射拷贝。

直接让 lane 0 发射行不行？在一维线程块里，读硬件 lane 编号和检查 `threadIdx.x` 的低 5 位都能选出 lane 0。可在这次实验中，**读硬件编号能直接发射，检查低 5 位却在加载指令外多了一层循环**。

<details class="article-contents">
<summary>文章目录</summary>
<ol>
<li><a href="#predicates">四种发射条件</a></li>
<li><a href="#lane-id">跨行的 warp</a></li>
<li><a href="#election">CUTLASS 如何选举</a></li>
<li><a href="#completion">何时能读 tile</a></li>
<li><a href="#sass-loop">SASS 中的回跳</a></li>
<li><a href="#registers">寄存器用量</a></li>
<li><a href="#reproduce">复现实验</a></li>
</ol>
</details>

{% include gpu-flow.html diagram="issuer" %}

## 四种发射条件，哪些会生成循环？
{: #predicates}

我们用四个内核发射同一条 `cp.async.bulk.tensor.1d` 加载指令。TensorMap 描述符、坐标、共享内存目的地址和 barrier 地址都相同，只有发射条件不同。

| 发射条件 | 循环 | 寄存器数 |
| --- | :---: | ---: |
| `elect_one()` 调用 `elect.sync` | 无 | 4 |
| 物理 `%laneid == 0` | 无 | 4 |
| `(threadIdx.x & 31) == 0` | 有 | 4 |
| `flags_by_x[threadIdx.x] != 0` | 有 | 8 |

分别用 CUDA 12.8.93 和 13.1.115 编译到 Hopper（`sm_90`）和 Blackwell（`sm_100`），四种组合的结果都和表中一致。最后一列是 `ptxas -v` 报告的整个内核每线程使用的通用寄存器数。

最后一行是对照组。即使线程块是一维的，从内存读出的标志也可能让多个 lane 同时发射。第三行为什么也需要考虑这种情况？把线程块改成两行就能看到原因。

## 一个 warp 里怎么会选出两个线程？
{: #lane-id}

用 `dim3(48, 2, 1)` 启动时，每行 48 个线程。物理 warp 1 包含线性编号 32 到 63 的线程，恰好跨过两行。逐行找出 x 是 32 的倍数的线程，就能看到两次命中。

{% include warp-lanes.html %}

lane 0 的 x 是 32，lane 16 的 x 是 0。两者的线性编号分别是 32 和 48，都满足 `(threadIdx.x & 31) == 0`。如果这两个线程用同一组参数发射，就会为同一块 tile 提交两次传输请求。

### 从 lane 0 广播能解决吗？

[CUTLASS 的两个 warp 编号函数][warp] 都从 `threadIdx.x / 32` 算起。`canonical_warp_idx()` 直接返回各线程算出的商，`canonical_warp_idx_sync()` 则用 `__shfl_sync(0xffffffff, value, 0)` 把 lane 0 的商广播给整个 warp。

在常见的一维 GEMM 线程块里，32 个 lane 原本就会算出相同的商。广播让编译器看出这个值来自同一个线程，方便它为生产者和消费者的角色分支生成整个 warp 一致的比较或跳转。按 [shuffle 的参与规则][shuffle]，掩码里尚未退出的线程都要用同一个掩码执行同一条 shuffle，源 lane 也必须参与。

回到两行的例子。warp 1 广播后都得到 1，恰好正确。可 warp 2 的 lane 0 在 (16, 1)，广播的是 0。这样一来，warp 0 和 warp 2 都可能认领同一项任务。**广播能让编号一致，编号算错了也会一起错。**

任意形状的线程块都可以先按 CUDA 的 x 优先顺序计算线性线程编号，再求 warp 和 lane。这两代 GPU 的 `warpSize` 都是 32。

```cpp
unsigned tid = threadIdx.x + blockDim.x *
               (threadIdx.y + blockDim.y * threadIdx.z);
unsigned warp = tid / warpSize;
unsigned lane = tid % warpSize;
```

## CUTLASS 如何选出发射线程？
{: #election}

回到一维线程块。假设每个 warp 都有 32 个线程，所有线程一起到达下面这段代码，流水级、barrier 和拷贝参数都已准备好。

```cpp
int warp = cutlass::canonical_warp_idx_sync();
if (warp == 0) {
    if (cute::elect_one_sync()) {
        // 每个 tile 发射一次。barrier 已由流水线准备好。
        cute::copy(tma_load.with(barrier), src_tile, dst_tile);
    }
}
```

外层 `if` 把这块 tile 分给 warp 0，内层 `if` 从该 warp 中选出一个线程。去掉外层判断，**每个参与的 warp 都会选出一个线程**。四个 warp 各搬一块 tile 正合适，四个 warp 拿到同一块 tile 就会重复发射。

### 掩码决定谁参加选举

[PTX 8.0 引入的 `elect.sync`][elect] 支持 SM90 及更高架构。`elect.sync d|p, mask` 把获选的 lane 编号写入 `d`，只在该 lane 上把谓词 `p` 置真。只关心谓词时，可以写成 `elect.sync _|p, mask`，丢弃编号。

给定相同的成员掩码，选举结果是确定的。具体选中哪个 lane 由实现决定，即使是编号最小的参与者也要检查自己的谓词。

假设只有奇数 lane 进入分支。此时直接检查 `lane_id == 0` 会漏掉这次传输，消费者可能一直等不到数据。[CuTe 的无参 `elect_one_sync()`][helper] 使用全掩码，放进这个分支也会违反参与条件。可以在分支前用 ballot 得到奇数 lane 的掩码，再让这些成员用同一掩码执行同一条 `elect.sync`。

### 在源码里找到 A、B 两次加载

在 CUTLASS v4.5.1 的两个 GEMM 实现中，选举位置略有不同，每次拷贝都只有一个发射者。

* **Hopper SM90** 的 cooperative GEMM 在入口处用 `warp_idx == 0 && lane_predicate` [预取 TMA 描述符][prefetch]。真正的 tile 加载要沿着[负责加载的 warp][sm90-dispatch] 进入主循环。[获选的线程][sm90-elect] 逐个取得可写的流水级，再用该级的 barrier [提交 A、B 两次拷贝][sm90-copies]。
* **Blackwell SM100** 也把主循环加载分给[专门的 warp][sm100-dispatch]。它在 K 维循环中先取得流水级和 barrier，再[选出一个线程提交 A、B 两次拷贝][sm100-copies]。

这两条路径来自 CUTLASS 的公开实现。要判断某个 cuBLAS 内核采用哪条路径，还得检查对应版本实际分派到的二进制。

## 消费者什么时候能读 tile？
{: #completion}

选举只决定谁发射。消费者还要等这一流水级的实际传输字节数与预期相符。[Hopper 教程][tutorial] 让同一个线程登记 A、B 两块 tile 的总字节数，再分别发起两次拷贝。

在上面的 Hopper GEMM 里，[CUTLASS 流水线][pipeline] 已经负责登记和等待。

1. `producer_acquire` 等到流水级空闲，指定的线程调用 `arrive_and_expect_tx` 登记预期字节数。
2. A、B 的加载共用该级的 full barrier。每次拷贝完成时，硬件向它报告已传输的字节数。
3. 消费者等到对应的 barrier 阶段完成，读取共享内存，用完再释放流水级。

如果在两次 `copy` 旁又登记一遍总字节数，barrier 预期的传输量就会翻倍，消费者可能一直等下去。至于矩阵乘完成后谁能读结果，可以对照 [B300 上的六步交接图](/blog/gpu-fences/report/#tile)。

## 怎样从 SASS 看出加载指令在循环里？
{: #sass-loop}

每个执行 `cp.async.bulk.tensor` 的线程都请求一次传输。对应的[机器指令][sass] `UTMALDG.1D` 用一组 warp 共享的 uniform 寄存器（`UR`）提交一次加载。反方向的存储使用 `UTMASTG`，通过 bulk async-group 跟踪完成。这里的实验只看加载。

如果编译器无法确定最多只有一个线程发射，就可能生成 [CUDA 指南中的剥离循环][tma]（peeling loop）。每轮选出一个待处理的 lane，发射一次请求，再把它从待处理集合中移除。只要还有 lane 没处理，就跳回去继续选。

这是 `threadIdx.x` 版本在 `sm_90` 上的一段反汇编，省略了中间更新谓词的指令。

{% include tma-issue-loop.html %}

有请求没发完时，`BRA.U.ANY` 跳回 `0xb0`，把 `UTMALDG.1D` 包在循环里。运行时只有一个 lane 命中，一轮就够了。多个 lane 命中时，循环逐一发射它们的请求。

**只看到 `ELECT` 还不能断定有循环。** 选举版本也有 `ELECT`，其余 lane 提前退出，获选的线程直接发射。物理 lane 0 版本用 `S2R` 读取 `SR_LANEID`，比较后也直接发射。

## 发射循环和寄存器数有什么关系？
{: #registers}

回看表格，选举版本和检查 x 坐标的版本都只用 4 个寄存器，后者却有循环。四个版本的操作数在 warp 内一致，都没有寄存器溢出，也没有出现把通用寄存器的值送进 uniform 寄存器的 `R2UR`。

再把加载坐标从内核参数 `x` 改为 `x + threadIdx.x`。在 CUDA 12.8.93 的 `sm_90` 选举版本中，发射路径仍然没有循环，但这次出现了 `R2UR`。发射条件决定哪些线程能进入这条路径，坐标的来源则会影响编译器怎样准备操作数。

完整的 GEMM 还可能跨迭代保留描述符、坐标、tile 迭代器和 barrier 状态。CUTLASS 的 [Hopper cooperative GEMM][budget] 根据寄存器压力，把生产者和消费者的每线程配额设为 40/232 或 24/240。生产者用 `setmaxnreg.dec` 调低配额，消费者用 `setmaxnreg.inc` 申请更多寄存器来存放累加结果。

## 复现四组编译结果
{: #reproduce}

[下载 CUDA 实验源码](/assets/code/tma-issuer-probe.cu)，在文件所在目录用同一套 CUDA Toolkit 编译和反汇编。

```bash
nvcc -std=c++17 -O3 -arch=sm_90 -cubin -Xptxas=-v \
  tma-issuer-probe.cu -o probe.cubin
cuobjdump --dump-sass probe.cubin
```

将目标换成 `sm_100` 即可检查 Blackwell。分别用 CUDA 12.8.93 和 13.1.115 重复这两次编译，就能对照表里的结果。

这份源码只供离线反汇编，省略了 TensorMap 设置、barrier 初始化和完成等待。表里的寄存器数无法换算成运行时间。

读自己的 GEMM 时，可以先查清每块 tile 归哪个 warp、谁发射、谁登记字节数，再到 SASS 里找加载指令、回跳和 `R2UR`。要判断改写对寄存器溢出、占用率或延迟的影响，还得对照实际内核的 `ptxas` 报告，用目标线程块配置测量性能。

[所有博客文章](/blog/)

[warp]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/cutlass.h#L124-L143
[shuffle]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync
[elect]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync
[helper]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cute/arch/cluster_sm90.hpp#L179-L200
[prefetch]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L381-L414
[sm90-dispatch]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L598-L639
[sm90-elect]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L315-L325
[sm90-copies]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L370-L387
[sm100-dispatch]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp#L615-L646
[sm100-copies]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L605-L625
[tutorial]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L149-L177
[pipeline]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/pipeline/sm90_pipeline.hpp#L508-L524
[sass]: https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#hopper-instruction-set
[tma]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-tma-to-transfer-one-dimensional-arrays
[budget]: https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L147-L151

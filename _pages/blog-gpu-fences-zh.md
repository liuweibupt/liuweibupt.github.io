---
layout: single
gpu_article: fences
type: blog-translation
title: "从 Ampere 到 B300：一块矩阵数据要经过哪些 fence？"
permalink: /blog/gpu-fences/zh/
lang: zh-CN
alternate:
  url: /blog/gpu-fences/
  lang: en-US
  label: English
excerpt: "沿着一块矩阵从全局内存走到 Tensor Memory，再回到寄存器，读懂三代 NVIDIA GPU 的同步协议与 SASS。"
---

设想一个 B300 GEMM：加载 warp 把下一块矩阵搬进共享内存，MMA 发射线程让 Tensor Core 开始计算，写回 warp 从 Tensor Memory 取出累加结果。现在能复用输入缓冲区了吗？写回线程能读取自己的目标寄存器了吗？这两个问题都在问“完成没有”，但要等的硬件操作、结果的位置和观察完成的线程都不同。

[B300 八章图文报告](/blog/gpu-fences/report/) · [三代架构图](#fd-title-evolution) · [B300 交接图](#fd-title-handoff) · [SASS 实验](#sass-probes)

{% include gpu-flow.html diagram="reuse" %}

## 三代 GPU 把同一块 tile 交给谁？

{% include fence-diagrams.html diagram="evolution" %}

**Ampere（SM80）。** 典型的多级 GEMM 允许同一组 warp 一边为后续迭代发起 `cp.async`，一边处理已经就绪的 tile。参与线程分别提交全局内存到共享内存的拷贝，`cp.async.commit_group` 把本线程发起的拷贝编组，`cp.async.wait_group N` 允许最新的 N 组继续在途。若其他 warp 也要读这块共享内存，生产者等完自己的组之后，程序还要安排参与者之间的同步。随后，一个 warp 协同执行矩阵乘，累加结果分布在各 lane 的寄存器中。[PTX 异步拷贝组](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-commit-group) · [Ampere 调优指南](https://docs.nvidia.com/cuda/ampere-tuning-guide/)

**Hopper（SM90a）。** TMA 允许一个线程提交整块 tile；全局到共享内存的加载能在完成时为一个 `mbarrier` 记入已传输字节。另一侧由四个 warp 组成的 warpgroup 执行 `wgmma.mma_async`，累加器仍在寄存器里。缓冲区就绪、普通指令对累加器的访问、异步矩阵乘完成，各自有对应的同步点。比如，`wgmma.fence` 排序相关寄存器的访问，`wgmma.commit_group` 和 `wgmma.wait_group` 跟踪矩阵乘组。生产者和消费者还可以通过 `setmaxnreg` 调整寄存器配额。[Hopper TMA](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#tensor-memory-accelerator) · [WGMMA 寄存器排序](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions-wgmma-fence) · [站内文章：谁来发射 TMA？](/blog/tma-issuer/zh/)

**Blackwell Ultra（B300，SM103）。** 第五代 Tensor Core 把 MMA 累加结果写进片上 Tensor Memory（TMEM），Blackwell Ultra 每个 SM 有 256 KiB TMEM。加载、MMA 发射和写回因而能由不同 warp 承担，具体分成几种角色由内核决定。理解机器码时需要区分**发射粒度**和**数据宽度**：一个线程可以提交一条覆盖整个矩阵 tile 的 MMA 或拷贝；写回阶段的 `tcgen05.ld` 和 `tcgen05.st` 仍由 warp 按约定共同执行。图中标出的都是这些具体操作。[Blackwell Ultra 架构](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era) · [PTX 发射粒度](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-issue-granularity)

## 给生产者和消费者画出一条完整的依赖

先确定通信范围。假设一个线程写完数据后发布一个标志，另一个线程用 acquire 读取标志，再消费数据。两者的作用域需要覆盖彼此。同一个 CTA 内可以用 CTA 作用域；跨 CTA 的交接还要选相应的作用域和双方都能访问的存储位置。

设生产者先用普通指令把 B 写到共享内存。后续 `tcgen05.mma` 通过 async proxy 读 B。同一地址经过两条访问路径，写线程需要在交接时建立 generic → async 的可见性，例如执行 `fence.proxy.async.shared::cta`。如果另一个线程发射 MMA，还要有一条从写线程通向发射线程的同步关系；多名线程参与写入时，交接必须覆盖所有相关写入。[PTX 对共享内存和 async proxy 的规定](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-smem-access)

再看从全局内存用 TMA 装入 tile 的情形。生产者为当前 barrier 阶段登记预期的事务字节数；拷贝完成后硬件抵扣对应字节。例如，一个阶段只等一次生产者 arrival 和一块 16 KiB 的输入，登记的预期字节数就是 16,384。待登记的 arrival 全部到达、待完成的事务字节也归零，该阶段才完成。消费者要观察**正确的阶段**，读取数据之后还要交还缓冲区，生产者才能覆盖它。MMA 完成时通过 `tcgen05.commit` 发出的 arrival 则有自己的对象和条件。把两类完成信号画成两条箭头，更容易检查谁在等哪一次事件。[mbarrier 阶段完成条件](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion) · [tcgen05 的完成机制](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-mbarrier-completion)

{% include fence-diagrams.html diagram="handoff" %}

### 读懂图中的五种 tcgen05 同步操作

| 操作 | 它建立的保证 |
| --- | --- |
| `tcgen05.wait::st` | 等待执行线程此前发起的 TMEM store 完成。适用于寄存器 → TMEM 的数据流。 |
| `tcgen05.wait::ld` | 等待执行线程此前发起的 TMEM load 完成。随后普通指令可以使用返回寄存器里的数值。 |
| `tcgen05.commit` + `mbarrier` | 对该发射线程此前同一 CTA group 的受跟踪操作，如 MMA、SMEM → TMEM 拷贝和 shift，安排完成后的 arrival。消费者等待相应 barrier 阶段。 |
| `tcgen05.fence::before_thread_sync` | 将该线程此前的异步 tcgen05 操作排在后续用于交接的同步操作之前。 |
| `tcgen05.fence::after_thread_sync` | 将该线程后续的异步 tcgen05 操作排在此前用于交接的同步操作之后。 |

前两种 wait 都带 `.sync.aligned`：warp 必须按指令要求共同到达，而每个线程等待的是自己发起的相应访问。在跨线程路径上，before 和 after 要与真正传递顺序的操作配对，例如生产者的 arrival 和消费者成功的 wait。对一条典型的“MMA 写 D → 写回 warp 取 D”路径，`tcgen05.commit` 已经包含所需的 before 排序。消费者等到对应阶段完成，再执行 after、`tcgen05.ld` 和 `wait::ld`，就可以在寄存器中使用 D。[tcgen05.wait](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-wait) · [tcgen05.fence](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-special-sync-operations-fence) · [PTX 规范中的同步示例](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-canonical-sync-patterns)

还有一些依赖由指令配对本身保证。例如同一 warp、相同 CTA group 的连续 MMA，如果累加地址和形状符合规范，前一条写 D、后一条读同一累加器的操作就有流水顺序。这个保证有具体的操作数和地址条件，把它套用到普通共享内存写入、跨 warp 通知或者任意两次 TMEM 操作都会遗漏依赖。[PTX 列出的流水指令配对](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-pipelined-instructions)

## 从 PTX 1.4 到 9.5：每次增加了哪种排序能力？

读版本号时需要同时看两件事。*PTX ISA Notes* 给出一种拼写或限定符首次出现的语言版本，*Target ISA Notes* 给出可以使用它的硬件目标。两个日期可以相差数代。例如，PTX 9.5 才加入的特定 alias fence 形式，目标要求是 SM90 或更高。下表沿着这篇文章用到的几条指令族追溯。[PTX fence 指令及版本记录](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar)

| 首见 PTX | 指令或限定符 | 它解决的问题 |
| --- | --- | --- |
| 1.4 / 2.0 | `membar.cta`、`membar.gl`；后来加入 `membar.sys`（SM20+） | 将调用线程的内存访问按 CTA、设备或系统范围排序。 |
| 6.0 | `fence.acq_rel`、`fence.sc`（SM70+） | 明确排序强度和作用域，支持 Volta 时代的内存一致性模型。 |
| 7.0 | `cp.async`、提交组与等待，以及 `mbarrier`（SM80+） | 让程序跟踪在途拷贝，并在共享内存中维护可重复使用的 barrier 阶段。 |
| 7.5 | `membar.proxy.alias`（SM60+）、`fence.proxy.alias`（SM70+） | 给经过不同虚拟别名访问同一物理位置的访问建立所需顺序。 |
| 7.8 | `.cluster` 作用域、`mbarrier.try_wait`（SM90+） | 把同步扩展到线程块集群，并允许查询 barrier 阶段是否完成。 |
| 8.0 | `fence.proxy.async`、`fence.mbarrier_init.release.cluster`、事务计数；`wgmma.fence` | SM90 增加 async proxy 与集群 barrier 初始化的排序；SM90a 的 WGMMA 有单独的寄存器排序契约。 |
| 8.3 | `fence.proxy.tensormap::generic`（SM90+） | 让 generic proxy 对 TensorMap 描述符的更新对读取描述符的代理可见。 |
| 8.6 | 第五代 Tensor Core 的 wait、commit 和 before/after fence；普通 fence 新增 acquire/release 和 `.sync_restrict` | 前者配合 SM100a 等受支持目标上的 TMEM 和 MMA；后者有各自的目标条件，包括 SM90+。 |
| 9.3 / 9.4 | fabric proxy 方向限定符（SM100+）；随后增加限定集群共享内存读取的排序和带作用域的 alias acquire/release（SM90+） | 将排序限定到特定代理、访问方向或读集合。 |
| 9.5 | `fence.alias.sync_restrict::read.release.sys`（SM90+） | 为别名访问提供限定读取集合的系统范围 release 形式。 |
{: .fence-lineage}

例如，普通 `fence.acq_rel.gpu` 选的是设备作用域和 acquire-release 顺序；`fence.proxy.async.shared::cta` 选的是 generic 与 async 两条代理之间、针对 CTA 共享内存的顺序。两者也都不构成多个线程同时到达的 rendezvous。检查同步错误时，应明确写出数据地址、访问代理和需要观察结果的线程。[PTX 内存一致性模型](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model)

## 把同一条依赖追到 SASS
{: #sass-probes}

下面三份可下载的 PTX 都声明 `.version 9.0`，分别以 `sm_80`、`sm_90a`、`sm_103a` 为目标。我们用 CUDA 13.1.115 和 13.2.86 的工具分别编译，表中列出的关键指令在两次反汇编中一致。上面的谱系按 **PTX ISA 9.5 手册**核对；这里的实验回答的是给定指令如何被具体工具链翻译。三个目标都做了离线编译与反汇编，未测量 GPU 执行时间。

| 编译目标与程序 | 在相应函数里看到的 SASS |
| --- | --- |
| [Ampere 源码](/assets/code/gpu-fences/ampere.ptx) | 拷贝、提交组、等待组对应 `LDGSTS.E.128`、`LDGDEPBAR`、`DEPBAR.LE`。另一个函数里的 warp MMA 生成 `HMMA.16816.F32`。 |
| [Hopper 源码](/assets/code/gpu-fences/hopper.ptx) | 独立的 TMA 加载函数中出现 `ELECT` 和 `UTMALDG.1D`。矩阵乘函数中出现 `WARPGROUP.ARRIVE`、`HGMMA.64x8x16.F32` 和 `WARPGROUP.DEPBAR.LE`。 |
| [Blackwell Ultra 源码](/assets/code/gpu-fences/blackwell.ptx) | MMA 及其完成通知生成 `UTCHMMA`、`UTCBAR`；独立的 SMEM → TMEM 拷贝及其通知生成 `UTCCP.T.S`、`UTCBAR`。warp 集体执行的 TMEM 读写则保留了 `STTM`、`LDTM`。 |

在 B300 目标的反汇编里，`UTCHMMA` 用 `UR` 操作数描述矩阵和 TMEM 位置，`LDTM R5, tmem[UR4]` 则把 TMEM 的结果送回通用寄存器。单线程可以发射矩阵工作，结果仍然要分发给写回 warp 的各个 lane。观察这两条指令，比把整个内核概括成“标量发射”更能解释为什么有两种完成协议。

另一个值得看的是 `tmem_handoff`。在这段代码里，`STTM` 与 CTA barrier 之间出现了 `FENCE.VIEW.ASYNC.T`，barrier 之后还有 `LDTM`。同一份 PTX 中的 before/after fence 和 wait 并没有各生成一条同名的机器指令。删掉一条 PTX 再比较机器码，可以研究编译器如何实现排序；单看某处的 `NOP` 无法推出延迟，更不能据此删去源程序里的同步。

下载上表的源文件后，用同一 CUDA Toolkit 的 `ptxas` 和 `nvdisasm` 复现即可。下面用 B300 目标举例。这些程序保留了研究发射和等待所需的指令，省略了可运行内核所需的描述符、TMEM 分配与 barrier 初始化。

```sh
ptxas -arch=sm_103a blackwell.ptx -o blackwell.cubin
nvdisasm blackwell.cubin
```

读实际内核时，先选定一块会被复用的 tile，找到最后一次写入、第一次读取，以及允许下一轮覆盖它的那个事件。沿着这三处检查代理可见性、完成通知和消费者等待，才能判断某条 fence 在保护什么。

[所有博客文章](/blog/)

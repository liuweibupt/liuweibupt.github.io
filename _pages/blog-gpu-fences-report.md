---
layout: single
type: blog-translation
title: "NVIDIA B300 的 Fence 与同步：从一块矩阵读懂 Blackwell"
permalink: /blog/gpu-fences/report/
lang: zh-CN
fence_diagrams: true
alternate:
  url: /blog/gpu-fences/report/en/
  lang: en-US
  label: English
excerpt: "跟踪一次矩阵计算中的写入、发射、完成和复用，读懂三代 GPU 的硬件通路、PTX 排序规则与 B300 的 SASS。"
---

B300 上的一次矩阵乘有两个容易混淆的“完成”。Tensor Core 把结果 D 写进 Tensor Memory（TMEM）时，写回 warp **可以开始读 D**。等这个 warp 把 D 搬进自己的寄存器，下一轮矩阵乘才**可以覆盖 D**。如果两个时刻共用一个“完成”标志，下一轮可能在上一轮还没读完时就覆盖结果。

这两个时刻对应两条不同的硬件路径。沿着一块矩阵走一圈，就能看清哪些指令负责排序，哪些事件真正代表操作完成。可以先看[六步交接图](#fd-title-handoff)，也可以从下面的访存图开始。

<details class="fence-contents" open>
<summary>报告目录</summary>
<ol>
<li><a href="#paths">一块数据的四个问题</a></li>
<li><a href="#evolution">三代架构与指令谱系</a></li>
<li><a href="#instructions">PTX 与 B300 机器指令对照</a></li>
<li><a href="#thread-sync">跨线程交接的四种情形</a></li>
<li><a href="#pipelining">同一 warp 的 13 组操作数依赖</a></li>
<li><a href="#tile">一次矩阵乘的六步交接</a></li>
<li><a href="#matrix">按生产者和消费者查同步方式</a></li>
<li><a href="#experiments">复现实验与规范出处</a></li>
</ol>
</details>

## 一、一块数据的四个问题
{: #paths}

假设若干线程用普通的 `st.shared` 写入矩阵 B，另一个线程发射矩阵乘，让 Tensor Core 从共享内存中读 B。要判断它能否读到新值，可以逐项回答四个问题。

<div class="fence-table fence-table--compact" role="region" tabindex="0" aria-label="数据交接的四个问题" markdown="1">

| 要问什么 | 在这个例子里 |
| --- | --- |
| 谁先执行？数据何时可见？ | 发射线程必须等到所有写 B 的线程交出数据。仅仅在时间上晚一点发射，不能证明 Tensor Core 能看见新值。 |
| 哪些线程之间通信？ | 这里的写线程和发射线程属于同一 CTA（线程块）。跨 CTA 的通信还要看它们是否同属一个 cluster，以及所选 scope 能否覆盖双方。 |
| 数据放在哪里？ | B 在共享内存，A 和累加器 D 可以在 TMEM。TMEM 有自己的寻址和操作数排序规则。 |
| 双方怎样访问这块存储？ | 普通共享内存写走 generic proxy，矩阵乘对 B 的共享内存读走 async proxy；同一地址的这两条访问路径需要建立顺序。 |

</div>

{% include fence-diagrams.html diagram="proxies" %}

在图里先找 **SMEM → Tensor Core**。写 B 的每个线程可以用 `fence.proxy.async.shared::cta` 把自己的写入交给 async proxy。然后，写线程和发射线程在 CTA barrier 会合。前者把**两条访问路径**接起来，后者把**不同的线程**接起来。换成 TMA 读描述符时，又多了一个 tensormap proxy；虚拟地址别名、fabric 和只读访问也各有自己的规则。判断是否需要跨 proxy fence，要看具体指令是否已经提供了隐含排序。[PTX 内存模型](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model) · [tcgen05 如何访问共享内存](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-smem-access)

## 二、从 Ampere 到 Hopper，再到 Blackwell
{: #evolution}

在三幅架构图之间切换，可以一直盯住两个位置：**谁发起搬运或矩阵乘，累加结果又留在哪里？**

{% include fence-diagrams.html diagram="evolution" %}

- **Ampere（SM80）。** 参与搬运的线程各自发起 `cp.async`，提交和等待自己的拷贝组。随后整个 warp 协同执行 `mma.sync`，每个 lane 留下累加器的一部分。典型多级 GEMM 用共享内存中的环形缓冲区让搬运与计算重叠；其他 warp 如果也要读这块 tile，需要另外建立交接。
- **Hopper（SM90a）。** 一个生产者线程就能让 TMA 搬整块 tile，barrier 记录到达的事务字节。另一侧四个 warp 共同发起 WGMMA，结果分布在这 128 个线程的寄存器里。生产者、消费者可以通过 `setmaxnreg` 调整寄存器配额。
- **Blackwell Ultra（B300，SM103）。** 一个指定线程可以发射 `tcgen05.mma`，Tensor Core 将累加结果写入每 SM 256 KiB 的 TMEM。搬运、发射和写回于是可以交给不同 warp。实际分几个角色取决于内核；将 D 从 TMEM 读回寄存器的 `tcgen05.ld` 仍是 warp 集体指令。[Hopper 调优指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/) · [Blackwell Ultra 架构](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) · [tcgen05 发射粒度](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-issue-granularity)

### 指令是在哪一代加入的？

PTX 版本说明一种写法何时进入语言，SM 目标说明它可以在哪些架构上运行。例如，PTX 9.5 新增的一种 alias fence 可以用于 SM90；它的规范版本比目标 GPU 更新。

<div class="fence-table fence-table--compact" role="region" tabindex="0" aria-label="PTX 版本与目标架构" markdown="1">

| PTX | 代表性指令、目标与变化 |
| --- | --- |
| 1.0 / 1.4 / 2.0 | 早期已有无计数的 `bar.sync`。1.4 加入 `membar.cta/gl`，2.0 加入 `membar.sys`（SM20+），区分 CTA、设备和系统作用域。 |
| 6.0 | Volta（SM70+）支持有作用域的 `fence.acq_rel` 和 `fence.sc`。可以直接表达发布、获取和更强的顺序要求。 |
| 7.0 / 7.5 | Ampere（SM80+）引入 `cp.async` 组和 `mbarrier` 阶段。7.5 引入 alias 排序，`membar.proxy.alias` 要求 SM60+，`fence.proxy.alias` 要求 SM70+。 |
| 7.8 | SM90+ 支持 cluster 作用域、cluster barrier 和 `mbarrier.try_wait`。不同 CTA 可以在同一 cluster 内合作。 |
| 8.0 / 8.1 | 8.0 增加 bulk 异步拷贝、barrier 事务字节、async proxy fence 和 cluster 范围的 barrier 初始化发布；SM90a 的 WGMMA 有自己的 fence 与组等待。8.1 的 `st.async` 可写远端共享内存，并对指定 barrier 记入已完成的事务字节。 |
| 8.3 | `fence.proxy.tensormap::generic` 和 `tensormap.cp_fenceproxy` 为运行时修改 TensorMap 提供了描述符发布与获取协议。 |
| 8.6 / 8.8 | 8.6 首次定义第五代 Tensor Core 的 `tcgen05` 同步指令，也增加了通用 fence 的 acquire/release 与部分受限形式。后续目标包括 SM103a 及相应家族目标；每条指令仍有自己的 target 列表。 |
| 9.3–9.5 | 9.3 增加 fabric proxy 方向（SM100+）；9.4 增加受限的 cluster 共享内存读、带作用域的 alias 形式，并为特定后续目标细分 MMA 完成通知。9.5 增加 `fence.alias.sync_restrict::read.release.sys`（SM90+）。 |

</div>

表中 9.3–9.5 的新形式来自手册。报告中的 CUDA 13.2 编译实验覆盖的是该工具链接受的 PTX 版本。[PTX 指令与目标版本记录](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar) · [PTX 版本记录](https://docs.nvidia.com/cuda/parallel-thread-execution/#release-notes)

## 三、PTX 与 B300 机器指令对照
{: #instructions}

先从要满足的条件选一张表。PTX 一栏说明程序可以依赖的语义，SASS 一栏列出新报告在 `sm_103a` 上观察到的指令片段。具体排列、记分牌号和是否出现单独的 opcode，会随上下文和工具链变化。

<details class="fence-reference" open markdown="1">
<summary>线程之间发布普通内存：通用 fence</summary>

<div class="fence-table" role="region" tabindex="0" aria-label="通用 fence 指令对照" markdown="1">

| PTX | 报告中的 B300 SASS | 何时使用 |
| --- | --- | --- |
| `fence.{release,acq_rel}.cta` ／ `fence.acquire.cta` | 前者可见 `MEMBAR.ALL.CTA`；后者的独立示例为 `NOP` | 在同一 CTA 内分别约束发布侧或获取侧。数据仍需借助标志或 barrier 交给另一线程。 |
| `fence.{release,acquire,acq_rel}.{cluster,gpu}` | release 示例有 `MEMBAR.ALL.GPU`、`ERRBAR`、`CGAERRBAR`；acquire 示例有 `CCTL.IVALL`；acq_rel 合并两段 | 范围覆盖双方的普通访存。cluster 拼写也可能生成 GPU 级机器指令。 |
| `fence.{release,acquire,acq_rel}.sys` | 发布侧示例为 `MEMBAR.ALL.SYS` 和错误屏障；获取侧可见 `CCTL.IVALL` | 系统作用域通信，还需满足内存本身的可访问性和一致性条件。 |
| `fence.sc` ／ `membar.{cta,gl,sys}` | `MEMBAR.SC.{CTA,GPU,SYS}` 等 | 为作用域充分的 SC fence 建立所需顺序。SM70+ 上旧式 `membar` 有相应的 SC fence 语义。 |
| `fence.release.sync_restrict::shared::cta.cluster` ／ `fence.acquire.sync_restrict::shared::cluster.cluster` | release 示例为 `MEMBAR.ALL.CTA`、`FENCE.VIEW.ASYNC.S`；acquire 示例为 `NOP` | cluster 内通过共享内存通信。限定到 shared 的形式只覆盖其声明的访问集合。 |
| `fence.mbarrier_init.release.cluster` | 与初始化相邻，独立示例为 `NOP` | 在其他 CTA 开始使用 barrier 之前，发布本 CTA 对该对象的初始化。 |

</div>

</details>

<details class="fence-reference" markdown="1">
<summary>同一存储的两种访问方式：async、TensorMap、alias 与 fabric</summary>

<div class="fence-table" role="region" tabindex="0" aria-label="跨代理 fence 指令对照" markdown="1">

| 访问路径或指令 | 报告中的指令片段 | 涉及的数据 |
| --- | --- | --- |
| `fence.proxy.async` | `MEMBAR.ALL.GPU`、`FENCE.VIEW.ASYNC.S` | generic 和 async 之间的排序，可通过下列空间限定缩小范围。 |
| `fence.proxy.async.shared::cta` ／ `.shared::cluster` | `MEMBAR.ALL.CTA` 或 `MEMBAR.ALL.GPU`，再接 `FENCE.VIEW.ASYNC.S` | 共享内存中的矩阵 B 等数据。不同发射线程之间还要建立执行顺序。 |
| `fence.proxy.async.global` | `FENCE.VIEW.ASYNC.G` | generic 写全局内存，随后异步引擎读取。 |
| `fence.proxy.async::generic.{release,acquire}.sync_restrict…` | shared release 示例有 `FENCE.VIEW.ASYNC.S`；对应 acquire 示例为 `NOP` | 按方向和受限的共享内存访问集合排序。PTX 9.4 新增的受限读形式还有非累积性条件。 |
| `fence.proxy.tensormap::generic.release` ／ `.acquire [addr], 128`（各加适用 scope） | release 示例包括 `MEMBAR.ALL.GPU`；acquire 示例包括 `CCTL.E.C.LDCU.IV.DEEP`、`UTMACCTL.IV`、`UTMACMDFLUSH` | 动态更新 128 字节 TensorMap。不同线程更新、使用描述符时，还要发布并观察对应版本。 |
| `tensormap.cp_fenceproxy` | `LDS`、`ATOMG.E.EXCH.STRONG.GPU` | 将共享内存中的描述符复制到全局内存，并带 release 语义。随后发射者按协议获取它。 |
| `fence.proxy.alias` 与定向 fabric fence | alias 示例为 `MEMBAR.SC.GPU` 或系统范围序列；fabric 形式按 PTX 9.3+ 查手册 | 两个虚拟地址映射同一物理位置，或通过 fabric handle 访问内存。 |

</div>

</details>

<details class="fence-reference" markdown="1">
<summary>让其他线程收到事件：CTA barrier、mbarrier、cluster barrier</summary>

<div class="fence-table" role="region" tabindex="0" aria-label="执行同步指令对照" markdown="1">

| 机制 | 报告中的指令片段 | 等待什么 |
| --- | --- | --- |
| `bar.sync` 或有参与计数的 named barrier | `BAR.SYNC.DEFER_BLOCKING` | 参与线程到达，并对覆盖的普通访存排序。异步矩阵乘和 TMA 有各自的完成机制。 |
| `mbarrier.arrive` | `SYNCS.ARRIVE.TRANS64…`；cluster release 可有额外 `MEMBAR` | 登记一次或指定计数的 arrival。release 形式还能发布相应的先前访问。 |
| `mbarrier.try_wait.parity` | `SYNCS.PHASECHK.TRANS64.TRYWAIT`；cluster acquire 示例含条件 `CCTL.IVALL` | 检查指定阶段，失败时重试。选定的 acquire/relaxed 语义关系到哪些普通访问可见。 |
| `barrier.cluster.arrive` 和 `barrier.cluster.wait` | `UCGABAR_ARV`、`UCGABAR_WAIT` | 让 cluster 的参与者会合。arrive 有 relaxed 形式，wait 使用 acquire 语义。 |

</div>

</details>

**第五代 Tensor Core 的五种同步操作**可以用三个动作来记：等自己的 TMEM 搬运，通知别人矩阵工作已完成，以及把张量操作排在交接信号的正确一侧。

<div class="fence-table" role="region" tabindex="0" aria-label="第五代 Tensor Core 五种同步操作" markdown="1">

| PTX | 完成条件或顺序 | 报告中的 B300 SASS 线索 |
| --- | --- | --- |
| `tcgen05.wait::st.sync.aligned` | warp 按规定共同执行，每个线程等待自己之前的 TMEM store 完成 | `STTM` 后见 `FENCE.VIEW.ASYNC.T`，后续指令可带记分牌等待。 |
| `tcgen05.wait::ld.sync.aligned` | 同样由 warp 共同执行，每个线程等待自己的 TMEM load 完成 | `LDTM` 使用写记分牌，后续使用者或 `NOP` 可等待该槽位。 |
| `tcgen05.commit` | 发射线程之前、同一 CTA group 的受跟踪 MMA、copy、shift 完成后，向指定 mbarrier 安排一次 arrival | `UTCBAR`；双 CTA 和 multicast 有对应变体。 |
| `tcgen05.fence::before_thread_sync` | 把本线程先前的异步张量操作排在后续交接之前 | 示例中可只表现为调度位置，也可见 `NOP`。 |
| `tcgen05.fence::after_thread_sync` | 把本线程后续的异步张量操作排在此前交接之后 | 与成功的 wait 或其他同步建立顺序，未必有同名机器指令。 |

</div>

例如，看到 `LDTM` 之后的 `NOP`，还要看这条指令是否在等待记分牌。仅凭助记符无法推出等待了多少周期。[tcgen05.wait](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-wait) · [tcgen05.fence](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-special-sync-operations-fence) · [tcgen05.commit](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen-async-sync-operations-commit)

## 四、如何把一次张量操作交给另一个线程？
{: #thread-sync}

以写回 warp 交还 D 为例。它要先等自己的 TMEM load 完成，然后发送 `empty`。下一轮的发射线程要先看到 `empty`，随后才能发起覆盖 D 的 MMA。两个 thread-sync fence 把张量操作放在信号的两侧；真正让两个线程发生联系的是这次发出和观察信号的事件。

<div class="fence-table fence-table--compact" role="region" tabindex="0" aria-label="跨线程交接的四种情形" markdown="1">

| 两端是谁 | 建立顺序的做法 |
| --- | --- |
| 同一 warp 的两个线程，操作数符合流水配对 | 仍需让先后两次发射在不同线程间有序。PTX 的示例用参与者匹配的 `bar.warp.sync`；符合配对条件时无需为了这次操作数依赖单独等待完成。 |
| 一个 warp 写 A，另一个线程发射读取 A 的 MMA | 写端 `st → wait::st → before_thread_sync → arrive(ready)`；读端成功等待 ready 后执行 `after_thread_sync → mma`。对先读后覆盖的反依赖，写回 warp 相应使用 `wait::ld`。 |
| MMA 发射线程交给读 D 的 warp | 发射端 `mma → commit(full)`。commit 本身隐含需要的 before 排序。接收端成功等待 full，再执行 `after_thread_sync → ld`。 |
| 收到完成通知后，再向第三方转发 | 转发者成功等待第一个阶段，执行 after；发布第二个信号前执行 before。最终消费者成功观察第二个阶段，再执行 after 和后续张量操作。 |

</div>

如果只是**同一线程**按顺序发出两条指令，也要先问它们是否在同一条硬件流水路径上。把 A 写到 TMEM 的 `st` 和马上读取 A 的 `mma` 属于不同操作族，发射者相同仍需要相应完成等待。[PTX 的五种规范同步模式](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-canonical-sync-patterns)

## 五、同一 warp 的 13 组操作数依赖
{: #pipelining}

最常见的一对是 K 循环中的连续累加。第一条 MMA 把结果写到 D，第二条把它当作累加输入 C。在同一 warp 发射、CTA group 相同、累加器地址和形状都一致时，PTX 保证这两次 TMEM 操作数访问按发射顺序发生。两条 MMA 之间因此可以连续发射。

如果把前一次 D 改作第二条 MMA 的 **A**，即使地址一模一样，结论也变了。下面的清单列有 **D 写 → C 读**，没有 **D 写 → A 读**；遇到后者，需要显式跟踪第一条 MMA 的完成。这是调试融合矩阵算子时很值得检查的一处细节。

<details class="fence-reference" markdown="1">
<summary>展开 PTX ISA 9.5 的 13 组配对与附加条件</summary>

下表的读和写都指相应的 **TMEM 操作数**。前十行要求相同的 `cta_group::N`。不同 warp 发出的指令需要另外同步；同一 warp 内由不同线程发射时，也要先保证发射次序。

<div class="fence-table" role="region" tabindex="0" aria-label="TMEM 操作数的 13 组依赖" markdown="1">

| 编号 | 先访问 → 后访问 | 附加条件 |
| --- | --- | --- |
| 1 | MMA 读 A 或元数据 → MMA 写 D | 同 N |
| 2 | MMA 读 A 或元数据 → copy 写 | 同 N |
| 3 | MMA 读 A 或元数据 → shift 写 | 同 N |
| 4 | MMA 读 C → MMA 写 D | 同 N、累加器地址和形状相同 |
| 5 | MMA 写 D → MMA 读 C | 同 N、累加器地址和形状相同 |
| 6 | MMA 写 D → MMA 写 D | 同 N、累加器地址和形状相同 |
| 7 | 非 `.4x256b` 形状的 copy 写 → MMA 读 A 或元数据 | 同 N、同地址 |
| 8 | `cp.4x256b` 写 → MMA 读 A 或元数据 | 同 N |
| 9 | shift 写 → MMA 读 A 或元数据 | 同 N |
| 10 | shift 读写 → `cp.4x256b` 写 | 同 N；9.5 清单此处写作 `mma.cp.4x256b`，早期手册列作 `cp.4x256b`。 |
| 11 | `st.sync.aligned` → `ld.sync.aligned` | 同 warp |
| 12 | `st.sync.aligned` → `st.sync.aligned` | 同 warp |
| 13 | `ld.sync.aligned` → `st.sync.aligned` | 同 warp |

</div>

CUDA 13.2 的归档手册还没有列出末三行。对较早版本的源代码做移植时，要核对目标版本的规则。机器码中恰好没有可见的 fence，不能作为该版本语言语义的依据。[PTX 9.5 配对清单](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-pipelined-instructions) · [CUDA 13.2 归档清单](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions)

</details>

**还有两类顺序值得单独记。** 同一线程的 `mma/cp/shift` 与其配套的 commit 隐式有序，`ld/st` 与其配套的 wait 也隐式有序。PTX 将这五种数据操作列为异步指令，将分配、释放、交还分配许可、fence、wait 和 commit 列入同步指令；commit 指令本身提交后，它安排的 arrival 要到受跟踪工作完成时才发生。

另一类是寄存器真依赖。如果同一线程下一条算术指令直接读 `tcgen05.ld` 的目标寄存器，PTX 保证这条依赖成立。可是，要通知别人覆盖原来的 TMEM 地址，必须等到对这块**存储**的读取完成。使用寄存器值和交回存储所有权是两个事件。[等待与 commit 的隐式排序](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-pipelined-instructions-implicit) · [同线程寄存器依赖](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-canonical-sync-patterns-reg-dependency-same-thread)

## 六、一次矩阵乘的六步交接
{: #tile}

现在把这些规则放回同一块 tile。B 在共享内存，A 在 TMEM，矩阵乘的结果 D 也在 TMEM。**P** 是写 A 的生产者，**M** 是 MMA 发射线程，**E** 是读 D 的写回 warp。在总览里沿实线追 A、B、D，沿虚线追三个 barrier；点选任一步可以对照参与者与 PTX。

{% include fence-diagrams.html diagram="handoff" %}

<div class="fence-table" role="region" tabindex="0" aria-label="一次矩阵乘的六步交接" markdown="1">

| 步骤 | 此时可以做什么？ | 对应的硬件线索 |
| --- | --- | --- |
| ① 写 B | 各写线程执行 `st.shared` 与 `fence.proxy.async.shared::cta`，CTA 全体参与者再共同会合；M 随后可以发起对 B 的异步读取。 | `MEMBAR.ALL.CTA`、`FENCE.VIEW.ASYNC.S`、`BAR.SYNC` |
| ② 写 A | P 集体执行 `tcgen05.st` 和 `wait::st`，各写线程的 TMEM 写入完成。 | `STTM`、`FENCE.VIEW.ASYNC.T` |
| ③ 交出 A | P 经 before 发出 ready；M 成功等到 ready 的对应阶段再执行 after。 | `SYNCS.ARRIVE`、`SYNCS.PHASECHK` |
| ④ 计算并交出 D | M 发射 MMA 并 commit 到 full。Tensor Core 写 D 完成后发出 arrival；E 观察到 full 后执行 after。 | `UTCHMMA`、`UTCBAR` |
| ⑤ 读 D | E 集体执行 `tcgen05.ld` 和 `wait::ld`，将 D 读入寄存器。这次等待保护后续对原 TMEM 区域的复用。 | `LDTM` 及其记分牌依赖 |
| ⑥ 交回 D 的存储 | E 经 before 发出 empty；M 成功等到 empty 后执行 after，下一轮才可覆盖 D。 | barrier 的 arrival 与阶段检查 |

</div>

下面是④到⑥的控制流伪代码。三个 barrier 都已初始化，`wait_phase` 表示重试直到**本轮**的阶段完成。ready 和 empty 的预期 arrival 数与真实发信号线程数匹配；如果每 warp 只由一名代表发信号，该代表必须先获得整个 warp 完成的保证。full 每轮只登记一次 MMA commit 的 arrival。

```text
M：tcgen05.mma(A, B, D)
   tcgen05.commit(full)             // 硬件在写完 D 后向 full 到达一次

E：wait_phase(full, full_phase)
   tcgen05.fence::after_thread_sync
   tcgen05.ld(D → d)
   tcgen05.wait::ld                 // D 的这次读取已完成
   tcgen05.fence::before_thread_sync
   arrive(empty)

M：wait_phase(empty, empty_phase)
   tcgen05.fence::after_thread_sync
   issue_next_mma_using(D)
```

如果改由 TMA 将 B 从全局内存加载到共享内存，输入侧还要为该阶段登记**事务字节数**。例如，搬运 16 KiB 就为相应的拷贝登记 16,384 字节；阶段要等预期 arrival 和未完成字节都归零。MMA commit 给 full 的是一次 **arrival**。混用这两种记账方式，会让读者等待一个尚未就绪、或永远无法完成的阶段。[mbarrier 的阶段完成条件](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion)

## 七、按生产者和消费者查同步方式
{: #matrix}

下表把常见交接按数据的来源和去向排列。阅读每一行时，先标出共享的那个地址，再找首次允许对方读或写它的事件。

<div class="fence-table" role="region" tabindex="0" aria-label="生产者与消费者选型矩阵" markdown="1">

| 从谁到谁 | 存储 | 交接方式 |
| --- | --- | --- |
| 普通线程 → 普通线程，同 CTA | SMEM / GMEM | 参与者匹配的 CTA barrier，或针对同一阶段的 release arrival 与成功的 acquire wait。 |
| 相邻 CTA，主动把数据写给对方 | DSMEM | `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes` 的远端写完成后记入事务字节。单独匹配预期 arrival 与字节，在 barrier 所属 CTA 等待并按协议获取共享内存。它只为这次写登记完成。 |
| 相邻 CTA，消费者主动拉取 | 生产者的 SMEM | 生产者按 cluster 范围 release 本 CTA 共享写，发出信号；消费者观察信号，以相应的受限 acquire 排序后再读远端地址。 |
| 一个 CTA → 另一个 CTA | GMEM | 所有写者先与发布线程同步，再由发布线程以足够 scope 发布标志。消费者获取该版本，再将顺序传给实际读者。 |
| 普通 SMEM 写 → TMA 或 Tensor Core 读 | SMEM | 各写者执行覆盖该存储的 async proxy fence，所有写者与发射线程再建立交接。 |
| 描述符更新者 → TMA 发射线程 | TensorMap | 发布新描述符，发出并观察相应版本信号，对描述符地址和大小执行适当的 tensormap acquire，再提交传输。更新时还要避免与正在使用旧描述符的操作冲突。 |
| P 写 → MMA 读 | TMEM 中的 A | 对先前冲突的写使用 `wait::st`；换线程时还要建立从写者到发射线程的顺序。 |
| TMA 加载 → 普通线程读 | SMEM | 期待的字节与 arrival 均到齐，消费者以合适语义观察成功的完成阶段。bulk-copy 完成包含规定的 async → generic proxy 排序。 |
| TMA 加载 → MMA 读 | SMEM | MMA 发射线程成功等待输入阶段，再把 MMA 排在同步之后；输入缓冲区的下次覆盖还需等最后一次读取结束。 |
| MMA / copy → 写回 warp | TMEM 中的 D | commit 到 full，成功等 full，after，再读 D。回收缓冲区前还要用 `wait::ld` 和 empty 交还存储。 |
| MMA / copy → 下一条 MMA | TMEM | 精确匹配第五节的操作数规则；不满足规则且地址冲突时，先取得前一操作的完成通知，再读或覆盖。 |

</div>

释放 TMEM 分配时也要走一遍这张表。收齐涉及这些列的 MMA/copy 等完成通知和读写 warp 的完成信号，再由负责释放的 warp 执行 `tcgen05.dealloc`。

## 八、复现实验与规范出处
{: #experiments}

原报告用 CUDA 13.2.86 的 `ptxas` 和 `nvdisasm -c -hex` 记录 `sm_103a` 的指令和记分牌位，也记录了与 `sm_100a` 的比较。本站附上三个可单独编译的 PTX 9.0 最小程序，用 CUDA 13.1.115 和 13.2.86 分别编译，以下关键指令在两次反汇编中均出现。

<div class="fence-table fence-table--compact" role="region" tabindex="0" aria-label="三代架构独立编译实验" markdown="1">

| 目标与源文件 | 在独立程序中复现的指令 |
| --- | --- |
| [SM80 · Ampere PTX](/assets/code/gpu-fences/ampere.ptx) | `LDGSTS.E.128 → LDGDEPBAR → DEPBAR.LE`；独立的矩阵乘函数生成 `HMMA.16816.F32`。 |
| [SM90a · Hopper PTX](/assets/code/gpu-fences/hopper.ptx) | TMA 路径中有 `ELECT → UTMALDG.1D`；WGMMA 路径中有 `WARPGROUP.ARRIVE → HGMMA.64x8x16.F32 → WARPGROUP.DEPBAR.LE`。 |
| [SM103a · Blackwell PTX](/assets/code/gpu-fences/blackwell.ptx) | MMA 和 copy 各自生成 `UTCHMMA → UTCBAR` 和 `UTCCP.T.S → UTCBAR`；TMEM 交接函数出现 `STTM`、`FENCE.VIEW.ASYNC.T`、CTA barrier 和 `LDTM`。 |

</div>

用同一版本的工具执行以下两行即可检查 B300 示例。三个程序用来编译、反汇编；这里没有测量上卡延迟或吞吐。

```sh
ptxas -arch=sm_103a blackwell.ptx -o blackwell.cubin
nvdisasm -c -hex blackwell.cubin
```

- 查 **fence 的语法、方向和目标架构**，看 [PTX fence 与 membar 指令](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar) 和 [TensorMap 发布指令](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-tensormap-cp-fenceproxy)。
- 查 **TMEM 操作数配对、线程间顺序与完成条件**，看 [第五代 Tensor Core 内存一致性模型](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model) 和[规范同步示例](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-canonical-sync-patterns)。
- 原报告的记分牌解释还参考了 GPIDL UTC 指令说明 §§6–12。关于执行顺序与可见性的区别，可参阅 [Yifan Yang 的 GPU 内存模型笔记](https://yang-yifan.github.io/blogs/memory_model/memory_model.html)。

<a href="{{ '/assets/reports/b300-fences-report.txt' | relative_url }}" download="b300_fences_report.md">下载原始 Markdown 报告</a> · [三代架构实验短文](/blog/gpu-fences/zh/) · [全部博客](/blog/)

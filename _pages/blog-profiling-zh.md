---
layout: single
gpu_article: profiling
type: blog-translation
title: "CPU、GPU、NPU 性能分析指南与历代 GPU 参数对照"
permalink: /blog/profiling/zh/
author_profile: true
lang: zh-CN
alternate:
  url: /blog/profiling/
  lang: en-US
  label: English
excerpt: "从流水线槽位、warp 发射和 DMA 时间线判断瓶颈。可对比 11 款 GPU，查阅 Fermi 到 Blackwell 的规格、微基准与 Nsight 命令。"
---

一次 GPU 实验里，调度器有 **99.46%** 的活跃周期发不出指令，显存吞吐却只有持续峰值的 **0.06%**。把同一批读取拆成八条独立的地址链，计时段快了 **6.41 倍**。这台 RTX 4090 到底在等什么？可以直接看[地址链实验](#chains)，也可以先从下面的流程图选择分析方法。

<nav class="pr-links" aria-label="快速入口"><a href="#specs">对比 11 款 GPU</a><a href="#history">历代架构与互联</a><a href="#memory-cycles">查访存延迟</a><a href="#tensor-data">查张量吞吐</a><a href="#drgpu">读 DrGPU 模型</a><a href="#ncu-reference">查 ncu 命令</a></nav>

<details class="article-contents">
<summary>文章目录</summary>
<ol>
<li><a href="#workflow">选择分析方法</a></li>
<li><a href="#specs">11 款 GPU 参数</a></li>
<li><a href="#cpu">CPU · Top-Down</a></li>
<li><a href="#gpu">GPU · 吞吐与停顿</a></li>
<li><a href="#pipeline">NPU · 搬运与气泡</a></li>
<li><a href="#drgpu">DrGPU · 归因模型</a></li>
<li><a href="#chains">实测 · 八条地址链</a></li>
<li><a href="#bandwidth">B300 · 数据布局</a></li>
<li><a href="#history">历代架构与 NVLink</a></li>
<li><a href="#micro">延迟与张量吞吐</a></li>
<li><a href="#nsight">Nsight 命令与指标</a></li>
<li><a href="#reproduce">复现、数据与术语</a></li>
</ol>
</details>

## 先确认谁在等谁
{: #workflow}

{% include profiling-flow.html %}

先固定输入规模、精度、批量和预热方式，记录一次迭代的耗时与输出。用时间线找关键路径。某个操作即使耗时很长，如果完全藏在另一段计算里，缩短它也未必能让迭代提前结束。

| 平台 | 第一份证据 | 分母 | 下一步 |
| --- | --- | --- | --- |
| CPU | 硬件计数器 | 可用流水线槽位 | 查前后端与推测，再定位到指令 |
| GPU 吞吐 | 每个 kernel 的 SoL | 子系统持续峰值 | 查具体的计算管线或存储层级 |
| GPU 调度 | No Eligible 与 PC 采样 | 前者看调度器活跃周期，后者看样本数 | 从没能发射的指令回溯数据依赖 |
| NPU | 每核各引擎的起止时间 | 同一个观察窗口 | 找到空档，再查依赖、搬运与负载分配 |

这几种视角可以配合使用。CPU 的乱序执行常能隐藏等待，GPU 用其他 warp 或独立指令填空，矩阵加速器常靠编译器或手工安排预取。**先看哪个等待露在关键路径上，再决定要优化哪一段。**

## 对比 GPU，哪一项上限变了？
{: #specs}

默认比较 H100 和 H200。两块卡的 SM 数相同，显存峰值带宽却相差约 43%。若程序主要在搬数据，可以据此估算收益。若时间花在一条串行地址链上，应该去查[依赖读取的延迟](#memory-cycles)。

{% include profiling-specs.html %}

{% include profiling-sku-notes.md %}

**算一次带宽下界。** 假设内核只读一遍 1 GB、没有写回，数据都来自显存。用字节数除以峰值带宽，H100 SXM 至少要 0.299 ms，H200 SXM 至少要 0.208 ms。真实 kernel 还受访问模式、并发度和计算开销影响。

**加上计算量再看。** 用 Roofline 估计 FP32 吞吐上限，取「算力峰值」与「显存带宽 × 每字节浮点运算数」中的较小值。若每读 1 字节做 16 次浮点运算，H100 的上限是 min(67, 3.35 × 16) = **53.6 TFLOP/s**，H200 是 min(67, 4.8 × 16) = **67 TFLOP/s**。带宽多了 43%，这个例子的吞吐上限只提高 25%。

## CPU 的槽位消耗在哪里？
{: #cpu}

[Intel Top-Down](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2024-0/top-down-microarchitecture-analysis-method.html) 把每个周期容纳一条微操作的机会称为一个 slot。顶层四类互斥，合计 100%。先看哪一类占得多，再问它为什么高。

{% include profiling-slots.html %}

**后端受限怎么查？** 如果是 Core Bound，查执行端口和长依赖链。如果是 Memory Bound，区分 L1、L2、L3、DRAM 和 Store Bound。再用改变工作集、访问步长或写入布局的实验验证。下层指标可能使用不同分母，不能强行加回顶层。

<details class="pr-detail" markdown="1">
<summary>怎么采 CPU 计数器？看哪些限制？</summary>

Intel 平台可用 VTune 或 Linux perf 配合 [pmu-tools 的 toplev](https://github.com/andikleen/pmu-tools)，AMD 平台可用 [AMD uProf](https://www.amd.com/en/developer/uprof.html)。PMU 可以直接统计事件，通常无需改源代码。事件随微架构变化，权限、计数器复用和采样开销也会影响结果。先核对本机支持的指标和事件运行时间。

```bash
perf list metric
perf stat --topdown --td-level 1 ./your_app
perf stat -e cycles:u,instructions:u,branches:u,branch-misses:u ./your_app
```

支持 [perf Top-Down](https://man7.org/linux/man-pages/man1/perf-stat.1.html) 的平台可以用第二条命令看顶层四类。部分旧款 Intel CPU 需要按核、全系统采集。第三条命令只统计基础事件，能算 IPC 和分支预测失败率。

</details>

### 实测 · 同一段循环，为什么慢了 156 倍？

在 AMD EPYC 9475F 上，我把 64 字节的节点打乱，连成一个环。每个节点里放一个指向下一节点的指针，只有一个绑核线程沿环读取。我把循环展开 16 次，反汇编里连续 16 条依赖加载之后才有一次减法和跳转。每跳平均退休约 1.125 条指令。

| 工作集 | 每跳耗时中位数，ns | 中间 50%，ns | 用户态周期/跳 | 用户态 IPC |
| --- | ---: | ---: | ---: | ---: |
| 32 KiB | 0.833 | 0.832–0.835 | 4.01 | 0.28075 |
| 512 KiB | 3.281 | 3.278–3.283 | 15.78 | 0.07131 |
| 8 MiB | 11.367 | 11.361–11.380 | 54.68 | 0.02058 |
| 128 MiB | 130.419 | 129.898–131.887 | 627.21 | 0.00179 |

每档预热两轮，再跑 13 轮，每轮 2,097,152 跳。计时用 `CLOCK_MONOTONIC_RAW`，周期和指令数用 `perf_event_open` 成组读取。**工作集扩大后，每跳耗时增至约 156 倍**，每周期退休的指令数（IPC）也跟着下降。这时，先把常用字段排得更紧凑，比继续省循环指令更值得测。

这颗核心的 L1D、L2 和所在的共享 L3 域分别是 48 KiB、1 MiB 和 32 MiB。四档大小有意跨过这些容量。每跳耗时还包括地址转换、循环和共享资源竞争。独立复测时，8 MiB 一档的中位数变成了 12.112 ns。

这组 AMD 测试只采了指令和周期。它说明每跳的工作量稳定，无法从这两项读数倒推出 Intel 的四类槽位占比。

## GPU 为什么发不出指令？
{: #gpu}

一个 SM 上有很多 warp，每个 warp 有 32 个线程位置。调度器可以在一组线程等数据时，让另一组先执行。于是**一个 warp 在等**和**整个调度器没活可做**是两个问题。

### 第一步 · 看哪个子系统接近上限

Nsight Compute 的 [Speed Of Light](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#metrics-overview) 把吞吐除以对应硬件的持续峰值。复合指标取归一化子项的最大值。Memory 高时，要分别看 L1/TEX、L2 和 DRAM。SM 和内存可以同时忙，两根柱子相加没有时间意义。

{% include profiling-triage.html %}

### 第二步 · 看发射机会，再找停顿的指令

先看 [Scheduler Statistics](https://docs.nvidia.com/nsight-compute/ComputeTriage/#triage-workflow) 有没有错过发射机会，再去源码里找等待最集中的指令。即使其他 warp 正在发射，[普通 PC 采样](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-sampling)也可能采到正在等待的 warp。带 `_not_issued` 的指标进一步限定到调度器没有发射的周期。

{% include profiling-stalls.md %}

## NPU 的下一块数据何时到？
{: #pipeline}

以矩阵乘和卷积为例，矩阵阵列负责大块计算，向量单元做激活或归一化，标量单元负责控制，DMA 搬运数据。不同芯片的划分各有差异。先在同一个时间窗内对齐每个核心的引擎轨迹，再看谁在等谁。

{% include profiling-overlap.html %}

**按图算一次利用率。** 固定核心 0 的前 100 个时间单位。预取从 50 提前到 25、再提前到 0，DMA 都忙了 50%。搬运 B 被计算 A 覆盖的比例从 0% 升到 50%、100%，矩阵单元处理 A 和 B 的总忙碌比例则从 50% 升到 75%、100%。

处理真实 trace 时，把同核、同引擎的忙碌区间裁到观察窗口，取并集后除以窗口长度，避免重复计时。再找矩阵泳道空档，看哪个前置任务最后完成。如果 DMA 已经结束，就查向量处理、标量调度和同步。若总是同一个核心拖后腿，检查分块是否均衡。

GPU 上的异步拷贝也能用这个思路分析。要知道哪一步发起了拷贝、消费方何时能读，参见[谁来发射 TMA？](/blog/tma-issuer/zh/)和[GPU 内存顺序](/blog/gpu-fences/zh/)。

[JAX 的 TPU Pallas 示例](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html#lookahead-prefetch)里，八轮计算依次读取块 `0 0 0 0 1 1 1 1`。从第 0 轮开始计数，默认到第 3 轮才为第 4 轮预取块 1。双缓冲加上 `use_lookahead=True`，最早第 0 轮就能发起这次搬运。

<details class="pr-detail" markdown="1">
<summary>公开实测 · TPU v5e 调整分块后快了多少？</summary>

分块的影响可以用 [JAX 在 TPU v5e 上公布的 BF16 方阵乘法数据](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html#performance-of-pipelined-kernels)来估量。下表把原始秒数换成毫秒，按两次平均耗时之比复算加速。列头是 `(bm, bk, bn)`。

| 矩阵阶数 | 128 × 128 × 128 | 512 × 1024 × 1024 | 加速 |
| ---: | ---: | ---: | ---: |
| 1,024 | 0.298 ms | 0.127 ms | 2.34× |
| 4,096 | 11.772 ms | 0.889 ms | 13.24× |
| 8,192 | 91.836 ms | 6.099 ms | 15.06× |

这组数据来自 JAX 团队，本机没有 TPU。示例先编译，再计时 100 次，每次等结果就绪，包含 Python 调度开销。换大块同时改变了数据复用、迭代次数和流水线首尾的开销。要单独量化预取的贡献，应该固定分块，只切换预取策略，再对照时间线看 B 到得早了多少。

</details>

## DrGPU 怎样把等待分到各级存储？
{: #drgpu}

{% include profiling-drgpu.md %}

## 实测 GPU · 显存带宽还有余量，为什么在等？
{: #chains}

接下来只改一个变量，单个线程同时追踪几条地址链。每次启动先预热 4,096 次，再计时 4,096 次，四个版本读的节点总数相同。

把 4,096 个节点随机串成一个环，每个节点占 64 字节，只读其中 4 字节的下标。沿环走一步，就是执行一次 `i = nodes[i].next`。

{% include profiling-chains.html %}

单链得走完一整圈。四条链从相距四分之一圈的位置出发，各走四分之一圈。线程轮流推进每条链，第一条还没拿到结果时，第二条就有机会发出请求。八条链同理。**整个实验只有一个活跃线程，额外的并行性来自这个线程内部。**

{% include profiling-bars.html %}

256 KiB 工作集下，单链每次加载花 272.34 周期，八条链摊下来只花 42.51 周期。我用**计时段经过的 SM 周期数除以 4,096**，所以地址计算和循环开销也算在内。八条链能同时有多个请求在路上，不能据此说某个请求在 42.51 周期内就回来了。

把环缩到 32 KiB，每轮走八圈，仍读 4,096 次。单链已经快了很多，八条链带来的加速也缩到 3.92 倍。真实程序里，如果手上有一批互不依赖的查表请求，就可以试着交错推进。如果只拿到一条链的起点，简单展开循环依然要等前一个地址。

这台共享机器上的 GPU 报告为 GeForce RTX 4090，128 个 SM，72 MiB L2。驱动报告约 48 GiB 显存，与 [NVIDIA 标准卡的 24 GB 规格](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=13)不同。每次启动先预热 4,096 次，正式计时不用 profiler。每轮打乱四种版本的顺序，轮换起点，CPU 核对所有终点。两批各 31 轮，256 KiB 的复测加速为 6.39 倍。

### 99.46% 和 0.06% 各自在数什么？
{: #counters}

`No Eligible` 关心调度器在活跃周期里能否找到一条可发射的 warp 指令。`DRAM Throughput` 关心显存接口的吞吐相对持续峰值有多高。单线程可以把自己的时间几乎全花在等待上，同时让整块卡的显存接口闲着。

这次单独用 Nsight Compute 跑 256 KiB 工作集。报告覆盖整个 kernel，包括预热，所以每个版本都有 **8,192 条全局加载指令**。

| 独立链 | 无可发射 warp | DRAM 吞吐占比 | 每条指令的周期数¹ | Long Scoreboard² |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 99.46% | 0.06% | 183.54 | 3,567,128 |
| 2 | 98.96% | 0.08% | 96.35 | 1,854,859 |
| 4 | 98.04% | 0.16% | 50.77 | 945,513 |
| 8 | 96.36% | 0.28% | 27.55 | 483,312 |

¹ 每条已发射指令摊到的 warp 周期，包含计算地址等指令。前三项指标来自同一次报告采集。<br>
² `smsp__warps_issue_stalled_long_scoreboard.sum`，按 warp 累加的等待计数，取另三次采集的中位数。

[原始记录](/assets/code/profiling/ncu_results.csv)的 `raw-1` 中，单链有 3,666,677 个调度器活跃周期，其中 20,001 个周期发射了指令。手算空过的比例为 **1 − 20,001 / 3,666,677 ≈ 99.45%**，与另一次报告的 99.46% 接近。

八条链时，`No Eligible` 仍超过 96%，但累计等待已经少了约 86%。**百分比的分母也跟着变小了。** 三次独立采集中，活跃周期总数的中位数从 3,666,677 降至 550,085。

会不会是八条链凑巧更容易命中缓存？我从 TEX 向 L2 请求的读扇区（sector）总数里减去命中数。四种版本的未命中扇区数中位数都是 4,096，整段 kernel 的加载次数和 L2 未命中数都没有明显减少。

[复测](/assets/code/profiling/ncu_repeat.csv)时，单链的两项百分比为 99.14% 和 0.54%。共享设备上的小流量读数有波动，但两次测量都能看出显存带宽还很充裕。

<details id="window" class="pr-detail" markdown="1">
<summary>异常复核 · 计时窗口加倍，为什么每次加载反而慢了 6.6 倍？</summary>

复查时我把预热和计时都加到 8,192 次，环仍是 256 KiB。单链从 272.34 跳到 **1,801.95 周期/次**，八链却几乎没动，还是 42.48。于是我又编译了一个版本，每走 1,024 步就读一次时钟。

| 计时段 | 每段的中位数，周期/次 |
| --- | ---: |
| 第 1–3 段 | 272.55、271.76、275.46 |
| 第 4–6 段 | 278.60、271.96、272.05 |
| 第 7 段 | 276.39 |
| 第 8 段 | **12,508.07** |

31 轮里，额外开销每次都集中在最后一段。第 4 段和第 8 段甚至读的是同一组地址，差别却有几十倍。

CUDA 的 [`clock64()`](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html) 读取 SM 上持续递增的时钟。线程没在执行的时间也可能落在两次读数之间。共享 GPU 当时还有其他负载，现有数据无法确定具体原因。我用较短的窗口比较四种写法，保留了[长窗口](/assets/code/profiling/gpu_long.csv)和[分段读数](/assets/code/profiling/gpu_segments.csv)，方便检查这个选择。

</details>

## B300 上，哪种内存布局更快？
{: #bandwidth}

CUDA 把 B300 当作一块 GPU。芯片内部，[两片裸片通过 NV-HBI 相连](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)，互联带宽标称 10 TB/s。一次读取既可能来自本地显存，也可能跨过这条链路。

[Wang 等人的 B300 实验，表 4](https://arxiv.org/pdf/2611.07535v2#page=10)把访问方固定在 die 0，只改数据放在哪里。下面是三个独立进程的中位数。依赖读用 `.cg` 绕过 L1，连续读带宽由另一个 kernel 测量。

{% include profiling-dies.html %}

8 MiB 能放进 L2，两端只差 3 ns。到了 256 MiB，查表时每一步都依赖前一步，相较于跨 die 读取，把数据放在本地能少等约 193 ns。连续读却能同时利用两边的内存通道，默认交错分配比全放本地多得到 **44%** 的带宽。

[NVIDIA 的 HGX 规格表](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components)给出每块 B200 SXM 180 GB、B300 SXM 288 GB，容量增加 60%，两者标称带宽上限都是 8 TB/s。这个上限对应整块卡。论文中固定访问方的测试只用了其中一侧的 SM。

## 从 Fermi 到 Blackwell，哪些参数会改变分析结论？
{: #history}

{% include profiling-history.md %}

## 微基准 · 从单次读取到整卡吞吐
{: #micro}

{% include profiling-micro.md %}

## 实操 · 从时间线走到源码
{: #nsight}

{% include profiling-trace.md %}

{% include profiling-ncu.md %}

## 复现实验和下载原始数据
{: #reproduce}

{% include profiling-lab.md %}

{% include profiling-glossary.md %}

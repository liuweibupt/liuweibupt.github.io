---
layout: single
gpu_article: profiling
type: blog-translation
title: "GPU 一直在等数据，为什么显存带宽用不到 1%？"
permalink: /blog/profiling/zh/
author_profile: true
lang: zh-CN
alternate:
  url: /blog/profiling/
  lang: en-US
  label: English
excerpt: "用 CPU 和 GPU 指针追逐实验、B300 跨芯片访存数据与 TPU 双缓冲时序图，区分访问延迟、带宽上限和可以重叠的等待。"
---

我让 GPU 上的一个线程沿着链表读 4,096 次预热，再读 4,096 次计时。Nsight Compute 对整个 kernel 的报告里，调度器有 **99.46%** 的活跃周期找不到能发射指令的 warp。再看 DRAM 吞吐，只有持续峰值的 **0.06%**。剩下的带宽为什么帮不上忙？

因为下一次要读的地址，还在上一次请求的返回值里。给同一个线程八个起点，读完同样一批节点，计时段就快了 **6.41 倍**。要看懂这三个数字，得分清一次请求等多久、同时能发出多少请求，以及哪些等待真的拖慢了下一步。

<details class="article-contents">
<summary>文章目录</summary>
<ol>
<li><a href="#chains">一个线程，八个起点</a></li>
<li><a href="#counters">读懂 ncu 的分母</a></li>
<li><a href="#window">长窗口里的异常</a></li>
<li><a href="#cpu">CPU 每跳的成本</a></li>
<li><a href="#bandwidth">B300 的数据布局</a></li>
<li><a href="#pipeline">TPU 的预取时机</a></li>
<li><a href="#workflow">下一步测什么</a></li>
<li><a href="#reproduce">代码与原始数据</a></li>
</ol>
</details>

## 一个线程，八个起点
{: #chains}

把 4,096 个节点随机串成一个环，每个节点占 64 字节，只读其中 4 字节的下标。沿环走一步，就是执行一次 `i = nodes[i].next`。

{% include profiling-chains.html %}

单链得走完一整圈。四条链从相距四分之一圈的位置出发，各走四分之一圈。线程轮流推进每条链，第一条还没拿到结果时，第二条就有机会发出请求。八条链同理。**整个实验只有一个活跃线程，额外的并行性来自这个线程内部。**

{% include profiling-bars.html %}

256 KiB 工作集下，单链每次加载花 272.34 周期，八条链摊下来只花 42.51 周期。我用**计时段经过的 SM 周期数除以 4,096**，所以地址计算和循环开销也算在内。八条链能同时有多个请求在路上，不能据此说某个请求在 42.51 周期内就回来了。

把环缩到 32 KiB，每轮走八圈，仍读 4,096 次。单链已经快了很多，八条链带来的加速也缩到 3.92 倍。真实程序里，如果手上有一批互不依赖的查表请求，就可以试着交错推进。如果只拿到一条链的起点，简单展开循环依然要等前一个地址。

这台共享机器上的 GPU 报告为 GeForce RTX 4090，128 个 SM，72 MiB L2。驱动报告约 48 GiB 显存，与 [NVIDIA 标准卡的 24 GB 规格](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=13)不同。每次启动先预热 4,096 次，正式计时不用 profiler。每轮打乱四种版本的顺序，轮换起点，CPU 核对所有终点。两批各 31 轮，256 KiB 的复测加速为 6.39 倍。

## 99.46% 和 0.06% 各自在数什么？
{: #counters}

`No Eligible` 关心调度器在活跃周期里能否找到一条可发射的 warp 指令。`DRAM Throughput` 关心显存接口的吞吐相对持续峰值有多高。单线程可以把自己的时间几乎全花在等待上，同时让整块卡的显存接口闲着。

这次单独用 Nsight Compute 跑 256 KiB 工作集。报告覆盖整个 kernel，包括预热，所以每个版本都有 **8,192 条全局加载指令**。

<div class="fence-table" markdown="1">

| 独立链 | 无可发射 warp | DRAM 吞吐占比 | 每条指令的周期数¹ | Long Scoreboard² |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 99.46% | 0.06% | 183.54 | 3,567,128 |
| 2 | 98.96% | 0.08% | 96.35 | 1,854,859 |
| 4 | 98.04% | 0.16% | 50.77 | 945,513 |
| 8 | 96.36% | 0.28% | 27.55 | 483,312 |

</div>

¹ 每条已发射指令摊到的 warp 周期，包含计算地址等指令。前三项指标来自同一次报告采集。<br>
² `smsp__warps_issue_stalled_long_scoreboard.sum`，按 warp 累加的等待计数，取另三次采集的中位数。

八条链时，`No Eligible` 仍超过 96%，但累计等待已经少了约 86%。**百分比的分母也跟着变小了。** 三次独立采集中，活跃周期总数的中位数从 3,666,677 降至 550,085。

会不会是八条链凑巧更容易命中缓存？我从 TEX 向 L2 请求的读扇区（sector）总数里减去命中数。四种版本的未命中扇区数中位数都是 4,096，整段 kernel 的加载次数和 L2 未命中数都没有明显减少。

[复测](/assets/code/profiling/ncu_repeat.csv)时，单链的两项百分比为 99.14% 和 0.54%。共享设备上的小流量读数有波动，但两次测量都能看出显存带宽还很充裕。

把等待归到 [Long Scoreboard](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-stall-reasons)，只说明指令在等经 L1TEX 路径返回的数据。要追到 DRAM，还得继续查 L1、L2 和显存流量。

在有很多 warp 的 kernel 里，一个 warp 等数据时，调度器可以发射另一个。先看 [Scheduler Statistics](https://docs.nvidia.com/nsight-compute/ComputeTriage/#triage-workflow) 有没有错过发射机会，再去源码里找等待最集中的指令。即使其他 warp 正在发射，[普通 PC 采样](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-sampling)也可能采到正在等待的 warp。带 `_not_issued` 的指标进一步限定到调度器没有发射的周期。

还有一个容易混淆的百分比。[Speed Of Light](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#metrics-overview) 里的复合吞吐指标取各子项归一化后的最大值。SM 和内存系统可以同时繁忙，把两者堆起来画成一根时间柱就丢掉了重叠关系。

## 计时窗口加倍，每次加载的成本怎么涨到了 6.6 倍？
{: #window}

复查时我把预热和计时都加到 8,192 次，环仍是 256 KiB。单链从 272.34 跳到 **1,801.95 周期/次**，八链却几乎没动，还是 42.48。于是我又编译了一个版本，每走 1,024 步就读一次时钟。

| 计时段 | 每段的中位数，周期/次 |
| --- | ---: |
| 第 1–3 段 | 272.55、271.76、275.46 |
| 第 4–6 段 | 278.60、271.96、272.05 |
| 第 7 段 | 276.39 |
| 第 8 段 | **12,508.07** |

31 轮里，额外开销每次都集中在最后一段。第 4 段和第 8 段甚至读的是同一组地址，差别却有几十倍。

CUDA 的 [`clock64()`](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html) 读取 SM 上持续递增的时钟。线程没在执行的时间也可能落在两次读数之间。共享 GPU 当时还有其他负载，现有数据无法确定具体原因。我用较短的窗口比较四种写法，保留了[长窗口](/assets/code/profiling/gpu_long.csv)和[分段读数](/assets/code/profiling/gpu_segments.csv)，方便检查这个选择。

## CPU 上，每跳的指令数几乎没变
{: #cpu}

换到 AMD EPYC 9475F，保留随机环，只让一个绑核线程沿一条链走。现在每个节点里放的是指针。我把循环展开 16 次，反汇编里连续 16 条依赖加载之后才有一次减法和跳转。每跳平均退休约 1.125 条指令。

<div class="fence-table" markdown="1">

| 工作集 | 每跳耗时中位数，ns | 中间 50%，ns | 用户态周期/跳 | 用户态 IPC |
| --- | ---: | ---: | ---: | ---: |
| 32 KiB | 0.833 | 0.832–0.835 | 4.01 | 0.28075 |
| 512 KiB | 3.281 | 3.278–3.283 | 15.78 | 0.07131 |
| 8 MiB | 11.367 | 11.361–11.380 | 54.68 | 0.02058 |
| 128 MiB | 130.419 | 129.898–131.887 | 627.21 | 0.00179 |

</div>

每档预热两轮，再跑 13 轮，每轮 2,097,152 跳。计时用 `CLOCK_MONOTONIC_RAW`，周期和指令数用 `perf_event_open` 成组读取。**工作集扩大后，每跳耗时增至约 156 倍**，每周期退休的指令数（IPC）也跟着下降。这时，先把常用字段排得更紧凑，比继续省循环指令更值得测。

这颗核心的 L1D、L2 和所在的共享 L3 域分别是 48 KiB、1 MiB 和 32 MiB。四档大小有意跨过这些容量。每跳耗时还包括地址转换、循环和共享资源竞争。独立复测时，8 MiB 一档的中位数变成了 12.112 ns。

如果用 [Intel Top-Down](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2024-0/top-down-microarchitecture-analysis-method.html) 分析类似循环，顶层分母是流水线可容纳微操作的位置总数，也就是 slots。四类分别是前端受限（Frontend Bound）、后端受限（Backend Bound）、错误推测（Bad Speculation）和成功退休（Retiring）。后端受限占比较高时，再区分执行资源和内存。上表的 AMD 计数器能说明每跳指令数很稳定，无法直接给出这四类占比。

## B300 上，哪种内存布局更快？
{: #bandwidth}

[Wang 等人的 B300 实验，表 4](https://arxiv.org/pdf/2611.07535v2#page=10)把访问方固定在 die 0，只改数据放在哪里。下面是三个独立进程的中位数。依赖读用 `.cg` 绕过 L1，连续读带宽由另一个 kernel 测量。

<div class="fence-table" markdown="1">

| 数据位置 | 8 MiB 依赖读，ns | 256 MiB 依赖读，ns | 256 MiB 连续读，GB/s |
| --- | ---: | ---: | ---: |
| 本地 die 0 | 135.8 | **295.3** | 3,628.1 |
| 远端 die 1 | 138.8 | 488.8 | 2,645.7 |
| 默认交错分配 | 137.3 | 466.1 | **5,229.8** |

</div>

8 MiB 能放进 L2，两端只差 3 ns。到了 256 MiB，查表时每一步都依赖前一步，相较于跨 die 读取，把数据放在本地能少等约 193 ns。连续读却能同时利用两边的内存通道，默认交错分配比全放本地多得到 **44%** 的带宽。

### 给这些数字找对参照

[NVIDIA 的 HGX 规格表](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components)给出每块 B200 SXM 180 GB、B300 SXM 288 GB，容量增加 60%，两者标称带宽上限都是 8 TB/s。这个上限对应整块卡。论文中固定访问方的测试只用了其中一侧的 SM。

{% include profiling-specs.html %}

看延迟时，我按测试方法找对照。[Luo 等，表 3](https://arxiv.org/pdf/2501.12084v2#page=7)和[沿用其测试程序的 Thürmer 等，表 8](https://arxiv.org/pdf/2611.05104v1#page=32)给出了下面的周期数。

<div class="fence-table" markdown="1">

| 文献测试设备 | L1 命中 | 共享内存 | L2 命中 |
| --- | ---: | ---: | ---: |
| RTX 4090 | 32.0 | 30.1 | 273.0 |
| A100 PCIe | 33.0 | 29.0 | 202.8–408 |
| H800 PCIe | 32.0 | 29.0 | 264.5–502 |
| H100 | 41.1 | 29.0 | 276.2 |
| B300 | 34.1 | 28.6 | 276.8 |

</div>

对于 RTX 4090 的 L2 命中延迟，Luo 等人在同页正文写的是约 284.8 周期，这里采用表 3 的 273.0。本机单链的 272.34 和它很接近，足以用来核对数量级。要判断计时段里究竟有多少请求命中 L2，还得把预热和计时段的计数器分开。

[DrGPU 的公式 3、4](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=3)用未命中率和分层延迟估算各级访存的贡献，再把估计值用于归因。要知道有多少等待能被隐藏，还得像开头那样改变独立请求数来验证。

## TPU 上，下一块数据什么时候到？
{: #pipeline}

分析能显式安排数据搬运的 AI 加速器（NPU）时，我会先看相邻两轮计算。以 TPU 上的矩阵乘法为例，算完 A 那一刻，下一块 B 到了没有？

{% include profiling-overlap.html %}

在固定的 100 个时间单位里，两条泳道各忙 50%，可下一轮最早能在 50、75 或 100 开始。只拿到两个忙碌占比，就缺了预取的开始时间。

[JAX 的 TPU Pallas 示例](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html#lookahead-prefetch)里，八轮计算依次读取块 `0 0 0 0 1 1 1 1`。从第 0 轮开始计数，默认到第 3 轮才为第 4 轮预取块 1。双缓冲加上 `use_lookahead=True`，最早第 0 轮就能发起这次搬运。

分块的影响可以用 [JAX 在 TPU v5e 上公布的 BF16 方阵乘法数据](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html#performance-of-pipelined-kernels)来估量。下表把原始秒数换成毫秒，按两次平均耗时之比复算加速。列头是 `(bm, bk, bn)`。

<div class="fence-table" markdown="1">

| 矩阵阶数 | 128 × 128 × 128 | 512 × 1024 × 1024 | 加速 |
| ---: | ---: | ---: | ---: |
| 1,024 | 0.298 ms | 0.127 ms | 2.34× |
| 4,096 | 11.772 ms | 0.889 ms | 13.24× |
| 8,192 | 91.836 ms | 6.099 ms | 15.06× |

</div>

这组数据来自 JAX 团队，本机没有 TPU。示例先编译，再计时 100 次，每次等结果就绪，包含 Python 调度开销。换大块同时改变了数据复用、迭代次数和流水线首尾的开销。要单独量化预取的贡献，应该固定分块，只切换预取策略，再对照时间线看 B 到得早了多少。

## 回到自己的程序，下一步测什么？
{: #workflow}

CPU 的 Top-Down 统计流水线槽位，GPU 调度器统计发射机会，刚才的双缓冲图记录操作在时间轴上的起止位置。把它们用到同一个程序里，我会先在完整的一次迭代里找谁在等谁。GPU 上可以先用 Nsight Systems 找出拖慢迭代的那次 kernel 或拷贝，TPU 上可以从 [XProf Trace Viewer](https://openxla.org/xprof/trace_viewer) 看相邻操作的时间关系。再针对那一段做对照实验。

{% include profiling-flow.html %}

如果同一个 kernel 前半段搬运、后半段计算，全程平均值还会掩盖阶段变化。Nsight Compute 的 [PM Sampling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#pm-sampling) 能给部分指标加上 GPU 时间戳。采样有间隔，跨轮重放也可能错位。定位到一段异常后，最好像上面的八段计时那样再缩小范围。

## 复现实验
{: #reproduce}

{% include profiling-lab.md %}

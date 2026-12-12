---
layout: single
gpu_article: profiling
type: blog
title: "Why Is the GPU Waiting at Less Than 1% of Peak DRAM Throughput?"
permalink: /blog/profiling/
author_profile: true
lang: en-US
alternate:
  url: /blog/profiling/zh/
  lang: zh-CN
  label: 中文版
excerpt: "How much of a memory delay can you hide? Follow a pointer chain on a CPU and GPU, compare three ways to place data on a B300, and move a TPU prefetch along a timeline."
---

I had one GPU thread follow a linked list for 4,096 warmup loads and then timed another 4,096. Across the whole kernel, Nsight Compute reported that the scheduler had no warp ready to issue an instruction in **99.46%** of its active cycles. DRAM throughput reached just **0.06%** of sustained peak. Why couldn't the spare bandwidth help?

The address for the next load was still on its way back from the previous one. Give the same thread eight starting addresses and it traverses the same nodes **6.41× faster** in the timed loop. To make sense of those three numbers, it helps to ask how long a request takes, how many can be in flight together, and which waits actually delay the next step.

<details class="article-contents">
<summary>On this page</summary>
<ol>
<li><a href="#chains">One thread, eight starts</a></li>
<li><a href="#counters">What ncu counts</a></li>
<li><a href="#window">A longer timing window</a></li>
<li><a href="#cpu">CPU cost per hop</a></li>
<li><a href="#bandwidth">Data placement on B300</a></li>
<li><a href="#pipeline">When to prefetch on TPU</a></li>
<li><a href="#workflow">What to measure next</a></li>
<li><a href="#reproduce">Code and raw data</a></li>
</ol>
</details>

## One thread, eight starting addresses
{: #chains}

I shuffled 4,096 nodes and linked them into a ring. Each node occupies 64 bytes. A hop reads just the four-byte index in `i = nodes[i].next`.

{% include profiling-chains.html %}

One chain makes a full lap. With four chains, the starting points lie a quarter of a lap apart and each chain covers a quarter of the ring. The thread advances them in turn, so it can issue a load for the second chain while the first is waiting. The same idea works with eight chains. **Only one thread is active. All the extra parallelism comes from within that thread.**

{% include profiling-bars.html %}

With a 256 KiB working set, the cost per load fell from 272.34 cycles on one chain to 42.51 on eight. I divided **elapsed SM cycles by 4,096**, including address arithmetic and loop overhead. With several requests in flight, an individual request can take much longer than 42.51 cycles to return.

I then shrank the ring to 32 KiB and made eight laps to keep the total at 4,096 loads. One chain was already much faster, and the speedup from eight chains fell to 3.92×. If your program has a batch of independent lookups, try interleaving them. If you have just one starting address, unrolling the loop still leaves each load waiting for the previous one.

The GPU on this shared machine identifies itself as a GeForce RTX 4090 with 128 SMs and 72 MiB of L2. The driver reports about 48 GiB of device memory, an unusual configuration given [NVIDIA's 24 GB specification](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=13). Each launch warmed up with 4,096 loads. I timed the loop with the profiler off, shuffled the four variants each round, rotated starting positions and checked every final index on the CPU. I ran two batches of 31 rounds. The second gave a 6.39× speedup at 256 KiB.

## What do 99.46% and 0.06% measure?
{: #counters}

`No Eligible` measures the fraction of active scheduler cycles with no warp ready to issue an instruction. `DRAM Throughput` compares traffic at the memory interface with its sustained peak. One thread can spend nearly all its time waiting while leaving the GPU's memory interface almost idle.

I ran Nsight Compute separately on the 256 KiB case. Its counters cover the whole kernel, including warmup, so each variant executed **8,192 global load instructions**.

<div class="fence-table" markdown="1">

| Chains | No Eligible | DRAM throughput | Cycles per issue¹ | Long Scoreboard² |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 99.46% | 0.06% | 183.54 | 3,567,128 |
| 2 | 98.96% | 0.08% | 96.35 | 1,854,859 |
| 4 | 98.04% | 0.16% | 50.77 | 945,513 |
| 8 | 96.36% | 0.28% | 27.55 | 483,312 |

</div>

¹ Warp cycles per issued instruction, including instructions that calculate addresses. The first three metrics come from one collection of Nsight Compute sections.<br>
² Total warp stalls counted by `smsp__warps_issue_stalled_long_scoreboard.sum`, reported as the median of three separate collections.

With eight chains, `No Eligible` still exceeded 96%, yet the cumulative stall count fell by about 86%. **The denominator of the percentage shrank too.** Across the three counter runs, the median number of active cycles fell from 3,666,677 to 550,085.

Did eight chains simply get more cache hits? Subtracting L2 hit sectors from total read sectors requested by TEX gave a median of 4,096 missed sectors in every variant. The loop sped up with roughly the same number of loads and L2 misses.

In a [repeat run](/assets/code/profiling/ncu_repeat.csv), the single chain registered 99.14% and 0.54%. The small traffic readings varied on this shared device. Both reports show ample DRAM bandwidth to spare.

A [Long Scoreboard](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-stall-reasons) stall points to a dependency on data returning through L1TEX. Tracing that wait to DRAM takes more evidence from L1, L2 and device memory traffic.

In a kernel with many warps, the scheduler can issue an instruction from another warp while the first one waits. Check [Scheduler Statistics](https://docs.nvidia.com/nsight-compute/ComputeTriage/#triage-workflow) for missed issue opportunities before looking for the instructions with the most stalls in the source view. [Regular PC sampling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-sampling) can capture a stalled warp even when another issues. Metrics with `_not_issued` restrict the sample to cycles in which the scheduler issued nothing.

Another percentage worth checking is the composite throughput in [Speed Of Light](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#metrics-overview). It takes the maximum of its normalized components. The SMs and the memory system can be busy at the same time. Stacking their percentages into one bar for elapsed time would erase that overlap.

## Why did the cost per load rise 6.6× in a longer window?
{: #window}

I doubled both warmup and measurement to 8,192 loads each, keeping the ring at 256 KiB. The single chain jumped from 272.34 to **1,801.95 cycles per load**. Eight chains barely moved, at 42.48. I built another version that read the clock every 1,024 hops.

| Interval | Median cycles per load in each interval |
| --- | ---: |
| 1–3 | 272.55, 271.76, 275.46 |
| 4–6 | 278.60, 271.96, 272.05 |
| 7 | 276.39 |
| 8 | **12,508.07** |

In all 31 runs, the extra time fell in the last interval. Intervals 4 and 8 even read the same addresses, yet the last interval took dozens of times longer.

CUDA's [`clock64()`](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html) reads a free-running clock on the SM. The interval between reads can include time when the thread isn't executing. Other workloads were active on the shared GPU, and the measurements leave the cause unresolved. I used the shorter window to compare variants. Both the [long-window results](/assets/code/profiling/gpu_long.csv) and the [individual intervals](/assets/code/profiling/gpu_segments.csv) are available to check that choice.

## On the CPU, instructions per hop barely changed
{: #cpu}

On an AMD EPYC 9475F, I pinned one thread to a core and followed a single randomized ring. Each node now held a pointer. With the loop unrolled 16 times, the disassembly showed 16 dependent loads followed by a subtract and a branch. The CPU retired about 1.125 instructions per hop.

<div class="fence-table" markdown="1">

| Working set | Median ns/hop | Middle 50%, ns | User cycles/hop | User IPC |
| --- | ---: | ---: | ---: | ---: |
| 32 KiB | 0.833 | 0.832–0.835 | 4.01 | 0.28075 |
| 512 KiB | 3.281 | 3.278–3.283 | 15.78 | 0.07131 |
| 8 MiB | 11.367 | 11.361–11.380 | 54.68 | 0.02058 |
| 128 MiB | 130.419 | 129.898–131.887 | 627.21 | 0.00179 |

</div>

For each size I ran two warmups followed by 13 timed runs of 2,097,152 hops each. I timed them with `CLOCK_MONOTONIC_RAW` and grouped the cycle and instruction counters with `perf_event_open`. **A hop on the largest ring took about 156 times as long as on the smallest.** Instructions retired per cycle (IPC) fell accordingly. At that point I'd try packing frequently accessed fields closer together before trimming another instruction from the loop.

I picked sizes that crossed the capacities of this core's 48 KiB L1 data cache, 1 MiB L2 and 32 MiB shared L3 domain. The cost per hop also includes address translation, loop overhead and contention for shared resources. In an independent repeat, the median for 8 MiB rose to 12.112 ns.

For a similar loop, [Intel's Top-Down method](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2024-0/top-down-microarchitecture-analysis-method.html) starts with pipeline slots, each an opportunity to process a micro-op. It divides them into Frontend Bound, Backend Bound, Bad Speculation and Retiring. A large backend contribution gives you a reason to distinguish execution resource limits from memory stalls. The AMD counters above establish a stable instruction count per hop. They can't give us those four slot fractions.

## Which memory layout wins on a B300?
{: #bandwidth}

[Wang et al., Table 4](https://arxiv.org/pdf/2611.07535v2#page=10) pinned the code issuing the requests to die 0 and varied data placement. The numbers below are medians across three independent processes. The dependent loads used `.cg` to bypass L1. A separate kernel measured streaming bandwidth.

<div class="fence-table" markdown="1">

| Placement | 8 MiB dependent read, ns | 256 MiB dependent read, ns | 256 MiB streaming read, GB/s |
| --- | ---: | ---: | ---: |
| Local die 0 | 135.8 | **295.3** | 3,628.1 |
| Remote die 1 | 138.8 | 488.8 | 2,645.7 |
| Default interleaving | 137.3 | 466.1 | **5,229.8** |

</div>

At 8 MiB the data fit in L2, and local and remote reads differed by just 3 ns. At 256 MiB, keeping data local saved about 193 ns per dependent lookup compared with the remote die. Streaming reads could use memory channels on both dies, so default interleaving delivered **44% more bandwidth** than local placement.

### Choosing a reference point

[NVIDIA's HGX specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components) list 180 GB per B200 SXM and 288 GB per B300 SXM. Capacity rose by 60% while both list up to 8 TB/s of memory bandwidth. That ceiling covers the entire GPU. The pinned test used SMs on just one die.

{% include profiling-specs.html %}

For latency, I look for comparable benchmarks. [Luo et al., Table 3](https://arxiv.org/pdf/2501.12084v2#page=7) and [Thürmer et al., Table 8](https://arxiv.org/pdf/2611.05104v1#page=32) report the following values in cycles. The latter study used the same benchmark binaries to add H100 and B300 results.

<div class="fence-table" markdown="1">

| GPU in study | L1 hit | Shared memory | L2 hit |
| --- | ---: | ---: | ---: |
| RTX 4090 | 32.0 | 30.1 | 273.0 |
| A100 PCIe | 33.0 | 29.0 | 202.8–408 |
| H800 PCIe | 32.0 | 29.0 | 264.5–502 |
| H100 | 41.1 | 29.0 | 276.2 |
| B300 | 34.1 | 28.6 | 276.8 |

</div>

For the RTX 4090 L2 hit latency, Luo et al. give about 284.8 cycles in the text on the same page. I used the 273.0 figure from Table 3 here. Its proximity to the 272.34 cycles on my single chain is a useful sanity check. To measure the L2 hit rate in the timed interval, we'd need separate counters for warmup and measurement.

[DrGPU's equations 3 and 4](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=3) use miss rates and latency at each level to estimate how much each contributes to memory stalls. To see how much waiting can be hidden, vary the number of independent requests as in the first experiment.

## On a TPU, when does the next tile arrive?
{: #pipeline}

For neural processing units (NPUs) that expose transfer scheduling, consider the TPU as an example. When computation on A finishes, is tile B ready?

{% include profiling-overlap.html %}

Within the same 100 time units, both tracks are busy 50% of the time. Yet the next computation can start at 50, 75 or 100. The two percentages leave out when the prefetch started.

In the [JAX Pallas example for TPU](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html#lookahead-prefetch), eight iterations read blocks `0 0 0 0 1 1 1 1`. Counting from zero, the default schedule waits until iteration 3 to prefetch block 1 for iteration 4. With double buffering and `use_lookahead=True`, the transfer can start as early as iteration 0.

To see how much tile shape matters, take the [JAX team's BF16 square matrix multiplications on TPU v5e](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html#performance-of-pipelined-kernels). The columns give tile dimensions `(bm, bk, bn)`. I converted seconds to milliseconds and computed speedups from the unrounded mean times.

<div class="fence-table" markdown="1">

| Matrix dimension | 128 × 128 × 128 | 512 × 1024 × 1024 | Speedup |
| ---: | ---: | ---: | ---: |
| 1,024 | 0.298 ms | 0.127 ms | 2.34× |
| 4,096 | 11.772 ms | 0.889 ms | 13.24× |
| 8,192 | 91.836 ms | 6.099 ms | 15.06× |

</div>

I had no TPU on this machine. The JAX team compiled first, then timed 100 calls, waiting for each result and including Python dispatch overhead. Larger tiles change data reuse, iteration count and the cost of filling and draining the pipeline. To isolate prefetching, hold the tile shape fixed, change only the prefetch policy and check the timeline for how much earlier B arrives.

## What should you measure next?
{: #workflow}

CPU Top-Down counts pipeline slots. GPU scheduler statistics track issue opportunities. The double-buffering diagram shows when each operation starts and ends. To use these observations together, I start with a full iteration and look for which operation is holding up the next. On a GPU, use Nsight Systems to locate the kernel or copy delaying the iteration. On a TPU, inspect the timing of adjacent operations in [XProf Trace Viewer](https://openxla.org/xprof/trace_viewer). Then run a controlled experiment on that part of the timeline.

{% include profiling-flow.html %}

A kernel that moves data in the first half and computes in the second can hide both phases in a single average. Nsight Compute's [PM Sampling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#pm-sampling) provides GPU timestamps for a subset of metrics. Samples are spaced apart and replay passes can drift out of alignment. Once an interval stands out, narrow it down with a finer measurement like the eight clock intervals above.

## Reproduce the experiments
{: #reproduce}

{% include profiling-lab.md %}

---
layout: single
gpu_article: profiling
type: blog
title: "Profiling CPUs, GPUs and NPUs with a Guide to NVIDIA GPU Generations"
permalink: /blog/profiling/
author_profile: true
lang: en-US
alternate:
  url: /blog/profiling/zh/
  lang: zh-CN
  label: 中文版
excerpt: "Trace stalls through CPU pipeline slots, GPU warp issue and NPU timelines. Compare 11 GPUs, explore Fermi through Blackwell and run the Nsight experiments."
---

In one GPU experiment the scheduler had nothing to issue in **99.46%** of its active cycles, while DRAM throughput reached just **0.06%** of sustained peak. Splitting the same reads into eight independent chains sped up the timed loop **6.41×**. What kept this RTX 4090 waiting? Jump to the [pointer-chain experiment](#chains) or start with the workflow below.

<nav class="pr-links" aria-label="Quick links"><a href="#specs">Compare 11 GPUs</a><a href="#history">GPU generations</a><a href="#memory-cycles">Memory latency</a><a href="#tensor-data">Tensor throughput</a><a href="#drgpu">DrGPU model</a><a href="#ncu-reference">ncu commands</a></nav>

<details class="article-contents">
<summary>On this page</summary>
<ol>
<li><a href="#workflow">Choose a method</a></li>
<li><a href="#specs">11 GPU specifications</a></li>
<li><a href="#cpu">CPU · Top-Down</a></li>
<li><a href="#gpu">GPU · throughput & stalls</a></li>
<li><a href="#pipeline">NPU · overlap</a></li>
<li><a href="#drgpu">DrGPU · attribution</a></li>
<li><a href="#chains">Lab · eight chains</a></li>
<li><a href="#bandwidth">B300 · placement</a></li>
<li><a href="#history">Generations & NVLink</a></li>
<li><a href="#micro">Latency & Tensor Cores</a></li>
<li><a href="#nsight">Nsight reference</a></li>
<li><a href="#reproduce">Code, data & glossary</a></li>
</ol>
</details>

## Which operation holds up the next one?
{: #workflow}

{% include profiling-flow.html %}

Fix the input size, precision, batch and warmup. Record the result and elapsed time for a complete iteration. A long operation can be fully hidden under another one. Shortening it might leave completion time unchanged.

| Platform | First evidence | Denominator | Next check |
| --- | --- | --- | --- |
| CPU | Hardware counters | Available pipeline slots | Inspect front end, back end and speculation, then hot instructions |
| GPU throughput | SoL per kernel | Sustained peak per subsystem | Identify the pipe or memory level |
| GPU scheduling | No Eligible and PC sampling | Active scheduler cycles and total samples respectively | Trace dependencies from stalled instructions |
| NPU | Per-core engine start and end times | One shared observation window | Find gaps, then check dependencies, transfers and load balance |

Use these views together. A CPU can hide waits through out-of-order execution. GPUs can issue work from other warps or independent instructions. Matrix accelerators often rely on compiler or manual prefetch schedules. **Find the exposed wait on the critical path before changing the code.**

## Which limit changes when you switch GPUs?
{: #specs}

Start with H100 and H200. They have the same SM count, but peak memory bandwidth differs by about 43%. That helps set expectations for streaming data. For a serial pointer chain, look up [dependent read latency](#memory-cycles).

{% include profiling-specs.html %}

{% include profiling-sku-notes.md %}

**A bandwidth lower bound.** A single 1 GB read from device memory, with no writeback, needs at least 0.299 ms on H100 SXM or 0.208 ms on H200 SXM at rated peak bandwidth. Access pattern, concurrency and compute cost determine how close a kernel gets.

**Include the work.** A simple FP32 Roofline caps throughput at the lower of peak compute and memory bandwidth times FLOPs per byte. At 16 FLOPs per byte, H100 tops out at min(67, 3.35 × 16) = **53.6 TFLOP/s**, H200 at min(67, 4.8 × 16) = **67 TFLOP/s**. The 43% bandwidth gain lifts this ceiling by only 25%.

## Where did the CPU’s pipeline slots go?
{: #cpu}

In [Intel’s Top-Down method](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2024-0/top-down-microarchitecture-analysis-method.html), a slot is an opportunity to handle one micro-op in one cycle. The four top-level categories partition the slots and sum to 100%. Follow the dominant category to its causes.

{% include profiling-slots.html %}

**If the back end dominates**, investigate ports and dependency chains for Core Bound. For Memory Bound, separate L1, L2, L3, DRAM and store pressure. Vary working set, stride or write layout to test the diagnosis. Lower-level metrics can use different denominators and need not sum to the parent.

<details class="pr-detail" markdown="1">
<summary>Collecting CPU counters and checking their limits</summary>

On Intel, use VTune or Linux perf with [pmu-tools and toplev](https://github.com/andikleen/pmu-tools). On AMD, try [AMD uProf](https://www.amd.com/en/developer/uprof.html). The PMU usually counts events without source changes. Event mappings vary by microarchitecture. Check permissions, event running time, multiplexing and sampling overhead.

```bash
perf list metric
perf stat --topdown --td-level 1 ./your_app
perf stat -e cycles:u,instructions:u,branches:u,branch-misses:u ./your_app
```

On supported processors the second command shows the four top-level [perf Top-Down](https://man7.org/linux/man-pages/man1/perf-stat.1.html) categories. Some older Intel CPUs require system-wide, per-core counting. The last command collects basic events for IPC and branch miss rate.

</details>

### Measurement · the same loop takes 156× as long

On an AMD EPYC 9475F, I pinned one thread to a core and followed a single randomized ring. Each 64-byte node held a pointer to the next. With the loop unrolled 16 times, the disassembly showed 16 dependent loads followed by a subtract and a branch. The CPU retired about 1.125 instructions per hop.

| Working set | Median ns/hop | Middle 50%, ns | User cycles/hop | User IPC |
| --- | ---: | ---: | ---: | ---: |
| 32 KiB | 0.833 | 0.832–0.835 | 4.01 | 0.28075 |
| 512 KiB | 3.281 | 3.278–3.283 | 15.78 | 0.07131 |
| 8 MiB | 11.367 | 11.361–11.380 | 54.68 | 0.02058 |
| 128 MiB | 130.419 | 129.898–131.887 | 627.21 | 0.00179 |

For each size I ran two warmups followed by 13 timed runs of 2,097,152 hops each. I timed them with `CLOCK_MONOTONIC_RAW` and grouped the cycle and instruction counters with `perf_event_open`. **A hop on the largest ring took about 156 times as long as on the smallest.** Instructions retired per cycle (IPC) fell accordingly. At that point I'd try packing frequently accessed fields closer together before trimming another instruction from the loop.

I picked sizes that crossed the capacities of this core's 48 KiB L1 data cache, 1 MiB L2 and 32 MiB shared L3 domain. The cost per hop also includes address translation, loop overhead and contention for shared resources. In an independent repeat, the median for 8 MiB rose to 12.112 ns.

These AMD measurements establish stable work per hop. Cycles and instructions alone cannot reconstruct the four Intel slot fractions.

## What prevents the GPU from issuing instructions?
{: #gpu}

An SM can host many warps, each with 32 thread positions. The scheduler can issue from one warp while another waits for data. A **waiting warp** and an **idle scheduler** describe different situations.

### Step 1 · identify the busy subsystem

Nsight Compute’s [Speed Of Light](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#metrics-overview) normalizes throughput by sustained peak. A composite takes the maximum of its normalized components. If Memory is high, inspect L1/TEX, L2 and DRAM separately. The SMs and memory can be busy simultaneously, so adding their percentages cannot give elapsed time.

{% include profiling-triage.html %}

### Step 2 · check issue opportunities before ranking stalls

Check [Scheduler Statistics](https://docs.nvidia.com/nsight-compute/ComputeTriage/#triage-workflow) for missed issue opportunities before looking for the instructions with the most stalls in the source view. [Regular PC sampling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-sampling) can capture a stalled warp even when another issues. Metrics with `_not_issued` restrict the sample to cycles in which the scheduler issued nothing.

{% include profiling-stalls.md %}

## When does the next tile reach the NPU?
{: #pipeline}

For matrix multiplication and convolution, an array handles the large matrix operations, vector units can handle activations or normalization, scalar units run control code, and DMA transfers data. The split varies by chip. Align the engines on each core in one observation window before following dependencies.

{% include profiling-overlap.html %}

**Read utilization from the diagram.** Focus on the first 100 time units on core 0. Moving the start from 50 to 25 to 0 keeps DMA at 50% utilization. The share of the copy hidden by computation on A rises from 0% to 50% to 100%. Matrix activity on A and B together rises from 50% to 75% to 100%.

For each engine on each core, clip busy intervals to the observation window. Divide the length of their union by the window length to avoid double counting. Find the gap on the matrix lane and identify the last prerequisite to finish. If DMA already finished, check vector work, scalar scheduling and synchronization. If one core consistently finishes last, check tile balance.

The same reasoning applies to GPU asynchronous copies. See [TMA issue](/blog/tma-issuer/) and [GPU memory ordering](/blog/gpu-fences/) for the producer and consumer sides.

In the [JAX Pallas example for TPU](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html#lookahead-prefetch), eight iterations read blocks `0 0 0 0 1 1 1 1`. Counting from zero, the default schedule waits until iteration 3 to prefetch block 1 for iteration 4. With double buffering and `use_lookahead=True`, the transfer can start as early as iteration 0.

<details class="pr-detail" markdown="1">
<summary>Published TPU v5e timings for two tile shapes</summary>

To see how much tile shape matters, take the [JAX team's BF16 square matrix multiplications on TPU v5e](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html#performance-of-pipelined-kernels). The columns give tile dimensions `(bm, bk, bn)`. I converted seconds to milliseconds and computed speedups from the unrounded mean times.

| Matrix dimension | 128 × 128 × 128 | 512 × 1024 × 1024 | Speedup |
| ---: | ---: | ---: | ---: |
| 1,024 | 0.298 ms | 0.127 ms | 2.34× |
| 4,096 | 11.772 ms | 0.889 ms | 13.24× |
| 8,192 | 91.836 ms | 6.099 ms | 15.06× |

I had no TPU on this machine. The JAX team compiled first, then timed 100 calls, waiting for each result and including Python dispatch overhead. Larger tiles change data reuse, iteration count and the cost of filling and draining the pipeline. To isolate prefetching, hold the tile shape fixed, change only the prefetch policy and check the timeline for how much earlier B arrives.

</details>

## How does DrGPU attribute memory stalls?
{: #drgpu}

{% include profiling-drgpu.md %}

## GPU measurement · waiting with idle bandwidth
{: #chains}

Vary one thing at a time. How many chains can one thread follow concurrently? Every launch performs 4,096 warmup loads and 4,096 timed loads, visiting the same number of nodes.

I shuffled 4,096 nodes and linked them into a ring. Each node occupies 64 bytes. A hop reads just the four-byte index in `i = nodes[i].next`.

{% include profiling-chains.html %}

One chain makes a full lap. With four chains, the starting points lie a quarter of a lap apart and each chain covers a quarter of the ring. The thread advances them in turn, so it can issue a load for the second chain while the first is waiting. The same idea works with eight chains. **Only one thread is active. All the extra parallelism comes from within that thread.**

{% include profiling-bars.html %}

With a 256 KiB working set, the cost per load fell from 272.34 cycles on one chain to 42.51 on eight. I divided **elapsed SM cycles by 4,096**, including address arithmetic and loop overhead. With several requests in flight, an individual request can take much longer than 42.51 cycles to return.

I then shrank the ring to 32 KiB and made eight laps to keep the total at 4,096 loads. One chain was already much faster, and the speedup from eight chains fell to 3.92×. If your program has a batch of independent lookups, try interleaving them. If you have just one starting address, unrolling the loop still leaves each load waiting for the previous one.

The GPU on this shared machine identifies itself as a GeForce RTX 4090 with 128 SMs and 72 MiB of L2. The driver reports about 48 GiB of device memory, an unusual configuration given [NVIDIA's 24 GB specification](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=13). Each launch warmed up with 4,096 loads. I timed the loop with the profiler off, shuffled the four variants each round, rotated starting positions and checked every final index on the CPU. I ran two batches of 31 rounds. The second gave a 6.39× speedup at 256 KiB.

### What do 99.46% and 0.06% measure?
{: #counters}

`No Eligible` measures the fraction of active scheduler cycles with no warp ready to issue an instruction. `DRAM Throughput` compares traffic at the memory interface with its sustained peak. One thread can spend nearly all its time waiting while leaving the GPU's memory interface almost idle.

I ran Nsight Compute separately on the 256 KiB case. Its counters cover the whole kernel, including warmup, so each variant executed **8,192 global load instructions**.

| Chains | No Eligible | DRAM throughput | Cycles per issue¹ | Long Scoreboard² |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 99.46% | 0.06% | 183.54 | 3,567,128 |
| 2 | 98.96% | 0.08% | 96.35 | 1,854,859 |
| 4 | 98.04% | 0.16% | 50.77 | 945,513 |
| 8 | 96.36% | 0.28% | 27.55 | 483,312 |

¹ Warp cycles per issued instruction, including instructions that calculate addresses. The first three metrics come from one collection of Nsight Compute sections.<br>
² Total warp stalls counted by `smsp__warps_issue_stalled_long_scoreboard.sum`, reported as the median of three separate collections.

In [raw-1](/assets/code/profiling/ncu_results.csv), one chain issued instructions in 20,001 of 3,666,677 active scheduler cycles. The fraction with no issue is **1 − 20,001 / 3,666,677 ≈ 99.45%**, close to the separately measured 99.46%.

With eight chains, `No Eligible` still exceeded 96%, yet the cumulative stall count fell by about 86%. **The denominator of the percentage shrank too.** Across the three counter runs, the median number of active cycles fell from 3,666,677 to 550,085.

Did eight chains simply get more cache hits? Subtracting L2 hit sectors from total read sectors requested by TEX gave a median of 4,096 missed sectors in every variant. The loop sped up with roughly the same number of loads and L2 misses.

In a [repeat run](/assets/code/profiling/ncu_repeat.csv), the single chain registered 99.14% and 0.54%. The small traffic readings varied on this shared device. Both reports show ample DRAM bandwidth to spare.

<details id="window" class="pr-detail" markdown="1">
<summary>Timing anomaly · why did doubling the window inflate cost per load by 6.6×?</summary>

I doubled both warmup and measurement to 8,192 loads each, keeping the ring at 256 KiB. The single chain jumped from 272.34 to **1,801.95 cycles per load**. Eight chains barely moved, at 42.48. I built another version that read the clock every 1,024 hops.

| Interval | Median cycles per load in each interval |
| --- | ---: |
| 1–3 | 272.55, 271.76, 275.46 |
| 4–6 | 278.60, 271.96, 272.05 |
| 7 | 276.39 |
| 8 | **12,508.07** |

In all 31 runs, the extra time fell in the last interval. Intervals 4 and 8 even read the same addresses, yet the last interval took dozens of times longer.

CUDA's [`clock64()`](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html) reads a free-running clock on the SM. The interval between reads can include time when the thread isn't executing. Other workloads were active on the shared GPU, and the measurements leave the cause unresolved. I used the shorter window to compare variants. Both the [long-window results](/assets/code/profiling/gpu_long.csv) and the [individual intervals](/assets/code/profiling/gpu_segments.csv) are available to check that choice.

</details>

## Which layout wins on B300?
{: #bandwidth}

CUDA sees a single B300 GPU. Inside it, [NV-HBI connects two dies](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) at a rated 10 TB/s. A read can reach memory on the local die or cross this link.

[Wang et al., Table 4](https://arxiv.org/pdf/2611.07535v2#page=10) pinned the code issuing the requests to die 0 and varied data placement. The numbers below are medians across three independent processes. The dependent loads used `.cg` to bypass L1. A separate kernel measured streaming bandwidth.

{% include profiling-dies.html %}

At 8 MiB the data fit in L2, and local and remote reads differed by just 3 ns. At 256 MiB, keeping data local saved about 193 ns per dependent lookup compared with the remote die. Streaming reads could use memory channels on both dies, so default interleaving delivered **44% more bandwidth** than local placement.

[NVIDIA's HGX specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components) list 180 GB per B200 SXM and 288 GB per B300 SXM. Capacity rose by 60% while both list up to 8 TB/s of memory bandwidth. That ceiling covers the entire GPU. The pinned test used SMs on just one die.

## Fermi to Blackwell · which changes matter for profiling?
{: #history}

{% include profiling-history.md %}

## Microbenchmarks · from one load to a whole GPU
{: #micro}

{% include profiling-micro.md %}

## Nsight in practice · from timeline to source
{: #nsight}

{% include profiling-trace.md %}

{% include profiling-ncu.md %}

## Reproduce the experiments and download the data
{: #reproduce}

{% include profiling-lab.md %}

{% include profiling-glossary.md %}

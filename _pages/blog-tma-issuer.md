---
layout: single
gpu_article: tma
type: blog
lang: en-US
alternate:
  url: /blog/tma-issuer/zh/
  lang: zh-CN
  label: 中文版
title: "Who Issues a TMA Copy? Warp Election in CUTLASS"
permalink: /blog/tma-issuer/
author_profile: true
excerpt: "Why does a test for lane zero sometimes produce a loop? Compare elect.sync, the hardware lane ID, and threadIdx.x in Hopper and Blackwell disassembly."
---

One thread can ask the Tensor Memory Accelerator (TMA) to move a whole tile from global to shared memory while other warps work on an earlier tile. CUTLASS assigns the load to a warp, then uses `elect.sync` to choose one lane to issue the copy.

Why not just pick lane zero? In a one-dimensional block, testing the hardware lane ID and checking the low five bits of `threadIdx.x` both pick lane zero. In my experiment, **the hardware ID test led straight to the load, but the low-bit test produced a loop around it**.

<details class="article-contents">
<summary>On this page</summary>
<ol>
<li><a href="#predicates">Four issue predicates</a></li>
<li><a href="#lane-id">A warp across two rows</a></li>
<li><a href="#election">Election in CUTLASS</a></li>
<li><a href="#completion">Waiting for the tile</a></li>
<li><a href="#sass-loop">The loop in SASS</a></li>
<li><a href="#registers">Register counts</a></li>
<li><a href="#reproduce">Reproduce the builds</a></li>
</ol>
</details>

{% include gpu-flow.html diagram="issuer" %}

## Which of the four predicates produce a loop?
{: #predicates}

I compiled four kernels that issue the same `cp.async.bulk.tensor.1d` load. I kept the tensor map, coordinate, shared-memory destination and barrier address fixed. Only the condition for issuing the copy changed.

| Issue predicate | Loop | Registers |
| --- | :---: | ---: |
| `elect_one()` using `elect.sync` | No | 4 |
| Physical `%laneid == 0` | No | 4 |
| `(threadIdx.x & 31) == 0` | Yes | 4 |
| `flags_by_x[threadIdx.x] != 0` | Yes | 8 |

The results matched across all four builds with CUDA 12.8.93 and 13.1.115 targeting Hopper (`sm_90`) and Blackwell (`sm_100`). The last column gives the per-thread register count that `ptxas -v` reported for each kernel.

The last row is a control. A flag read from memory can select multiple lanes even in a one-dimensional block. How can the test in the third row also select multiple lanes? Give the block a second row of threads.

## How can the same test pick two lanes in one warp?
{: #lane-id}

Launch a block with `dim3(48, 2, 1)`. Each row has 48 threads. Physical warp 1 covers linear thread ranks 32 through 63, so it straddles the two rows. Look for threads whose x coordinate is divisible by 32.

{% include warp-lanes.html %}

Lane 0 has x = 32 and lane 16 has x = 0. Both threads, at ranks 32 and 48, pass `(threadIdx.x & 31) == 0`. If they use identical copy operands, they request the same transfer twice.

### Can a broadcast from lane zero fix the index?

[Both CUTLASS warp-index helpers][warp] start with `threadIdx.x / 32`. The plain `canonical_warp_idx()` returns each lane’s quotient. The synchronized `canonical_warp_idx_sync()` broadcasts lane zero’s quotient with `__shfl_sync(0xffffffff, value, 0)`.

In a one-dimensional GEMM block, all 32 lanes in a full warp already get the same quotient. Broadcasting makes its common origin explicit to the compiler, which can then treat the producer and consumer branches as warp-uniform. The [shuffle rules][shuffle] require all non-exited lanes named in the mask to execute the same shuffle with that mask. The source lane must participate.

In our two-row block, broadcasting gives every lane in warp 1 the correct index of 1. But warp 2 starts at (16, 1). Its lane zero broadcasts 0, so warps 0 and 2 can both claim the same task. **A broadcast makes the value uniform even when the index is wrong.**

For an arbitrary block shape, compute the linear thread rank with x varying fastest, then derive the warp and lane. On these GPUs, `warpSize` is 32.

```cpp
unsigned rank = threadIdx.x + blockDim.x *
                (threadIdx.y + blockDim.y * threadIdx.z);
unsigned warp = rank / warpSize;
unsigned lane = rank % warpSize;
```

## How does CUTLASS choose the issuer?
{: #election}

Return to a one-dimensional block of full warps at a converged point. Assume a ready pipeline stage, a configured barrier and valid copy operands. Here `issue_tile_copy` stands for one TMA instruction.

```cpp
int warp = cutlass::canonical_warp_idx_sync();
if (warp == 0) {
    if (cute::elect_one_sync()) {
        issue_tile_copy(tensor_map, coords, shared_tile, stage_barrier);
    }
}
```

The outer `if` assigns the tile to warp 0. The inner `if` selects one lane in that warp. Drop the outer test and you get one issuer **per participating warp**. That works for four warps loading four different tiles. Give them the same tile and they submit four copies.

### Who participates in the election?

[PTX 8.0 introduced `elect.sync`][elect] for SM90 and later. The instruction `elect.sync d|p, mask` writes the elected lane ID to `d` and sets `p` to true only in that lane. The probe uses `elect.sync _|p, mask` to discard the ID.

A fixed member mask gives a deterministic choice. PTX leaves the winning lane number unspecified, so even the lowest participating lane must check its predicate.

Suppose only odd-numbered lanes enter a branch. Testing `lane_id == 0` there drops the copy entirely and can leave a consumer waiting for data. [CuTe’s no-argument `elect_one_sync()`][helper] uses a full mask, which also violates the participation rules in that branch. To elect within the subgroup, use a ballot before the branch to identify its members. Have those lanes execute the same election with the resulting mask.

### Where do the A and B copies happen?

Two CUTLASS v4.5.1 GEMMs place the election at different points. Both pick one issuer per copy.

* **Hopper SM90.** Near the entry to the cooperative GEMM, the `warp_idx == 0 && lane_predicate` branch [prefetches TMA descriptors][prefetch]. To find the tile transfers, follow the [load warp into the mainloop][sm90-dispatch]. The [elected lane][sm90-elect] acquires each write stage and [submits the A and B copies][sm90-copies] against its barrier.
* **Blackwell SM100.** The warp-specialized GEMM also [assigns a mainloop load warp][sm100-dispatch]. Inside the K-tile loop, the collective acquires a stage, obtains its barrier, then [elects one lane to submit both copies][sm100-copies].

These paths come from public CUTLASS implementations. To identify the path in a particular cuBLAS kernel, inspect the binary that version of cuBLAS dispatches.

## When can the consumer read the tile?
{: #completion}

Election settles who issues the copies. The consumer still needs to know when the bytes have arrived. In the [Hopper tutorial][tutorial], one thread registers the combined byte count of tiles A and B, then issues two copies.

In the Hopper GEMM above, the [CUTLASS pipeline][pipeline] already handles the accounting.

1. `producer_acquire` waits for a free stage. Its designated leader calls `arrive_and_expect_tx` with the expected byte count.
2. The A and B loads share the stage’s full barrier. Each completed transfer credits its bytes to that barrier.
3. Consumers wait for the matching barrier phase, read shared memory and release the stage for reuse.

Registering the total again next to the `copy` calls would double the expected byte count and could leave consumers waiting. For the next handoff, see [when the epilogue can read the MMA result](/blog/gpu-fences/report/en/#example).

## Spot the backward branch in SASS
{: #sass-loop}

Every thread that executes `cp.async.bulk.tensor` requests a transfer. The [native instruction][sass] for this load, `UTMALDG.1D`, issues one request with operands in warp-shared uniform registers (`UR`). The reverse store uses `UTMASTG` and tracks completion through a bulk async-group. This experiment covers loads only.

When the compiler cannot prove that at most one lane issues the copy, it can generate a [peeling loop][tma]. Each iteration elects one pending lane, issues its request and removes it from the pending set. If any lanes remain, execution branches back to the election.

Follow the `threadIdx.x` version from `0xb0` to `0xf0`. The diagram abbreviates the instructions that update predicate `P0`.

{% include tma-issue-loop.html %}

When requests remain, `BRA.U.ANY` targets `0xb0`, putting `UTMALDG.1D` inside the loop. One requesting lane needs only one iteration. If several lanes request transfers at runtime, the loop issues them one at a time.

**An `ELECT` alone doesn’t tell you whether there’s a loop.** The elected version also contains an `ELECT`. The other lanes exit and the winner issues the load directly. The physical lane-zero version uses an `S2R` read of `SR_LANEID` and a comparison, then issues the load directly too.

## What changes the register count?
{: #registers}

The elected and x-coordinate versions both used four registers despite their different control flow. All four kernels had uniform operands. None spilled registers or needed an `R2UR` transfer from a general-purpose register to a uniform register.

In a separate CUDA 12.8.93 build for `sm_90`, I changed the load coordinate from the kernel parameter `x` to `x + threadIdx.x`. The elected kernel still had no loop, but it now used `R2UR`. The predicate determines who can issue the load. The source of the coordinate affects how the compiler prepares the operands.

In a full GEMM, descriptors, coordinates, tile iterators and barrier state can stay live across iterations. Depending on register pressure, the [Hopper cooperative schedule][budget] sets producer/consumer budgets of 40/232 or 24/240 registers per thread. Producers reduce their allocation with `setmaxnreg.dec`, and consumers request more space for accumulators with `setmaxnreg.inc`.

## Reproduce the four builds
{: #reproduce}

[Download the CUDA probe]({{ '/assets/code/tma-issuer-probe.cu' | relative_url }}) and run these commands from its directory using tools from the same CUDA Toolkit.

```sh
nvcc -std=c++17 -O3 -arch=sm_90 -cubin -Xptxas=-v \
  tma-issuer-probe.cu -o probe.cubin
cuobjdump --dump-sass probe.cubin
```

Switch the target to `sm_100` for Blackwell. Repeat both builds with CUDA 12.8.93 and 13.1.115 to compare with the table.

This probe is for disassembly only. It omits tensor-map setup, barrier initialization and completion waits. The register counts alone tell us little about execution time.

When reading a GEMM, I first find the warp that owns the tile, the lane that submits the copy and the thread that registers the bytes. Then I look for the load, backward branches and `R2UR` in SASS. To evaluate spills, occupancy, latency or application speedup, check the kernel’s assembler report and measure performance with the target launch shape.

[All blog posts]({{ '/blog/' | relative_url }})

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

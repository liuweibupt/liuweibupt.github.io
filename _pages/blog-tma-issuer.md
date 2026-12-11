---
layout: single
type: blog
lang: en-US
alternate:
  url: /blog/tma-issuer/zh/
  lang: zh-CN
  label: 中文版
title: "Who Issues a TMA Copy? Warp Election in CUTLASS"
permalink: /blog/tma-issuer/
author_profile: true
excerpt: "Follow a Hopper or Blackwell TMA load from a CUTLASS producer warp to the elected lane, then compare four issue predicates in SASS."
---

A Tensor Memory Accelerator (TMA) load moves a whole tile from global to shared memory. One thread can submit the request while other warps work on an earlier tile. In CUTLASS, the kernel chooses a producer warp, then an election chooses the lane that issues each copy. Why make that choice explicit when a test for lane zero seems to describe the same job?

The difference shows up in the generated machine code. I compiled the same one-dimensional TMA load with four issue predicates. Both the election and a test of the hardware lane ID produced a single issue path on Hopper and Blackwell. A test of the low bits of `threadIdx.x` produced a loop around the TMA instruction, even though it picks the same lane as the hardware lane-ID test in a one-dimensional block.

## Choose a warp, then choose an issuer

Here is the control structure for a one-dimensional block of complete warps. The example assumes a ready pipeline stage, a configured barrier, and valid copy operands. `issue_tile_copy` stands for one TMA instruction.

```cpp
int warp = cutlass::canonical_warp_idx_sync();
if (warp == producer_warp) {             // Same decision in every lane of this warp
    if (cute::elect_one_sync()) {         // True for one participating lane
        issue_tile_copy(tensor_map, coords, shared_tile, stage_barrier);
    }
}
```

The outer condition gives the job to one warp within the block. Election alone would produce one issuer **per participating warp**. In PTX, `elect.sync d|p, membermask` returns the elected lane ID in `d` and makes predicate `p` true only in that lane. A fixed member mask gives a deterministic choice. PTX leaves the winning lane number unspecified. Even the lowest participating lane must test its predicate to find out whether it won. The CUTLASS helper uses the full warp mask on the `sm_90`-and-later instruction path and returns the predicate. [PTX election semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync) · [CuTe election helper](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cute/arch/cluster_sm90.hpp#L179-L200)

In the CUTLASS v4.5.1 Hopper cooperative GEMM, the warp assigned the mainloop load role calls the collective. Inside the collective, one elected lane acquires each write stage and submits the A and B copies against its barrier. There is also a `warp_idx == 0 && lane_predicate` branch near kernel entry. That branch **prefetches the TMA descriptors**. The tile transfers are the two later calls to `copy`. [Hopper role selection and prefetch](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L381-L414) · [Mainloop dispatch](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L598-L639) · [Election](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L315-L325) · [A and B copies](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L370-L387)

The Blackwell SM100 warp-specialized GEMM also dispatches a mainloop load warp. Its collective acquires a stage, obtains the barrier, and then elects one lane **inside** the K-tile loop for the A and B copies. The two implementations place the election at different points while preserving one issuer per copy. These are public CUTLASS implementations. Establishing which path a particular closed-source cuBLAS kernel uses requires inspecting that kernel’s binary. [Blackwell mainloop dispatch](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp#L615-L646) · [Blackwell stage acquisition and copies](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L605-L625)

## Why broadcast the warp index?

For its one-dimensional thread layout, CUTLASS computes `threadIdx.x / 32` and broadcasts lane zero’s value with `__shfl_sync(0xffffffff, value, 0)`. At run time all 32 lanes of a complete warp already have the same quotient. The shuffle makes its common origin explicit to the compiler, so it can treat subsequent producer and consumer role decisions as warp-uniform. Election gives one lane a true predicate and the others a false predicate. [CUTLASS warp-index helper](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/cutlass.h#L124-L143) · [PTX shuffle semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync)

The launch shape matters. In a block with `dim3(48, 2)`, physical warp 1 covers linear thread ranks 32 through 63. Its first 16 lanes have `(x, y) = (32…47, 0)`, and its remaining lanes have `(x, y) = (0…15, 1)`. Both ranks 32 and 48 pass `(threadIdx.x & 31) == 0`. Physical warp 2 starts at `(16, 1)`, so broadcasting its lane zero’s `threadIdx.x / 32` yields 0 even though its warp index is 2. The shuffle faithfully broadcasts the value it was given.

For a general 3D block, derive the warp and lane from CUDA’s x-fastest linear thread rank. On these GPUs a warp has 32 lanes.

```cpp
unsigned rank = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
unsigned warp = rank / warpSize;
unsigned lane = rank % warpSize;
```

If the algorithm needs to broadcast that warp index, use a mask describing the actual participants and an active source lane. In the full-warp example above, the helper is called at a converged point. Every lane named in the election mask must reach the election. A shuffle also requires the named non-exited lanes to reach the same operation with the same mask, and its chosen source must participate. A full mask inside a lane-dependent branch can violate those requirements. For example, if only odd-numbered lanes enter a branch, testing for physical lane zero there drops the copy entirely. A consumer waiting for those bytes could then stall. For an intentional subgroup, use a ballot before divergence to establish its membership, then elect among those lanes with the resulting mask. [PTX election semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync) · [PTX shuffle semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync)

## When a TMA issue turns into a loop

PTX describes which threads execute a copy. At the SASS level, the native load in this example is `UTMALDG.1D` with operands in warp-shared uniform registers (`UR`). The reverse tensor store uses `UTMASTG` and tracks completion through a bulk async-group. The experiment below concerns loads. A kernel can supply a predicate that is true in several lanes, and each lane that reaches the PTX instruction requests a transfer. When the compiler cannot establish that at most one lane issues the copy, it can *peel* the active lanes. Each iteration elects a pending lane, issues one request, removes that lane from the pending set, and branches back if any remain. NVIDIA describes this lowering in its TMA programming guide. [CUDA guide to single-thread TMA issue](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-tma-to-transfer-one-dimensional-arrays)

Here is the issue loop in the `threadIdx.x` version on `sm_90`, with the predicate-update instructions abbreviated. The backward branch targets the election immediately before the load.

```text
0x00b0  @P0 ELECT P1, URZ, PT
0x00c0      UTMALDG.1D [UR4], [UR8]
            ... update the pending-lane predicate P0 ...
0x00f0  @P0 BRA.U.ANY 0xb0
```

With one requesting lane, that lane can complete in one iteration. With multiple requesting lanes, the loop serializes their requests. Seeing a loop in a cubin tells you which paths the binary supports. The runtime predicates determine how often a warp follows the back edge.

## Four predicates, four compilation targets

I kept the tensor map, coordinate, shared-memory destination, and barrier address identical across four kernel entry points. Each contains the same `cp.async.bulk.tensor.1d` global-to-shared load. I compiled each with CUDA 12.8.93 and 13.1.115 for both Hopper (`sm_90`) and Blackwell (`sm_100`). The loop decisions and register counts below matched in all four builds. [Download the CUDA probe]({{ '/assets/code/tma-issuer-probe.cu' | relative_url }})

| Issue predicate | SASS loop around TMA? | Registers per thread |
| --- | --- | ---: |
| `elect_one()` using PTX `elect.sync` | No | 4 |
| Physical `%laneid == 0` | No | 4 |
| `(threadIdx.x & 31) == 0` | Yes | 4 |
| `flags_by_x[threadIdx.x] != 0` | Yes | 8 |

For the elected case, SASS contains an `ELECT`, an exit for the other lanes, and one straight-line TMA issue. For physical lane zero, an `S2R` read of `SR_LANEID` and a comparison select the issuer. The two remaining versions contain an election *inside* the peel loop. The runtime flag can select several lanes even in a one-dimensional block. It serves as a control where preserving per-lane issue semantics matters.

To reproduce one build, run these commands from the directory containing the downloaded source. Change the toolkit on your path and the architecture flag for the other three combinations.

```sh
nvcc -std=c++17 -O3 -arch=sm_90 -cubin -Xptxas=-v tma-issuer-probe.cu -o probe.cubin
cuobjdump --dump-sass probe.cubin
```

This is a disassembly-only probe. It omits tensor-map setup, barrier initialization, and completion waits. The observations describe compiler output. Kernel latency, occupancy, and application speedup require a runnable pipeline and measurements.

## Election and the register budget

Election establishes how many lanes can enter the issue path. Register allocation also depends on where the operands come from. For the uniform operands in the four-way comparison, all builds reported zero spill loads and stores, and none needed an `R2UR` transfer from a general-purpose register to a uniform register. The x-coordinate predicate generated a loop at exactly the same four-register count as the elected case. In a separate CUDA 12.8.93 `sm_90` build, changing the coordinate from `x` to `x + threadIdx.x` made the elected kernel use `R2UR`. Its TMA issue still had no peel loop.

In a full GEMM, descriptors, coordinates, tile iterators, and barrier state can stay live across iterations. Extra general-purpose registers or spills can matter to the producer. CUTLASS’s Hopper cooperative schedule sets producer/consumer register requirements to 40/232 or 24/240 registers per thread depending on register pressure. The schedule uses `setmaxnreg.dec` on the producer side and `setmaxnreg.inc` on the consumer side to redistribute the register budget. The probe’s four or eight registers describe small kernels in isolation. To assess a change in a real kernel, inspect its SASS and assembler resource report together, then measure its effect with the target launch shape. [CUTLASS register budgets](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L147-L151)

## Who accounts for completion?

Once the issuer is chosen, the stage still needs a completion protocol. In the Hopper CUTLASS pipeline above, `producer_acquire` waits until the write stage is free, and its designated leader calls `arrive_and_expect_tx` for the configured transaction byte count. The A and B loads use that stage’s full barrier, which tracks their transferred bytes. Consumers wait for the appropriate phase before reading shared memory and later release the stage for reuse. Adding another expected-byte update around the copies would charge the same transfers twice and could leave consumers waiting. [CUTLASS producer acquisition](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/include/cutlass/pipeline/sm90_pipeline.hpp#L508-L524)

When reading a TMA kernel, I first find the warp assigned to load the tile, then follow its lane predicate to the copy and its stage barrier to the consumer. That path establishes who submits the work and when the tile is safe to read. Disassembly then shows what it costs the compiler to express that choice on a particular target.

[All blog posts]({{ '/blog/' | relative_url }})

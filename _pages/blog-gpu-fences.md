---
layout: single
gpu_article: fences
type: blog-translation
lang: en-US
alternate:
  url: /blog/gpu-fences/zh/
  lang: zh-CN
  label: 中文版
title: "When Is a GPU Tile Ready? Fences from Ampere to Blackwell"
permalink: /blog/gpu-fences/
author_profile: true
excerpt: "Follow one matrix tile through a copy engine, Tensor Cores, and an epilogue warp to see which operation establishes order and which one signals completion."
---

A Blackwell kernel can finish issuing a matrix multiply while its accumulator is still being written. Later, the epilogue can finish issuing a load of that accumulator while the result is still on its way to the thread’s registers. Both consumers need to wait, but they wait for different events. The Tensor Core signals completion of the multiply through a barrier in shared memory. The epilogue thread observes completion of its own load with `tcgen05.wait::ld`.

[Full B300 report](/blog/gpu-fences/report/en/) · [Architecture diagram](#fd-title-evolution) · [Blackwell handoff diagram](#fd-title-handoff) · [SASS experiments](#sass-probes)

{% include gpu-flow.html diagram="reuse" %}

## Who moves the tile, and where does the sum live?

On **Ampere**, each participating lane can issue a `cp.async` copy from global to shared memory. A thread can group its copies and wait for them. If another warp will read the tile, the producers still need to communicate that it is ready. A warp then executes `mma.sync` collectively. Each lane holds a fragment of the accumulator in its registers. [Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)

On **Hopper**, one producer thread can ask the Tensor Memory Accelerator (TMA) to copy an entire tile. A shared-memory barrier tracks the incoming data. Four warps execute `wgmma.mma_async` together as a warpgroup. The accumulator still spans the participating threads’ registers, but WGMMA can keep working while the warpgroup issues more instructions. The warpgroup commits its MMA instructions in groups and waits before reading the accumulated values. Specialized kernels can use `setmaxnreg` to redistribute register capacity between producer and compute warpgroups. [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#tensor-memory-accelerator) · [WGMMA group completion](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group)

On **Blackwell**, a single designated thread can issue `tcgen05.mma` for one CTA, or for a supported pair of CTAs. The Tensor Cores write the accumulator to Tensor Memory (TMEM). Epilogue warps then load it into registers. Blackwell Ultra has **256 KiB of TMEM per SM**. A kernel can assign TMA loads, MMA issue and the epilogue to separate warps. The schedule determines how many warps take each role. In particular, TMEM loads, stores and their waits are warp collectives even when one thread issued the MMA. [Blackwell Ultra architecture](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) · [PTX issue granularity](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity)

{% include fence-diagrams.html diagram="evolution" %}

## What must the consumer observe?

**Memory scope** specifies which threads an ordering operation can cover. For example, when a producer writes shared data and publishes a flag, a release store and a matching acquire load that observes it can make those writes visible to the consumer. Their scopes must cover the communicating threads. A CTA scope works for threads in one block. It is too narrow for a consumer in another block. A scope also does not grant access to a memory region. [PTX memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model)

**Memory proxy** describes *how* memory is accessed. Suppose threads fill operand B using ordinary shared-memory stores, then a Tensor Core operation reads B through the async proxy. The producer threads can publish their writes with `fence.proxy.async.shared::cta` and rendezvous with the issuer at a CTA barrier. The fence orders the generic stores before the async reads. The rendezvous ensures the issuer can proceed after all writers have published their part of B. [PTX proxy fences](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar) · [Shared-memory access by tcgen05](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-smem-access)

**An mbarrier phase** records which generation of a pipeline stage has completed. The ordinary barrier used for a TMA load counts pending arrivals and outstanding transaction bytes. Suppose a stage expects one producer arrival and a 16 KiB input tile. The producer can arrive and register 16,384 expected bytes in the same operation. TMA accounts for those bytes as the transfer completes. The phase advances when both counts reach zero. A consumer waiting on the old phase can then read the tile. Reusing the stage also requires the previous consumers to finish reading it. [TMA completion protocol](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-tma-to-transfer-one-dimensional-arrays) · [mbarrier phase completion](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion)

## Five controls in a Blackwell handoff

Consider a kernel with operand A in TMEM, operand B in shared memory and accumulator D in TMEM. One warp stores A, another thread issues the MMA, and an epilogue warp loads D. Each transition has its own condition.

| PTX operation | What the kernel can rely on |
| --- | --- |
| `tcgen05.wait::st` | Each issuing thread waits for its earlier TMEM stores to complete. Producers can then hand A to the MMA issuer. |
| `tcgen05.fence::before_thread_sync` | A producer orders earlier asynchronous tcgen05 operations before a subsequent synchronization operation, such as its arrival on a barrier. |
| `tcgen05.fence::after_thread_sync` | A consumer orders later asynchronous tcgen05 operations after a preceding synchronization operation, such as a successful wait for the producer. |
| `tcgen05.commit` + mbarrier | The issuer schedules one arrival when its earlier, matching `tcgen05.mma`, `tcgen05.cp` or `tcgen05.shift` work completes. The consumer can wait for the corresponding phase. |
| `tcgen05.wait::ld` | After a warp collectively issues a TMEM load, each thread waits for its own loaded values before reading the destination registers. |

The two `fence::…thread_sync` operations order tensor operations around the signal that connects producer and consumer. For a dependency that requires the result to be complete, the appropriate wait or completion arrival supplies that additional guarantee. The MMA issuer’s commit accounts for a completion **arrival**. A TMA global-to-shared copy accounts for **bytes** on its configured barrier. Even a kernel that uses both mechanisms for the same tile must account for each event in the right phase. [tcgen05 completion mechanisms](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions-implicit) · [PTX cross-thread handoff examples](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-diff-thread)

{% include fence-diagrams.html diagram="handoff" %}

D has two distinct consumers. When the same warp issues consecutive MMAs with the same CTA-group setting, accumulator address and shape, PTX orders the first write to D before the next MMA reads it as C. That pair can accumulate along K without a barrier between every pair of instructions. [PTX pipelined instruction pairs](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions)

An epilogue warp reading D into registers first waits for the MMA completion phase, orders its subsequent TMEM access, and issues `tcgen05.ld`. Its `wait::ld` makes the register values usable. If a different warp will overwrite the same TMEM allocation, the epilogue must communicate when its reads have finished. The allocation can then hold the next accumulator even while the epilogue continues processing the previous tile in registers.

## What appears in machine code?
{: #sass-probes}

I assembled the three **PTX 9.0** programs linked below for Ampere, Hopper and Blackwell Ultra. I inspected the compiled kernels with CUDA tools **13.1.115** and **13.2.86**. Both builds produced the instruction sequences shown here. Each row follows one path through a probe. These are compile-and-disassemble results.

| Target and probe | Selected SASS in issue order |
| --- | --- |
| `sm_80`, copy and consume | `LDGSTS.E.128`, `LDGDEPBAR`, `DEPBAR.LE SB0, 0x0`, then `LDS` |
| `sm_80`, warp MMA | `HMMA.16816.F32` |
| `sm_90a`, TMA tile load | `ELECT`, then `UTMALDG.1D` |
| `sm_90a`, one WGMMA group | `WARPGROUP.ARRIVE`, `HGMMA.64x8x16.F32` using `gsb0`, then `WARPGROUP.DEPBAR.LE gsb0, 0x0` |
| `sm_103a`, MMA or copy, then commit | One function shows `ELECT`, `UTCHMMA`, then `UTCBAR`. A separate function shows `UTCCP.T.S` followed by `UTCBAR`. |
| `sm_103a`, TMEM store, rendezvous and load | `STTM`, `FENCE.VIEW.ASYNC.T`, `BAR.SYNC.DEFER_BLOCKING`, then `LDTM` |

The Hopper WGMMA source explicitly commits a group. Its disassembly expresses the group through the MMA’s `gsb0` operand and the group wait. On Blackwell, `UTCBAR` schedules the completion notification in both the MMA probe and the shared-to-TMEM copy probe. The last probe contains a view fence, a CTA barrier and additional instructions, including `NOP`s. A timing measurement would be needed to assign a cost to this sequence. The comments in each source file give the assembly and disassembly commands. [Ampere PTX]({{ '/assets/code/gpu-fences/ampere.ptx' | relative_url }}) · [Hopper PTX]({{ '/assets/code/gpu-fences/hopper.ptx' | relative_url }}) · [Blackwell PTX]({{ '/assets/code/gpu-fences/blackwell.ptx' | relative_url }})

## How the PTX vocabulary grew

PTX **9.5** documents the following milestones. The PTX version identifies when a spelling entered the language. The target determines where it can execute.

| PTX ISA | Representative additions and target requirements |
| --- | --- |
| 1.4 / 2.0 | `membar.cta` and `membar.gl` covered CTA and device ordering. Version 2.0 added `membar.sys` for `sm_20` and later. |
| 6.0 | The scoped `fence` instruction and formal memory consistency model arrived for `sm_70` and later. |
| 7.0 / 7.5 / 7.8 | 7.0 brought `cp.async` and `mbarrier` on `sm_80`. 7.5 added proxy fences for virtual aliases, with `membar.proxy` on `sm_60+` and `fence.proxy` on `sm_70+`. 7.8 added cluster scope on `sm_90+`. |
| 8.0 / 8.3 / 8.6 | 8.0 added async-proxy fencing, TMA bulk copies and transaction accounting on `sm_90+`, with WGMMA on `sm_90a`. 8.3 added directional fences for tensor-map updates on `sm_90+`. 8.6 added acquire/release and restricted fence forms on `sm_90+`, and introduced the Blackwell tcgen05 family on supported targets such as `sm_100a`. |
| 9.3 / 9.4 / 9.5 | 9.3 added directional fabric-proxy fence forms on `sm_100+`. 9.4 added a restriction for reads of cluster shared memory and acquire/release forms for alias-proxy fences on `sm_90+`. 9.5 added `fence.alias.sync_restrict::read.release.sys` on `sm_90+`. |
{: .fence-lineage}

When reviewing a kernel, pick one actual reuse of storage. Trace the last reader, the next writer and the event between them. In this example, a phase meaning “the MMA has finished writing D” and one meaning “the epilogue has finished reading D” describe different points in the lifetime of the same allocation. Naming those two events is enough to expose an overwrite that otherwise looks correctly fenced. [PTX instruction and target history](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar) · [PTX release notes](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#release-notes)

[All blog posts](/blog/)

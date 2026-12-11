---
layout: single
type: blog
lang: en-US
alternate:
  url: /blog/gpu-fences/report/
  lang: zh-CN
  label: 完整中文版
title: "NVIDIA B300 Fences and Synchronization: A PTX and SASS Reference"
permalink: /blog/gpu-fences/report/en/
author_profile: true
fence_diagrams: true
excerpt: "Trace fences from Ampere to Blackwell Ultra, look up their B300 machine instructions, and follow six handoffs in a Tensor Memory pipeline."
---

A B300 matrix kernel can have three outstanding operations on one tile. A producer warp is writing an operand to Tensor Memory (TMEM), a Tensor Core is accumulating a result, and an epilogue warp is reading an earlier result into registers. Each has a different completion event. This report follows those events from the PTX memory model down to examples of the machine instructions that implement them.

For a shorter introduction, see the [English overview]({{ '/blog/gpu-fences/' | relative_url }}). The [full Chinese report]({{ '/blog/gpu-fences/report/' | relative_url }}) and the <a href="{{ '/assets/reports/b300-fences-report.txt' | relative_url }}" download="b300_fences_report.md">original Markdown download</a> accompany this edition.

<details class="fence-contents" open>
<summary>Report contents</summary>
<ol>
<li><a href="#paths">Identify the two accesses</a></li>
<li><a href="#evolution">Three generations of matrix hardware</a></li>
<li><a href="#instructions">PTX and B300 machine instructions</a></li>
<li><a href="#handoffs">Four cross-thread handoffs</a></li>
<li><a href="#pairs">Thirteen ordered TMEM operand pairs</a></li>
<li><a href="#example">A complete tile transfer and reuse</a></li>
<li><a href="#matrix">Producer–consumer protocol matrix</a></li>
<li><a href="#sources">Sources and reproduction</a></li>
</ol>
</details>

## 1. Identify the two accesses
{: #paths}

Start with the storage that will be read or overwritten. Which operation touches it first? Which thread issues the second operation? If an engine does the work asynchronously, which event tells the second thread it can proceed?

* **Execution order** establishes which operation may be issued next. **Memory order** determines which effects the observer may rely on. A relaxed barrier arrival can communicate progress. Publishing ordinary writes through that signal also requires appropriate memory ordering.
* **Scope** identifies the participating threads. PTX distinguishes CTA (thread block), cluster, GPU and system scope. The synchronizing operations’ scopes must cover their participants. A wider scope does not give a thread an address it can access.
* **Storage** identifies the data at risk. A single matrix operation can read shared memory, write an accumulator to TMEM, then deliver a register fragment to an epilogue. Blackwell Ultra has 256 KiB of TMEM per SM, organized as 128 lanes by 512 columns of 32-bit words.
* **Proxy** identifies the method of access. An ordinary shared store and a Tensor Core’s later read of the same shared address use different proxies. Establishing order between them is a separate step from getting the issuing threads to rendezvous.

The diagram follows the payload, descriptor and completion signal separately. When TMA reads a tensor, its descriptor lookup uses the **tensormap** proxy and the data transfer uses the **async** proxy. The barrier state lives in shared memory. Other PTX rules cover virtual aliases, fabric handles and read-only accesses. [PTX memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model)

{% include fence-diagrams.html diagram="proxies" %}

## 2. From Ampere register fragments to Blackwell TMEM
{: #evolution}

<div class="fence-table" role="region" tabindex="0" aria-label="GPU generation and accumulator comparison" markdown="1">

| Architecture | Who moves the inputs and issues the matrix work? | Where does the accumulator live? |
| --- | --- | --- |
| Ampere, `sm_80` | Participating lanes issue their own `cp.async` copies. A warp executes `mma.sync` collectively. A multistage kernel can overlap copies for the next tile with MMA on the current tile. | Each lane holds a fragment in registers. The issuing thread waits for its copy groups, then threads synchronize if other lanes or warps will consume the tile. |
| Hopper, `sm_90a` | One thread can launch a TMA transfer. A warpgroup of 128 threads issues WGMMA collectively and tracks groups of asynchronous MMAs. | Accumulator fragments remain in the warpgroup’s registers. A specialized kernel can redistribute register capacity between producer and compute warpgroups with `setmaxnreg`. |
| Blackwell Ultra, `sm_103a` | One designated thread can issue a `tcgen05.mma` or `tcgen05.cp` for a supported one- or two-CTA configuration. Separate warps can stage data, issue matrix work and run the epilogue. | The accumulator resides in TMEM. Epilogue warps load it into registers collectively. Issuer count, matrix width and the number of cooperating epilogue warps are distinct quantities. |

</div>

The corresponding disassembly makes the changes in ownership visible. The Ampere probes contain `LDGSTS.E.128`, `LDGDEPBAR` and `DEPBAR.LE` on the copy path, and `HMMA.16816.F32` on the matrix path. Hopper shows `ELECT` with `UTMALDG.1D` for the tile load, and `WARPGROUP.ARRIVE`, `HGMMA.64x8x16.F32` and `WARPGROUP.DEPBAR.LE` for matrix work. Blackwell shows `ELECT`, `UTCHMMA` and `UTCBAR` in the MMA probe, and `UTCCP.T.S` followed by `UTCBAR` in a separate copy probe. Select a generation to follow its data path.

{% include fence-diagrams.html diagram="evolution" %}

PTX language versions and GPU targets evolve independently. For example, the following read-restricted alias fence first appears in PTX 9.5 even though its minimum target is `sm_90`. [PTX fence version and target notes](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)

<div class="fence-table" role="region" tabindex="0" aria-label="PTX ISA and target history" markdown="1">

| PTX ISA | What was added | Representative target |
| --- | --- | --- |
| 1.4 / 2.0 | `membar.cta` and `membar.gl`, followed by `membar.sys`. | CTA/device forms across targets, system form on `sm_20+`. |
| 6.0 | Scoped `fence.sc` and `fence.acq_rel` and the formal memory consistency model. | `sm_70+`. |
| 7.0 / 7.5 / 7.8 | Asynchronous copy groups and mbarriers, then alias-proxy fences, then cluster scope and cluster barriers. | `cp.async` on `sm_80+`, `membar.proxy` on `sm_60+`, `fence.proxy` on `sm_70+`, cluster scope on `sm_90+`. |
| 8.0 / 8.3 | Bulk tensor copies, mbarrier transaction counts, async-proxy and mbarrier-init fences, followed by tensor-map update and publication instructions. | `sm_90+` for TMA and directional tensor-map fences. WGMMA uses `sm_90a`. |
| 8.6–9.0 | Fifth-generation Tensor Core operations and their completion mechanisms. Generic fences gained separate acquire/release and restricted operations. PTX 8.8 introduced `sm_103a` and family targets including `sm_100f` and `sm_103f`. | tcgen05 on supported Blackwell targets, including `sm_100a` and `sm_103a`. Many restricted generic fences also support `sm_90+`. |
| 9.3 / 9.4 | Fabric-proxy alias fences, then scoped alias forms and a read restriction for cluster shared memory. A separate tcgen05 commit variant can signal completion of MMA reads of shared operand A. | Fabric forms require `sm_100+`. The two generic fence extensions support `sm_90+`. The restricted MMA commit requires an eligible newer target such as `sm_107f`. |
| 9.5 | `fence.alias.sync_restrict::read.release.sys` for system-scope release of earlier reads through virtual aliases. | `sm_90+`. |

</div>

## 3. Read PTX fences in a B300 disassembly
{: #instructions}

The original report used **CUDA 13.2, ptxas 13.2.86** targeting **`sm_103a`**, followed by `nvdisasm -c -hex`. The tables give representative sequences from that report. The same PTX can lower differently depending on the compiler, surrounding operations and live dependencies. Instruction counts and scoreboard assignments describe the selected compilation. Source-level ordering and completion requirements follow the PTX specification.

### Generic memory, scope and restricted fences

<div class="fence-table" role="region" tabindex="0" aria-label="Scoped thread fences and machine instructions" markdown="1">

| PTX form | Representative B300 instructions | What is ordered |
| --- | --- | --- |
| `fence.release.cta`, `fence.acq_rel.cta`, `fence.acquire.cta` | Release/acq-rel show `MEMBAR.ALL.CTA`. The isolated acquire shows `NOP`. | Ordinary accesses within CTA scope, with the direction supplied by the qualifier. |
| `fence.release.{cluster,gpu}` | `MEMBAR.ALL.GPU`, `ERRBAR`, `CGAERRBAR` | Prior accesses on the release side of the communication. |
| `fence.acquire.{cluster,gpu}` | `CCTL.IVALL` with scoreboard waits | Accesses after the acquire. The scoped acq-rel probe combines the release sequence and cache control. |
| `fence.{release,acquire,acq_rel}.sys` | System release uses `MEMBAR.ALL.SYS` and error-barrier instructions. Acquire shows `CCTL.IVALL`. | System-scope communication on supported memory. |
| `fence.sc` and legacy `membar` | `MEMBAR.SC.CTA`, `.GPU` or `.SYS`, with additional cache/error-barrier instructions for wider forms | Strong fence ordering. On `sm_70+`, legacy `membar` is equivalent to a corresponding scoped `fence.sc`. |
| `fence.release.sync_restrict::shared::cta.cluster` | `MEMBAR.ALL.CTA`, `FENCE.VIEW.ASYNC.S` | Publish earlier accesses to local shared memory for a cluster handoff. |
| `fence.acquire.sync_restrict::shared::cluster.cluster` | `NOP` in the isolated probe | Order later accesses to cluster shared memory. Global memory falls outside this restriction. |
| `fence.mbarrier_init.release.cluster` | No distinct fence mnemonic in the reported initialization sequence | Publish mbarrier initialization before another CTA uses the object. |

</div>

A concrete choice follows from the last three rows. If a neighboring CTA pulls data from the producer’s shared allocation, the producer can release the local shared-memory writes before signaling, and the consumer can acquire cluster shared memory after observing the signal. If the payload includes global-memory writes, that narrower pair only covers the shared part.

### Cross-proxy fences and tensor-map operands

<div class="fence-table" role="region" tabindex="0" aria-label="Proxy fences and tensor-map operands" markdown="1">

| PTX form or operand | B300 observation | Purpose |
| --- | --- | --- |
| `fence.proxy.async` | `MEMBAR.ALL.GPU`, `FENCE.VIEW.ASYNC.S` | Order generic/async accesses across the applicable state spaces. |
| `fence.proxy.async.shared::cta` / `.shared::cluster` | `MEMBAR.ALL.CTA` / `MEMBAR.ALL.GPU`, each followed by `FENCE.VIEW.ASYNC.S` | Shared-memory proxy handoff. The state-space qualifier identifies which accesses are covered. Thread synchronization is a separate part of the protocol. |
| `fence.proxy.async.global` | `FENCE.VIEW.ASYNC.G` | Order generic/async accesses to global memory. |
| `fence.proxy.async::generic` with restricted cluster release/acquire | Release shows `MEMBAR.ALL.CTA` and `FENCE.VIEW.ASYNC.S`. The isolated acquire shows `NOP`. | Directional handoff for the specified local or cluster shared-memory accesses. The later read-only restriction has narrower, non-cumulative semantics. |
| `fence.proxy.tensormap::generic.release.scope` | `MEMBAR.ALL.GPU`, `ERRBAR`, `CGAERRBAR` in the release probe | Publish descriptor changes made through the generic proxy. |
| `fence.proxy.tensormap::generic.acquire.scope [addr], 128` | `DEPBAR`, `CCTL.E.C.LDCU.IV.DEEP`, `UTMACCTL.IV`, `UTMACMDFLUSH` | Acquire the descriptor at the supplied address and size before an operation uses it through the tensormap proxy. |
| `tensormap.cp_fenceproxy… [dst], [src], 128` | `LDS` and `ATOMG.E.EXCH.STRONG.GPU` for the GPU-scope example | A warp copies an updated 128-byte descriptor from shared to global memory and releases the update. A consumer on another thread must also establish the publication handoff. |
| `fence.proxy.alias` | Reported alternatives include `MEMBAR.SC.GPU` or a system-scope sequence with `CCTL.IVALL`. | Order accesses through different virtual mappings to the same underlying location. |
| Directional fabric alias, scoped alias, and read-only release forms | PTX 9.3–9.5 specification entries | Establish the specified direction, scope and access set. These later forms are listed separately from the CUDA 13.2 disassemblies. |

</div>

### Execution barriers and tensor controls

<div class="fence-table" role="region" tabindex="0" aria-label="Barrier and tensor completion instructions" markdown="1">

| PTX form | B300 observation | What to check at the consumer |
| --- | --- | --- |
| `bar.sync` | `BAR.SYNC.DEFER_BLOCKING` | Participating CTA threads reached the barrier. Separate async operations must meet their own completion rules. |
| `mbarrier.arrive` / `mbarrier.try_wait.parity` | `SYNCS.ARRIVE.TRANS64…` / `SYNCS.PHASECHK.TRANS64.TRYWAIT`. Cluster release/acquire can add memory or cache instructions. | A **successful** wait for the intended phase. The wait addresses a barrier in the waiting CTA’s shared memory. For an ordinary TMA barrier, pending arrivals and outstanding transaction bytes must both reach zero. |
| `barrier.cluster.arrive` / `barrier.cluster.wait` | `UCGABAR_ARV` / `UCGABAR_WAIT` and associated ordering instructions | CTAs in the cluster reach the rendezvous. Arrive permits relaxed or release semantics. Wait uses acquire semantics. |
| `tcgen05.fence::before_thread_sync` / `::after_thread_sync` | No distinct fence mnemonic in the report’s examples. Scheduling instructions can still appear. | Earlier or later asynchronous tensor operations stay on the required side of the inter-thread signal. |
| `tcgen05.wait::st.sync.aligned` | `FENCE.VIEW.ASYNC.T` after `STTM` in the store probe | Earlier TMEM stores by the issuing thread have completed. The warp executes the aligned wait collectively. |
| `tcgen05.wait::ld.sync.aligned` | `LDTM` sets a write scoreboard. A subsequent instruction can wait on it. | Earlier TMEM loads by the issuing thread have completed, including the reads that must finish before the storage is reused. |
| `tcgen05.commit…mbarrier::arrive::one [bar]` | `UTCBAR`, with two-CTA or multicast variants for the corresponding forms | One arrival on the selected mbarrier when the issuer’s prior matching MMA/copy/shift work completes. No TMA byte count is added by this commit. |

</div>

In the report’s scoreboard notation, `WR=SBx` assigns a dependency slot and `WAIT=SBx` waits for it. The slot number can change when an instruction moves. A `NOP` bearing a wait can enforce a real dependency. See the three small compile-only examples for sequences also checked with CUDA 13.1.115 and 13.2.86. [Ampere source]({{ '/assets/code/gpu-fences/ampere.ptx' | relative_url }}) · [Hopper source]({{ '/assets/code/gpu-fences/hopper.ptx' | relative_url }}) · [Blackwell source]({{ '/assets/code/gpu-fences/blackwell.ptx' | relative_url }})

## 4. Four patterns for handing tensor work to another thread
{: #handoffs}

The two thread-sync fences attach tensor work to an intervening execution-order event. On the producer side, `before_thread_sync` keeps preceding asynchronous tensor work before the signal. On the consumer side, `after_thread_sync` orders subsequent tensor work after the observed signal. Whether the producer must also **finish** its operation depends on the operand pair and issuing warps.

<div class="fence-table" role="region" tabindex="0" aria-label="Four tensor handoff patterns" markdown="1">

| Producer and consumer | Producer side | Consumer side |
| --- | --- | --- |
| Different lanes of the same warp, with a listed pipelined pair such as copy to MMA operand A | Issue the copy and establish inter-thread execution order. PTX shows a participating-warp rendezvous for this case. | Execute the matching synchronization before MMA. The eligible operand pair permits issue before the copy has fully drained. |
| A TMEM store or load in one warp hands the location to MMA/copy in another | `wait::st` for stores or `wait::ld` for loads, then `before_thread_sync` and a relaxed arrival. | Successfully wait for that phase, execute `after_thread_sync`, then issue the dependent operation. |
| MMA/copy/shift writes a result that a thread will load or overwrite | Issue a matching `tcgen05.commit` against a completion barrier. The commit includes the ordering needed for the tracked operations before its arrival. | Wait successfully, execute `after_thread_sync`, then issue the TMEM access. |
| A third thread receives a forwarded completion | First issuer commits to barrier 1. The relay waits for it, executes `after_thread_sync`, then `before_thread_sync` before arriving at barrier 2. | The final consumer waits for barrier 2 and executes `after_thread_sync` before its dependent tensor operation. |

</div>

The relay matters when the warp that observes one stage’s completion also controls permission to reuse another stage. The arrival count on each barrier describes its own set of signalers. [PTX inter-thread synchronization](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-inter-thread-sync) · [Canonical cross-thread examples](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-diff-thread)

## 5. Match the operand before relying on same-warp pipelining
{: #pairs}

PTX lists specific pairs of asynchronous instructions from the **same warp** whose accesses to particular TMEM operands are ordered. The entries below use `N` for the CTA-group setting, C for the accumulator read by an MMA and D for its output. RAW is read-after-write, WAR is write-after-read, and WAW is write-after-write.

<div class="fence-table" role="region" tabindex="0" aria-label="Thirteen ordered TMEM operand pairs" markdown="1">

| First TMEM access | Following TMEM access | Required match |
| --- | --- | --- |
| MMA reads A or metadata | MMA writes D (WAR) | Same `N` |
| MMA reads A or metadata | Copy writes (WAR) | Same `N` |
| MMA reads A or metadata | Shift writes (WAR) | Same `N` |
| MMA reads C | MMA writes D (WAR) | Same `N`, accumulator address and shape |
| MMA writes D | MMA reads C (RAW) | Same `N`, accumulator address and shape |
| MMA writes D | MMA writes D (WAW) | Same `N`, accumulator address and shape |
| Copy writes, shape other than `.4x256b` | MMA reads A or metadata (RAW) | Same `N` and address |
| `cp.4x256b` writes | MMA reads A or metadata (RAW) | Same `N` |
| Shift writes | MMA reads A or metadata (RAW) | Same `N` |
| Shift reads/writes | `cp.4x256b` writes (WAR/WAW) | Same `N`. The 9.5 list prints an extra `mma.` in the second mnemonic. |
| `tcgen05.st` writes | `tcgen05.ld` reads (RAW) | Same warp |
| `tcgen05.st` writes | `tcgen05.st` writes (WAW) | Same warp |
| `tcgen05.ld` reads | `tcgen05.st` writes (WAR) | Same warp |

</div>

A K-loop commonly uses the fifth row. The first MMA writes D and the next reads that accumulator as C. If the next MMA instead reads the same location as **A**, the dependency falls outside that row and requires explicit completion. The table also concerns **TMEM**. The shared-memory reads of `tcgen05.mma` and `tcgen05.cp` use the async proxy and follow their own ordering rules. [PTX pipelined pairs](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions) · [Shared-memory accesses](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-smem-access)

Three additional rules cover common code outside the table. First, a same-thread commit tracks prior `mma`, `cp` or `shift` with matching CTA-group size. Second, the corresponding `wait::ld` or `wait::st` tracks earlier loads or stores by that thread. Third, a **true register dependency** from `tcgen05.ld` to an instruction using its result is respected directly. That last rule does not establish a memory-reuse signal for another writer. Before freeing TMEM columns, account for all outstanding operations using them and synchronize with the warp that will deallocate them. [Completion pairings](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions-implicit) · [Register dependencies](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-reg-dependency-same-thread)

## 6. A complete tile transfer and reuse
{: #example}

Consider `D = A × B` in one CTA. A producer warp P writes A into TMEM. Writer threads place B in shared memory. A designated thread M issues the MMA and its commit. Epilogue warps E load D back into registers. The three shared-memory barriers have independent phases. **Ready** counts the producers signaling that A is available. **Full** expects one MMA-completion arrival. **Empty** counts the epilogue readers releasing D.

{% include fence-diagrams.html diagram="handoff" %}

<div class="fence-table" role="region" tabindex="0" aria-label="Six steps in one tile handoff" markdown="1">

| Step | Handoff | Why it is safe to proceed |
| --- | --- | --- |
| 1. Publish B | Each writer stores its part of B, executes `fence.proxy.async.shared::cta`, and joins the CTA rendezvous. | B’s generic writes are ordered for the subsequent async read. M learns that all writers have published. |
| 2. Store A | P executes the collective `tcgen05.st` followed by `wait::st`. | The TMEM store has completed before P offers A to another warp. |
| 3. Hand A to M | P executes `before_thread_sync` and arrives on **ready**. M waits for that phase and executes `after_thread_sync`. | The signal connects the completed A stores to M’s use of A. |
| 4. Finish MMA | M issues MMA and a same-group commit to **full**. E waits for the expected phase, then executes `after_thread_sync`. | The Tensor Core’s completion arrival tells E that D can be read. |
| 5. Read D | E executes the collective `tcgen05.ld` followed by `wait::ld`. | E has finished reading the TMEM allocation and can work on its register values. |
| 6. Release D | E executes `before_thread_sync` and arrives on **empty**. M waits for that phase and executes `after_thread_sync`. | M can overwrite D for the next tile while E continues processing the earlier values in registers. |

</div>

**Full** and **empty** answer different questions about D. Combining them into a single “done” flag risks starting the next matrix multiply while the epilogue is still reading the previous accumulator.

## 7. Select a protocol for the producer and consumer
{: #matrix}

<div class="fence-table" role="region" tabindex="0" aria-label="Producer and consumer protocol matrix" markdown="1">

| Producer → consumer | Storage and scope | Protocol for this handoff |
| --- | --- | --- |
| Ordinary writes → ordinary reads in a CTA | Shared memory, CTA | A convergently reached CTA barrier with matching participation, or release arrival and successful acquire wait on the same mbarrier phase. |
| Cluster push → destination CTA | Distributed shared memory | The weak `st.async` issues a remote store with `mbarrier::complete_tx::bytes`. Set the expected byte count and supply each required arrival separately. After a successful relaxed wait, acquire the cluster shared-memory accesses before reading the payload. |
| Cluster pull → neighboring CTA | Producer’s shared allocation, cluster | Release the local shared writes, send a relaxed signal, observe it, then acquire cluster shared memory before the remote read. |
| Ordinary global stores → another CTA | Global memory, GPU | Bring the writers’ stores into the publishing thread’s scope with appropriate synchronization. Release a flag at GPU scope. At the consumer, acquire the publication, then synchronize its participating readers. |
| Ordinary shared stores → TMA store or tensor operand read | Shared memory, CTA | Publish each writer’s data with the shared async-proxy fence. Rendezvous with the issuer. |
| Descriptor writer → TMA issuer | Global tensor map | Release the descriptor update, communicate that publication to the consumer, acquire the descriptor address and size, then submit the transfer. |
| TMEM store → MMA | TMEM, CTA | Use `wait::st` for the producer’s conflicting store. For a cross-warp handoff, order the publisher and consumer around their shared synchronization event. |
| TMA load → ordinary reader | Shared-memory destination | Register the expected bytes and arrivals, then wait successfully with the synchronization semantics needed by the consumer. Bulk-copy completion provides the specified async-to-generic visibility. |
| MMA/copy → epilogue | TMEM | Commit to **full**, observe the phase, execute the after fence and load. Before signaling reuse, wait for outstanding epilogue reads. |
| TMA load → MMA | Shared-memory input | Observe the TMA completion phase, order the MMA after that synchronization, then issue it. Keep the stage live until the matrix consumer has finished with it. |
| Tensor copy or MMA → another MMA | TMEM | Use the exact operand-pair rule for eligible same-warp accesses. For conflicting, non-pipelined accesses, signal completion of the earlier instruction before reusing or reading the result. |

</div>

## 8. Sources and reproduction
{: #sources}

The technical tables adapt the supplied B300 report. Its SASS record uses CUDA 13.2.86 targeting `sm_103a`. The original also reports comparisons with `sm_100a`. The three downloadable probes in section 3 reproduce selected paths independently. The tables identify newer PTX features separately where the source report provides specification coverage only.

* NVIDIA’s [PTX ISA 9.5 memory model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model), [fence instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar), and [tensor-map publication instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-tensormap-cp-fenceproxy) define the memory and proxy ordering contracts.
* The [tcgen05 memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model) and [issue granularity table](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity) specify operand pairing, completion and thread participation. NVIDIA’s [Blackwell Ultra architecture article](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) describes the TMEM capacity and two-CTA capability.
* The original report credits the GPIDL UTC instruction descriptions (§§6–12) for its scoreboard interpretation, Yifan Yang’s discussion for the distinction between memory ordering and execution ordering, and the Feishu `tcgen05-sync` example for the illustrated handoff. [GPU Memory Consistency Model, Yifan Yang](https://yang-yifan.github.io/blogs/memory_model/memory_model.html)

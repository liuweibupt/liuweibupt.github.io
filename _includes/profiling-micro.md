{% assign zh = false %}
{% if page.lang == "zh-CN" %}{% assign zh = true %}{% endif %}

### {% if zh %}一次读取要等多少个周期？{% else %}How many cycles does a dependent read take?{% endif %}
{: #memory-cycles}

{% if zh %}
先沿一条随机地址链读，再逐步扩大工作集。只要下一次读取必须等这次返回，就能在曲线上看到缓存装不下时的台阶。**横向看同一张卡的各层差距，纵向先核对测试方法。** 以下都是论文的周期数。Global 一列记录各自的片外访问测试，破折号表示该实验未给出可比读数。
{% else %}
Follow one random address chain and grow the working set. With each address dependent on the last result, cache capacity limits show up as steps in the curve. **Compare levels within a row first. Check the test method before comparing rows.** All figures below are published cycle counts. Global refers to the study’s off-chip access test. A dash marks an unreported measurement.
{% endif %}

| GPU | L1 | {% if zh %}共享内存{% else %}Shared{% endif %} | L2 | Global | {% if zh %}来源{% else %}Source{% endif %} |
| --- | ---: | ---: | ---: | ---: | --- |
| V100 | 28 | 19 | 193 | 375 | [Jia 2018](https://arxiv.org/pdf/1804.06826#page=22) |
| T4 | 32 | 19 | 188 | 296 | [Jia 2019](https://arxiv.org/pdf/1903.07486#page=18) |
| A100 PCIe | 33.0 | 29.0 | 202.8–408 | 566 | [Luo 2025](https://arxiv.org/pdf/2501.12084v2#page=7) |
| RTX 4090 | 32.0 | 30.1 | 273.0 | 571 | [Luo 2025](https://arxiv.org/pdf/2501.12084v2#page=7) |
| H800 PCIe | 32.0 | 29.0 | 264.5–502 | 656 | [Luo 2025](https://arxiv.org/pdf/2501.12084v2#page=7) |
| H100 | 41.1 | 29.0 | 276.2 | — | [Thürmer 2026](https://arxiv.org/pdf/2611.05104v1#page=32) |
| B300 | 34.1 | 28.6 | 276.8 | — | [Thürmer 2026](https://arxiv.org/pdf/2611.05104v1#page=32) |

{% if zh %}
为什么 H800 的 L2 是一段范围？[逐次读取计时](https://arxiv.org/pdf/2501.12084v2#page=8)看到了两组命中，近分区约 **258.0** 周期，远分区约 **414.1** 周期。若你的 kernel 频繁访问远端分区，只用平均命中率会漏掉这部分代价。
{% else %}
Why a range for H800 L2? [Timing individual loads](https://arxiv.org/pdf/2501.12084v2#page=8) revealed two groups of hits, about **258.0** cycles in the near partition and **414.1** in the far one. A hit rate alone misses the cost of favoring the far partition.
{% endif %}

<details class="pr-detail" markdown="1">
<summary>{% if zh %}同一张卡有几组延迟，应该选哪一组？{% else %}Which latency should I use when the same GPU has several?{% endif %}</summary>

{% if zh %}
[Jia 的两代对照](https://arxiv.org/pdf/1903.07486#page=22)测的是无冲突共享内存访问。V100 和 T4 的 Global 数值对应 L2 未命中、TLB 命中的情形。Luo 2025 的缓存测试用随机步幅，共享内存则固定为 4 字节步幅。Thürmer 等人沿用后一套程序补测了 H100 和 B300。

下面保留另一组文献数值，方便复查旧模型。前三行来自 [Luo 2024 表 IV](https://arxiv.org/pdf/2402.13499v1#page=6)。末行来自 [Abdelkhalik 等人的 A100 表 IV](https://arxiv.org/pdf/2208.11174#page=6)，作者在 Global 测试中旁路缓存。
{% else %}
[Jia’s comparison](https://arxiv.org/pdf/1903.07486#page=22) uses conflict-free shared memory. For V100 and T4, Global corresponds to an L2 miss with a TLB hit. Luo 2025 uses random strides for caches and a fixed four-byte stride for shared memory. Thürmer et al. reused the Luo suite on H100 and B300.

To reproduce older models, use the matching measurements. The first three rows below come from [Luo 2024, Table IV](https://arxiv.org/pdf/2402.13499v1#page=6). [Abdelkhalik et al., Table IV](https://arxiv.org/pdf/2208.11174#page=6) report the last row and describe bypassing caches for their Global test.
{% endif %}

| GPU | L1 | {% if zh %}共享内存{% else %}Shared{% endif %} | L2 | Global |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 · 2024 | 43.4 | 30.1 | 273.0 | 541.5 |
| A100 PCIe · 2024 | 37.9 | 29.0 | 261.5 | 466.3 |
| H800 PCIe · 2024 | 40.7 | 29.0 | 263.0 | 478.8 |
| A100 · 2022 | 33 | {% if zh %}读 23 / 写 19{% else %}23 load / 19 store{% endif %} | 200 | 290 |

{% if zh %}
- **按测试配对。** Luo 2025 在 RTX 4090 的正文写约 284.8 周期，主表采用论文表 3 的 273.0。文中实测的 272.34 与之接近。要确定命中比例，还要把预热与计时段分开计数。
- **分开估算命中和未命中。** 同一篇论文的表 4 里，A100 近端和远端命中分别为 208.0、356.6 周期，未命中为 474.9、622.7。H800 对应的两组未命中为 555.5、743.7。这个逐次计时实验和上表的整链平均值口径不同。
- **没有测过的型号留空。** A800、H200、RTX PRO 5000 / 6000 与 B200 没有出现在上面同一组读延迟测试中。若要用这些设备做预测，应在目标机器重测。尤其不要把 H800 的周期数套给 H100 或 H200。
{% else %}
- **Match the test.** For RTX 4090 L2, Luo 2025 mentions about 284.8 cycles in the text. The main table uses 273.0 from Table 3. The local 272.34 is close. Establishing a hit rate still requires separating counter collection for warmup and the timed pass.
- **Separate hits from misses.** In Table 4, near and far A100 hits cost 208.0 and 356.6 cycles. Misses cost 474.9 and 622.7. H800 near and far misses cost 555.5 and 743.7. These are per-access measurements, while the main table includes averages over entire chains.
- **Measure missing models.** The studies above give no comparable point for A800, H200, RTX PRO 5000 / 6000 or B200. Rerun the probe on the target device. In particular, substituting H800 timings for H100 or H200 would hide differences.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}A100 指令的 4 周期和每周期 64 个结果能同时成立吗？{% else %}How can A100 take four cycles and produce 64 results per cycle?{% endif %}</summary>

{% if zh %}
可以。依赖链要等结果才能继续，许多独立指令则能同时填满流水线。[A100 微基准表 II、V](https://arxiv.org/pdf/2208.11174#page=5)报告每条指令的平均周期数（CPI）。最后一列取自 [CUDA 吞吐表的 CC 8.0 栏](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#arithmetic-instructions)，单位是每 SM 每周期的标量结果。一次 FMA 给出一个结果，计为两次浮点运算。
{% else %}
A dependent chain must wait for each result. Independent operations can fill a pipeline. The first timing columns give cycles per instruction (CPI) from [A100 microbenchmarks, Tables II and V](https://arxiv.org/pdf/2208.11174#page=5). The last column uses scalar results per SM per clock from [CUDA’s CC 8.0 column](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#arithmetic-instructions). One FMA produces one result and counts as two floating-point operations.
{% endif %}

| PTX | {% if zh %}依赖链 CPI{% else %}Dependent CPI{% endif %} | {% if zh %}独立 CPI{% else %}Independent CPI{% endif %} | {% if zh %}结果/周期/SM{% else %}Results/clock/SM{% endif %} |
| --- | ---: | ---: | ---: |
| `mad.rn.f32` → FFMA | 4 | 2 | 64 |
| `add.u32` | 4 | 2 | 64 |
| `add.f32` | — | 2 | 64 |
| `mul.rn.f32` | — | 2 | 64 |

{% if zh %}
粗估时，共享内存无冲突约 20–30 周期、L1 命中约 28–40 周期、L2 和显存访问可达数百周期。常见的 L2 约 200、显存 400–800 只是起点。寄存器操作数是否就绪取决于生产指令，不能统一记成 0–1 周期。共享内存也要说明按 bank、warp 还是整个 SM 计带宽，孤立的 32 B/周期无法直接套用。

[DrGPU](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=3) 对未合并访问的每笔额外事务计入约 2 周期的发射代价。换 GPU 时，可以固定数据量，改变线程访问步幅，再一起检查事务数和执行时间。
{% else %}
For a first estimate, conflict-free shared memory often costs 20–30 cycles and L1 hits around 28–40. Rough starting values of 200 for L2 and 400–800 for device memory vary widely. A register operand becomes ready according to its producer, so a fixed 0–1 cycle entry would mislead. A shared-memory figure of 32 B/clock also needs a scope such as bank, warp or SM.

[DrGPU](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=3) charges about two extra issue cycles per additional transaction in its coalescing model. To recalibrate, keep the byte count fixed, vary the stride across threads and check transactions alongside runtime.
{% endif %}

</details>

### {% if zh %}Tensor Core 跑得快，为什么整步没快那么多？{% else %}How much of a Tensor Core gain reaches the full step?{% endif %}
{: #tensor-data}

{% if zh %}
以 B200 为例。若问题是「结果何时可用」，查依赖链延迟。若问题是「每秒能做多少次乘加」，查持续吞吐。若问题是「训练快了多少」，看相同模型、批量和精度下的样本数或 token 数。三种测量的分母各不相同。
{% else %}
On B200, use a dependency chain to ask when a result becomes available. Use sustained throughput to count how many multiply-adds finish per second. For training, compare samples or tokens per second with the same model, batch size and precision. Each question needs a different measurement.
{% endif %}

<details class="pr-detail" markdown="1">
<summary>{% if zh %}从 Volta 到 Blackwell，哪些变化影响算子选择？{% else %}From Volta to Blackwell, what changes kernel selection?{% endif %}</summary>

| {% if zh %}代表架构{% else %}Architecture{% endif %} | {% if zh %}第几代{% else %}Generation{% endif %} | TC/SM | {% if zh %}新增或常用路径{% else %}Selected paths{% endif %} |
| --- | ---: | ---: | --- |
| [Volta](https://arxiv.org/abs/1804.06826) | 1 | 8 | FP16 · 4 × 4 × 4 |
| [Turing](https://arxiv.org/abs/1903.07486) | 2 | 8 | INT8 / INT4 / binary |
| [Ampere A100](https://arxiv.org/abs/2208.11174) | 3 | 4 | TF32 / BF16 / FP64 · {% if zh %}结构稀疏{% else %}structured sparsity{% endif %} |
| [Ada](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=13) | 4 | 4 | FP8 |
| [Hopper](https://arxiv.org/pdf/2501.12084v2#page=28) | 4 | 4 | FP8 · `wgmma` · Transformer Engine |
| [Blackwell Ultra](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) | 5 | 4 | FP6 / FP4 · `tcgen05` · TMEM |

{% if zh %}
[Hopper 实验](https://arxiv.org/pdf/2501.12084v2#page=28)中，大规模计算的 FP8 吞吐接近 FP16 的两倍。小规模时，格式转换会吃掉部分收益。异步矩阵指令 `wgmma` 让计算和搬运更容易重叠。另一条指令路径 DPX 在论文的 16 位整数动态规划应用中达到 4.75 倍加速。

**一次搬得慢，整步却更快。** [H800 的 TMA 计时](https://arxiv.org/pdf/2501.12084v2#page=10)含异步指令发射和屏障等待，比普通读取多约 170 周期。但把搬运与计算重叠后，[FP16 矩阵乘的图 5](https://arxiv.org/pdf/2501.12084v2#page=13)在矩阵阶数超过 7,000 时，吞吐从约 450 提升到 600 TFLOP/s，约为 1.33 倍。作者在结论中概括为 1.5 倍。估算自己的收益时，要匹配矩阵大小和流水线配置。

**跨 SM 也要算搬运。** 在 [H800 的双块集群实验](https://arxiv.org/pdf/2501.12084v2#page=21)中，直接读本地共享内存花 29 周期，走分布式共享内存（DSM）接口读本地花 33，读另一 SM 花 181。若改为先写全局内存、再由另一 SM 读回，一写一读共 1,110 周期。
{% else %}
In the [Hopper study](https://arxiv.org/pdf/2501.12084v2#page=28), FP8 reached nearly twice the FP16 throughput at scale. Format conversion eroded gains on smaller problems. Asynchronous `wgmma` lets computation overlap with transfers. A separate 16-bit integer dynamic programming application saw 4.75× with DPX.

**A costlier transfer can still speed up the step.** [The H800 TMA timing](https://arxiv.org/pdf/2501.12084v2#page=10) included asynchronous issue and barrier waits. It took about 170 cycles more than a regular load. With transfers overlapped, [Figure 5 for FP16 matrix multiply](https://arxiv.org/pdf/2501.12084v2#page=13) reports about 600 versus 450 TFLOP/s above dimension 7,000, or 1.33×. The authors summarize the speedup as 1.5× in the conclusion. Match the matrix size and pipeline when projecting gains.

**Include transfers between SMs.** In [H800 tests with a two-block cluster](https://arxiv.org/pdf/2501.12084v2#page=21), reading local shared memory directly took 29 cycles. The distributed shared memory (DSM) interface took 33 for a local read and 181 to read another SM. A store and a load through global memory took 1,110 cycles together.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}指令级 · 换 tile 或累加精度，延迟和吞吐怎么变？{% else %}Instructions · what changes with tile shape and accumulator precision?{% endif %}</summary>

{% if zh %}
[Jarmusch 等人表 V](https://arxiv.org/pdf/2512.02189v3#page=7)让后一次矩阵乘加依赖前一次的累加结果。下表是论文报告的 FP16 单指令延迟（SI-LAT），单位为周期。**只有第一行的矩阵形状相同。** 横向比较其他行时，运算量也变了。
{% else %}
[Jarmusch et al., Table V](https://arxiv.org/pdf/2512.02189v3#page=7) chain matrix multiply-adds through the accumulator. These are their FP16 single-instruction timings (SI-LAT) in cycles. **Only the first row matches tile shapes.** Each other pair does a different amount of arithmetic.
{% endif %}

| Hopper · `wgmma` | {% if zh %}周期{% else %}Cycles{% endif %} | B200 · `tcgen05.mma` | {% if zh %}周期{% else %}Cycles{% endif %} |
| --- | ---: | --- | ---: |
| 64 × 64 × 16 | 32.0 | 64 × 64 × 16 | 11.0 |
| 64 × 128 × 16 | 64.0 | 128 × 128 × 16 | 11.3 |
| 64 × 256 × 16 | 128.0 | 256 × 256 × 16 | 11.4 |

{% if zh %}
Hopper 的 `wgmma` 由 4 个 warp 协作。表 V 将 Blackwell 一栏标作 warp 级，但按 [PTX 发射语义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma)，一个线程就能发起整个 `tcgen05.mma`，操作可涉及一个 CTA 或一对 CTA。读代码时要分开发射者、参与计算的资源和结果就绪时刻。

再看[表 VI](https://arxiv.org/pdf/2512.02189v3#page=7)。FP16 输入换用 FP32 累加，报告的延迟只增加 0.3 周期，吞吐却减半。浮点吞吐用 **TFLOP/s**，整数用 **TOPS**。
{% else %}
Four warps cooperate on Hopper `wgmma`. Table V describes the Blackwell case as warp-level. Under [PTX issue semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma), a single thread can initiate the whole `tcgen05.mma` for one CTA or a CTA pair. Distinguish who issues the instruction, which resources participate and when the result becomes available.

In [Table VI](https://arxiv.org/pdf/2512.02189v3#page=7), switching the accumulator to FP32 for FP16 inputs adds just 0.3 cycles while halving the reported throughput. Rates are **TFLOP/s** for floating point and **TOPS** for integers.
{% endif %}

| {% if zh %}输入 A/B{% else %}Input A/B{% endif %} | {% if zh %}累加 C/D{% else %}Accumulator C/D{% endif %} | {% if zh %}周期{% else %}Cycles{% endif %} | {% if zh %}吞吐{% else %}Rate{% endif %} |
| --- | --- | ---: | ---: |
| FP16 | FP16 | 11.2 | 964.8 |
| FP16 | FP32 | 11.5 | 482.4 |
| BF16 | FP32 | 11.4 | 481.6 |
| FP8 | FP16 | 11.8 | 1,925.3 |
| FP8 | FP32 | 12.1 | 1,912.8 |
| FP6 | FP16 † | 12.3 | 2,567.2 |
| FP4 | FP16 † | 12.6 | 3,850.1 |
| INT8 | INT32 | 11.9 | 3,928.5 |

{% if zh %}
† 表 VI 将所有行的形状标成 `m64n8k16`。但 [PTX 形状表](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-shape)中，稠密 `.kind::f8f6f4` 的 K 从 32 起。论文正文又将 FP4、FP6 的累加写成 FP32。复测这些行时，先检查编译后指令及描述符。上面的数值保留论文口径，不宜直接用作硬件延迟常数。
{% else %}
† Table VI labels every row `m64n8k16`. The [PTX shape table](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-shape) lists K starting at 32 for dense `.kind::f8f6f4`, and the paper’s prose describes FP32 accumulation for FP4 and FP6. Check the emitted instructions and descriptors when reproducing these rows. Treat the figures as reported observations with unresolved configuration details.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}整卡吞吐 · B200 和 H200 各种精度差多少？{% else %}Device throughput · B200 and H200 across precisions{% endif %}</summary>

{% if zh %}
[Jarmusch 等人表 VII](https://arxiv.org/pdf/2512.02189v3#page=8)另测整卡矩阵吞吐。浮点行单位为 TFLOP/s，INT8 为 TOPS。百分比沿用作者计算峰值时的假设。例如 44.8 ÷ 99.6% 反推的 FP64 峰值约为 45 TFLOP/s。在其他 SKU 上，要用该卡对应的同类峰值重算。FP32 行属于论文的矩阵测试，与产品表里的通用 FP32 峰值分开读。FP64 走单独的计算路径。
{% else %}
[Jarmusch et al., Table VII](https://arxiv.org/pdf/2512.02189v3#page=8) give a separate device-wide matrix throughput test. Floating-point rows use TFLOP/s and INT8 uses TOPS. Percentages use the authors’ peak assumptions. For example, 44.8 ÷ 99.6% implies about 45 TFLOP/s for FP64. On another SKU, recompute the fraction against the matching peak for that device. Keep the matrix test’s FP32 row separate from the product spec for general FP32 arithmetic. FP64 takes a separate execution path.
{% endif %}

| {% if zh %}精度{% else %}Format{% endif %} | B200 | {% if zh %}B200 峰值占比{% else %}B200 % of peak{% endif %} | H200 | B200/H200 |
| --- | ---: | ---: | ---: | ---: |
| FP64 | 44.8 | 99.6% | 34.0 | 1.32× |
| FP32 | 482.0 | 96.4% | 378.4 | 1.27× |
| TF32 | 964.5 | 96.5% | 756.9 | 1.27× |
| BF16 | 1,926.4 | 96.3% | 1,513.5 | 1.27× |
| FP16 | 1,929.6 | 96.5% | 1,515.2 | 1.27× |
| FP8 | 3,850.6 | 96.3% | 3,026.9 | 1.27× |
| FP6 | 5,134.4 | 96.0% | — | — |
| FP4 | 7,700.2 | 96.2% | — | — |
| INT8 | 3,928.5 | 98.2% | 3,088.4 | 1.27× |

{% if zh %}
换成流式内存测试，B200 的 4 GB 与 16 GB [STREAM Triad](https://arxiv.org/pdf/2512.02189v3#page=10) 分别得到 4.141 和 4.140 TB/s，约为 8 TB/s 的 51.8%。一个是混合读写，另一个是矩阵运算。把「峰值占比」直接跨测试相减，得不到等待时间。
{% else %}
Switch to [STREAM Triad](https://arxiv.org/pdf/2512.02189v3#page=10), and B200 reaches 4.141 and 4.140 TB/s at 4 and 16 GB, or 51.8% of 8 TB/s. This test mixes reads and writes. The matrix test measures arithmetic. Subtracting the two peak percentages would tell us nothing about stall time.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}B200 搬运 · TMA、TMEM 和同步各占什么成本？{% else %}B200 data movement · TMA, TMEM and synchronization costs{% endif %}</summary>

{% if zh %}
TMA 按块异步搬运数据。TMEM 是 Tensor Core 使用的片上存储。一个负责传输，一个存放数据。[建模论文表 VII](https://arxiv.org/pdf/2605.04178v1#page=7)用单独的微基准标定下面几项。
{% else %}
TMA moves tiles asynchronously. TMEM holds data on chip for Tensor Cores. [The modeling paper’s Table VII](https://arxiv.org/pdf/2605.04178v1#page=7) calibrates these costs with separate microbenchmarks.
{% endif %}

{% if zh %}
| 操作 | 校准值 | 用于估算 |
| --- | ---: | --- |
| TMA 拷贝 | 420 周期 | 预取下一块要提前多久 |
| `mbarrier` 等待与提交 | 40–50 周期 | 同步开销 |
| TMEM 读 / 写 | 16 / 8 TB/s | TMEM 与共享内存间搬运 tile 的吞吐 |

420 周期不能代入普通全局加载的延迟。可以先看计算能覆盖多少搬运，再把暴露出来的等待和同步计入关键路径。

[TMEM 由软件显式分配](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)，B200 每 SM 有 256 KiB。[原论文](https://arxiv.org/pdf/2512.02189v3#page=5)中表现较好的 tile 为 64 × 64 个元素，按 FP8 算是 4 KiB。作者在[讨论部分](https://arxiv.org/pdf/2512.02189v3#page=9)把 61%–82% 称为「命中率」，但它缺少与硬件缓存未命中等价的定义。估算时应跟踪实际分配量、复用次数和传输字节，不能把它塞进 L1/L2 的未命中率公式。
{% else %}
| Operation | Calibration | What to estimate |
| --- | ---: | --- |
| TMA copy | 420 cycles | How early to prefetch the next tile |
| `mbarrier` wait and commit | 40–50 cycles | Synchronization cost |
| TMEM read / write | 16 / 8 TB/s | Tile transfers between TMEM and shared memory |

Keep the 420-cycle copy parameter separate from global load latency. Estimate how much transfer time computation covers before adding exposed waits and synchronization to the critical path.

[Software explicitly allocates TMEM](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory). B200 provides 256 KiB per SM. The [original study](https://arxiv.org/pdf/2512.02189v3#page=5) found 64 × 64 elements effective, or 4 KiB for FP8. Its [discussion](https://arxiv.org/pdf/2512.02189v3#page=9) describes a 61%–82% “hit rate” without establishing a hardware-cache equivalent. For a model, track allocations, reuse and bytes transferred. Keep this ratio out of L1/L2 miss equations.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}B200 解压引擎 · 为什么压缩比高了，输入带宽反而下降？{% else %}B200 decompression · why does input bandwidth fall as compression improves?{% endif %}</summary>

{% if zh %}
[100 MB 的 LZ4 实验](https://arxiv.org/pdf/2512.02189v3#page=5)里，重复数据每读 1 字节能展开约 15 字节。因此输入只需 14.63 GB/s，输出就达到 219.80 GB/s。评估解压引擎（DE）能否及时供给下一阶段，优先看输出。
{% else %}
In a [100 MB LZ4 experiment](https://arxiv.org/pdf/2512.02189v3#page=5), each compressed byte of repetitive data expanded to about 15 bytes. Just 14.63 GB/s of input fed 219.80 GB/s of output. Use the output rate to check whether the decompression engine (DE) can feed the next stage.
{% endif %}

| {% if zh %}数据{% else %}Pattern{% endif %} | {% if zh %}压缩比{% else %}Ratio{% endif %} | {% if zh %}输入 GB/s{% else %}In GB/s{% endif %} | {% if zh %}输出 GB/s{% else %}Out GB/s{% endif %} | ms |
| --- | ---: | ---: | ---: | ---: |
| {% if zh %}随机{% else %}Random{% endif %} | 1.00× | 173.23 | 172.55 | 0.608 |
| {% if zh %}混合{% else %}Mixed{% endif %} | 1.98× | 80.11 | 158.94 | 0.660 |
| {% if zh %}重复{% else %}Repetitive{% endif %} | 15.02× | 14.63 | 219.80 | 0.477 |
| {% if zh %}全零{% else %}Zeros{% endif %} | 245.45× | 0.85 | 209.83 | 0.500 |

{% if zh %}
另外一组 [nvCOMP 分块实验](https://arxiv.org/pdf/2512.02189v3#page=6)改变块大小和并发深度。256 KB 块在深度 8、批量 256 时测到 112.10 GB/s。这个配置属于分块实验，不能拿来解释上一张表的 219.80 GB/s。
{% else %}
A separate [nvCOMP sweep](https://arxiv.org/pdf/2512.02189v3#page=6) varied chunk size and concurrency. The 256 KB chunks reached 112.10 GB/s at depth 8 and batch 256. That configuration belongs to the chunk sweep. The 219.80 GB/s above comes from varying the data pattern.
{% endif %}

| {% if zh %}块大小{% else %}Chunk{% endif %} | {% if zh %}并发深度{% else %}Depth{% endif %} | {% if zh %}饱和批量{% else %}Batch at saturation{% endif %} | {% if zh %}峰值 GB/s{% else %}Peak GB/s{% endif %} |
| ---: | ---: | ---: | ---: |
| 32 KB | 1 | 1,024 | 55.84 |
| 64 KB | 2 | 512 | 71.70 |
| 128 KB | 8 | 256 | 87.67 |
| 256 KB | 8 | 256 | 112.10 |

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}整步验证 · 训练、推理与每瓦吞吐{% else %}Full workloads · training, inference and throughput per watt{% endif %}</summary>

{% if zh %}
[Jarmusch 等人表 X、XI](https://arxiv.org/pdf/2512.02189v3#page=10)把比较扩展到应用。在 GPT-1.3B 训练里，吞吐多了约 55%，每瓦吞吐则高了约 32%。要分开看速度与能效。
{% else %}
[Jarmusch et al., Tables X and XI](https://arxiv.org/pdf/2512.02189v3#page=10) extend the comparison to applications. GPT-1.3B training achieved about 55% more tokens per second and 32% more tokens per second per watt. Those measure speed and efficiency separately.
{% endif %}

| {% if zh %}负载{% else %}Workload{% endif %} | {% if zh %}单位{% else %}Unit{% endif %} | B200 | H200 | {% if zh %}提升倍数{% else %}Gain{% endif %} |
| --- | --- | ---: | ---: | ---: |
| ResNet-50 · batch 1,024 | img/s | 2,928 | 1,580 | 1.85× |
| GPT-1.3B · batch 128 | tok/s | 14,363 | 9,240 | 1.55× |
| GPT-1.3B | tok/s/W | 20.63 | 15.6 | 1.32× |
| 8 × 7B · FP8 | tok/s | 51,200 | 32,400 | 1.58× |
| Attention | µs | 284 | 468 | 1.65× |

{% if zh %}
最后一行用 H200 延迟除以 B200 延迟。复现可查[作者的代码和数据](https://github.com/UD-CRPL/IPDPS_26_B200_Microbenchmark)。换型号要重新选基线。例如[另一组对照](https://arxiv.org/pdf/2507.10789#page=8)里，Blackwell GB203 的 L2 命中约 358 周期，Hopper GH100 却只需约 273 周期。同属 Blackwell 的 B200 和 GB203 也不能互换数据。
{% else %}
The latency row divides H200 time by B200 time. See the [authors’ code and data](https://github.com/UD-CRPL/IPDPS_26_B200_Microbenchmark) for replication. Choose a fresh baseline when changing chips. In [a separate comparison](https://arxiv.org/pdf/2507.10789#page=8), an L2 hit took about 358 cycles on Blackwell GB203 versus 273 on Hopper GH100. GB203 and B200 also need their own measurements despite sharing the Blackwell name.
{% endif %}

</details>

{% assign hist_zh = false %}
{% if page.lang == "zh-CN" %}{% assign hist_zh = true %}{% endif %}

{% if hist_zh %}
同一个 8 MiB 的随机访问测试，换卡后可能已经换了测量对象。V100 的 L2 只有 6 MiB，装不下整个工作集。A100 的 L2 有 40 MiB，预热后有机会把它全部留在片上。**比较显存延迟前，先让工作集明显大于两张卡的 L2，再用计数器确认请求到了显存。**
{% else %}
An 8 MiB random-access test can measure different things on two GPUs. The working set exceeds the V100’s 6 MiB L2 but could fit entirely in the A100’s 40 MiB L2 after warmup. **To compare DRAM latency, exceed both L2 capacities by a wide margin and verify DRAM traffic with counters.**
{% endif %}

{% include profiling-cache.html %}

<details class="pr-detail" markdown="1">
<summary>{% if hist_zh %}从 Fermi 到 Blackwell，芯片和显存怎样变化？{% else %}How did silicon and memory change from Fermi to Blackwell?{% endif %}</summary>

{% if hist_zh %}
年份取架构首次亮相的时间。每行选择一款实际产品，晶体管数以十亿为单位，面积为单片 mm²。最后一列是单卡显存峰值，单位 GB/s。
{% else %}
The year marks the architecture’s debut. Each row uses one shipping product. Silicon figures give billions of transistors and die area in mm². The last column shows peak device memory bandwidth in GB/s.
{% endif %}

| {% if hist_zh %}年份 · 架构{% else %}Year · architecture{% endif %} | GPU | {% if hist_zh %}芯片{% else %}Chip{% endif %} | {% if hist_zh %}制程{% else %}Process{% endif %} | {% if hist_zh %}十亿 / mm²{% else %}Bn / mm²{% endif %} | {% if hist_zh %}显存 · GB/s{% else %}Memory · GB/s{% endif %} |
| --- | --- | --- | --- | ---: | --- |
| 2010 Fermi | M2090 | GF110 | 40 nm | 3 / 520 | GDDR5 · 177 |
| 2012 Kepler | K40 | GK110B | 28 nm | 7.1 / 551 | GDDR5 · 288 |
| 2014 Maxwell | M40 | GM200 | 28 nm | 8 / 601 | GDDR5 · 288 |
| 2016 Pascal | P100 SXM2 | GP100 | 16 nm | 15.3 / 610 | HBM2 · 720 |
| 2017 Volta | V100 SXM2 | GV100 | 12 nm | 21.1 / 815 | HBM2 · 900 |
| 2018 Turing | RTX 2080 Ti | TU102 | 12 nm | 18.6 / 754 | GDDR6 · 616 |
| 2018 Turing | T4 | TU104 | 12 nm | 13.6 / 545 | GDDR6 · 320 |
| 2020 Ampere | A100 SXM4 80 GB | GA100 | 7 nm | 54.2 / 826 | HBM2e · 2,039 |
| 2022 Ada | RTX 4090 | AD102 | 4N | 76.3 / 608.5 | GDDR6X · 1,008 |
| 2022 Hopper | H100 SXM5 | GH100 | 4N | 80 / 814 | HBM3 · 3,350 |
| 2024 Blackwell | B200 SXM | GB100 | 4NP | 208 / — | HBM3e · 8,000 |

{% if hist_zh %}
同代产品也有差异。以 [GeForce 900 系列](https://www.nvidia.com/en-in/geforce/900-series/)为例，GTX 980 有 2,048 个 CUDA 核心，GTX 980 Ti 有 2,816 个，336 GB/s 的带宽属于后者。Pascal 的 GTX 1080 Ti 用 GDDR5X，P100 用 HBM2。Ampere 同时有三星 8N 的 GA102 和台积电 7 nm 的 GA100。Blackwell 的 B200 统计两片合计的晶体管数，RTX 5090 属于另一条 GDDR7 产品线。工艺栏的 4N 和 4NP 沿用厂商命名。
{% else %}
Even within the [GeForce 900 series](https://www.nvidia.com/en-in/geforce/900-series/), the GTX 980 has 2,048 CUDA cores and the GTX 980 Ti has 2,816. The 336 GB/s bandwidth belongs to the latter. Pascal paired the GTX 1080 Ti with GDDR5X and the P100 with HBM2. Ampere included both Samsung 8N GA102 and TSMC 7 nm GA100. The B200 transistor count covers two dies. The RTX 5090 belongs to a separate GDDR7 line. The table retains the foundry names 4N and 4NP.
{% endif %}

{% if hist_zh %}
**对照其他型号。** 以下各卡与上表同代，芯片配置和额定频率仍需单独查证。旧卡可用 [CUDA 型号索引](https://developer.nvidia.com/cuda/gpus/legacy)核对计算能力。
{% else %}
**Matching other cards.** The GPUs below share a generation with the examples above. Check each model’s exact configuration and clock separately. See [CUDA’s legacy GPU index](https://developer.nvidia.com/cuda/gpus/legacy) for compute capabilities.
{% endif %}

| {% if hist_zh %}架构{% else %}Architecture{% endif %} | GPU | {% if hist_zh %}架构{% else %}Architecture{% endif %} | GPU |
| --- | --- | --- | --- |
| Fermi | GTX 480 / 580, Quadro Plex 7000 | Turing | RTX 2080 Ti, T4 |
| Kepler | GTX 680, K40m, K80 | Ampere | RTX 3090, A800 |
| Maxwell | GTX 980 / 980 Ti, Quadro M5000 | Ada Lovelace | RTX 6000 Ada |
| Pascal | GTX 1080 Ti | Hopper | H200, H800 |
| Volta | TITAN V | Blackwell | RTX 5090, RTX PRO 6000 |

[GF110–GP100](https://pc.watch.impress.co.jp/video/pcw/docs/755/994/1.pdf) · [M2090](https://www.nvidia.com/docs/io/105880/ds_tesla-m2090_lr.pdf) · [K40](https://www.nvidia.com/content/PDF/kepler/Tesla-KSeries-Overview-LR.pdf#page=2) · [K40–V100](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf#page=15) · [Turing](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=14) · [Ampere](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) · [Ada](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=13) · [Hopper](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) · [Blackwell](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)

</details>

<details class="pr-detail" markdown="1">
<summary>{% if hist_zh %}按卡查算力、核心数和功耗，怎样选对峰值？{% else %}Which peak applies to the kernel? Cores, throughput and power by GPU{% endif %}</summary>

{% if hist_zh %}
以 P100 为例，10.6 TFLOP/s 除以 720 GB/s 得到约 **14.7 FLOP/B**。只算 FP32 且每读写一字节显存做 10 次浮点运算，带宽给出的理想上限是 7.2 TFLOP/s。换成 Tensor Core 矩阵乘，要重新选择对应输入、累加精度和稀疏性的峰值。
{% else %}
The P100’s 10.6 TFLOP/s divided by 720 GB/s gives **14.7 FLOP/B**. A kernel doing ten FP32 operations per byte of DRAM traffic has an ideal bandwidth ceiling of 7.2 TFLOP/s. For a Tensor Core matrix multiply, choose a peak that matches the input format, accumulator and sparsity.
{% endif %}

| GPU | {% if hist_zh %}CUDA 核心{% else %}CUDA cores{% endif %} | FP32 | FP64 | Tensor | W |
| --- | ---: | ---: | ---: | --- | ---: |
| M2090 | 512 | 1.331 | 0.665 | — | 225 |
| K40 | 2,880 | 5.0 | 1.7 | — | 235 |
| M40 | 3,072 | 6.8 | 0.21 | — | 250 |
| P100 SXM2 | 3,584 | 10.6 | 5.3 | — | 300 |
| V100 SXM2 | 5,120 | 15.7 | 7.8 | FP16 · 125 | 300 |
| RTX 2080 Ti | 4,352 | 13.4 | ≈0.42 | FP16 · 53.8 | 250 |
| T4 | 2,560 | 8.1 | — | FP16 · 65 | 70 |
| A100 SXM4 | 6,912 | 19.5 | 9.7 | FP16 · 312 | 400 |
| RTX 4090 | 16,384 | 82.6 | ≈1.29 | FP8 · 660.6 | 450 |
| H100 SXM5 | 16,896 | 67 | 34 | FP8 · 1,979 | 700 |
| B200 SXM | 18,944 | 75 | 37 | FP4 · 9,000 | 1,000 |

{% if hist_zh %}
数值为 TFLOP/s，FP32、FP64 列用普通算术峰值。Tensor 列列出一种稠密模式，FP16 行按 FP32 累加。末列为板卡标称功耗或功耗上限。≈ 按白皮书的 FP64 比率换算，破折号表示未列或不适用。

- K40 在 745 MHz 基频时为 4.29 / 1.43，表里按 875 MHz Boost。完整 GP100 有 3,840 个 FP32 单元，P100 启用 56 个 SM，共 3,584 个。
- RTX 2080 Ti 采用公版参考频率。切到 FP16 累加，同一张卡可报 107.6 TFLOP/s。T4 的 130 TOPS 则是 INT8。
- [RTX 4090 的 FP8](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=29) 按 FP16 累加，改用 FP32 累加时稠密峰值降至 330.3。开启结构化稀疏，RTX 4090 和 H100 的 FP8 标称值分别为 1,321.2 和 3,958，HGX B200 的 FP4 为每 GPU 18,000。只有输入满足稀疏约束，才适合用这组数估利用率。
{% else %}
All rates are in TFLOP/s. FP32 and FP64 use conventional arithmetic peaks. The Tensor column selects one dense mode, with FP32 accumulation for the FP16 entries. The last column gives rated board power or a configured maximum. Approximate FP64 rates follow published ratios. A dash marks an omitted or inapplicable value.

- At its 745 MHz base clock the K40 delivers 4.29 / 1.43. The table uses 875 MHz boost. The full GP100 has 3,840 FP32 units. The P100 enables 56 SMs for 3,584 units.
- The RTX 2080 Ti uses reference clocks. FP16 accumulation raises its peak to 107.6 TFLOP/s. The T4’s 130 TOPS figure uses INT8.
- [RTX 4090 FP8](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=29) uses FP16 accumulation here. FP32 accumulation lowers its dense peak to 330.3. With structured sparsity, RTX 4090 and H100 FP8 peaks reach 1,321.2 and 3,958. HGX B200 FP4 reaches 18,000 per GPU. Use those rates only for inputs meeting the sparsity requirements.
{% endif %}

[Pascal](https://developer.nvidia.com/blog/inside-pascal/) · [T4](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=66) · [A100](https://www.nvidia.com/en-us/data-center/a100/) · [H100](https://www.nvidia.com/en-us/data-center/h100/) · [HGX B200](https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu)

</details>

<details class="pr-detail" markdown="1">
<summary>{% if hist_zh %}拆开一个 SM，指令在哪个分区执行？{% else %}Inside an SM, which partition executes the instruction?{% endif %}</summary>

{% if hist_zh %}
先看每个 SM 有几个调度器，再看每个调度器能使用哪些执行单元。CUDA 核心数按 FP32 通路计。Tensor 和 RT 两列都按每个 SM 计数，括号内是代际。
{% else %}
Start with the scheduler count per SM and then look at which execution units each scheduler can use. CUDA cores count FP32 paths. Tensor and RT counts are per SM, with generation in parentheses.
{% endif %}

| GPU | {% if hist_zh %}调度器{% else %}Schedulers{% endif %} | {% if hist_zh %}分区{% else %}Partitions{% endif %} | FP32 | Tensor | RT |
| --- | ---: | ---: | ---: | ---: | ---: |
| GF110 SM | 2 | — | 32 | — | — |
| GK110B SMX | 4 | — | 192 | — | — |
| GM200 SMM | 4 | 4 | 128 | — | — |
| GP100 SM | 2 | 2 | 64 | — | — |
| GV100 | 4 | 4 | 64 | 8 (1) | — |
| TU102 / TU104 | 4 | 4 | 64 | 8 (2) | 1 (1) |
| GA100 | 4 | 4 | 64 | 4 (3) | — |
| GA102 | 4 | 4 | 128 | 4 (3) | 1 (2) |
| AD102 | 4 | 4 | 128 | 4 (4) | 1 (3) |
| GH100 | 4 | 4 | 128 | 4 (4) | — |
| [GB100](https://isaref.com/chip/nvidia-blackwell-sm) | 4 | 4 | 128 | 4 (5) | — |
| GB202 | 4 | 4 | 128 | 4 (5) | 1 (4) |

{% if hist_zh %}
**再缩到一个处理分区。** 下表每行对应一个 warp scheduler 和一个 dispatch 单元。四个分区合起来才是一个 SM。Turing 的 TU102 有两个 FP64 单元分布在整个 SM 上，按整 SM 记录。
{% else %}
**Zoom in to one processing partition.** Each row below covers one warp scheduler and one dispatch unit. Four partitions make an SM. TU102 has two FP64 units per SM, so that count stays at SM scope.
{% endif %}

| {% if hist_zh %}分区{% else %}Partition{% endif %} | FP32 | INT32 | FP64 | Tensor | LD/ST |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GV100](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf#page=18) | 16 | 16 | 8 | 2 | 8 |
| [TU102](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=18) | 16 | 16 | 2 / SM | 2 | 4 |
| [GA100](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf#page=22) | 16 | 16 | 8 | 1 | 8 |
| [GH100](https://developer-blogs.nvidia.com/wp-content/uploads/2024/08/CUDA-Programming-and-Optimization.pdf#page=5) | 32 | 16 | 16 | 1 | 8 |

{% if hist_zh %}
特殊函数单元（SFU）也要看吞吐。以原生 32 位倒数指令为例，[CUDA 吞吐表](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-c-programming-guide/index.html#arithmetic-instructions)给出这四种架构每 SM 每周期 16 个结果，均摊到四个分区是 4 个。GA102 和 AD102 各有一组 FP32 与 INT32 复用的通路，同时做整数寻址时，两类指令的峰值不能相加。

**调度器如何知道一条指令可以发射？** [Huerta 等人的逆向分析](https://arxiv.org/pdf/2503.20481#page=3)发现，固定延迟的依赖可由编译器在指令控制位中编码等待周期，访存等可变延迟的操作还要等硬件跟踪完成。模型还考虑指令流预取缓冲、寄存器文件缓存和读端口竞争。

[表 4–7](https://arxiv.org/pdf/2503.20481#page=11)中，RTX A6000 的执行周期预测平均绝对百分比误差（MAPE）从 32.22% 降到 13.98%，相差 18.24 个百分点。迁到 RTX 2080 Ti 后，从 26.67% 降到 19.73%。依赖跟踪所需的存储量估计占寄存器文件的 0.09%，传统 scoreboard 对照为 5.32%。这些比例衡量的是模型精度与存储开销。
{% else %}
For special function units (SFUs), check throughput. For example, the [CUDA throughput table](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-c-programming-guide/index.html#arithmetic-instructions) lists 16 native FP32 reciprocal results per SM per cycle on these four architectures, averaging four per partition. GA102 and AD102 share some execution paths between FP32 and INT32. Adding their two peak rates would double count those paths.

**How does a scheduler know an instruction can issue?** [Huerta et al.](https://arxiv.org/pdf/2503.20481#page=3) found compiler-encoded stall counts for fixed-latency dependencies. Operations with variable latency, including memory loads, still need hardware to track completion. Their model also accounts for instruction prefetching through a stream buffer, a register file cache and contention for read ports.

In [Tables 4–7](https://arxiv.org/pdf/2503.20481#page=11), mean absolute percentage error (MAPE) for predicted cycles fell from 32.22% to 13.98% on RTX A6000, a drop of 18.24 percentage points. On RTX 2080 Ti it fell from 26.67% to 19.73%. The estimated storage for dependency tracking was 0.09% of the register file, compared with 5.32% for the conventional scoreboard model.
{% endif %}

[Fermi](https://www.nvidia.com/content/PDF/fermi_white_papers/NVIDIA_Fermi_Compute_Architecture_Whitepaper.pdf#page=10) · [SMX / SMM](https://docs.nvidia.com/cuda/maxwell-tuning-guide/) · [GA102 / AD102](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=10) · [GB202](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=9)

</details>

<details class="pr-detail" id="cache-table" markdown="1">
<summary>{% if hist_zh %}工作集放得下吗？查寄存器、共享内存和 L2{% else %}Will the working set fit? Registers, shared memory and L2{% endif %}</summary>

{% if hist_zh %}
前三个数字按每个 SM 计，单位 KiB。寄存器容量按 32 位寄存器折算。L1 和共享内存（SMEM）共用一块存储时，增大共享内存会挤占 L1。末列 L2 由整张卡共享，单位 MiB。
{% else %}
The first three figures are KiB per SM, counting four bytes per register. Where L1 and shared memory (SMEM) share storage, reserving more SMEM leaves less room for L1. The final column gives device-wide L2 in MiB.
{% endif %}

| GPU | {% if hist_zh %}寄存器{% else %}Registers{% endif %} | L1 + SMEM | {% if hist_zh %}最大 SMEM{% else %}Max SMEM{% endif %} | L2 |
| --- | ---: | ---: | ---: | ---: |
{% for card in site.data.profiling_cache %}| {{ card.model }} | {{ card.regs_kib }} | {% if card.unified_kib and card.unified_kib != "" %}{{ card.unified_kib }}{% elsif hist_zh %}独立{% else %}Separate{% endif %} | {{ card.shared_kib }} | {{ card.l2_mib }} |
{% endfor %}

{% if hist_zh %}
- **一个线程块能分多少？** [Maxwell](https://docs.nvidia.com/cuda/maxwell-tuning-guide/) 和 [Pascal](https://developer.nvidia.com/blog/inside-pascal/) 的单块上限是 48 KiB。H100 有 228 KiB/SM，单块至多 227 KiB。超过 48 KiB 要选择动态共享内存并显式申请更高上限，详见 [CUDA 表 34–35](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)。
- **同代 L2 为什么有几个数？** Maxwell 的 GM204 有 2 MiB，M40 的 GM200 有 3 MiB。T4 的 [TU104](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=65) 容量是 GP104 的两倍。完整 AD102 有 96 MiB，RTX 4090 启用 72 MiB。[Blackwell 调优指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)列出的是 GB200。[Alpay 等人的设备表](https://arxiv.org/pdf/2606.24934#page=5)给出 B200 的 126 MiB 和 RTX 5090 的 96 MiB。[RTX PRO 6000](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=46) 取工作站版。
- **一次请求取了多少字节？** 在 [Nsight Compute 的缓存统计](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)里，一条 128 B 缓存行分为四个 32 B 扇区（sector）。按扇区数估计传输量时乘 32 B。如果一个 warp 的 32 个线程连续读取对齐的 32 位元素，理想情况下只需要四个扇区。
{% else %}
- **How much fits in one thread block?** [Maxwell](https://docs.nvidia.com/cuda/maxwell-tuning-guide/) and [Pascal](https://developer.nvidia.com/blog/inside-pascal/) cap each block at 48 KiB. H100 supports 228 KiB per SM and 227 KiB per block. Above 48 KiB per block, use dynamic shared memory and explicitly opt in. See [CUDA Tables 34–35](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html).
- **Why does L2 vary within a generation?** Maxwell’s GM204 has 2 MiB and the M40’s GM200 has 3 MiB. The T4’s [TU104](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=65) doubles the GP104 capacity. The full AD102 has 96 MiB, of which the RTX 4090 enables 72 MiB. The [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) lists GB200. [Alpay et al.](https://arxiv.org/pdf/2606.24934#page=5) report 126 MiB for B200 and 96 MiB for RTX 5090. [RTX PRO 6000](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=46) uses the workstation model.
- **How many bytes did the request move?** In [Nsight Compute’s cache metrics](https://docs.nvidia.com/nsight-compute/ProfilingGuide/), a 128 B line contains four 32 B sectors. Multiply the sector count by 32 B to estimate traffic. Ideally a warp of 32 threads reading aligned, contiguous 32-bit values needs just four sectors.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if hist_zh %}把 float 改成 float4，哪一层会变快？{% else %}Which memory level benefits from switching float to float4?{% endif %}</summary>

{% if hist_zh %}
[Luo 等人表 5](https://arxiv.org/pdf/2501.12084v2#page=9)的每对数字依次是标量 FP32 和向量 FP32.v4。L1、SMEM 看单个 SM 每周期传输的字节数，L2 看全卡每周期的字节数。最后一列用 float4 测显存吞吐量，单位 GB/s。
{% else %}
Each pair in [Luo et al., Table 5](https://arxiv.org/pdf/2501.12084v2#page=9) shows scalar FP32 followed by vector FP32.v4. L1 and SMEM count bytes per SM per cycle. L2 counts bytes per cycle across the GPU. The final column gives device memory throughput in GB/s using float4.
{% endif %}

| GPU | L1 | SMEM | L2 | {% if hist_zh %}显存{% else %}DRAM{% endif %} |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 63.7 / 121.2 | 63.7 / 126.5 | 1,622.2 / 1,708.0 | 929.8 |
| A100 PCIe 40 GB | 99.5 / 106.8 | 127.9 / 126.2 | 1,853.7 / 2,007.9 | 1,407.2 |
| H800 PCIe | 125.8 / 124.1 | 127.4 / 127.9 | 4,472.3 / 3,942.4 | 1,861.5 |

{% if hist_zh %}
RTX 4090 的 L1 吞吐提高到原来的 **1.90 倍**，H800 的 L2 吞吐却下降约 **12%**。复测时保持总字节数、地址对齐和工作集不变，查看生成的加载指令宽度，再比较各层吞吐和内核总时间。A100 和 H800 的 L2 都分成两区，改变工作分配还会改变访问近端和远端分区的比例。

- **改变工作集。** [RTX 3060 Ti 重复读实验](https://quant67.com/post/gpu-kernel/03-memory-hierarchy/03-memory-hierarchy.html)固定 304 个线程块，每块 256 个线程。工作集从 2 MB 增至 64 MB，有效带宽从 3,472 降到 401 GB/s。约 3.4 TB/s 只描述这张卡小工作集下的读速率，不能当作 A100 的 L2 峰值。
- **改变访问位置。** [Chips and Cheese 的 B200 测试](https://chipsandcheese.com/p/nvidias-b200-keeping-the-cuda-juggernaut)用 Vulkan 测出，本地 L2 吞吐约 21 TB/s，跨区后约 16.8 TB/s。这里按秒计，和表中每周期的数字比较前要先核对实测频率与访问模式。
{% else %}
RTX 4090 L1 throughput rose **1.90×**, while H800 L2 throughput fell about **12%**. Hold bytes transferred, alignment and working set constant. Check the generated load width, then compare throughput at each level and total kernel time. A100 and H800 each have two L2 partitions. Reassigning work may also change the fraction of requests going to the nearer partition.

- **Change the working set.** An [RTX 3060 Ti repeated-read test](https://quant67.com/post/gpu-kernel/03-memory-hierarchy/03-memory-hierarchy.html) held the grid at 304 blocks of 256 threads. Increasing the working set from 2 MB to 64 MB cut effective bandwidth from 3,472 to 401 GB/s. The roughly 3.4 TB/s rate describes that card and small working set. It cannot establish an A100 L2 peak.
- **Change the access location.** [Chips and Cheese’s B200 tests](https://chipsandcheese.com/p/nvidias-b200-keeping-the-cuda-juggernaut) used Vulkan and reported about 21 TB/s within the local L2 partition and 16.8 TB/s as accesses crossed partitions. Check measured clocks and access patterns before comparing those rates with the per-cycle figures above.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if hist_zh %}多卡通信要多久？分清 NVLink 单向速率、双向总量和拓扑{% else %}How long will communication take? NVLink direction, totals and topology{% endif %}</summary>

{% if hist_zh %}
H100 SXM 标称的 900 GB/s 是一张卡所有链路收发相加的总量。单向发送最多 **18 × 25 = 450 GB/s**，发出 9 GB 至少需要 **20 ms**。单对 GPU 能用多少条链路，还得看路径和同时通信的其他 GPU。
{% else %}
The H100 SXM’s 900 GB/s adds both directions across all links on one GPU. Peak outbound bandwidth is **18 × 25 = 450 GB/s**, so sending 9 GB takes at least **20 ms**. The rate available to a pair of GPUs depends on the route and competing traffic.
{% endif %}

| GPU | NVLink | {% if hist_zh %}链路数 × 单向 GB/s{% else %}Links × GB/s one way{% endif %} | {% if hist_zh %}双向 GB/s{% else %}GB/s both ways{% endif %} | NVSwitch | {% if hist_zh %}系统 · GPU 数{% else %}System · GPUs{% endif %} |
| --- | ---: | ---: | ---: | ---: | --- |
| P100 | 1 | 4 × 20 | 160 | — | DGX-1 · 8 |
| V100 | 2 | 6 × 25 | 300 | 1 | DGX-2 · 16 |
| A100 | 3 | 12 × 25 | 600 | 2 | DGX A100 · 8 |
| H100 | 4 | 18 × 25 | 900 | 3 | DGX H100 · 8 |
| B200 / GB200 | 5 | 18 × 50 | 1,800 | 4 | GB200 NVL72 · 72 |

{% if hist_zh %}
NVLink 和 NVSwitch 栏表示代际。最后一列举出具体配置。V100 在 DGX-1 是 8 卡，DGX-2 通过交换芯片连到 16 卡。扩到多机时，[Hopper 的 NVLink Switch System](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)最多连接 256 张 GPU，[第五代 NVLink](https://docs.nvidia.com/base-command-manager/product-manuals/nvidia-mission-control/nvlinkinfo) 的互联域上限为 576 张。实际分析先用 `nvidia-smi topo -m` 查本机路径，测单向点对点速率，再按真实消息大小和参与卡数测集合通信。
{% else %}
NVLink and NVSwitch columns give generation numbers. The last column lists sample configurations. The DGX-1 used eight V100s and the DGX-2 connected 16 through switches. Across systems, the [Hopper NVLink Switch System](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) can connect up to 256 GPUs, and a [fifth-generation NVLink](https://docs.nvidia.com/base-command-manager/product-manuals/nvidia-mission-control/nvlinkinfo) domain can span 576. Inspect local paths with `nvidia-smi topo -m`, measure one-way peer bandwidth, then test the collective at the real message size and GPU count.
{% endif %}

[Pascal](https://developer.nvidia.com/blog/inside-pascal/) · [Volta / Ampere](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) · [NVSwitch](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html) · [NVLink](https://www.nvidia.com/en-us/data-center/nvlink/)

</details>

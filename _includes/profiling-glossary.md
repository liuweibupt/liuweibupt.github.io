{% assign zh = false %}{% if page.lang == "zh-CN" %}{% assign zh = true %}{% endif %}
<details class="pr-detail" markdown="1">
<summary>{% if zh %}术语与延伸阅读{% else %}Glossary and further reading{% endif %}</summary>

| {% if zh %}术语{% else %}Term{% endif %} | {% if zh %}含义{% else %}Meaning{% endif %} |
| --- | --- |
| TMAM | Top-down Microarchitecture Analysis Method{% if zh %}，自顶向下的微架构分析方法{% endif %} |
| PMU | Performance Monitoring Unit{% if zh %}，处理器的性能监控单元{% endif %} |
| CUPTI | [CUDA Profiling Tools Interface](https://docs.nvidia.com/cupti/){% if zh %}，CUDA 性能数据采集接口{% endif %} |
| SIMT / SM | Single Instruction, Multiple Threads / Streaming Multiprocessor{% if zh %}，单指令多线程 / 流多处理器{% endif %} |
| Warp / CTA | {% if zh %}NVIDIA GPU 上的 32 线程调度单元 / 线程块{% else %}32 thread positions scheduled together / cooperative thread array (block){% endif %} |
| SoL / Stall reason | Speed of Light · {% if zh %}子系统吞吐占持续峰值的比例 / warp 未前进的原因{% else %}throughput relative to sustained peak / why a warp did not advance{% endif %} |
| DSA / GEMM | Domain-Specific Accelerator / General Matrix Multiplication{% if zh %}，领域专用加速器 / 通用矩阵乘法{% endif %} |
| DMA | Direct Memory Access{% if zh %}，直接内存访问{% endif %} |
| Bubble / Overlap | {% if zh %}流水线空档 / 同一时间里不同操作共同执行的部分{% else %}Idle pipeline interval / time during which operations run concurrently{% endif %} |
| TMA / TMEM | Tensor Memory Accelerator / Tensor Memory{% if zh %}，异步搬运硬件 / 张量存储{% endif %} |

{% if zh %}微基准设计可以从 [Wong 等人的 GPU 微架构测量](https://doi.org/10.1109/ISPASS.2010.5452013)和 [Mei 与 Chu 的存储层次研究](https://arxiv.org/abs/1509.02308)读起。也可以从 [CUDA MODE 的课程索引](https://github.com/cuda-mode/lectures)找配套练习。{% else %}For microbenchmark design, see [Wong et al. on GPU microarchitecture](https://doi.org/10.1109/ISPASS.2010.5452013), [Mei and Chu on the memory hierarchy](https://arxiv.org/abs/1509.02308) and the [CUDA MODE lecture index](https://github.com/cuda-mode/lectures).{% endif %}
</details>

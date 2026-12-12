{% assign zh = false %}{% if page.lang == "zh-CN" %}{% assign zh = true %}{% endif %}

### {% if zh %}用 nsys 找出哪些操作在同一时刻运行{% else %}Use nsys to find concurrent operations{% endif %}
{: #nsys-trace}

{% if zh %}
先用 [Nsight Systems](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) 记录 CUDA 操作。下面用 2025.5.2 跑[同一个探针](#reproduce)，把 GPU 上每次拷贝和 kernel 的开始时间、持续时间及 stream 导成 CSV。
{% else %}
Use [Nsight Systems](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) to trace CUDA operations. These commands ran [the same probe](#reproduce) under 2025.5.2 and exported start, duration and stream for every GPU copy and kernel.
{% endif %}

```bash
nsys profile -t cuda --sample=none --cpuctxsw=none -o step ./gpu_probe --profile
nsys stats --report cuda_gpu_trace --format csv --output . step.nsys-rep
```

<figure class="pr-fig" aria-labelledby="trace-title" markdown="0">
  <figcaption id="trace-title">{% if zh %}同一条 stream 上的四次启动 · RTX 4090 实测{% else %}Four launches on one stream · RTX 4090 trace{% endif %}</figcaption>
  <div class="pr-timeline">
    <span>{% if zh %}链数{% else %}Chains{% endif %}</span><div class="pr-axis">{% for n in (0..4) %}<span>{{ n | times: 4 }}</span>{% endfor %}</div><b>{% if zh %}耗时{% else %}Time{% endif %}</b>
    {% assign starts = "4295293 7883509 10842440 13475354" | split: " " %}
    {% assign durations = "1319689 695300 365187 198241" | split: " " %}
    {% assign counts = "1 2 4 8" | split: " " %}
    {% for start in starts %}{% assign duration = durations[forloop.index0] %}
    <span>{{ counts[forloop.index0] }}</span><span class="pr-track" title="{{ start | divided_by: 1000000.0 | round: 3 }} ms"><i style="margin-left:{{ start | divided_by: 160000.0 }}%;width:{{ duration | divided_by: 160000.0 }}%"></i></span><b>{{ duration | divided_by: 1000000.0 | round: 3 }}</b>
    {% endfor %}
  </div>
  <p>{% if zh %}横轴与耗时单位均为 ms。零点是第一次主机到设备拷贝的起点。蓝条包括预热和计时段，拷贝省略。{% else %}Start times and durations are in ms. Zero marks the first host-to-device copy. Blue bars include warmup and timed loads. Copies are omitted.{% endif %}</p>
</figure>

{% if zh %}
例如单链从 4.295 ms 开始，约 5.615 ms 结束，双链从 7.884 ms 才开始。两者没有重叠。中间的空白只说明这两个 kernel 都没在跑。[完整的九条记录](/assets/code/profiling/probe_trace.csv)里还有拷贝，其他进程也能用这块 GPU。

再看另一次采集的 [ncu 活跃周期](/assets/code/profiling/probe_activity.csv)。单链的 L2 平均活跃 7,798.28 周期，FMA 管道平均活跃 256 周期。两个计数来自不同硬件实例，没有起止时刻，无法还原出谁先谁后。下载[绘图脚本](/assets/code/profiling/plot_activity.py)，每一列只比较同一引擎在不同 kernel 中的活动量。
{% else %}
The first kernel starts at 4.295 ms and ends around 5.615 ms. The second starts at 7.884 ms. They do not overlap. The gap tells us only that neither kernel was running. [All nine records](/assets/code/profiling/probe_trace.csv) include copies, and other processes can use this GPU.

In a separate [ncu collection](/assets/code/profiling/probe_activity.csv), one chain averaged 7,798.28 active cycles per L2 slice and 256 per FMA pipe instance. The counters describe different hardware instances and carry no start times. The [plotting script](/assets/code/profiling/plot_activity.py) compares kernels within each engine independently.
{% endif %}

```bash
python3 plot_activity.py probe_activity.csv  # Matplotlib → activity.svg
```

<details class="pr-detail" markdown="1">
<summary>{% if zh %}何时用硬件计数器、采样，何时插桩？{% else %}When to count, sample or instrument{% endif %}</summary>

{% if zh %}
- **统计总量。** 性能监控单元（PMU）在硬件里累加事件，工具可通过 [CUPTI](https://docs.nvidia.com/cupti/) 读取。可同时记录的事件有限，本机对单次启动收集 `basic` 就用了 8 轮。先在分析器外计时，再单独采指标。
- **找到热点。** PC 采样周期性抽取 warp 的指令位置和状态。本机 ncu 2025.4.1 默认自动选择间隔。手动设 `--warp-sampling-interval n` 时，间隔是 2 的 (5 + n) 次方个周期，填 0 和 6 分别对应 32 和 2,048 周期。[PM Sampling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#pm-sampling) 给一部分性能指标加上时间戳，能看一段时间内的变化。逐次操作是否重叠仍要看起止记录。
- **检查具体值和执行路径。** 插桩会在选中的位置插入记录指令。GVProf 用 Sanitizer API 查重复的内存值。CUDAAdvisor 和 CUDA Flux 都用 LLVM 插桩，前者分析控制流和数据流，后者统计动态指令组合。只有在计数和采样回答不了问题时，才需要这类细节。[DrGPU 的相关工作](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=2)提到过百倍至千倍的开销，实际代价取决于插桩点和记录量。
{% else %}
- **Totals.** The performance monitoring unit (PMU) counts hardware events. Tools can read them through [CUPTI](https://docs.nvidia.com/cupti/). Only some events can be collected together. A single launch under `basic` took eight passes here. Measure baseline time independently.
- **Hotspots.** PC sampling periodically records a warp’s instruction address and state. The local ncu 2025.4.1 defaults to automatic selection. Setting `--warp-sampling-interval n` requests a period of 2^(5 + n) cycles, so 0 and 6 select 32 and 2,048 cycles respectively. [PM Sampling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#pm-sampling) adds timestamps to a subset of performance metrics. To check overlap between specific operations, inspect their start and end times.
- **Values and paths.** Instrumentation adds recording instructions at selected sites. GVProf uses the Sanitizer API to find redundant memory values. CUDAAdvisor and CUDA Flux use LLVM instrumentation to inspect control and data flow and characterize the dynamic instruction mix, respectively. Use this detail when sampling falls short. [DrGPU’s related work](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=2) discusses slowdowns of 100–1,000×. Cost depends on placement and logging volume.
{% endif %}

</details>

{% assign zh = false %}
{% if page.lang == "zh-CN" %}{% assign zh = true %}{% endif %}

### {% if zh %}用 ncu 查一个 kernel{% else %}Inspect one kernel with ncu{% endif %}
{: #ncu-reference}

{% if zh %}
先用 `basic` 看计算和访存哪一侧更忙。若两边都低，先看调度器有没有可发射的 warp。若访存侧高，先查哪一级搬了多少数据。下面的清单来自 RTX 4090 上的 Nsight Compute 2025.4.1。换卡或升级后，可用同一批命令查本机支持的名称。
{% else %}
Start with `basic` to compare compute and memory throughput. If both are low, check whether the scheduler has eligible warps. If memory throughput is high, trace the bytes through each level. The listings below come from Nsight Compute 2025.4.1 on an RTX 4090. Run the queries again after changing GPUs or tool versions.
{% endif %}

<details class="pr-detail" markdown="1">
<summary>{% if zh %}采集报告 · 从 basic 到指定 section 和 full{% else %}Collect a report with basic, selected sections or full{% endif %}</summary>

{% if zh %}
以下 Bash 示例用[复现实验](#reproduce)里的 `gpu_probe`。先保存基础报告，再从已有报告导出 CSV。第二条命令直接读取文件，无需重跑 kernel。
{% else %}
These Bash examples use `gpu_probe` from the [reproduction guide](#reproduce). Save the basic report, then export its counters to CSV. The second command reads the file without rerunning the kernel.
{% endif %}

```bash
ncu --clock-control none --cache-control none \
  --set basic -o report_basic ./gpu_probe --profile
ncu -i report_basic.ncu-rep --page raw --csv --log-file basic.csv
```

{% if zh %}
**把调度和访存放在一起看。** 比较发射率、warp 等待原因与缓存访问，再决定要不要追到具体指令。
{% else %}
**Compare scheduling with memory traffic.** Check issue activity, warp stalls and cache accesses together before inspecting individual instructions.
{% endif %}

```bash
ncu --clock-control none --cache-control none \
  --section SpeedOfLight --section SchedulerStats \
  --section WarpStateStats --section MemoryWorkloadAnalysis \
  -o report_focus ./gpu_probe --profile
```

{% if zh %}
**要定位到源码行时**，用 `nvcc -lineinfo` 编译。在这个例子里只采第一次启动。打开报告的 Source 页，对照 CUDA 源码、SASS 和停顿采样。
{% else %}
**To find a source line**, compile with `nvcc -lineinfo`. This example profiles only the first launch. Use the Source page to match CUDA lines to SASS instructions and stall samples.
{% endif %}

```bash
ncu --clock-control none --cache-control none \
  --set full --launch-count 1 --import-source yes \
  -o report_full ./gpu_probe --profile
```

{% if zh %}
`none` 让 ncu 不锁频、不在每轮前主动清缓存。各轮的频率和缓存热度可能不同。采集多组硬件计数器时，工具可能[重放 kernel](https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html#kernel-replay)，某些指标还需要插桩。验证加速比时，在 profiler 外重新计时。
{% else %}
The two `none` settings leave clocks alone and skip cache flushing. Clock rates and warm cache contents can vary between passes. Collecting multiple counter groups may require [kernel replay](https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html#kernel-replay), and some metrics require instrumentation. Measure speedup in a separate run outside the profiler.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}按问题选报告 · 6 个 set 和 25 个 section{% else %}Choose a report by question · 6 sets and 25 sections{% endif %}</summary>

{% if zh %}
`--set` 选择一组报告，`--section` 只挑要看的部分。下表的数量是 `--list-sets` 估计的指标数。一次能同时采多少指标还取决于硬件。`full` 也有范围，例如 `PmSampling_WarpStates` 属于 `pmsampling`，不在这版 `full` 里。
{% else %}
Use `--set` for a bundle or `--section` for individual reports. The counts are metric estimates from `--list-sets`. Hardware determines which metrics fit in a single pass. Even `full` leaves out some sections. For example, `PmSampling_WarpStates` is in `pmsampling` and absent from this version of `full`.
{% endif %}

| Set | {% if zh %}指标数估计{% else %}Est. metrics{% endif %} | {% if zh %}什么时候用{% else %}When to use it{% endif %} |
| --- | ---: | --- |
| `basic` | 213 | {% if zh %}默认概览，含启动、占用率、吞吐和负载分布{% else %}Default overview of launch, occupancy, throughput and balance{% endif %} |
| `detailed` | 996 | {% if zh %}补看计算、访存、源码、Roofline 和 Tile{% else %}Add compute, memory, source, Roofline and Tile detail{% endif %} |
| `full` | 8,051 | {% if zh %}聚焦少数启动，查指令、调度、等待和分层 Roofline{% else %}Inspect instructions, scheduling, stalls and hierarchical roofs on a few launches{% endif %} |
| `nvlink` | 122 | {% if zh %}核对 GPU 互连拓扑和流量{% else %}Check interconnect topology and traffic{% endif %} |
| `pmsampling` | 550 | {% if zh %}观察 kernel 内部的阶段变化{% else %}Track changes during a kernel{% endif %} |
| `roofline` | 6,679 | {% if zh %}比较不同精度和存储层级的上限{% else %}Compare limits across precisions and memory levels{% endif %} |

```bash
ncu --list-sets
ncu --list-sections
ncu --section SchedulerStats --list-metrics
```

{% if zh %}
下面用的是命令行识别的 [section 标识符](https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html#sections-and-rules)。例如报告标题里的 GPU Speed Of Light Throughput 对应 `SpeedOfLight`。这一版从访存表查命中率，从 `SourceCounters` 查分支效率。
{% else %}
Use the [section identifiers](https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html#sections-and-rules) accepted by the CLI. For example, the heading GPU Speed Of Light Throughput maps to `SpeedOfLight`. This version puts cache hit rates in the memory tables and branch efficiency in `SourceCounters`.
{% endif %}

| {% if zh %}要回答的问题{% else %}Question{% endif %} | `--section` |
| --- | --- |
| {% if zh %}计算和访存谁更忙？各 SM 的负载均匀吗？{% else %}Which resources are busy? Is work balanced across SMs?{% endif %} | `SpeedOfLight` · `WorkloadDistribution` |
| {% if zh %}网格、线程块、寄存器或共享内存是否限制驻留 warp 数？{% else %}Do grid, block, register or shared memory limits reduce residency?{% endif %} | `LaunchStats` · `Occupancy` |
| {% if zh %}调度器多久能发射一次？warp 在等什么？{% else %}How often can schedulers issue? What do warps wait for?{% endif %} | `SchedulerStats` · `WarpStateStats` |
| {% if zh %}哪条算术管道最忙？执行了哪些指令？{% else %}Which pipelines and instruction types dominate?{% endif %} | `ComputeWorkloadAnalysis` · `InstructionStats` |
| {% if zh %}分支在哪里发散？停顿集中在哪条 SASS？{% else %}Where do branches diverge and stalls cluster in SASS?{% endif %} | `SourceCounters` |
| {% if zh %}L1/TEX、L2、DRAM 之间搬了多少数据？{% else %}How much data moves between L1/TEX, L2 and DRAM?{% endif %} | `MemoryWorkloadAnalysis` · `MemoryWorkloadAnalysis_Chart` |
| {% if zh %}一次请求触及几个扇区？命中率和共享内存 bank 冲突如何？{% else %}How many sectors per request, cache hits and shared bank conflicts?{% endif %} | `MemoryWorkloadAnalysis_Tables` |
| {% if zh %}哪些阶段的计数器或 warp 状态变了？{% else %}When do counters or warp states change?{% endif %} | `PmSampling` · `PmSampling_WarpStates` |
| {% if zh %}算术强度落在 Roofline 的哪里？{% else %}Where does the kernel sit on the Roofline?{% endif %} | `SpeedOfLight_RooflineChart` |
| {% if zh %}FP64、FP32 在各层分别受什么限制？{% else %}What limits FP64 and FP32 at each level?{% endif %} | `SpeedOfLight_HierarchicalDoubleRooflineChart` · `SpeedOfLight_HierarchicalSingleRooflineChart` |
| {% if zh %}FP16、Tensor Core 距离各层上限多远？{% else %}How close are FP16 and Tensor Core workloads to each roof?{% endif %} | `SpeedOfLight_HierarchicalHalfRooflineChart` · `SpeedOfLight_HierarchicalTensorRooflineChart` |
| {% if zh %}设备如何互连？哪些 NVLink 链路有流量？{% else %}How are GPUs connected and which NVLink paths carry traffic?{% endif %} | `Nvlink` · `Nvlink_Topology` · `Nvlink_Tables` |
| {% if zh %}是否有芯片间链路？主机内存的 NUMA 距离如何？{% else %}Is there a chip-to-chip link? Which NUMA nodes are nearby?{% endif %} | `C2CLink` · `NumaAffinity` |
| {% if zh %}Tile IR kernel 怎样启动、占用了哪些资源？{% else %}How was a Tile IR kernel launched and which resources did it use?{% endif %} | `Tile` |

{% if zh %}
清单列出本机安装的报告模板。能否得到数据还要看设备和工作负载，例如 RTX 4090 无法提供 NVLink 流量。
{% else %}
This lists installed templates. Data availability depends on the device and workload. For instance, an RTX 4090 cannot report NVLink traffic.
{% endif %}

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}解释诊断提示 · 24 条分析规则{% else %}Interpret findings · 24 analysis rules{% endif %}</summary>

{% if zh %}
ncu 默认对已采集的数据应用适用规则。下面只运行顶层瓶颈规则。若它提示调度不足，下一步就查 `SchedulerStats` 的 eligible warps 和发射率，验证这个判断。
{% else %}
By default, ncu runs the applicable rules on the collected data. The example limits analysis to the top-level bottleneck rule. If the result points to scheduling, check eligible warps and issue rate in `SchedulerStats`.
{% endif %}

```bash
ncu --list-rules
ncu --clock-control none --cache-control none \
  --set basic --rule SOLBottleneck ./gpu_probe --profile
```

| {% if zh %}下一步查什么{% else %}Where to investigate{% endif %} | `--rule` |
| --- | --- |
| {% if zh %}吞吐上限和浮点 Roofline{% else %}Throughput and floating-point roofs{% endif %} | `SOLBottleneck` · `SOLFPRoofline` |
| {% if zh %}启动形状、理论与实际占用率{% else %}Launch shape, theoretical and achieved occupancy{% endif %} | `LaunchConfiguration` · `TheoreticalOccupancy` · `AchievedOccupancy` |
| {% if zh %}执行单元间负载、Tile 资源{% else %}Load imbalance and Tile resources{% endif %} | `WorkloadImbalance` · `TileAnalysis` |
| {% if zh %}发射空槽、等待与分支发散{% else %}Unused issue slots, stalls and divergent branches{% endif %} | `IssueSlotUtilization` · `CPIStall` · `ThreadDivergence` |
| {% if zh %}计算瓶颈与浮点指令组成{% else %}Compute limits and floating-point instruction mix{% endif %} | `Compute` · `FPInstructions` |
| {% if zh %}高利用率管道和低吞吐管道{% else %}Busy pipelines and slow pipelines{% endif %} | `HighPipeUtilization` · `SlowPipeLimiter` |
| {% if zh %}访存瓶颈、慢速地址空间、局部内存和寄存器溢出{% else %}Memory limits, slow apertures, local memory and spills{% endif %} | `Memory` · `MemoryApertureUsage` · `LocalMemoryUsage` |
| {% if zh %}全局访存合并、缓存访问模式、L2 压缩{% else %}Global coalescing, cache access patterns and L2 compression{% endif %} | `UncoalescedGlobalAccess` · `MemoryCacheAccessPattern` · `MemoryL2Compression` |
| {% if zh %}共享内存访问效率和 bank 冲突{% else %}Shared memory access efficiency and bank conflicts{% endif %} | `UncoalescedSharedAccess` · `SharedMemoryConflicts` |
| {% if zh %}指令地址采样和硬件计数器采样质量{% else %}Program counter and performance monitor sample quality{% endif %} | `PCSamplingData` · `PMSamplingData` |

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}读懂指标名 · 计数器、后缀与 4 种选择器{% else %}Decode metric names · counters, suffixes and four selectors{% endif %}</summary>

{% if zh %}
以 `dram__bytes_read.sum.per_second` 为例。`dram` 指显存，`bytes_read` 是读取字节数，`sum` 把各实例相加，`per_second` 再换算成每秒读取的字节数。去掉最后一段得到总读取量，保留它得到读带宽。
{% else %}
Read `dram__bytes_read.sum.per_second` from left to right. The DRAM counter records bytes read, `sum` combines the hardware instances and `per_second` converts that total to bytes per second. Drop the last suffix for volume. Keep it for bandwidth.
{% endif %}

| {% if zh %}后缀{% else %}Suffix{% endif %} | {% if zh %}读数口径{% else %}What it measures{% endif %} |
| --- | --- |
| `.avg` · `.min` · `.max` · `.sum` | {% if zh %}同类硬件实例的均值、最小值、最大值、总和。若要比较多轮结果，还需单独统计每轮读数。{% else %}Mean, minimum, maximum and sum across hardware instances within a launch. Repeated runs need a separate average.{% endif %} |
| `.per_cycle_elapsed` · `.per_cycle_active` | {% if zh %}分别除以该单元经历的周期、活跃的周期。空闲时间只进入前一个分母。{% else %}Per elapsed cycle or per active cycle of that unit. Only the first denominator includes idle cycles.{% endif %} |
| `.pct_of_peak_sustained_elapsed` · `.pct_of_peak_sustained_active` | {% if zh %}相对持续峰值的百分比，分别按全部或活跃周期计算。{% else %}Percent of sustained peak over elapsed or active cycles.{% endif %} |
| `.ratio` · `.pct` | {% if zh %}比率及其百分数形式，常见于命中率。{% else %}Ratio or percentage, common for cache hits.{% endif %} |

{% if zh %}
本机 `--query-metrics` 返回 **3,001** 个常规指标基名，PM 采样查询返回 **1,802** 个。两份清单有重叠。先查基名，再用 `suffix` 查有效的完整名称。`all` 列出所有完整名称，输出较长。
{% else %}
The local query listed **3,001** profiling base names and **1,802** PM sampling base names. The lists overlap. Look up a base name first, then query its valid suffixes. The `all` mode lists every full name and produces a large file.
{% endif %}

```bash
ncu --query-metrics
ncu --query-metrics-mode base > base.txt
ncu --query-metrics-mode suffix --metrics sm__throughput,dram__bytes_read
ncu --query-metrics-mode all > all.txt
ncu --query-metrics-collection groups
ncu --query-metrics-collection pmsampling > pm.txt
```

{% if zh %}
`--metrics` 接受逗号分隔的指标或选择器。单个指标只能加一种前缀。下表左列可直接传给 `--metrics`，详见 [CLI 选择器](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#command-line-options-profile)。
{% else %}
Pass a comma-separated list to `--metrics`. Each metric accepts one prefix. Each row below gives a valid argument. See the [CLI selectors](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#command-line-options-profile).
{% endif %}

| {% if zh %}参数{% else %}Argument{% endif %} | {% if zh %}选择方式{% else %}Selection{% endif %} |
| --- | --- |
| `'regex:^dram__bytes_read\.sum$'` | {% if zh %}正则默认匹配子串，首尾加锚点可精确限定。{% else %}Regex matches substrings by default. Anchors constrain both ends.{% endif %} |
| `group:memory__l2_cache_table` | {% if zh %}一次选择 L2 表的整组指标。{% else %}Collect the L2 table’s metric group.{% endif %} |
| `breakdown:sm__throughput` | {% if zh %}展开 SM 综合吞吐背后的输入指标。{% else %}Expand the inputs to the SM throughput metric.{% endif %} |
| `pmsampling:dram__bytes_read.sum` | {% if zh %}按时间采样显存读取量。仅支持单轮可采且无需修改 SASS 的指标。{% else %}Sample DRAM read volume over time. Requires a single pass and no SASS patching.{% endif %} |

</details>

<details class="pr-detail" markdown="1">
<summary>{% if zh %}按硬件单元找指标 · 导出六列周期数据{% else %}Find metrics by unit and export six cycle counters{% endif %}</summary>

{% if zh %}
指标开头的 `sm__` 指 SM，`smsp__` 指 SM 子分区，`l1tex__` 和 `lts__` 分别指 L1/TEX 和 L2 切片。下表列出这张卡可查询的完整名称。若全局读的扇区数很高，还要对照请求数和有效字节数，才能判断地址是否分散。
{% else %}
The prefixes `sm__`, `smsp__`, `l1tex__` and `lts__` identify the SM, SM subpartition, L1/TEX and L2 slice. The table lists full names available on this card. A high global load sector count needs context. Compare it with request count and useful bytes to check whether addresses are scattered.
{% endif %}

| {% if zh %}要查什么{% else %}Question{% endif %} | {% if zh %}指标{% else %}Metrics{% endif %} |
| --- | --- |
| {% if zh %}SM 和访存系统分别达到持续峰值的几成？{% else %}What fraction of peak did compute and memory reach?{% endif %} | `sm__throughput.avg.pct_of_peak_sustained_elapsed` · `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` |
| {% if zh %}每个 SM 平均经历多少周期？实际占用率多高？{% else %}How many cycles elapsed per SM? What occupancy was achieved?{% endif %} | `sm__cycles_elapsed.avg` · `sm__warps_active.avg.pct_of_peak_sustained_active` |
| {% if zh %}ALU 和 FMA 管道忙了多久？{% else %}How many cycles were the ALU and FMA pipes busy?{% endif %} | `sm__pipe_alu_cycles_active.avg` · `sm__pipe_fma_cycles_active.avg` |
| {% if zh %}Tensor 管道有多少 HMMA/QMMA 活跃周期？{% else %}How many Tensor cycles were active for HMMA/QMMA?{% endif %} | `sm__pipe_tensor_op_hmma_cycles_active_v2.avg` |
| {% if zh %}MIO 发射了多少指令？warp 为队列空位累计等了多少周期？{% else %}How many MIO instructions issued and how many warp cycles waited for queue space?{% endif %} | `sm__mio_inst_issued.sum` · `smsp__warps_issue_stalled_mio_throttle.sum` |
| {% if zh %}L1/TEX 处理了多少全局读扇区？整体扇区命中率多高？{% else %}How many global load sectors reached L1/TEX? What was the overall sector hit rate?{% endif %} | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` · `l1tex__t_sector_hit_rate.pct` |
| {% if zh %}L2 接收多少请求？整体扇区命中率和活跃周期如何？{% else %}How many L2 requests, what sector hit rate and how many active cycles?{% endif %} | `lts__t_requests.sum` · `lts__t_sector_hit_rate.pct` · `lts__cycles_active.avg` |
| {% if zh %}显存读写了多少字节？忙了多少周期？{% else %}How many DRAM bytes were read or written? How many cycles were active?{% endif %} | `dram__bytes_read.sum` · `dram__bytes_write.sum` · `dram__cycles_active.avg` |
| {% if zh %}活跃线程选择相同分支目标的比例多高？{% else %}How often did active threads choose the same branch target?{% endif %} | `smsp__sass_average_branch_targets_threads_uniform.pct` |

{% if zh %}
下面的 Bash 命令保留[实验 CSV]({{ '/assets/code/profiling/probe_activity.csv' | relative_url }}) 中的 HMMA 旧列名，方便逐列核对。2025.4.1 已把它标成弃用。新脚本可改用表中的 `_v2.avg`，并同步更新读取列名。两者都只覆盖 HMMA/QMMA。
{% else %}
This Bash command keeps the original HMMA column from the [experiment CSV]({{ '/assets/code/profiling/probe_activity.csv' | relative_url }}) for comparison. Version 2025.4.1 marks it deprecated. For a new script, use the `_v2.avg` name above and update the CSV reader too. Both counters cover HMMA/QMMA only.
{% endif %}

```bash
metrics=sm__cycles_elapsed.avg,sm__pipe_alu_cycles_active.avg
metrics+=,sm__pipe_fma_cycles_active.avg,sm__pipe_tensor_op_hmma_cycles_active.avg
metrics+=,dram__cycles_active.avg,lts__cycles_active.avg
ncu --clock-control none --cache-control none \
  --metrics "$metrics" --page raw --csv --log-file engines.csv \
  ./gpu_probe --profile
```

{% if zh %}
读取文件时，跳过以 `==` 开头的工具消息和表头下方的单位行，按列名取值。`sm__cycles_elapsed.avg` 是每个 SM 平均经历的周期。其余五列分别记录各单元的活跃周期。不同单元可以同时工作，DRAM 和 SM 的时钟也可能不同，不能把五项相加当作 kernel 时长。[NVIDIA 指标定义](https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html#metrics-structure)给出了各类计数器的聚合方式。
{% else %}
Skip tool messages starting with `==` and the units row under the header. Select columns by name. `sm__cycles_elapsed.avg` counts elapsed cycles per SM. The remaining columns count active cycles in their respective units. Units can operate concurrently and DRAM and SM clocks may differ, so adding them cannot give kernel duration. See [NVIDIA’s metric definitions](https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html#metrics-structure) for the aggregation rules.
{% endif %}

</details>

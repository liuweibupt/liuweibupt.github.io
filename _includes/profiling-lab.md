{% assign zh = false %}
{% if page.lang == "zh-CN" %}{% assign zh = true %}{% endif %}
{% assign lab = "/assets/code/profiling/" | relative_url %}
{% if zh %}
下载 [cpu_probe.cpp]({{ lab }}cpu_probe.cpp)、[gpu_probe.cu]({{ lab }}gpu_probe.cu) 和 [summarize.py]({{ lab }}summarize.py) 到同一个目录。2026 年 12 月 12 日的测试环境为 Linux、GCC 13.3、CUDA 13.1.115、驱动 610.57.04 和 Nsight Compute 2025.4.1。换显卡时请调整 `sm_89`。CPU 程序默认绑定当前逻辑核，也可以传入核号，本次用的是 40。若系统不允许读取 PMU，程序保留计时，计数器列留空。
{% else %}
Save [cpu_probe.cpp]({{ lab }}cpu_probe.cpp), [gpu_probe.cu]({{ lab }}gpu_probe.cu) and [summarize.py]({{ lab }}summarize.py) in one directory. For the December 12, 2026 runs I used Linux, GCC 13.3, CUDA 13.1.115, driver 610.57.04 and Nsight Compute 2025.4.1. Adjust `sm_89` for your GPU. The CPU program pins itself to the current logical CPU by default. I passed 40 on this machine. If PMU access is unavailable, the timer still runs and the counter fields stay blank.
{% endif %}

```bash
g++ -O3 -std=c++17 -march=native cpu_probe.cpp -o cpu_probe
./cpu_probe > cpu_results.csv
nvcc -O3 -std=c++17 -lineinfo -arch=sm_89 gpu_probe.cu -o gpu_probe
./gpu_probe > gpu_results.csv
python3 summarize.py cpu_results.csv gpu_results.csv
```

{% if zh %}
在 `nvcc` 命令里加 `-DLONG_WINDOW` 可以把预热和计时各加倍。改用 `-DSEGMENTS` 可以复现单链分段计时。下面用未加这两个宏的默认版本单独跑 profiler。第一条采集四组报告，后面三次只取指定计数器。为避免改动共享设备的状态，保留原时钟策略和缓存内容。
{% else %}
Add `-DLONG_WINDOW` to the `nvcc` command to double both passes. Use `-DSEGMENTS` instead to time eight intervals on one chain. Run the profiler separately on the default build. The first command collects four sections. Three further runs collect specific counters. I left clock policy and cache contents under normal system control on this shared device.
{% endif %}

```bash
ncu --clock-control none --cache-control none \
  --section SpeedOfLight --section SchedulerStats \
  --section WarpStateStats --section MemoryWorkloadAnalysis \
  --csv --log-file sections.csv ./gpu_probe --profile

metrics=smsp__inst_executed_op_global_ld.sum,smsp__cycles_active.sum
metrics+=,smsp__warps_issue_stalled_long_scoreboard.sum,smsp__issue_active.sum
metrics+=,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum
metrics+=,lts__t_sectors_srcunit_tex_op_read.sum
for i in 1 2 3; do
  ncu --clock-control none --cache-control none \
    --metrics "$metrics" --page raw --csv --log-file "profile-$i.csv" \
    ./gpu_probe --profile
done
python3 summarize.py --ncu sections.csv profile-{1,2,3}.csv > ncu_results.csv
```

{% if zh %}
**实验记录** · [CPU 首测]({{ lab }}cpu_results.csv) / [复测]({{ lab }}cpu_repeat.csv) · [GPU 首测]({{ lab }}gpu_results.csv) / [复测]({{ lab }}gpu_repeat.csv) / [长窗口]({{ lab }}gpu_long.csv) / [分段]({{ lab }}gpu_segments.csv) · [ncu 选取的指标]({{ lab }}ncu_results.csv)

`summarize.py` 从原始周期数和纳秒数重新计算中位数和四分位数。区间覆盖该批样本中间的 50%。`ncu` 的 section 和指标随版本和设备变化，可用 `ncu --list-sections` 和 `ncu --query-metrics` 查看本机支持的选项，详见 [CLI 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)。
{% else %}
**Lab data** · [CPU]({{ lab }}cpu_results.csv) / [repeat]({{ lab }}cpu_repeat.csv) · [GPU]({{ lab }}gpu_results.csv) / [repeat]({{ lab }}gpu_repeat.csv) / [long window]({{ lab }}gpu_long.csv) / [segments]({{ lab }}gpu_segments.csv) · [selected ncu metrics]({{ lab }}ncu_results.csv)

`summarize.py` recomputes medians and quartiles from integer cycles and nanoseconds. The interquartile range covers the middle 50% of a batch. Sections and metrics vary by device and release. Check `ncu --list-sections` and `ncu --query-metrics` on your machine. See the [CLI reference](https://docs.nvidia.com/nsight-compute/NsightComputeCli/).
{% endif %}

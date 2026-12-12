{% assign zh = false %}{% if page.lang == "zh-CN" %}{% assign zh = true %}{% endif %}
{% if zh %}
如果 `long_scoreboard` 很多，到底该改 L1 访问方式，还是让数据多留在 L2？[Hao 等人的 DrGPU](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=3) 先估计空掉的发射机会，再用计数器和微基准给不同原因分配权重。

第一步，按相同的 SM 和周期范围比较理想 IPC 与实际 IPC。论文在所研究的 GPU 上取每个 SM 每周期 4 条 warp 指令。假设实测为 2.5，则缺口是 **(4 − 2.5) / 4 = 37.5%**。完全没发射和只填满部分槽位，都会产生缺口。

第二步，针对设备内存这一支，把访存路径拆成三段。下式中 *m₁* 是 L1 未命中率，*m₂* 是到达 L2 的请求中又未命中的比例，*q* 是每个 warp 请求需要的平均 L1 访问次数。
{% else %}
If many warps stall on `long_scoreboard`, should you improve the L1 access pattern or keep more data in L2? [Hao et al.’s DrGPU](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=3) estimates unused issue capacity, then weights possible causes using counters and microbenchmarks.

First compare ideal and achieved IPC over the same SMs and cycles. The paper assumes four warp instructions per SM per cycle on the GPUs studied. At 2.5 the gap is **(4 − 2.5) / 4 = 37.5%**. Both empty and partially filled issue cycles contribute.

For the device memory branch, let *m₁* be the L1 miss rate, *m₂* the conditional miss rate among requests reaching L2, and *q* the mean number of L1 accesses per warp request.
{% endif %}

<div class="pr-eq" markdown="0">
<code>C₁ = L₁ + cc × (q − 1)</code>
<code>C₂ = m₁ × L₂</code>
<code>C<sub>DRAM</sub> = m₁ × m₂ × L<sub>DRAM</sub></code>
</div>

<figure class="pr-fig pr-model" aria-labelledby="model-title" markdown="0">
<figcaption id="model-title">{% if zh %}100 个请求中，有多少要访问显存？{% else %}How many of 100 requests reach DRAM?{% endif %}</figcaption>
<p>{% if zh %}模型演示。假设每层成本为 28、200 和 400 周期，每个请求访问一次 L1。拖动滑块观察下游请求如何变化。{% else %}Model example. Assume costs of 28, 200 and 400 cycles and one L1 access per request. Adjust the miss rates to see the downstream traffic.{% endif %}</p>
<div class="pr-knobs" hidden>
<label>L1 {% if zh %}未命中{% else %}misses{% endif %} <output for="pr-m1">40%</output><input id="pr-m1" type="range" min="0" max="100" step="5" value="40"></label>
<label>L2 {% if zh %}未命中{% else %}misses{% endif %} <output for="pr-m2">25%</output><input id="pr-m2" type="range" min="0" max="100" step="5" value="25"></label>
</div>
<div class="pr-route pr-traffic" role="status" aria-atomic="true">
{% assign counts = "100 40 10" | split: " " %}{% assign costs = "28 80 40" | split: " " %}{% assign levels = "L1 L2 DRAM" | split: " " %}
{% for level in levels %}<div><b>{{ level }}</b><span><strong>{{ counts[forloop.index0] }}</strong> {% if zh %}个请求{% else %}requests{% endif %}</span>
<small><em>{{ costs[forloop.index0] }}</em> {% if zh %}周期 / 初始请求{% else %}cycles per initial request{% endif %}</small></div>{% endfor %}
</div>
</figure>

{% if zh %}
初始状态下，100 次请求平均有 40 次到达 L2，10 次继续访问显存。三项权重为 28、80、40，**优先调查 L2**。如果把 L1 未命中率从 40% 降到 20%，后两项一起减半。可以先改布局，再检查 L2 读请求和整步耗时是否都下降。

这里用的分层成本只为演示。论文的 V100 示例中，每多一次 L1 访问的成本 *cc* 取 2 周期。换架构或指令要重新标定。直接代入从 SM 起算的累计延迟会重复计算路径，对重叠的请求求和也得不到墙钟时间。
{% else %}
Initially 40 of 100 requests reach L2 on average and 10 reach DRAM. The weights are 28, 80 and 40. **Investigate L2 first.** Halving the L1 miss rate to 20% halves both downstream terms. Try a layout change and check both L2 reads and time per step.

These are illustrative layer costs. The paper uses *cc* = 2 cycles per extra L1 access in its V100 example. Recalibrate when the architecture or operation changes. Cumulative latencies measured from the SM can double count earlier stages, and summing overlapping requests cannot recover elapsed time.
{% endif %}

<details class="pr-detail" markdown="1">
<summary>{% if zh %}DrGPU 的 5 类、13 种停顿各查什么？{% else %}DrGPU’s five groups and 13 stall reasons{% endif %}</summary>

{% if zh %}
[原论文图 1](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=4)从当时的 18 种 warp 状态中选了 13 种。这里按根因分组，编号对应表中不同原因。

| 类别 | 具体原因 | 继续检查 |
| --- | --- | --- |
| 设备内存 | ① 等待读取完成 ② 加载发不出去 | 分层延迟、条件未命中率、合并访问、队列压力 |
| 同步 | ③ CTA 内等待其他 warp ④ 等内存屏障 | 每块线程数、活跃 warp、各线程工作量、barrier 和 `__threadfence` 成本 |
| 指令 | ⑤ 退出前等写回 ⑥ 指令依赖 ⑦ 管线竞争 | 尾部 store、访存与 FP64 / 整数指令比例、整数 / 逻辑 / 分支 / FP32 / IMA 管线活跃度 |
| 共享内存 | ⑧ 等待共享内存访问 ⑨ 共享内存指令排队 | 每请求 bank 冲突数、单次访问成本、额外 wavefront、MIO 队列 |
| 其他 | ⑩ dispatch 受阻 ⑪ 常量缓存 ⑫ 无指令可取 ⑬ 等分支判定 | 寄存器读取、常量地址分散、指令缓存、分支路径 |

在设备内存、同步和共享内存三支都要检查驻留上限。先看架构能容纳多少 warp，再用每线程寄存器、每块共享内存和 block 大小计算理论驻留数，最后对照实际活跃 warp。理论就低，先看资源占用。理论高、实际低，检查小网格、尾波和负载不均。
{% else %}
[Figure 1](https://research.spec.org/icpe_proceedings/2023/proceedings/p43.pdf#page=4) selects 13 of the 18 warp states available at the time. Each numbered item below is one reason.

| Group | Causes | Evidence to collect |
| --- | --- | --- |
| Device memory | ① Waiting for data ② Delayed load issue | Layer costs, conditional misses, coalescing and queue pressure |
| Synchronization | ③ CTA barrier ④ Memory barrier | Block size, active warps, work imbalance, barrier and `__threadfence` costs |
| Instruction | ⑤ Stores pending at exit ⑥ Dependencies ⑦ Pipe contention | Tail stores, memory / FP64 / integer mix, integer / logic / branch / FP32 / IMA pipe activity |
| Shared memory | ⑧ Waiting for data ⑨ Delayed issue | Bank conflicts per request, shared latency, extra wavefronts and MIO queue |
| Other | ⑩ Dispatch ⑪ Constant cache ⑫ No instruction ⑬ Branch resolution | Register reads, constant address spread, instruction cache, divergent paths |

For both memory groups and synchronization, compare architectural warp capacity with the theoretical limit from registers per thread, shared memory per block and block size. Compare that with observed active warps. A low theoretical limit points to resource use. A gap between achieved and theoretical occupancy suggests checking grid size, the final wave and load balance.
{% endif %}
</details>

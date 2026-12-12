{% if page.lang == "zh-CN" %}
举个例子。若某次加载的结果用于下一条乘法，源码里被标记为等待的可能是那条乘法。沿寄存器依赖往前找生产者，再判断应该调整地址布局、提高并发，还是把不相关的计算插到等待期间。

<details class="pr-detail" markdown="1">
<summary>看到 long_scoreboard、wait、barrier 或 throttle，该追哪条线？</summary>

| Warp 状态 | 调度器看到什么 | 用什么验证 |
| --- | --- | --- |
| `long_scoreboard` | 等 L1TEX 路径的数据依赖 | 找依赖的加载，查 L1、L2、DRAM 流量和独立请求数 |
| `short_scoreboard` | 等 MIO 路径的数据依赖，常见于共享内存 | 查共享内存 bank 冲突、额外 wavefront 和指令类型 |
| `wait` | 等固定延迟的执行依赖 | 找前一条算术指令，尝试交错独立计算 |
| `barrier` | 等同一 CTA 的其他 warp 到达 | 比较各 warp 在 `__syncthreads()` 前的工作量 |
| `membar` | 等待内存顺序约束完成 | 先核实同步范围和正确性，再看屏障频率 |
| `branch_resolving` | 下一条指令地址取决于分支结果 | 查分支目标和每条指令的活跃线程数 |
| `selected` / `not_selected` | 获选发射 / 已就绪但其他 warp 获选 | 若发射槽已经很满，先保留现有并发度 |
| `mio_throttle` | 内存 I/O 队列缺少空位 | 查共享内存指令、特殊函数 MUFU 和动态分支 BRX / JMX |
| `lg_throttle` | 全局或局部内存指令队列拥堵 | 查 load/store 指令数量、寄存器溢出和合并访问 |
| `tex_throttle` | 纹理指令队列拥堵 | 查纹理指令密度与局部性 |
| `math_pipe_throttle` | 目标执行管线繁忙 | 对照各算术管线活跃周期与指令组合 |
| `drain` / `dispatch_stall` | 退出前等写回 / 已选中但派发受阻 | 查尾部写入和执行资源冲突 |
| `imc_miss` / `no_instruction` | 等立即数常量缓存 / 下一条指令尚未准备好 | 查常量访问、指令缓存和展开后的代码体积 |
| `sleeping` / `misc` | 线程阻塞或休眠 / 其他硬件原因 | 查显式休眠和等待循环，对照源码和相邻指令 |

本机 2025.4.1 的 PC 采样里有这 18 种状态。查询“无指令”时注意，常规计数器用 `no_instruction`，PC 采样用 `no_instructions`。

[官方 Warp Stall 定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-stall-reasons)给出等待条件。一个加载可能先堵住队列，再延误依赖它的计算。结合 Source 和 SASS 看因果顺序，规则给出的建议和预估收益都需要单独实验验证。
</details>
{% else %}
Consider a load followed by a multiply that consumes its result. The multiply can be the instruction marked as waiting. Follow the register back to its producer. Then try changing the address layout, increasing concurrency or scheduling independent work in between.

<details class="pr-detail" markdown="1">
<summary>How to investigate long_scoreboard, wait, barrier and throttle states</summary>

| Warp state | What the scheduler sees | Check next |
| --- | --- | --- |
| `long_scoreboard` | Dependency on an L1TEX operation | Producer load, L1/L2/DRAM traffic and independent requests |
| `short_scoreboard` | MIO dependency, often shared memory | Bank conflicts, extra wavefronts and instruction type |
| `wait` | Fixed-latency execution dependency | Previous arithmetic instruction and available independent work |
| `barrier` | Other warps in the CTA have yet to arrive | Work per warp before `__syncthreads()` |
| `membar` | Memory ordering operation pending | Required ordering scope and barrier frequency |
| `branch_resolving` | Waiting for a branch target | Active threads per instruction and control paths |
| `selected` / `not_selected` | Issued / eligible but another warp won | Check issue rate before changing occupancy |
| `mio_throttle` | Memory I/O queue full | Shared memory instructions, MUFU special functions and BRX / JMX dynamic branches |
| `lg_throttle` | Local or global load/store queue pressure | Instruction count, spills and coalescing |
| `tex_throttle` | Texture instruction queue pressure | Texture locality and instruction density |
| `math_pipe_throttle` | Execution pipe busy | Per-pipe activity and instruction mix |
| `drain` / `dispatch_stall` | Pending writes at exit / dispatch blocked | Tail stores and execution resource conflicts |
| `imc_miss` / `no_instruction` | Immediate constant cache miss / instruction unavailable | Constants, I-cache and unrolled code size |
| `sleeping` / `misc` | Blocked or sleeping threads / other hardware causes | Inspect sleep calls, polling and nearby instructions |

These 18 states are available for PC sampling in the local 2025.4.1 installation. For missing instructions, look for `no_instruction` in regular counters and `no_instructions` in PC sampling.

The [warp stall definitions](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-stall-reasons) describe waiting conditions. A load can first congest a queue and then delay its consumer. Trace the dependency in Source and SASS. Test rule suggestions and predicted savings in a separate run.
</details>
{% endif %}

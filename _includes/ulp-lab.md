{% assign zh = false %}
{% if page.lang == "zh-CN" %}{% assign zh = true %}{% endif %}
{% assign lab = "/assets/code/ulp/" | relative_url %}
{% if zh %}
**只重放历史案例**，下载 [oracle.hpp]({{ lab }}oracle.hpp) 和 [replay.cpp]({{ lab }}replay.cpp)。需要 C++17、GMP 和 MPFR 4.2 以上版本，无需 GPU。程序还检查了 binary32 在 ±1、零、最小正规数和最小次正规数附近的间距。
{% else %}
**Replay the historical case** with [oracle.hpp]({{ lab }}oracle.hpp) and [replay.cpp]({{ lab }}replay.cpp). This requires C++17, GMP and MPFR 4.2 or later. It runs on the CPU and checks binary32 spacing at ±1, zero, the smallest normal and the smallest subnormal.
{% endif %}

```bash
g++ -std=c++17 -O2 replay.cpp -lmpfr -lgmp -o replay
./replay > replay.csv
```

{% if zh %}
**运行两套 GPU 测试**，再下载 [sweep.cu]({{ lab }}sweep.cu) 和 [summarize.py]({{ lab }}summarize.py)。2026 年 12 月 12 日实测使用 Linux、GCC 13.3、MPFR 4.2.1、CUDA 13.1.115、驱动 610.57.04、GeForce RTX 4090。OpenCL 选用完整配置，编译时指定 `-cl-std=CL3.0` 并检查内核语言版本。需安装 OpenCL 开发库和支持 FP64 的驱动。多卡机器请核对首个 OpenCL 平台的首张 GPU 与 CUDA 设备 0 是否对应同一张卡，并按设备调整 `sm_89`。
{% else %}
**Run both GPU tests** with [sweep.cu]({{ lab }}sweep.cu) and [summarize.py]({{ lab }}summarize.py) in the same directory. I used Linux, GCC 13.3, MPFR 4.2.1, CUDA 13.1.115, driver 610.57.04 and a GeForce RTX 4090 on December 12, 2026. The full-profile OpenCL build requests `-cl-std=CL3.0` and checks the kernel language version. Install OpenCL development libraries and a driver supporting FP64. On multi-GPU systems, check that the first GPU on the first OpenCL platform matches CUDA device 0. Adjust `sm_89` for your GPU.
{% endif %}

```bash
nvcc -std=c++17 -O2 -arch=sm_89 sweep.cu \
  -lOpenCL -lmpfr -lgmp -o sweep
nvcc -std=c++17 -O2 -arch=sm_89 -DRELAXED --use_fast_math \
  sweep.cu -lOpenCL -lmpfr -lgmp -o fast
./sweep 256 > default.csv
./fast 256 > fast.csv
python3 summarize.py default.csv fast.csv > summary.csv
```

{% if zh %}
[案例复算 CSV]({{ lab }}replay.csv) · [分组统计 CSV]({{ lab }}summary.csv) · [逐点结果 ZIP，约 1.7 MB]({{ lab }}samples.zip)

每个 CSV 的 `grid` 部分包含 32,768 行，每行有两套 API 的输出。`issue` 和 `large` 两行只记录两个额外的 FP64 案例，不参与网格统计。把上面两次运行的 256 改成 512 后，我得到的两个文件分别与原文件逐字节相同。这批 GPU 样本都是有限、非零的正规结果，未覆盖特殊值和整个输入域。
{% else %}
[Replay CSV]({{ lab }}replay.csv) · [Summary CSV]({{ lab }}summary.csv) · [Per-input results, ZIP, about 1.7 MB]({{ lab }}samples.zip)

Each device CSV contains 32,768 `grid` rows with both API outputs. The extra FP64 cases labelled `issue` and `large` are excluded from the grid statistics. Repeating both runs at 512 bits instead of 256 produced byte-identical files for each mode. The GPU samples cover a limited domain and all measured outputs were finite, nonzero and normal.
{% endif %}

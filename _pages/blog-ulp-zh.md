---
layout: single
gpu_article: ulp
type: blog-translation
title: "同一个 sinpi 结果，怎么从 2.09 ULP 变成了 4.80 ULP？"
permalink: /blog/ulp/zh/
author_profile: true
lang: zh-CN
alternate:
  url: /blog/ulp/
  lang: en-US
  label: English
excerpt: "复算一次 SYCL-CTS 的精度争议，用 MPFR 检验 OpenCL 和 CUDA，再看快速数学下 log 偏了 6,009 ULP 为什么仍在误差范围内。"
---

一条测试要求 `sinpi(x)` 的误差不超过 4 ULP。设备返回的数没变，我用 MPFR 复算了两次。第一次得到 **2.09 ULP，通过**。第二次得到 **4.80 ULP，超限**。

两次计算的差别只有一行。第一次，我把日志里的十进制数交给了高精度库。第二次，我把设备收到的那 64 位交给了它。

<details class="article-contents">
<summary>文章目录</summary>
<ol>
<li><a href="#replay">重放一次精度争议</a></li>
<li><a href="#ruler">在 1.0 附近数格子</a></li>
<li><a href="#oracle">参考值也要验算</a></li>
<li><a href="#sweep">同一张卡，两套 API</a></li>
<li><a href="#fast-log">log 的 6,009 ULP</a></li>
<li><a href="#exceptions">零和 NaN 怎么验</a></li>
<li><a href="#reproduce">代码和逐点数据</a></li>
</ol>
</details>

## 日志里的小数漏掉了什么？
{: #replay}

`sinpi(x)` 计算的是 sin(πx)。[SYCL-CTS #860](https://github.com/KhronosGroup/SYCL-CTS/issues/860) 给出的输入是 `0.8783900046`。按最近偶数舍入，把这个十进制数存进 `double`，就得到了下面这个略大的数。

```text
0.87839000460000005165994707567733712494373321533203125
```

{% include ulp-replay.html %}

输入只向上挪了约 0.465 个输入 ULP。这里的正弦曲线正在下降，两个函数真值相差约 **2.713 个输出 ULP**，恰好把原先的 2.087 推到了 4.800。报告人随后也[更正了判断](https://github.com/KhronosGroup/SYCL-CTS/issues/860#issuecomment-1928643238)。

我又把这串输入位交给本机 RTX 4090。OpenCL C 3.0 和 CUDA 都返回 `0x1.7dc5344149042p-2`，和当时测试套件的参考结果一致。它离正确舍入的结果 **0 步**，离数学真值仍有 **0.200294 ULP** 的距离。

所以重放浮点问题时，我会在日志里同时记下输入和输出，用 C 的 `%a` 打印十六进制浮点数。若还要查 NaN 的符号或载荷，就直接保存原始位模式。

## 相邻两个数，怎么会差 2 ULP？
{: #ruler}

ULP 是末位单位。用 [OpenCL C 的定义](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#relative-error-as-ulps)，先把函数的精确实数结果记作 *r*。当它夹在两个相邻的有限浮点数之间时，两数之差就是一格。若它恰好落在格点上，取最近的两个不同有限浮点数之间的距离。然后用绝对误差除以这一格的大小。

{% include ulp-ruler.html %}

在 1.0 这里，向上走一步恰好跨了两格。这也是 [OpenCL-CTS 的 FP32 误差函数](https://github.com/KhronosGroup/OpenCL-CTS/blob/582a46ed63f96481ac28acc35b4c8a4cd5c1f3aa/test_common/harness/errorHelpers.cpp#L471-L490)给 2 的幂单独分支的原因。往零走，格子也有下限。保留次正规数时，binary32 在最小正规数、次正规数和零处都用 2⁻¹⁴⁹，binary64 的下限为 2⁻¹⁰⁷⁴。

[CUDA 13.1 数学函数表](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#cuda-c-mathematical-standard-library-functions)把库函数结果和目标精度下正确舍入的值比较。下文把从一个数走到另一个数所需的相邻跳转次数记作**步数**。对本次同号、非零、有限的输出，可以直接把位模式当无符号整数，取差的绝对值。

## 怎样验证参考值本身？
{: #oracle}

测试里常把参考值叫作 golden。拿 `sinpi` 来说，最容易写的版本就是先算 π × x，再调用 `sin`。把 x 取成 **2⁴⁰ + ¼** 试试。它在 binary64 中能精确表示，整数部分是偶数，答案正好是 √2 / 2。

<div class="fence-table" markdown="1">

| 计算路径 | 最终 binary64 结果 | 相对真值的绝对误差 |
| --- | --- | ---: |
| 主机 `double` 乘 π 再算正弦 | `0x1.69e6fe22c46f7p-1` | 2.40 × 10¹² ULP |
| 主机 `long double` 计算再转回 | `0x1.6a09e9a5c50e9p-1` | 8.70 × 10⁸ ULP |
| GPU 的 `sinpi`，两套 API 一致 | `0x1.6a09e667f3bccp-1` | 0.565 ULP |
| MPFR 正确舍入到 binary64 | `0x1.6a09e667f3bcdp-1` | 0.435 ULP |

</div>

本机 `DBL_MANT_DIG` 为 53，`LDBL_MANT_DIG` 为 64。多出的 11 位确实有用，但在巨大整数上先乘近似的 π，已经丢掉了部分相位信息。[OpenCL-CTS 的参考实现](https://github.com/KhronosGroup/OpenCL-CTS/blob/582a46ed63f96481ac28acc35b4c8a4cd5c1f3aa/test_conformance/math_brute_force/reference_math.cpp#L3343-L3357)会先利用周期性缩小参数范围，再乘 π。排查时要看主机类型的有效位数和参考算法，设备端只需执行被测精度的函数。

我的参考程序直接用 [MPFR 的 `mpfr_sinpi`](https://www.mpfr.org/mpfr-current/mpfr.html#Transcendental-Functions)，分别向下、向上舍入，给真值画出上下界。

```cpp
mpfr_set_d(x, input, MPFR_RNDN);
mpfr_sinpi(lo, x, MPFR_RNDD);
mpfr_sinpi(hi, x, MPFR_RNDU);
```

如果两个端点舍入到同一个目标数，就能确定正确舍入值。算 ULP 误差时仍保留两个端点，用它们检查单位间距和误差的上下界。若结论不一致，程序会停下，提示提高精度。开头的案例用 128、256、512 位分别重算，三次输出的误差一致。遇到紧贴阈值的结果，应直接拿高精度上下界和阈值比较，避免显示时的舍入改变判定。

## 同一张 RTX 4090 上的 OpenCL 和 CUDA
{: #sweep}

我把 [0.5, 1) 等分成 4,096 段，每段取中点。所有输入都能在 binary32 和 binary64 中精确表示，两套 API 读同一份数据。为避免把不同的误差定义混在一起，下面对两套 API 都按**相对数学真值的 ULP 误差**统计。每格都是默认编译选项下这 4,096 个点里的最大值。

<div class="fence-table" markdown="1">

| 函数 | OpenCL FP32 | CUDA FP32 | OpenCL FP64 | CUDA FP64 |
| --- | ---: | ---: | ---: | ---: |
| `sinpi` | 1.342 | 0.945 | 1.255 | 1.255 |
| `sin` | 1.208 | 1.208 | 1.070 | 1.070 |
| `exp` | 1.381 | 1.381 | 0.774 | 0.774 |
| `log` | 0.813 | 0.813 | 0.525 | 0.525 |

</div>

换成与正确舍入值之间的步数，上面 16 组的最大值全是 **1 步**。即使最大值相同，逐点表现也有差别。FP32 的 `sinpi`，OpenCL 有 3,313 个点与正确舍入值一致，CUDA 有 3,725 个。这个区间只覆盖了输入空间的一小部分。

### 对照文档时先看表头

下表按 FP32 / FP64 排列。OpenCL 一列采用完整配置下普通函数的[单精度](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#table-ulp-float-math)和[双精度](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#table-ulp-double)要求。CUDA 的[标准函数](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#cuda-c-mathematical-standard-library-functions)和[扩展函数](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#non-standard-cuda-mathematical-functions)表给出了广泛测试中观测到的最大误差，未穷举所有输入。

<div class="fence-table" markdown="1">

| 函数 | OpenCL 允许上限，ULP | CUDA 文档最大误差，ULP |
| --- | --- | --- |
| `sinpi` | 4 / 4 | 1 / 2 |
| `sin` | 4 / 4 | 2 / 2 |
| `exp` | 3 / 3 | 2 / 1 |
| `log` | 3 / 3 | 1 / 1 |
| `sqrt` | 3 / 正确舍入 | 0 / 0 |

</div>

函数名也会误导人。OpenCL 的 `half_sin` 接受和返回 `float`，在规定输入范围内允许 8,192 ULP。真正以 `half` 运算的 `sin` 要查 [FP16 表](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#table-ulp-half-math)。`native_sin` 的精度由实现定义。

## 快速数学下，6,009 ULP 算不算超限？
{: #fast-log}

给 OpenCL 加上 `-cl-fast-relaxed-math`，CUDA 加上 `--use_fast_math`，再跑一遍。两边的 FP32 `log` 都有 3,779 个点的输出改变了。离 1 最近的输入是 `0x1.fff8p-1`，即 0.99993896484375。

| 这个输入的 FP32 结果 | 相对真值的误差 |
| --- | ---: |
| 默认 · `-0x1.0002p-14` | 0.010 ULP |
| 快速 · `-0x1.ffa61ep-15` | 6,008.510 ULP |

`log(x)` 越靠近零，浮点格子越密。这里一格只有 2⁻³⁷，绝对误差 4.372 × 10⁻⁸ 就能跨过六千多格。

从正确舍入值走到快速版本的输出，先走 256 步到达 −2⁻¹⁴。过了这里，每步缩短到 2⁻³⁸，还要走 11,505 步。合计 **11,761 步**，其中后半程的每一步只值半个原来的 ULP。

{% include ulp-log.html %}

在 [0.5, 2] 区间里，[OpenCL 放宽数学优化后的表格](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#table-float-ulp-relaxed)对 `log` 规定了 2⁻²¹ 的绝对误差上限。CUDA 在[快速模式下把 `logf` 换成 `__logf`](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#use-fast-math-effect)，[文档列出的绝对误差](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#single-precision-only-intrinsic-functions)是 2<sup>−21.41</sup>。这批样本的最大绝对误差在另一个输入 `0x1.1ab8p-1` 上出现，也低于两个数值。

## 零和 NaN 怎么验？
{: #exceptions}

两个浮点数相减，验不出零的符号。[OpenCL 的特殊值规则](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#additional-requirements-beyond-c99-tc2)要求普通 `sinpi` 对负整数返回负零。遇到 `sinpi(-1)`，我会先查 `signbit`。涉及次正规数时，还要查设备的 `CL_FP_DENORM` 和[编译选项](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html#compiler-options)，确认是否允许将极小值按零处理。

[OpenCL-CTS #1037](https://github.com/KhronosGroup/OpenCL-CTS/issues/1037) 记录了一个 `copysign` 问题。报告人怀疑 NaN 的符号在主机类型转换中丢失。[合入的修正](https://github.com/KhronosGroup/OpenCL-CTS/pull/1970)让 FP64 测试直接走双精度路径，[参考函数](https://github.com/KhronosGroup/OpenCL-CTS/blob/582a46ed63f96481ac28acc35b4c8a4cd5c1f3aa/test_conformance/math_brute_force/reference_math.cpp#L1087-L1098)从两个参数分别取幅度位和符号位。遇到这类问题，增加 MPFR 位数也找不回已经丢掉的符号。

## 复现实验
{: #reproduce}

{% include ulp-lab.md %}

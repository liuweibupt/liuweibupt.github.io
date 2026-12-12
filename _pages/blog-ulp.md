---
layout: single
gpu_article: ulp
type: blog
title: "How Did the Same sinpi Result Go from 2.09 to 4.80 ULP?"
permalink: /blog/ulp/
author_profile: true
lang: en-US
alternate:
  url: /blog/ulp/zh/
  lang: zh-CN
  label: 中文版
excerpt: "Revisit a SYCL-CTS accuracy dispute, test OpenCL and CUDA against MPFR, and see why a fast log result can be off by 6,009 ULP and still fall within the stated bounds."
---

A test gave `sinpi(x)` an error budget of 4 ULP. I took the reported device result and checked it twice with MPFR. The first time it **passed at 2.09 ULP**. The second time it **failed at 4.80 ULP**.

Only one line changed. On the first pass, I gave the high-precision library the decimal input printed in the log. On the second, I gave it the 64 bits the device received.

<details class="article-contents">
<summary>On this page</summary>
<ol>
<li><a href="#replay">Replaying the dispute</a></li>
<li><a href="#ruler">Counting steps near 1.0</a></li>
<li><a href="#oracle">Checking the reference</a></li>
<li><a href="#sweep">Two APIs, one GPU</a></li>
<li><a href="#fast-log">A log off by 6,009 ULP</a></li>
<li><a href="#exceptions">Signed zeros and NaNs</a></li>
<li><a href="#reproduce">Code and sample data</a></li>
</ol>
</details>

## What did the decimal input leave out?
{: #replay}

`sinpi(x)` computes sin(πx). The input in [SYCL-CTS #860](https://github.com/KhronosGroup/SYCL-CTS/issues/860) was `0.8783900046`. Storing that decimal in a `double` using round-to-nearest, ties-to-even gives a slightly larger number.

```text
0.87839000460000005165994707567733712494373321533203125
```

{% include ulp-replay.html %}

The input moved up by just 0.465 input ULP. The sine curve is falling here, and the two exact function values differ by about **2.713 output ULP**. That pushed the measured error from 2.087 to 4.800. The reporter later [corrected the assessment](https://github.com/KhronosGroup/SYCL-CTS/issues/860#issuecomment-1928643238).

I sent the same input bits to my RTX 4090. OpenCL C 3.0 and CUDA both returned `0x1.7dc5344149042p-2`, matching the test suite's original reference. That result is **0 steps** from the correctly rounded value and still **0.200294 ULP** from the exact mathematical answer.

For a reproducible floating-point test, I log both input and output using C's `%a` format for hexadecimal floating-point values. If a NaN's sign or payload matters, I save the raw bits.

## How can two adjacent numbers be 2 ULP apart?
{: #ruler}

ULP stands for unit in the last place. Under the [OpenCL C definition](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#relative-error-as-ulps), start with the exact real result *r*. If *r* falls between adjacent finite floating-point numbers, the gap between them is one ULP. If *r* is exactly representable, use the distance to its nearest distinct finite neighbor. Divide the absolute error by that spacing.

{% include ulp-ruler.html %}

One step up from 1.0 spans two of those units. That's why the [OpenCL-CTS FP32 error calculation](https://github.com/KhronosGroup/OpenCL-CTS/blob/582a46ed63f96481ac28acc35b4c8a4cd5c1f3aa/test_common/harness/errorHelpers.cpp#L471-L490) handles powers of two separately. As you move toward zero, the spacing reaches a floor. With subnormals preserved, binary32 uses 2⁻¹⁴⁹ at the smallest normal, throughout the subnormal range and at zero. The binary64 floor is 2⁻¹⁰⁷⁴.

The [CUDA 13.1 math tables](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#cuda-c-mathematical-standard-library-functions) compare a library result with the correctly rounded value in the target format. I call the distance between them the **step count**. Each move to an adjacent representable value counts as one step. For the finite, nonzero, same-sign pairs in this experiment, I can read both bit patterns as unsigned integers and take the absolute difference.

## How do you check the reference itself?
{: #oracle}

A test often treats its reference as the golden answer. The simplest way to write a reference for `sinpi` is to multiply π by x and call `sin`. Try **2⁴⁰ + ¼** for x. It fits exactly in binary64, and its integer part is even, so the answer is exactly √2 / 2.

<div class="fence-table" markdown="1">

| Computation | Final binary64 result | Absolute error in ULP |
| --- | --- | ---: |
| Host `sin(π × x)` in `double` | `0x1.69e6fe22c46f7p-1` | 2.40 × 10¹² ULP |
| Host `long double`, then cast back | `0x1.6a09e9a5c50e9p-1` | 8.70 × 10⁸ ULP |
| GPU `sinpi` on both APIs | `0x1.6a09e667f3bccp-1` | 0.565 ULP |
| MPFR rounded correctly to binary64 | `0x1.6a09e667f3bcdp-1` | 0.435 ULP |

</div>

On this host, `DBL_MANT_DIG` is 53 and `LDBL_MANT_DIG` is 64. The extra 11 bits help, but multiplying such a large argument by an approximation to π already loses some phase information. The [OpenCL-CTS reference implementation](https://github.com/KhronosGroup/OpenCL-CTS/blob/582a46ed63f96481ac28acc35b4c8a4cd5c1f3aa/test_conformance/math_brute_force/reference_math.cpp#L3343-L3357) uses periodicity to reduce the argument before multiplying by π. Check both the host type's precision and the reference algorithm. The device only needs to run the function at the precision under test.

I used [MPFR's `mpfr_sinpi`](https://www.mpfr.org/mpfr-current/mpfr.html#Transcendental-Functions) directly, rounding down and up to bracket the exact answer.

```cpp
mpfr_set_d(x, input, MPFR_RNDN);
mpfr_sinpi(lo, x, MPFR_RNDD);
mpfr_sinpi(hi, x, MPFR_RNDU);
```

If both endpoints round to the same value in the target format, that value is correctly rounded. I keep both endpoints to check the ULP spacing and bound the error. If the two bounds disagree on the reported result, the program stops and asks for more precision. Repeating the opening example at 128, 256 and 512 bits gave the same errors each time. For a result close to a threshold, compare the high-precision bounds directly with the limit before rounding for display.

## OpenCL and CUDA on the same RTX 4090
{: #sweep}

I split [0.5, 1) into 4,096 equal intervals and took the midpoint of each. Every input is exactly representable in both binary32 and binary64. Both APIs read the same data. To compare them on the same scale, I measured **ULP error against the exact mathematical result** for both. Each cell gives the largest error among the 4,096 inputs with default compiler settings.

<div class="fence-table" markdown="1">

| Function | OpenCL FP32 | CUDA FP32 | OpenCL FP64 | CUDA FP64 |
| --- | ---: | ---: | ---: | ---: |
| `sinpi` | 1.342 | 0.945 | 1.255 | 1.255 |
| `sin` | 1.208 | 1.208 | 1.070 | 1.070 |
| `exp` | 1.381 | 1.381 | 0.774 | 0.774 |
| `log` | 0.813 | 0.813 | 0.525 | 0.525 |

</div>

Measured from the correctly rounded value, the maximum in all 16 cells was **1 step**. Equal maxima can hide differences at individual inputs. For FP32 `sinpi`, OpenCL matched the correctly rounded value at 3,313 points and CUDA at 3,725. This interval covers only a small part of the input space.

### Check the table headings first

Each pair below gives FP32 / FP64. The OpenCL full profile specifies accuracy requirements for ordinary functions in its [single-precision](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#table-ulp-float-math) and [double-precision](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#table-ulp-double) tables. CUDA's tables for [standard](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#cuda-c-mathematical-standard-library-functions) and [nonstandard](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#non-standard-cuda-mathematical-functions) functions report the largest errors observed in extensive testing. Those tests covered a subset of the input space.

<div class="fence-table" markdown="1">

| Function | OpenCL limit, ULP | CUDA reported maximum, ULP |
| --- | --- | --- |
| `sinpi` | 4 / 4 | 1 / 2 |
| `sin` | 4 / 4 | 2 / 2 |
| `exp` | 3 / 3 | 2 / 1 |
| `log` | 3 / 3 | 1 / 1 |
| `sqrt` | 3 / correctly rounded | 0 / 0 |

</div>

Names can be misleading. OpenCL's `half_sin` takes and returns a `float` and allows 8,192 ULP within its specified input range. For `sin` operating on a `half`, use the [FP16 table](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#table-ulp-half-math). The accuracy of `native_sin` is implementation-defined.

## Does a 6,009 ULP error exceed the fast math limit?
{: #fast-log}

I repeated the sweep with `-cl-fast-relaxed-math` for OpenCL and `--use_fast_math` for CUDA. Each API changed its FP32 `log` output at 3,779 points. The input closest to 1 was `0x1.fff8p-1`, or 0.99993896484375.

| FP32 result at this input | Error from the exact value |
| --- | ---: |
| Default · `-0x1.0002p-14` | 0.010 ULP |
| Fast · `-0x1.ffa61ep-15` | 6,008.510 ULP |

As `log(x)` approaches zero, representable values get closer together. Here one ULP is just 2⁻³⁷, so an absolute error of 4.372 × 10⁻⁸ spans over six thousand units.

Starting from the correctly rounded value, it takes 256 steps to reach −2⁻¹⁴. From there each step shrinks to 2⁻³⁸ and it takes another 11,505 steps to reach the fast result. That adds up to **11,761 steps**, with each step in the second stretch worth half the original ULP.

{% include ulp-log.html %}

On [0.5, 2], [OpenCL's relaxed math table](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#table-float-ulp-relaxed) sets an absolute error limit of 2⁻²¹ for `log`. CUDA [replaces `logf` with `__logf` under fast math](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#use-fast-math-effect) and [reports an absolute error](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/mathematical-functions.html#single-precision-only-intrinsic-functions) of 2<sup>−21.41</sup>. The largest absolute error in this sample occurred at a different input, `0x1.1ab8p-1`, and fell below both figures.

## How do you test zeros and NaNs?
{: #exceptions}

Subtraction alone can't distinguish the signs of two zeros. [OpenCL's special-value rules](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_C.html#additional-requirements-beyond-c99-tc2) require ordinary `sinpi` to return negative zero for negative integers. For `sinpi(-1)`, I'd check `signbit` first. For subnormals, check the device's `CL_FP_DENORM` support and the [compiler options](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html#compiler-options) to see whether flushing to zero is allowed.

[OpenCL-CTS #1037](https://github.com/KhronosGroup/OpenCL-CTS/issues/1037) describes a `copysign` problem. The reporter suspected that a host conversion had lost the sign of a NaN. The [merged fix](https://github.com/KhronosGroup/OpenCL-CTS/pull/1970) routes the FP64 test directly through the double-precision path. The [reference function](https://github.com/KhronosGroup/OpenCL-CTS/blob/582a46ed63f96481ac28acc35b4c8a4cd5c1f3aa/test_conformance/math_brute_force/reference_math.cpp#L1087-L1098) takes the magnitude bits from one argument and the sign bit from the other. Once a conversion loses that sign, no amount of extra MPFR precision can recover it.

## Reproduce the experiments
{: #reproduce}

{% include ulp-lab.md %}

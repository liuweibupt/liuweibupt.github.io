---
layout: single
type: blog
title: "MPSFU: How Can a GPU’s Special-Function Unit Keep Up with Tensor Cores?"
permalink: /blog/mpsfu/
author_profile: true
excerpt: "How one FP32 polynomial datapath becomes two FP16 or BF16 lanes, and what that buys three Transformer kernels on Ventus."
---

Our work on GPU special-function units appeared in *IEEE Transactions on Circuits and Systems II: Express Briefs*. We asked whether an SFU could deliver two independent 16-bit results per cycle while preserving its FP32 functions and accuracy. We built MPSFU to find out, then integrated it into the Ventus open-source RISC-V GPGPU.

Yi Yu, Wei Liu, Yumin Hou, Tianyi Liu, Juan Fang, and Hu He coauthored *MPSFU: A Shared-Datapath Multi-Precision Special-Function Unit for Open-Source GPGPUs*. The team spans Beijing University of Technology, Tsinghua University, and the Institute of Computing Technology, Chinese Academy of Sciences. [IEEE Xplore](https://ieeexplore.ieee.org/document/11744429/) · [DOI 10.1109/TCSII.2026.3745382](https://doi.org/10.1109/TCSII.2026.3745382) · [Source code](https://github.com/THU-DSP-LAB/sfu)

## Why softmax can take as long as matrix multiplication

Tensor Cores have steadily increased matrix multiplication throughput across FP16, BF16, FP8, and FP4. In attention, however, the two matrix products are separated by softmax. The first product computes the scores *QK*<sup>T</sup>. Softmax exponentiates and normalizes those scores to obtain the weights *P*, which the second product multiplies by *V*. Special functions also appear in activations such as SwiGLU and GELU.

Consider attention with *M* queries, *N* keys, and head dimension *d*. The two matrix products perform roughly 4*MNd* floating-point operations (FLOPs), and softmax computes *MN* exponentials. That works out to about 4*d* matrix FLOPs per exponential, or 512 at *d* = 128.

The paper uses NVIDIA’s B200 as an example. One streaming multiprocessor (SM) can deliver 8,192 BF16 Tensor Core FLOPs and about 16 exponentials per cycle at peak. Their throughput ratio is 512 to one. At a head dimension of 128, the exponentials alone could therefore take about as many cycles as the matrix products. FlashAttention-4 explores computing some exponentials in software with polynomials. We explored the complementary hardware question of how much more work an SFU could do each cycle.

## From a packed instruction to two hardware lanes

A typical SFU divides the input domain into intervals and approximates a function with a low-degree polynomial on each interval. Let *x*<sub>h</sub> select the interval and *u* be the local coordinate within it. A quadratic approximation has the form

*f̂*(*x*) = *c*<sub>0</sub>(*x*<sub>h</sub>) + *c*<sub>1</sub>(*x*<sub>h</sub>)*u* + *c*<sub>2</sub>(*x*<sub>h</sub>)*u*<sup>2</sup>.

Changing the coefficient table lets several functions use the same arithmetic datapath. A conventional implementation typically produces one FP32 result per cycle. A packed instruction exposes two 16-bit operands, but the hardware still determines how many results it can produce. For the packed FP16/BF16 special-function instructions we examined on an RTX 5060, disassembly showed two single-lane multifunction-unit (MUFU) operations. Throughput measurements confirmed that these instructions fell short of two independent results per cycle.

### One FP32 quadratic or two independent linear approximations

MPSFU switches the same arithmetic resources between two configurations.

| Mode | Functions | Results per cycle |
| --- | --- | ---: |
| FP32 | exp2, rcp, sqrt, rsqrt, log2, sin, cos, tanh, GELU, SiLU | 1 |
| Packed FP16 or BF16 | exp2, tanh, GELU, SiLU | 2 |

Here, exp2 is the base-two exponential, rcp is the reciprocal, and rsqrt is the reciprocal square root. GELU and SiLU are activation functions used in Transformers.

In FP32 mode, a squarer computes *u*<sup>2</sup>. Multipliers form *c*<sub>1</sub>*u* and *c*<sub>2</sub>*u*<sup>2</sup>, and the datapath aligns and adds both products to *c*<sub>0</sub>. All ten FP32 functions share this quadratic datapath.

FP16 and BF16 have shorter significands. With our choice of intervals, a linear approximation meets the accuracy target for each of the four packed functions. For each lane *i* ∈ {0, 1}, the approximation is

*f̂*<sub>pk</sub>(*x*<sub>i</sub>) = *c̃*<sub>0</sub>(*x*<sub>h,i</sub>) + *c̃*<sub>1</sub>(*x*<sub>h,i</sub>)*u*<sub>i</sub>.

The two inputs can fall in different intervals in the same cycle. Six 2-to-1 multiplexers change the connections between the multipliers and adders so that each lane can evaluate its own linear polynomial.

### Two addresses into one coefficient table

The 57 bits in each FP32 table entry comprise 27 for *c*<sub>0</sub>, 17 for *c*<sub>1</sub>, and 13 for *c*<sub>2</sub>. Each packed lane needs only the leading bits of *c*<sub>0</sub> and *c*<sub>1</sub>. One lane reuses part of the full-width coefficient selector. The other has a smaller selector that reads just those leading bits. This gives the two lanes independent interval addresses while sharing the stored coefficients.

Simply truncating coefficients optimized for FP32 can introduce too much error. The packed lanes use a linear polynomial, the FP32 lane uses a quadratic, and the two configurations quantize coordinates, truncate products, and accumulate terms differently. Those differences matter when choosing bits that all three formats will use.

## Fitting activation functions to the coefficient bits

Activations cover a wide input range and can require fine resolution near zero. Uniform intervals across the entire domain can make the table large. For an activation input, we express its magnitude as &#124;*x*&#124; = *m* × 2<sup>*e*</sup>, with 1 ≤ *m* < 2. The exponent *e* identifies the binade, the interval between adjacent powers of two. Within each binade, the normalized function splits into an affine term and a residual according to

*h*<sub>*e*</sub>(*m*) = *f*(*m* × 2<sup>*e*</sup>) / 2<sup>*e*</sup> = *km* + *δ*<sub>*e*</sub>(*m*).

The possible slopes are *k* = 0, ½, and 1. The hardware generates *km* by selecting zero, shifting, or passing *m* through. The table holds coefficients for the smaller residual. For tanh, GELU, and SiLU, this reduces the largest linear coefficient by a factor of 9.5 to 14.3. With the same interval count and field widths, the 17-bit linear coefficient gains the equivalent of about three to four bits of fractional precision. We store coefficients for positive inputs and reconstruct negative outputs using the odd symmetry of tanh and the corresponding identities for GELU and SiLU.

### Optimizing against the fixed-point circuit

A good real-valued fit is a starting point. Coordinate quantization, fixed-point multiplication, product truncation, shifts, accumulation, and final normalization all affect the implemented error. Our optimizer uses a fixed-point model equivalent to the RTL and proceeds in five steps.

1. Initialize the coefficients with an enhanced minimax fit.
2. Evaluate the error in the fixed-point datapath.
3. Search the discrete coefficient values from coarse to fine.
4. Recheck candidates over a dense sweep of FP32 inputs.
5. Exhaustively check the packed input encodings.

Each change to a shared coefficient has to satisfy the packed-mode accuracy constraints. Within those constraints, the search reduced the following FP32 maximum errors, measured in units in the last place (ULPs).

| Function | Before search (ULP) | After search (ULP) |
| --- | ---: | ---: |
| exp2 | 1.59 | 1.44 |
| rcp | 0.93 | 0.89 |
| sqrt | 1.33 | 0.76 |
| rsqrt | 1.75 | 1.26 |

For some functions, the mean error fell by as much as a factor of two.

## What does sharing cost in silicon?

We generated RTL from Chisel and synthesized six designs with Synopsys Design Compiler for a TSMC 22 nm process. All six met the 1 GHz target. We used gate-level simulation to obtain switching activity and estimated dynamic and leakage power. Table I of the paper gives the synthesized areas and estimated energies below. In each energy column, the unit is picojoules per individual output, including in modes that produce two outputs per cycle.

| Design | Area (µm²) | FP32 (pJ/result) | FP16×2 (pJ/result) | BF16×2 (pJ/result) |
| --- | ---: | ---: | ---: | ---: |
| FP32-only | 5,373.7 | 3.13 | — | — |
| Separate | 9,690.2 | 3.27 | 1.61 | 1.56 |
| Hybrid | 7,830.7 | 3.27 | 2.26 | 2.15 |
| Indep. coeff. reads | 7,770.3 | 3.75 | 1.97 | 1.89 |
| No affine | 7,390.0 | 3.57 | 1.81 | 1.71 |
| MPSFU | 7,389.3 | 3.57 | 1.86 | 1.78 |

The FP32-only design implements the ten FP32 functions. Separate adds a complete dual-lane 16-bit unit to that design. Hybrid combines FP32 computation with an independent 16-bit compute path. The independent-coefficient-read variant gives the packed lanes separate coefficient read networks. The no-affine variant omits the affine–residual decomposition.

MPSFU uses **23.7% less area than Separate**. Separate has lower packed FP16 energy per result (1.61 versus 1.86 pJ), while MPSFU’s smaller footprint reduces the area–energy product by 12.2–16.8% across the modes. Against FP32-only, adding packed execution increases area by 37.5% and FP32 energy per result by about 14%. That is the cost of retaining all ten FP32 functions and gaining two 16-bit results per cycle.

## How accurate are the approximations?

We used MPFR high-precision reference values, swept the FP32 input domain densely, and exhaustively checked all 2<sup>16</sup> bit patterns for each of FP16 and BF16. We also checked subnormal inputs and special values separately.

### FP32 accuracy on four arithmetic functions

The table compares MPSFU with the RTX 5060 MUFU. All errors are in ULPs.

| Function | MPSFU mean | MPSFU max. | MUFU mean | MUFU max. |
| --- | ---: | ---: | ---: | ---: |
| exp2 | 0.39 | 1.44 | 0.42 | 2.06 |
| rcp | 0.26 | 0.89 | 0.28 | 0.97 |
| sqrt | 0.26 | 0.76 | 0.29 | 0.94 |
| rsqrt | 0.29 | 1.26 | 0.32 | 1.51 |

MPSFU had lower mean and maximum error on all four functions shown. Across the broader comparison, MPSFU had lower FP32 error for most functions. The absolute-error comparisons for sine and cosine gave mixed results.

### Packed FP16 and BF16 accuracy

Packed exp2 had a maximum error of about 1 ULP. For tanh, GELU, and SiLU, we evaluated absolute error to reflect their output ranges. In FP16 the maximum absolute errors for GELU and SiLU were 1.09 × 10<sup>−3</sup> and 2.71 × 10<sup>−3</sup>, respectively. In BF16, which has fewer significand bits, the corresponding errors were 1.55 × 10<sup>−2</sup> and 1.59 × 10<sup>−2</sup>.

## How much faster are kernels on Ventus?

We integrated four MPSFUs per Ventus SM, with eight vector execution lanes per MPSFU. In RTL simulation, we counted cycles from kernel launch to completion. The table gives the speedup of packed FP16×2 over the FP32 MPSFU execution path on the same Ventus configuration.

| Kernel | Input | FP16×2 speedup |
| --- | --- | ---: |
| Online softmax | One row of 8,192 elements | 1.44× |
| Fused SwiGLU | 65,536 elements | 1.74× |
| Bias + GELU | 65,536 elements | 1.92× |

Each packed SFU can produce two results per cycle. Online softmax also has to find a row maximum, sum the exponentials, and normalize the outputs. Those reductions and normalization limit how much of the kernel benefits from the second lane. In the fused activation kernels, more elements amortize the fixed overhead, and the measured speedups come closer to the two-lane throughput ratio.

Bias + GELU also illustrates how the data format affects the rest of a kernel. Packed execution lets the kernel read and write FP16 values and add the bias at low precision. It moves less data and can use both SFU lanes. The 1.92× result includes those effects and describes this kernel from launch to completion in RTL simulation.

## How does MPSFU compare with other SFU designs?

Earlier work includes multifunction interpolators, programmable piecewise-polynomial units, and accelerators dedicated to softmax or activation functions. MPSFU combines precision-dependent arithmetic sharing with a coefficient table designed for both modes, then tests the result in a GPU.

Table III of the paper lists UniSFU at 6,800 µm² and 500 MHz with six FP32 functions. MPSFU synthesized to 7,389.3 µm² at 1 GHz, about 8.7% more area at the reported implementation points. Its broader function set includes reciprocal, square-root, and logarithm operations as well as four packed 16-bit functions. Each design has its own implementation scope and configuration, which matters when comparing the reported frequencies and areas.

## What the GPU integration taught us

Adding a second low-precision lane changes both the circuit and its numerical approximation. A quadratic datapath supplies the multipliers and adders for two linear approximations. Making that reuse practical requires choosing coefficient bits that work in both modes, down to the truncation and accumulation performed by the RTL.

The Ventus results show where this matters for a GPU architect. Two packed outputs per cycle translated to 1.92× for bias + GELU and 1.44× for online softmax, where reductions and normalization still take time. As matrix throughput grows, the mix of special-function capacity, reduction throughput, and data movement determines how much of that throughput a workload can use.

[Original article in Chinese on Zhihu](https://zhuanlan.zhihu.com/p/2096981471168934812) · [All blog posts]({{ '/blog/' | relative_url }})

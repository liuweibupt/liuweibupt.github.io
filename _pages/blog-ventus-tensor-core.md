---
title: "Designing a Tensor Core for the Ventus GPGPU"
layout: single
type: blog
permalink: /blog/ventus-tensor-core/
author_profile: true
excerpt: "TensorForge measures what a multi-precision Tensor Core costs to build. TensorGauge tests how its arithmetic affects neural networks."
---

Which number formats should the Ventus Tensor Core support, and how much precision should it keep while accumulating a dot product? Both decisions affect the circuit and the models that run on it. Our design work brings together two projects. TensorForge explores the hardware, and TensorGauge tests the numerical behavior in software.

<figure>
  <a href="{{ '/images/blog/ventus-tensor-core/design-goals.png' | relative_url }}"><img src="{{ '/images/blog/ventus-tensor-core/design-goals.png' | relative_url }}" width="1440" height="804" alt="Ventus design goals alongside a GPU throughput plot, a table of supported number formats, and examples of quantization scales."></a>
  <figcaption>Matrix multiplication drives demand for Tensor Core throughput. AI workloads also differ in number format and in whether a quantization scale applies to a whole tensor, a channel, or a block. Ventus has to support these choices within its area and power budgets.</figcaption>
</figure>

<details>
  <summary>Read the design goals in English</summary>
  <p>The slide compares 2,048 operations per cycle per streaming multiprocessor on A100, 4,096 on H100, and 8,192 on B200. Newer designs also support more number formats and scaling schemes.</p>
  <p>Different workloads motivate different paths. The examples include FP16/BF16 computation with 4-bit weights in GPTQ and AWQ, INT8 computation in SmoothQuant, E4M3/E5M2 for FP8 training, and FP4/NVFP4 for 4-bit weights and activations. For Ventus, each added format has to justify the throughput it delivers and the area and power it consumes.</p>
</details>

## TensorForge measures the cost of the circuit

TensorForge takes a set of number formats, a choice of which arithmetic units to share, and array parameters such as dot-product length and tile shape. We synthesize the resulting circuits with the same flow to compare area, power, and timing. In the designs shown below, sharing a single datapath across all formats gives the smallest area. Separating floating-point and integer paths can offer a better trade-off across the three metrics. [TensorForge publication](/publication/2026-10-01-tensorforge) · [Interactive design explorer](/TensorForge/) · [Detailed write-up in Chinese](https://zhuanlan.zhihu.com/p/2096551752862643717)

<figure>
  <a href="{{ '/images/blog/ventus-tensor-core/tensorforge.png' | relative_url }}"><img src="{{ '/images/blog/ventus-tensor-core/tensorforge.png' | relative_url }}" width="1440" height="801" loading="lazy" alt="TensorForge synthesis flow and a scatterplot of area efficiency in TFLOPS per square millimeter against energy efficiency in TFLOPS per watt."></a>
  <figcaption>The design sweep varies the precision set, resource sharing, and array organization. The plot places the 22 nm TensorForge implementations alongside published designs from several process nodes.</figcaption>
</figure>

<details>
  <summary>Read the TensorForge results in English</summary>
  <p>The sweep covers FP16, BF16, FP8, FP6, FP4, and integer formats. It also varies clock gating and pipelining. The circuits are synthesized with Synopsys Design Compiler using a TSMC 22 nm library.</p>
  <p>For dot-product lengths from 4 to 128, the slide reports about 20–42% area savings and 22–48% power savings with lookup-table FP4. In its comparison with published implementations, TensorForge reports 1.68× the area efficiency and 1.23× the energy efficiency for FP8. The corresponding FP4 figures are 1.69× and 4.73×. The comparison plot identifies the process node for each design.</p>
</details>

## TensorGauge tests the precision a model needs

TensorGauge turns a proposed arithmetic design into a bit-accurate CUDA model and integrates it with PyTorch. We can then vary accumulation precision and order, measure the error in a matrix multiplication, and run the same arithmetic through training or inference. An operator's error can level off while training accuracy still changes. The accumulation width a model needs also depends on the input format. [TensorGauge publication](/publication/2026-07-01-tensorgauge) · [Detailed write-up in Chinese](https://zhuanlan.zhihu.com/p/2055039798231012182)

<figure>
  <a href="{{ '/images/blog/ventus-tensor-core/tensorgauge.png' | relative_url }}"><img src="{{ '/images/blog/ventus-tensor-core/tensorgauge.png' | relative_url }}" width="1440" height="809" loading="lazy" alt="TensorGauge workflow from hardware specification through CUDA and PyTorch, with plots of operator error and training accuracy against accumulator precision."></a>
  <figcaption>Operator tests and end-to-end runs probe different effects of rounding. The training results illustrate how the required number of fractional bits changes across FP16, FP8, NVFP4, and MXFP4.</figcaption>
</figure>

<details>
  <summary>Read the TensorGauge results in English</summary>
  <p>In the reported operator tests, the variance retention ratio approaches one with at least 16 fractional bits, and the variance metric stabilizes at about 17–19 bits. The training experiments indicate thresholds of more than 23 bits for FP16, about 21 for FP8, more than 23 for NVFP4, and more than 28 for MXFP4. The accumulation order also affects training accuracy.</p>
  <p>The CUDA model reaches 10.74% of native GPU execution speed in the reported evaluation, four to five orders of magnitude faster than the GPU simulators used for comparison. That speed makes it practical to run training and inference with a candidate arithmetic design.</p>
</details>

## Bringing the two measurements together

TensorGauge helps us decide which arithmetic choices preserve model accuracy. TensorForge tells us what hardware those choices require. Together they let us choose a Ventus Tensor Core design using both model behavior and the cost of implementing the circuit.

<figure>
  <a href="{{ '/images/blog/ventus-tensor-core/joint-design.png' | relative_url }}"><img src="{{ '/images/blog/ventus-tensor-core/joint-design.png' | relative_url }}" width="1440" height="809" loading="lazy" alt="Tensor Core datapaths between TensorGauge examples of accumulation precision and TensorForge comparisons of component area."></a>
  <figcaption>Intermediate precision affects software-visible results. Datapath organization affects how much area and power the Tensor Core uses. Both inform the same microarchitecture decision.</figcaption>
</figure>

<details>
  <summary>Read the design examples in English</summary>
  <p>The slide illustrates the numerical question with SageAttention2's observations about H100 FP8 accumulation and DeepSeek-V3's use of CUDA cores alongside Tensor Cores to improve accumulation precision. On the hardware side, the area breakdown shows how changing the Tensor Core configuration changes its share of the streaming multiprocessor. A designer can test a change in accumulation precision with TensorGauge and compare the cost of implementing it with TensorForge.</p>
</details>

[Original post in Chinese](https://zhuanlan.zhihu.com/p/2096556999823704507) · [All blog posts](/blog/)

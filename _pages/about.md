---
permalink: /
title: "Wei Liu"
author_profile: true
hide_title: true
redirect_from:
  - /about/
  - /about.html
---

# About Me

I am a Ph.D. student in [DSPLab](https://dsp.ime.tsinghua.edu.cn/) at Tsinghua University's School of Integrated Circuits, advised by [Hu He](https://www.sic.tsinghua.edu.cn/info/1010/1734.htm). I earned my bachelor's degree in Artificial Intelligence from Beijing University of Posts and Telecommunications (BUPT). My research spans **computer architecture for AI** and **AI for integrated circuit design** (AI4IC).

- **GPU microarchitecture for AI workloads**, including Tensor Cores with tensor memory (TMEM), special-function units (SFUs), integer and floating-point execution units, and the Tensor Memory Accelerator (TMA).
- **System simulation**, from reverse-engineering and modeling GPU microarchitectures to developing performance simulators for GPUs and AI inference frameworks. I use these simulators for **design-space exploration (DSE)**, evaluating GPU architectures and advanced packaging options for emerging AI workloads.
- **AI4IC** and, more broadly, the **capabilities and limitations of AI models**.

I am a core contributor to [Ventus](https://github.com/THU-DSP-LAB/ventus-gpgpu), an open-source RISC-V GPGPU. I lead AI hardware development for Ventus, including the [design of Tensor Cores](/blog/ventus-tensor-core/) and supporting execution units such as [SFUs](/blog/mpsfu/) and TMA. I study how to balance compute and memory resources for AI workloads within area and power budgets.

## Talks and Tutorials
{: #tutorials}

- **Oct 18, 2026** · [RISC-V Summit China Ventus Tutorial](/tutorial/riscv-summit-china-2026). I presented *Ventus GPGPU Tensor Core: From Numerical Precision to Synthesis-Driven Implementation*. [WeChat coverage](https://mp.weixin.qq.com/s/Xot6Gtu7-K6qHMq5rdafow?scene=1&click_id=126)
- **Oct 18, 2025** · [MICRO 2025 Ventus Tutorial](/publication/2025-10-18-micro-tutorial-tensor-core). I presented *A Multi-Precision Reusable Tensor Core Design*. [WeChat coverage](https://mp.weixin.qq.com/s/IfLo3lu1V_97UKzaxK0bdw?scene=1&click_id=127)

## Selected Publications

- **ICCAD 2026** · [TensorForge: Synthesis-Backed Design Space Exploration of Multi-Precision Tensor Core Microarchitectures](/publication/2026-10-01-tensorforge). [Code](https://github.com/liuweibupt/TensorForge) · [Explorer](/TensorForge/) · [Zhihu write-up](https://zhuanlan.zhihu.com/p/2096551752862643717)
- **ICCAD 2026** · [GVM: Online Differential Verification for SIMT GPGPUs](/publication/2026-10-02-gvm).
- **IEEE TCAS-II 2026** · [MPSFU: A Shared-Datapath Multi-Precision Special-Function Unit for Open-Source GPGPUs](/publication/mpsfu). [IEEE Xplore](https://ieeexplore.ieee.org/document/11744429/) · [Code](https://github.com/THU-DSP-LAB/sfu) · [Blog post](/blog/mpsfu/)
- **ARITH 2026** · [TensorGauge: A Pre-silicon End-to-end Framework for Quantifying Numerical Effects of Tensor Core Microarchitecture in GEMM](/publication/2026-07-01-tensorgauge). [DOI](https://doi.org/10.1109/ARITH69512.2026.00028)
- **JSA 2026** · [EdgeRV: A Scalable Meta-Instruction-Driven RISC-V Coprocessor for Edge DNN Inference](/publication/edgerv).
- **IEEE TVLSI 2025** · [RISC-V-Based GPGPU With Vector Capabilities for High-Performance Computing](/publication/2025-08-01-riscv-gpgpu-tvlsi).

[All publications](/publications/)

## Selected Projects

- [Ventus GPGPU](https://github.com/THU-DSP-LAB/ventus-gpgpu) · Open-source RISC-V GPGPU. [Tensor Core design write-up](/blog/ventus-tensor-core/)
- [DLAFNet](https://github.com/liuweibupt/DLAFNet) · Fusion of aerial imagery and 3D LiDAR point clouds for remote-sensing semantic segmentation.
- **DriveLM inference optimization** · AWQ/PTQ, LoRA fusion, and FP16 Tensor Core acceleration to reduce memory use and speed up inference.

[Open-source projects](/projects/) · [Patents](/patents/)

## Internships

- **ByteDance** · Recommendation and advertising algorithms
- **ByteDance** · Performance profiling for AI chips
- **Tencent TEG** · Project Up (青云计划)

## Honors and Awards

- **2025–2026** · National Scholarship
- **2025** · First Prize, National Undergraduate Integrated Circuit Innovation and Entrepreneurship Competition
- **2024–2025** · First-Class Scholarship, Tsinghua University
- **2024** · Outstanding Graduate of Beijing
- **2023** · Second Prize, Huawei ICT Competition Global Final
- **Undergraduate study** · First-Class Scholarship, Beijing University of Posts and Telecommunications (awarded twice, top 3% in the major)

## Education

- **Sep 2024–Present** · Tsinghua University, School of Integrated Circuits. Ph.D. student in Electronic Information.
- **Sep 2020–Jul 2024** · Beijing University of Posts and Telecommunications, School of Artificial Intelligence. Bachelor's degree in Artificial Intelligence.

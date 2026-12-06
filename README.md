<p align="center">
  <h1 align="center">[AAAI 2027] Real-World Knowledge-Guided Change Data Synthesis for Remote Sensing</h1>
  <p align="center">
    <strong>KnowChange</strong> &mdash; Official PyTorch implementation
  </p>
</p>

<p align="center">🎉 We’re excited to share that our KnowChange paper has been accepted to <strong>AAAI 2027</strong>!</p>

<p align="center">
  <a href="./README.md">English</a> | <a href="./README_zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10.20-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://knowchange.vercel.app/"><img src="https://img.shields.io/badge/Project-Website-0EA5E9?style=flat-square&logo=vercel&logoColor=white" alt="Project Website"></a>
  <a href="https://arxiv.org/abs/2608.24263"><img src="https://img.shields.io/badge/Paper-arXiv%3A2608.24263-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
  <a href="https://github.com/LINGQI711/KnowChange"><img src="https://img.shields.io/badge/Repository-KnowChange-181717?style=flat-square&logo=github&logoColor=white" alt="Repository"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR"><img src="https://img.shields.io/badge/Datasets-Know--BCD%20%2F%20SEC%20%2F%20HR-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Datasets"></a>
  <a href="https://huggingface.co/CAPTAIN-RSLM/KnowChange-L2M"><img src="https://img.shields.io/badge/Weights-KnowChange--L2M-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="L2M Weights"></a>
  <a href="https://huggingface.co/CAPTAIN-RSLM/KnowChange-M2I"><img src="https://img.shields.io/badge/Weights-KnowChange--M2I-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="M2I Weights"></a>
</p>

---

## News

- **2026.12.4** We released the [Know-BCD, Know-SEC, and Know-HR datasets](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR) and pretrained weights for [KnowChange-L2M](https://huggingface.co/CAPTAIN-RSLM/KnowChange-L2M) and [KnowChange-M2I](https://huggingface.co/CAPTAIN-RSLM/KnowChange-M2I) on Hugging Face.
- **2026.12.2** We’re excited to [announce](https://github.com/LINGQI711/KnowChange/commit/30db1c5652c8b3fffcef105dcede12ad09257fc1) that our KnowChange paper has been accepted to **AAAI 2027**! 🔥🔥🔥
- **2026.9.2** We added the paper link and citation to the [project website](https://knowchange.vercel.app/).
- **2026.8.25** We submitted the first version of our paper to [arXiv](https://arxiv.org/abs/2608.24263). 🔥
- **2026.8.23** We updated the [project website](https://knowchange.vercel.app/) with new demo videos and revised author affiliations.
- **2026.8.6** We [released the KnowChange code](https://github.com/LINGQI711/KnowChange/commit/7b98c9548e23af7d60ab9e1ebdba4182d0581020), including training scripts, inference pipelines, and the interactive web app. 🔥

## TODO

**All planned release tasks completed.**

- [x] KnowChange inference with MIMO, Doubao, GLM, and Qwen backends
- [x] Interactive web application
- [x] Release mask-to-image training scripts
- [x] Release layout-to-mask training scripts
- [x] Release Know-BCD, Know-SEC, and Know-HR datasets
- [x] Release KnowChange-L2M and KnowChange-M2I pretrained weights
- [x] Update dataset, model, and project-page links

---

## Results and Data Synthesis Examples

<p align="center">
  <img src="fig/readme_figures/knowchange_results_and_examples.png" alt="KnowChange results and data synthesis examples" width="100%">
</p>

KnowChange improves change-detection accuracy and generalization across multiple benchmarks, while supporting data synthesis for different change-detection settings.

<p align="center">
  <img src="fig/readme_figures/long_term.png" alt="Synthesized sequence showing the same urban scene changing over time" width="100%">
</p>

KnowChange synthesizes long-term urban evolution from a single input scene.

<p align="center">
  <img src="fig/readme_figures/flood_simulation.webp" alt="Simulated flood extent and corresponding remote-sensing images at six time steps" width="100%">
</p>

Flood simulation from t = 0 to t = 5.

---

## Overview

**KnowChange** is a knowledge-guided framework for synthesizing remote-sensing change data. Given a pre-change image, its semantic mask, and desired change types, KnowChange uses pretrained vision-language models as knowledge sources to reason about plausible change locations and class transitions. Generalizable layout-to-mask and mask-to-image models then produce coherent post-change semantic masks and images.

KnowChange avoids fixed, handcrafted transition rules and supports diverse building and semantic change types in a unified pipeline. The synthesized datasets deliver strong synthetic-to-real transfer and data-augmentation performance at a compact scale.

### Motivation

![KnowChange Motivation](fig/readme_figures/knowchange_introduction.png)

### Framework

![KnowChange Architecture](fig/readme_figures/knowchange_architecture.png)

---

## Environment Setup

The main training and inference environment uses **Python 3.10.20**, **PyTorch 2.4.0**, and CUDA 12.1.

```bash
git clone https://github.com/LINGQI711/KnowChange.git
cd KnowChange

conda create -n knowchange python=3.10.20
conda activate knowchange

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

Change3D and ChangeFormer use their own environment configurations. Refer to the README files in their respective directories or to their original repositories:

- [Change3D](https://github.com/zhuduowang/Change3D)
- [ChangeFormer](https://github.com/wgcban/ChangeFormer)

## Apply the Diffusers Patch

KnowChange includes a customized ControlNet variant that accepts CLIP text features as spatial control. Apply the patch before running inference:

```bash
python diffusers_patch/apply_patch.py
```

---

## Datasets and Models

| Resource | Description | Link |
|---|---|---|
| **Know-BCD** | 12,498 synthetic building-change pairs: 10,000 train / 2,498 test | [Hugging Face](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR/tree/main/Know-BCD_parts) |
| **Know-SEC** | 10,000 semantic-change pairs; original source label encoding | [Hugging Face](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR/tree/main/Know-SEC_parts) |
| **Know-HR** | 10,000 high-resolution semantic-change pairs; original source label encoding | [Hugging Face](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR/tree/main/Know-HR_parts) |
| **KnowChange-L2M** | FLUX layout-to-mask LoRA weights | [Hugging Face](https://huggingface.co/CAPTAIN-RSLM/KnowChange-L2M) |
| **KnowChange-M2I** | Mask-to-image UNet and text-conditioned ControlNet weights | [Hugging Face](https://huggingface.co/CAPTAIN-RSLM/KnowChange-M2I) |
| **FLUX.1-Fill-dev** | Base image synthesis model | [ModelScope](https://www.modelscope.cn/models/AI-ModelScope/FLUX.1-Fill-dev) |
| **HySCDG** | Follow-up component | [Hugging Face Models](https://huggingface.co/Yanis236/HySCDG) |

> Datasets are distributed as approximately 1 GiB archive parts with SHA-256 checksums and a restore script. See the [dataset card](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR) for download and extraction instructions. Know-SEC and Know-HR retain FLAIR/OpenEarthMap source class IDs; use the corresponding processing scripts below when converting labels to SECOND/HRSCD categories.

---

## Repository Structure

```text
KnowChange/
├── diffusers_patch/          # Diffusers customization and installer
├── Inference/                # Inference pipelines, tools, utilities, and VLM agents
├── Train_L2M/               # FLUX layout-to-mask training code
├── Train_M2I/               # Stable Diffusion mask-to-image training code
├── Lab/
│   ├── changeformer/         # 2D change-detection experiments
│   └── Change3D/             # Semantic change and captioning experiments
├── web/                      # Interactive generation application
├── fig/                      # Architecture and result figures
├── requirements.txt
└── README.md
```
---

## Training

KnowChange is trained in two stages:

1. **Layout-to-Mask (L2M).** Train the FLUX-based model that converts a semantic layout into a remote-sensing mask. See [`Train_L2M/`](./Train_L2M/) for environment preparation, dataset configuration, and launch commands.
2. **Mask-to-Image (M2I).** Train the Stable Diffusion-based model that converts the generated mask into a remote-sensing image. See [`Train_M2I/`](./Train_M2I/) for configuration, full-model/LoRA training, and multi-GPU launch instructions.

The two directories contain the complete stage-specific training steps and configuration examples. For the underlying inpainting interfaces and expected pipeline inputs, refer to the official Hugging Face Diffusers implementations:

- [`FluxFillPipeline`](https://huggingface.co/docs/diffusers/api/pipelines/flux#diffusers.FluxFillPipeline) for FLUX.1-Fill-based layout-to-mask training.
- [`StableDiffusionInpaintPipeline`](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/inpaint#diffusers.StableDiffusionInpaintPipeline) for Stable Diffusion-based mask-to-image training.

KnowChange includes project-specific pipeline modifications under [`diffusers_patch/`](./diffusers_patch/). Use the official implementations above as references, and follow the local training README files when running this repository.

---

## Inference

KnowChange supports several VLM backends:

```bash
# Qwen(default)
python ./Inference/scripts/KnowChange_qwen.py

# MIMO 
python ./Inference/scripts/KnowChange_mimo.py

# Doubao
python ./Inference/scripts/KnowChange_doubao.py

# GLM
python ./Inference/scripts/KnowChange_glm.py
```

### Launch the Web Application

```bash
python ./web/scripts/app.py
```

### Data Processing

```bash
# Building change detection (LEVIR-CD)
python ./Inference/tool/process_Levircd.py

# Semantic change detection (SECOND)
python ./Inference/tool/process_SECOND_Only_Semantic.py

# High-resolution semantic change detection (HRSCD)
python ./Inference/tool/process_HRSCD.py
```

---

## Downstream Training and Evaluation

### Building Change Detection

```bash
bash Lab/changeformer/scripts/run_ChangeFormer_LEVIR.sh
bash Lab/changeformer/scripts/eval_ChangeFormer_LEVIR.sh
```

### Semantic Change Detection under SECOND

```bash
bash Lab/Change3D/scripts/run_Change3D_SCD_V15.sh
bash Lab/Change3D/scripts/eval_Change3D_Second.sh
```

### Semantic Change Detection under HRSCD

```bash
bash Lab/Change3D/scripts/run_Change3D_HRSCD.sh
bash Lab/Change3D/scripts/eval_Change3D_HRSCD.sh
```

---

## Hardware Requirements

- **Mask-to-image synthesis:** approximately 8 GB VRAM
- **Full knowledge-guided pipeline:** approximately 40 GB VRAM

Configure the VLM backend and API credentials in:

```text
Inference/vlm/vlm_test.py
```

Never commit private API keys to the repository.

---

## Citation

```bibtex
@misc{qi2026realworldknowledgeguidedchangedata,
  title={Real-World Knowledge-Guided Change Data Synthesis for Remote Sensing},
  author={Yaoyi Qi and Xingxing Weng and Chao Pang and Yongkang Cui and Xiangyu Hao and Xiaokang Zhang and Guibo Zhu and Gui-Song Xia},
  year={2026},
  eprint={2608.24263},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2608.24263},
}
```

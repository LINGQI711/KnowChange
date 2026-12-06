<p align="center">
  <h1 align="center">[AAAI 2027] Real-World Knowledge-Guided Change Data Synthesis for Remote Sensing</h1>
  <p align="center">
    <strong>KnowChange</strong> &mdash; PyTorch 官方实现
  </p>
</p>

<p align="center">🎉 很高兴与大家分享，我们的 KnowChange 论文已被 <strong>AAAI 2027</strong> 录取！</p>

<p align="center">
  <a href="./README.md">English</a> | <a href="./README_zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10.20-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://knowchange.vercel.app/"><img src="https://img.shields.io/badge/项目主页-Website-0EA5E9?style=flat-square&logo=vercel&logoColor=white" alt="项目主页"></a>
  <a href="https://arxiv.org/abs/2608.24263"><img src="https://img.shields.io/badge/论文-arXiv%3A2608.24263-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv 论文"></a>
  <a href="https://github.com/LINGQI711/KnowChange"><img src="https://img.shields.io/badge/代码-KnowChange-181717?style=flat-square&logo=github&logoColor=white" alt="代码仓库"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR"><img src="https://img.shields.io/badge/数据集-Know--BCD%20%2F%20SEC%20%2F%20HR-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="数据集"></a>
  <a href="https://huggingface.co/CAPTAIN-RSLM/KnowChange-L2M"><img src="https://img.shields.io/badge/权重-KnowChange--L2M-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="L2M 权重"></a>
  <a href="https://huggingface.co/CAPTAIN-RSLM/KnowChange-M2I"><img src="https://img.shields.io/badge/权重-KnowChange--M2I-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="M2I 权重"></a>
</p>

---

## 最新动态

- **2026.12.4** 我们在 Hugging Face 发布了 [Know-BCD、Know-SEC 和 Know-HR 数据集](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR)，以及 [KnowChange-L2M](https://huggingface.co/CAPTAIN-RSLM/KnowChange-L2M) 和 [KnowChange-M2I](https://huggingface.co/CAPTAIN-RSLM/KnowChange-M2I) 预训练权重。
- **2026.12.2** 很高兴[宣布](https://github.com/LINGQI711/KnowChange/commit/30db1c5652c8b3fffcef105dcede12ad09257fc1)，KnowChange 论文已被 **AAAI 2027** 录取！🔥🔥🔥
- **2026.9.2** 我们在[项目主页](https://knowchange.vercel.app/)中加入了论文链接和引用信息。
- **2026.8.25** 我们将论文初版提交至 [arXiv](https://arxiv.org/abs/2608.24263)。🔥
- **2026.8.23** 我们更新了[项目主页](https://knowchange.vercel.app/)，加入新演示视频并修订作者单位信息。
- **2026.8.6** 我们[发布了 KnowChange 代码](https://github.com/LINGQI711/KnowChange/commit/7b98c9548e23af7d60ab9e1ebdba4182d0581020)，包括训练脚本、推理流程和交互式网页应用。🔥

## 任务进度

**所有计划中的发布任务均已完成。**

- [x] 支持 MIMO、Doubao、GLM 和 Qwen 后端的 KnowChange 推理
- [x] 发布交互式网页应用
- [x] 发布 Mask-to-Image 训练脚本
- [x] 发布 Layout-to-Mask 训练脚本
- [x] 发布 Know-BCD、Know-SEC 和 Know-HR 数据集
- [x] 发布 KnowChange-L2M 和 KnowChange-M2I 预训练权重
- [x] 更新数据集、模型和项目主页链接

---

## 实验结果与数据合成示例

<p align="center">
  <img src="fig/readme_figures/knowchange_results_and_examples.png" alt="KnowChange 实验结果与数据合成示例" width="100%">
</p>

KnowChange 在多个基准数据集上显著提升变化检测模型的精度与泛化能力，并能面向不同变化检测需求合成数据。

<p align="center">
  <img src="fig/readme_figures/long_term.png" alt="同一城市场景随时间变化的遥感影像合成序列" width="100%">
</p>

KnowChange 从单时相遥感影像出发，合成展现城市长期演变的长时序影像。

<p align="center">
  <img src="fig/readme_figures/flood_simulation.webp" alt="六个时刻的模拟淹没范围及对应的遥感影像" width="100%">
</p>

洪水模拟（t = 0 至 t = 5）。

---

## 项目简介

**KnowChange** 是一个知识引导的遥感变化数据合成框架。给定变化前影像、语义掩码和目标变化类型，KnowChange 使用预训练视觉语言模型作为知识源，推理合理的变化位置和类别转换。随后，具有泛化能力的 Layout-to-Mask 和 Mask-to-Image 模型生成连贯的变化后语义掩码与影像。

KnowChange 无需固定的人工转换规则，在统一流程中支持多种建筑变化和语义变化类型。以较紧凑的合成数据规模，KnowChange 在合成到真实迁移与数据增强任务中均取得了良好表现。

### 研究动机

![KnowChange 研究动机](fig/readme_figures/knowchange_introduction.png)

### 整体框架

![KnowChange 整体框架](fig/readme_figures/knowchange_architecture.png)

---

## 环境配置

主要训练与推理环境使用 **Python 3.10.20**、**PyTorch 2.4.0** 和 CUDA 12.1。

```bash
git clone https://github.com/LINGQI711/KnowChange.git
cd KnowChange

conda create -n knowchange python=3.10.20
conda activate knowchange

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

Change3D 和 ChangeFormer 使用各自的环境配置。请参阅对应目录内的 README 或原始仓库。

- [Change3D](https://github.com/zhuduowang/Change3D)
- [ChangeFormer](https://github.com/wgcban/ChangeFormer)

## 应用 Diffusers 补丁

KnowChange 包含一个定制 ControlNet 变体，可接收 CLIP 文本特征作为空间控制信号。运行推理前请应用补丁。

```bash
python diffusers_patch/apply_patch.py
```

---

## 数据集与模型

| 资源 | 说明 | 链接 |
|---|---|---|
| **Know-BCD** | 12,498 对建筑变化合成样本，其中训练集 10,000 对、测试集 2,498 对 | [Hugging Face](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR/tree/main/Know-BCD_parts) |
| **Know-SEC** | 10,000 对语义变化样本，保留原始源数据标签编码 | [Hugging Face](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR/tree/main/Know-SEC_parts) |
| **Know-HR** | 10,000 对高分辨率语义变化样本，保留原始源数据标签编码 | [Hugging Face](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR/tree/main/Know-HR_parts) |
| **KnowChange-L2M** | FLUX Layout-to-Mask LoRA 权重 | [Hugging Face](https://huggingface.co/CAPTAIN-RSLM/KnowChange-L2M) |
| **KnowChange-M2I** | Mask-to-Image UNet 与文本条件 ControlNet 权重 | [Hugging Face](https://huggingface.co/CAPTAIN-RSLM/KnowChange-M2I) |
| **FLUX.1-Fill-dev** | 基础图像合成模型 | [ModelScope](https://www.modelscope.cn/models/AI-ModelScope/FLUX.1-Fill-dev) |
| **HySCDG** | 后续组件 | [Hugging Face Models](https://huggingface.co/Yanis236/HySCDG) |

> 数据集以约 1 GiB 的分卷压缩包形式发布，并提供 SHA-256 校验值和恢复脚本。下载及解压方式请参阅[数据集卡片](https://huggingface.co/datasets/CAPTAIN-RSLM/Know-BCD-SEC-HR)。Know-SEC 和 Know-HR 保留 FLAIR/OpenEarthMap 源类别 ID，转换为 SECOND/HRSCD 类别时请使用下文对应的数据处理脚本。

---

## 仓库结构

```text
KnowChange/
├── diffusers_patch/          # Diffusers 定制代码与安装脚本
├── Inference/                # 推理流程、工具、实用函数和 VLM 智能体
├── Train_L2M/                # FLUX Layout-to-Mask 训练代码
├── Train_M2I/                # Stable Diffusion Mask-to-Image 训练代码
├── Lab/
│   ├── changeformer/         # 二维变化检测实验
│   └── Change3D/             # 语义变化与描述生成实验
├── web/                      # 交互式生成应用
├── fig/                      # 框架图和结果图
├── requirements.txt
├── README.md
└── README_zh-CN.md
```

---

## 模型训练

KnowChange 分为两个阶段进行训练。

1. **Layout-to-Mask（L2M）**。训练基于 FLUX 的模型，将语义布局转换为遥感掩码。环境准备、数据配置与启动命令请参阅 [`Train_L2M/`](./Train_L2M/)。
2. **Mask-to-Image（M2I）**。训练基于 Stable Diffusion 的模型，将生成的掩码转换为遥感影像。配置、全量模型与 LoRA 训练、多 GPU 启动方式请参阅 [`Train_M2I/`](./Train_M2I/)。

两个目录包含完整的分阶段训练步骤和配置示例。底层修复接口及流水线输入可参考 Hugging Face Diffusers 官方实现。

- [`FluxFillPipeline`](https://huggingface.co/docs/diffusers/api/pipelines/flux#diffusers.FluxFillPipeline)，用于基于 FLUX.1-Fill 的 Layout-to-Mask 训练。
- [`StableDiffusionInpaintPipeline`](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/inpaint#diffusers.StableDiffusionInpaintPipeline)，用于基于 Stable Diffusion 的 Mask-to-Image 训练。

KnowChange 的项目定制流水线位于 [`diffusers_patch/`](./diffusers_patch/)。运行本仓库时请以本地训练说明为准，并将上述官方实现作为接口参考。

---

## 模型推理

KnowChange 支持多种 VLM 后端。

```bash
# Qwen（默认）
python ./Inference/scripts/KnowChange_qwen.py

# MIMO
python ./Inference/scripts/KnowChange_mimo.py

# Doubao
python ./Inference/scripts/KnowChange_doubao.py

# GLM
python ./Inference/scripts/KnowChange_glm.py
```

### 启动网页应用

```bash
python ./web/scripts/app.py
```

### 数据处理

```bash
# 建筑变化检测（LEVIR-CD）
python ./Inference/tool/process_Levircd.py

# 语义变化检测（SECOND）
python ./Inference/tool/process_SECOND_Only_Semantic.py

# 高分辨率语义变化检测（HRSCD）
python ./Inference/tool/process_HRSCD.py
```

---

## 下游训练与评估

### 建筑变化检测

```bash
bash Lab/changeformer/scripts/run_ChangeFormer_LEVIR.sh
bash Lab/changeformer/scripts/eval_ChangeFormer_LEVIR.sh
```

### SECOND 语义变化检测

```bash
bash Lab/Change3D/scripts/run_Change3D_SCD_V15.sh
bash Lab/Change3D/scripts/eval_Change3D_Second.sh
```

### HRSCD 语义变化检测

```bash
bash Lab/Change3D/scripts/run_Change3D_HRSCD.sh
bash Lab/Change3D/scripts/eval_Change3D_HRSCD.sh
```

---

## 硬件要求

- **Mask-to-Image 合成**：约需 8 GB 显存
- **完整知识引导流程**：约需 40 GB 显存

请在以下文件中配置 VLM 后端和 API 凭据。

```text
Inference/vlm/vlm_test.py
```

请勿将私有 API 密钥提交到仓库。

---

## 引用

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

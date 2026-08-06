# Change3D (CVPR 2025 Highlight)

> 📄 Paper: [arXiv 2503.18803](https://arxiv.org/pdf/2503.18803) | [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Change3D_Revisiting_Change_Detection_and_Captioning_from_A_Video_Modeling_CVPR_2025_paper.pdf)
> 🔗 Official GitHub: [https://github.com/zhuduowang/Change3D](https://github.com/zhuduowang/Change3D)

A unified video-based framework for change detection and captioning. Supports BCD, SCD, BDA, and CC tasks using only ~6–13% of the parameters of SOTA methods.

---

## Installation

```bash
conda create -n Change3D python=3.11.0
conda activate Change3D
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Pretrained Weight

Download [X3D-L](https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics/X3D_L.pyth) and place it in the root directory.

## Data Preparation

### BCD (Binary Change Detection)

Download [LEVIR-CD](https://chenhao.in/LEVIR/), [WHU-CD](http://gpcv.whu.edu.cn/data/building_dataset.html), [CLCD](https://github.com/liumency/CropLand-CD). Crop images to 256×256 patches.

```
Train/Val/Test
├── t1/      # T1 images (jpg/png)
├── t2/      # T2 images (jpg/png)
└── label/  # binary change masks (jpg/png)
```

### SCD (Semantic Change Detection)

Download [HRSCD](https://rcdaudt.github.io/hrscd/) and [SECOND](https://captain-whu.github.io/SCD/). Crop to 256×256 patches.

```
Train/Test
├── t1/      # T1 images
├── t2/      # T2 images
├── label1/  # semantic mask of T1
├── label2/  # semantic mask of T2
└── change/  # binary change mask
```

### BDA (Building Damage Assessment)

Download [xBD](https://xview2.org/dataset). Crop to 256×256 patches.

```
Train/Test
├── t1/      # T1 images
├── t2/      # T2 images
├── label1/  # damage localization mask
└── label2/  # damage level mask
```

### CC (Change Captioning)

Download [LEVIR-CC](https://github.com/Chen-Yang-Liu/RSICC) and [DUBAI-CC](https://disi.unitn.it/~melgani/datasets.html). Follow [RSICCformer's preprocessing](https://github.com/Chen-Yang-Liu/RSICC/blob/main/create_input_files.py).

## Train & Evaluate

BCD example (training + evaluation):

```bash
python ./scripts/train_BCD.py \
  --dataset LEVIR-CD \
  --file_root /path/to/LEVIR-CD \
  --pretrained /path/to/X3D_L.pyth \
  --save_dir ./exp \
  --gpu_id 0
```

Other task scripts: `train_SCD.py`, `train_BDA.py`, `train_CC.py`, `train_SCD_Focalloss.py`.

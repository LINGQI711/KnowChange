# KnowChange Diffusers Patch

本目录包含对 `diffusers` 库的定制补丁，用于支持 `ControlTextNetModel`（基于 CLIP 文本条件的 ControlNet）。

## 文件说明

```
diffusers_patch/
├── apply_patch.py          # 补丁安装脚本（主入口）
├── controlnet_textCov.py   # 源码文件（将被复制到 diffusers 安装目录）
└── README.md              # 本文件
```

## 快速开始

### 安装补丁

```bash
cd diffusers_patch
python apply_patch.py
```

脚本会自动：
1. 找到 diffusers 安装路径
2. 将 `controlnet_textCov.py` 复制到 `diffusers/models/controlnets/`
3. 修改 `diffusers/models/controlnets/__init__.py`
4. 修改 `diffusers/models/__init__.py`
5. 修改 `diffusers/__init__.py`

### 使用

安装完成后，在代码中：

```python
from diffusers import ControlTextNetModel

# 或
from diffusers.models.controlnets import ControlTextNetModel
```

### 卸载

```bash
python apply_patch.py --uninstall
```

或者重新安装 diffusers：

```bash
pip install --force-reinstall diffusers
```

## ControlTextNetModel 说明

`ControlTextNetModel` 是 KnowChange 项目自定义的 ControlNet 变体，支持直接接收 **CLIP 文本编码特征**（而非传统的图像条件）作为控制信号。

主要特性：
- **512 通道文本条件输入**：直接接收 CLIP text encoder 输出的 512 维特征
- **选择性权重加载**：支持从预训练 ControlNet 加载兼容权重
- **灵活的训练模式**：支持 clip_only / controlnet_only / full / freeze_all 四种模式

详情见论文：*Real-World Knowledge-Guided Change Data Synthesis for Remote Sensing*

## 版本兼容性

- diffusers >= 0.33.0（已测试 0.33.1）
- Python >= 3.9
- PyTorch >= 2.0

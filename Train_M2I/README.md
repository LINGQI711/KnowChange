# Mask-to-Image Training

This directory contains the Stable Diffusion training code for KnowChange's semantic-guided mask-to-image stage. It supports both full-model fine-tuning and LoRA training around the project's ControlTextNet/inpainting pipeline.

## Files

- `scripts/train_lora_full.py`: main Accelerate entry point for full or LoRA training.
- `config/config.yaml`: model paths, dataset options, optimizer settings, and output directories.
- `config/acc_config_3gpu.yaml`: example three-GPU Accelerate configuration.
- `data/`: loaders for OpenEarthMap, FLAIR, GID, Vaihingen, Potsdam, SkySA, xBD, and related datasets.
- `models/`: KnowChange pipeline, trainer, and model utilities.
- `utils/`: logging, visualization, and dataset utilities.
- `tool/`: auxiliary data-preparation scripts.

## Environment

Create the repository environment and apply the bundled Diffusers extension before training:

```bash
conda env create -f environment.yml
conda activate knowchange
python diffusers_patch/apply_patch.py
```

The patch provides the custom `ControlTextNetModel` components imported by this training code. Dataset files and pretrained checkpoints are not included in this repository.

## Configure the experiment

Edit `Train_M2I/config/config.yaml` before launching a job. Replace the author-machine values for:

- the pretrained Stable Diffusion/inpainting model;
- ControlNet, UNet, and ControlTextNet checkpoints when used;
- `data_root` and any dataset-specific roots;
- checkpoint, log, and sample output directories.

Also select the desired datasets, resolution, batch size, mixed precision, number of epochs, learning rate, and checkpoint interval. Several dataset helpers contain fallback/example `/home/...` paths; update the loader corresponding to any dataset you enable.

## Train

Run commands from the repository root.

Full fine-tuning:

```bash
accelerate launch Train_M2I/scripts/train_lora_full.py \
  --config Train_M2I/config/config.yaml \
  --mode full
```

Example three-GPU launch:

```bash
accelerate launch \
  --config_file Train_M2I/config/acc_config_3gpu.yaml \
  Train_M2I/scripts/train_lora_full.py \
  --config Train_M2I/config/config.yaml \
  --mode full
```

Resume from a checkpoint by adding:

```bash
--resume /path/to/checkpoint
```

## Outputs

Checkpoints, logs, and samples are written to the directories configured in `Train_M2I/config/config.yaml`. Generated checkpoints, caches, test images, and local experiment outputs are intentionally excluded from the repository.


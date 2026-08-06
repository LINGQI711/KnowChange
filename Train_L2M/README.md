# Layout-to-Mask Training

This directory contains the FLUX-based training code for KnowChange's layout-to-mask stage. The project-specific entry point trains LoRA adapters on top of `AI-ModelScope/FLUX.1-Fill-dev` and supports mixing several remote-sensing datasets.

## Files

- `train.py`: config-driven KnowChange training entry point.
- `dataloader.py`: multi-dataset loading, preprocessing, and mask construction.
- `config/config.yaml`: dataset switches, paths, and training hyperparameters.
- `train_dreambooth_inpaint_lora_flux.py`: command-line DreamBooth/LoRA alternative.
- `train_dreambooth_flux (1).py`: retained experimental training entry point.

## Environment

Create the repository environment first:

```bash
conda env create -f environment.yml
conda activate knowchange
```

The training code uses PyTorch, Accelerate, Diffusers, Transformers, PEFT, Torchvision, Pillow, PyYAML, TensorBoard, and tqdm. Dataset files and pretrained checkpoints are not included in this repository.

## Configure the data

Edit `Train_L2M/config/config.yaml` before training. In particular:

1. Enable only the datasets available on your machine under `dataloader.datasets`.
2. Set dataset roots according to the dataset loaders used by your environment.
3. Replace `skysa_jsonl_path` if SkySA is enabled; the default value is an author-machine path.
4. Adjust `batch_size`, `num_workers`, resolution, LoRA rank, learning rate, and output directories for your hardware.

The default configuration enables OpenEarthMap, FLAIR, Vaihingen, Potsdam, and GID, while SkySA is disabled.

## Train

Run the config-driven entry point from the repository root:

```bash
accelerate launch Train_L2M/train.py
```

For a single process, the same entry point can also be started with:

```bash
python Train_L2M/train.py
```

The command-line DreamBooth/LoRA implementation can be used as an alternative:

```bash
accelerate launch Train_L2M/train_dreambooth_inpaint_lora_flux.py \
  --pretrained_model_name_or_path AI-ModelScope/FLUX.1-Fill-dev \
  --instance_data_dir /path/to/images \
  --mask_data_dir /path/to/masks \
  --output_dir ./checkpoints/flux_lora \
  --mixed_precision fp16
```

Use `python Train_L2M/train_dreambooth_inpaint_lora_flux.py --help` for the complete argument list.

## Outputs

The default config writes checkpoints to `./checkpoints` and logs to `./logs`. These generated artifacts are ignored by Git and should be stored separately from the source code.

## Notes

- Some optional dataset/example branches retain absolute paths from the original research environment. Search the selected loader for `/home/` and replace those paths before running it.

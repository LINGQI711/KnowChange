# ChangeFormer — Binary Change Detection (Our Modified Version)

> Based on the original ChangeFormer paper and codebase.
>
> 📄 Paper: [Remote Sensing Change Detection (Segmentation) using Deformable Transformers](https://arxiv.org/abs/2206.03394)
> 🔗 Official GitHub: [https://github.com/wgcban/ChangeFormer](https://github.com/wgcban/ChangeFormer)

---

## Our Modification: Dice + CE Mixed Loss

We replaced the original single cross-entropy loss with a mixed `CE + Dice` loss to improve foreground (change) recall on imbalanced change-detection datasets.

### Changed Files

| File | Change |
|------|--------|
| `models/losses.py` | Added `DiceLoss`, `CombinedLoss`; fixed `cross_entropy` device-aware weight handling |
| `models/trainer.py` | Added `ce_dice` and `ce_fl` loss branches in the loss-selection block |

### Loss Implementation Details

**`DiceLoss`** — focuses on the foreground (change) class:
- Applies `softmax` then flattens to `(N, C, H×W)` before computing Dice, keeping memory efficient
- Uses per-class weights: `[0.0, 1.0]` — background is ignored, only foreground Dice is optimized
- Smooth term: `1e-5`

**`CombinedLoss`** — weighted sum of two losses:
```python
total_loss = weight_a * loss_a(pred, gt) + weight_b * loss_b(pred, gt)
# Returns (total_loss, loss_a_scalar, loss_b_scalar) for easy logging
```

**`cross_entropy`** fix — class weights are now moved to the correct device automatically:
```python
weight = weight.to(input.device)
```

### `--loss ce_dice` (our default setting)

```python
loss_ce  = cross_entropy                               # class weights [1.0, 2.0]
loss_dice = DiceLoss(n_classes=2, weights=[0.0, 1.0])  # foreground-focused
self._pxl_loss = CombinedLoss(loss_ce, loss_dice, weight_a=1, weight_b=0.4)
# total = 1.0 × CE + 0.4 × Dice
```

> **Note:** The loss weights (`weight_a=1`, `weight_b=0.4`) are hard-coded in `trainer.py` and **cannot be changed via CLI arguments**.

### Available `--loss` Options

| `--loss` | Description |
|----------|-------------|
| `ce` | Cross-Entropy only (original ChangeFormer) |
| `fl` | Focal Loss (alpha computed from training set) |
| `ce_fl` | CE × 1.0 + Focal × 0.4 |
| `miou` | mIoU Loss with inverse-frequency class weights |
| `dice` | Dice Loss (foreground-only, `weights=[0.0, 1.0]`) |
| `ce_dice` | **CE × 1.0 + Dice × 0.4 (our modification)** |
| `mmiou` | Minimax mIoU Loss |

---

## Environment Setup & Reproduction

### 1. Create conda environment

```bash
conda create -n changeformer python=3.8
conda activate changeformer
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure data paths

All dataset paths are managed centrally in `data_config.py`. Open it and set `root_dir` for your dataset:

```python
elif data_name == 'LEVIR':
    self.label_transform = "norm"
    self.root_dir = '/path/to/your/LEVIR-CD+/LEVIR-CD+/test_512'
```

The `data_name` used in your shell script must match a key defined in `data_config.py`. For a quick test without downloading the full dataset, use the built-in `quick_start_LEVIR` or `quick_start_DSIFN` entry, which points to `./samples_LEVIR/` and `./samples_DSIFN/` respectively.

### 4. Train

```bash
bash scripts/run_ChangeFormer_LEVIR.sh
```

Edit the script to set:
- `CUDA_VISIBLE_DEVICES` — which GPU to use
- `data_name` — must match an entry in `data_config.py`
- `checkpoint_root` / `vis_root` — your output directories

The script defaults to `--loss ce_dice` (CE × 1.0 + Dice × 0.4).

### 5. Evaluate

```bash
bash scripts/eval_ChangeFormer_LEVIR.sh
```

Edit the script to set:
- `CUDA_VISIBLE_DEVICES`
- `data_name` — must match an entry in `data_config.py`
- `checkpoints_root` — the checkpoint directory created during training
- `model_path_suffix` / `checkpoint_name` — path to your saved `.pt` file

---

## Training

### Data Preparation

Organize your dataset in the LEVIR-CD format:

```
data/
└── LEVIR/
    ├── train/
    │   ├── A/          # pre-change images
    │   ├── B/          # post-change images
    │   └── label/      # binary change masks (0 / 255)
    └── test/
        ├── A/
        ├── B/
        └── label/
```

Key parameters used in our experiment:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `net_G` | `ChangeFormerV6` | final version of ChangeFormer |
| `img_size` | `512` | input image size |
| `batch_size` | `24` | |
| `lr` | `0.0002` | initial learning rate |
| `max_epochs` | `100` | iteration-based, not epoch-based |
| `embed_dim` | `256` | transformer embedding dimension |
| `optimizer` | `adamw` | choices: `sgd`, `adam`, `adamw` |
| `lr_policy` | `Cosine` | cosine annealing LR schedule |
| `loss` | `ce_dice` | our mixed loss |
| `multi_scale_train` | `True` | multi-scale supervision during training |
| `multi_scale_infer` | `False` | single-scale inference |
| `shuffle_AB` | `False` | do not shuffle temporal order |

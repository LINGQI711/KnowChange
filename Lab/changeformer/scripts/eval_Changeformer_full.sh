#!/usr/bin/env bash

set -euo pipefail

base_dir="/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main"
python_entry="${base_dir}/eval_cd.py"

gpus=0
net_G=ChangeFormerV6
split=test
img_size=512
embed_dim=256
batch_size=24
lr=0.0002
loss=ce_dice

DEFAULT_CUDA=${DEFAULT_CUDA:-0}

EXP_DSIFN=${EXP_DSIFN:-SCD_V15_50}
EXP_SECOND=${EXP_SECOND:-SCD_V15_50}
EXP_WHU=${EXP_WHU:-SCD_V15_50}
EXP_LEVIR=${EXP_LEVIR:-data_Gen_FSC_BCD}

CHECK_DSIFN=${CHECK_DSIFN:-best_ckpt.pt}
CHECK_SECOND=${CHECK_SECOND:-best_ckpt.pt}
CHECK_WHU=${CHECK_WHU:-last_ckpt.pt}
CHECK_LEVIR=${CHECK_LEVIR:-last_ckpt.pt}

VIS_DSIFN=${VIS_DSIFN:-"${base_dir}/vis_result_DSIFN"}
VIS_SECOND=${VIS_SECOND:-"${base_dir}/vis_result_SECOND"}
VIS_WHU=${VIS_WHU:-"${base_dir}/vis_result_WHU"}
VIS_LEVIR=${VIS_LEVIR:-"${base_dir}/vis_result_1"}

CUDA_DSIFN=${CUDA_DSIFN:-$DEFAULT_CUDA}
CUDA_SECOND=${CUDA_SECOND:-$DEFAULT_CUDA}
CUDA_WHU=${CUDA_WHU:-$DEFAULT_CUDA}
CUDA_LEVIR=${CUDA_LEVIR:-$DEFAULT_CUDA}

usage() {
  echo "用法: bash scripts/eval_Changeformer_full.sh"
  echo "环境变量可覆盖默认配置："
  echo "  DEFAULT_CUDA, CUDA_DSIFN, CUDA_SECOND, CUDA_WHU, CUDA_LEVIR"
  echo "  EXP_DSIFN, EXP_SECOND, EXP_WHU, EXP_LEVIR"
  echo "  CHECK_DSIFN, CHECK_SECOND, CHECK_WHU, CHECK_LEVIR"
  echo "  VIS_DSIFN, VIS_SECOND, VIS_WHU, VIS_LEVIR"
  echo "  MODEL_DIR 指向训练生成的模型目录(包含best_ckpt.pt/last_ckpt.pt)"
  echo "示例: DEFAULT_CUDA=0 EXP_LEVIR=data_Gen_FSC_BCD bash scripts/eval_Changeformer_full.sh"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -f "$python_entry" ]]; then
  echo "找不到评估入口: $python_entry"
  exit 1
fi

echo "进入目录: $base_dir"
cd "$base_dir"

run_eval() {
  local data_name="$1"
  local exp_suffix="$2"
  local checkpoint_file="$3"
  local vis_root="$4"
  local cuda_id="$5"

  local checkpoints_root="${base_dir}/checkpoint_${exp_suffix}"
  local project_name="CD_ChangeFormerV6_${exp_suffix}_b${batch_size}_lr${lr}_adamw_train_test_100_Cosime_${loss}_multi_train_True_multi_infer_False_shuffle_AB_False_embed_dim_256_test"
  local model_path_suffix="CD_ChangeFormerV6_${exp_suffix}_b${batch_size}_lr${lr}_adamw_train_test_100_Cosime_${loss}_multi_train_True_multi_infer_False_shuffle_AB_False_embed_dim_256"
  local checkpoint_name="${checkpoints_root}/${model_path_suffix}/${checkpoint_file}"

  if [[ -n "${MODEL_DIR:-}" ]]; then
    checkpoints_root="$(dirname "$MODEL_DIR")"
    local model_dir_basename
    model_dir_basename="$(basename "$MODEL_DIR")"
    checkpoint_name="${MODEL_DIR}/${checkpoint_file}"
    if [[ ! -f "$checkpoint_name" ]]; then
      if [[ -f "${MODEL_DIR}/best_ckpt.pt" ]]; then
        checkpoint_name="${MODEL_DIR}/best_ckpt.pt"
      elif [[ -f "${MODEL_DIR}/last_ckpt.pt" ]]; then
        checkpoint_name="${MODEL_DIR}/last_ckpt.pt"
      fi
    fi
  fi

  if [[ ! -f "$checkpoint_name" ]]; then
    echo "跳过 ${data_name}: 未找到模型权重 ${checkpoint_name}"
    return 0
  fi

  echo "开始评估 ${data_name} | 使用权重: ${checkpoint_name} | CUDA: ${cuda_id}"
  CUDA_VISIBLE_DEVICES="${cuda_id}" python "$python_entry" \
    --split "$split" \
    --net_G "$net_G" \
    --embed_dim "$embed_dim" \
    --img_size "$img_size" \
    --vis_root "$vis_root" \
    --checkpoints_root "$checkpoints_root" \
    --checkpoint_name "$checkpoint_name" \
    --gpu_ids "$gpus" \
    --project_name "$project_name" \
    --data_name "$data_name"
}

run_eval "DSIFN" "$EXP_DSIFN" "$CHECK_DSIFN" "$VIS_DSIFN" "$CUDA_DSIFN"
run_eval "SECOND" "$EXP_SECOND" "$CHECK_SECOND" "$VIS_SECOND" "$CUDA_SECOND"
run_eval "LEVIR" "$EXP_LEVIR" "$CHECK_LEVIR" "$VIS_LEVIR" "$CUDA_LEVIR"
run_eval "WHU" "$EXP_WHU" "$CHECK_WHU" "$VIS_WHU" "$CUDA_WHU"

echo "四个数据集评估完成"

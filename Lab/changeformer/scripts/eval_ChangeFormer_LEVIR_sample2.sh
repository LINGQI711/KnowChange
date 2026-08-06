#!/usr/bin/env bash

gpus=0
data_name=SECOND
net_G=ChangeFormerV6
split=test
img_size=512
embed_dim=256
batch_size=20
lr=0.0002
max_epochs=186
# ====== ONLY MODIFY THIS LINE TO SWITCH EXPERIMENT ======
exp_suffix="FSC_SECOND_Sampled_5"  # 可选值: "random", "Copy-Paste", "random_style","Flux_Style_More"
# =========================================================
loss=ce_dice
base_dir="/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main"
checkpoints_root="${base_dir}/checkpoint_${exp_suffix}"
project_name="CD_ChangeFormerV6_${exp_suffix}_b${batch_size}_lr${lr}_adamw_train_test_${max_epochs}_Cosime_${loss}_multi_train_True_multi_infer_False_shuffle_AB_False_embed_dim_256_test"
model_path_suffix=CD_ChangeFormerV6_${exp_suffix}_b${batch_size}_lr${lr}_adamw_train_test_${max_epochs}_Cosime_${loss}_multi_train_True_multi_infer_False_shuffle_AB_False_embed_dim_256
checkpoint_name="${checkpoints_root}/${model_path_suffix}/last_ckpt.pt"
vis_root="${base_dir}/vis_result_1"

CUDA_VISIBLE_DEVICES=5 python "${base_dir}/eval_cd.py" \
    --split "${split}" \
    --net_G "${net_G}" \
    --embed_dim "${embed_dim}" \
    --img_size "${img_size}" \
    --vis_root "${vis_root}" \
    --checkpoints_root "${checkpoints_root}" \
    --checkpoint_name "${checkpoint_name}" \
    --gpu_ids "${gpus}" \
    --project_name "${project_name}" \
    --data_name "${data_name}"
#!/bin/bash

# ================= 配置区域 =================
# 1. 设置项目根目录 (避免重复写长路径)
PROJECT_ROOT="/home/user/KnowChange/Lab/Lab2/Change3D"

# 2. 设置当前要跑的数据集名称 (在这里修改! 例如: "FSC-180K" 或 "SECOND")
DATASET_NAME="VLMV2"
# DATASET_NAME="SECOND"  # 如果要跑 SECOND，取消这行注释即可

# 3. 其他可变参数
GPU_ID=6
max_steps=50000
BATCH_SIZE=8
NUM_CLASS=7  # 注意：如果不同数据集类别数不同，这里记得也要改
# ===========================================

echo "🚀 开始训练任务..."
echo "📂 数据集: $DATASET_NAME"
echo "📍 项目路径: $PROJECT_ROOT"

# 进入项目目录sadsacon
cd "$PROJECT_ROOT" || exit

# 运行训练脚本
# 路径会自动根据上面的 DATASET_NAME 拼接
python "$PROJECT_ROOT/scripts/train_SCD.py" \
  --dataset "$DATASET_NAME" \
  --file_root "$PROJECT_ROOT/datas/$DATASET_NAME" \
  --save_dir "$PROJECT_ROOT/checkpoints/checkpoint_$DATASET_NAME" \
  --num_class $NUM_CLASS \
  --batch_size $BATCH_SIZE \
  --max_steps $max_steps \
  --in_height 512 \
  --in_width 512 \
  --gpu_id $GPU_ID \
  --exp_name /home/user/KnowChange/Lab/Lab2/Change3D/checkpoints/checkpoint_${DATASET_NAME}/iter_$max_steps \
  --pretrained /home/user/KnowChange/Lab/Lab2/Change3D/X3D_L/X3D_L.pyth
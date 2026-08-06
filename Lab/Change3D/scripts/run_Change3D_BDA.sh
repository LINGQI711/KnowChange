#!/bin/bash

# ================= 配置区域 =================
# 1. 项目代码根目录
PROJECT_ROOT="/home/user/KnowChange/Lab/Lab2/Change3D"

# 2. 数据集根目录 (您生成的512裁剪版数据)
DATA_ROOT="/home/user/datasets/xBD/data_Change3D_Format_512"

# 3. 预训练权重路径 (请确认此文件存在) 
PRETRAINED_PATH="/home/user/KnowChange/Lab/Lab2/Change3D/X3D_L/X3D_L.pyth"

# 4. 训练参数
DATASET_NAME="xBD"
GPU_ID=4
BATCH_SIZE=8       # 512尺寸显存占用较大，如果OOM(显存溢出)请调小此值
NUM_CLASS=5        # xBD通常为5类 (0:背景, 1:无损, 2:轻微, 3:严重, 4:倒塌)
IN_SIZE=512        # 输入尺寸
LR=2e-4
MAX_STEPS=40000    # 根据需要调整迭代次数
# ===========================================

echo "🚀 初始化环境..."
echo "📍 项目路径: $PROJECT_ROOT"
echo "📂 数据路径: $DATA_ROOT"

# ------------------------------------------------------------------
# [关键步骤] 自动修复文件夹名称不匹配问题
# 代码需要: train, hold, test
# 实际数据: Train, Val, Test
# 解决方法: 在数据目录下创建软链接
# ------------------------------------------------------------------
cd "$DATA_ROOT" || exit

if [ -d "Train" ] && [ ! -d "train" ]; then
    echo "🔗 创建链接: Train -> train"
    ln -s Train train
fi

if [ -d "Val" ] && [ ! -d "hold" ]; then
    echo "🔗 创建链接: Val -> hold (代码中验证集叫hold)"
    ln -s Val hold
fi

if [ -d "Test" ] && [ ! -d "test" ]; then
    echo "🔗 创建链接: Test -> test"
    ln -s Test test
fi

# 返回项目目录
cd "$PROJECT_ROOT" || exit

# ------------------------------------------------------------------
# 开始训练
# ------------------------------------------------------------------
echo "🔥 开始训练 xBD (512x512)..."

python "$PROJECT_ROOT/scripts/train_BDA.py" \
  --dataset "$DATASET_NAME" \
  --file_root "$DATA_ROOT" \
  --save_dir "$PROJECT_ROOT/checkpoints/checkpoint_${DATASET_NAME}_512" \
  --pretrained "$PRETRAINED_PATH" \
  --num_class $NUM_CLASS \
  --batch_size $BATCH_SIZE \
  --in_height $IN_SIZE \
  --in_width $IN_SIZE \
  --max_steps $MAX_STEPS \
  --lr $LR \
  --gpu_id $GPU_ID \
  --num_workers 4

echo "🎉 训练脚本执行完毕!"
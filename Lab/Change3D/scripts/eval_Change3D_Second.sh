
cd /home/user/KnowChange/Lab/Lab2/Change3D

DATASET_NAME="SECOND"
python /home/user/KnowChange/Lab/Lab2/Change3D/scripts/eval_SCD.py \
  --dataset SECOND \
  --file_root /home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND \
  --checkpoint_path /home/user/KnowChange/Lab/Lab2/Change3D/checkpoints/checkpoint_SECOND_1%_Augmented100/iter_30000_shuffle/checkpoint.pth \
  --num_class 7 \
  --batch_size 8 \
  --in_height 512 \
  --in_width 512 \
  --gpu_id 2 \
  --save_results \
  --pretrained /home/user/KnowChange/Lab/Lab2/Change3D/X3D_L/X3D_L.pyth
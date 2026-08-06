
cd /home/user/KnowChange/Lab/Lab2/Change3D

DATASET_NAME="SECOND"
python /home/user/KnowChange/Lab/Lab2/Change3D/scripts/eval_SCD_V3.py \
  --dataset SCSCD7 \
  --file_root /home/user/KnowChange/Lab/Lab2/Change3D/datas/SCSCD7 \
  --checkpoint_path /home/user/KnowChange/Lab/Lab2/Change3D/checkpoints/checkpoint_Changen-S9-27K_SCSCD7/iter_30000_shuffle/checkpoint_30000.pth \
  --num_class 7 \
  --batch_size 8 \
  --in_height 512 \
  --in_width 512 \
  --gpu_id 4 \
  --save_results \
  --pretrained /home/user/KnowChange/Lab/Lab2/Change3D/X3D_L/X3D_L.pyth
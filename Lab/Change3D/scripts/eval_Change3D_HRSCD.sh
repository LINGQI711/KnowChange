
cd /home/user/KnowChange/Lab/Lab2/Change3D

python /home/user/KnowChange/Lab/Lab2/Change3D/scripts/eval_SCD_v2.py \
  --dataset HRSCD_512_0.2 \
  --file_root /home/user/KnowChange/Lab/Lab2/Change3D/datas/HRSCD_512_0.2_v2 \
  --checkpoint_path /home/user/KnowChange/Lab/Lab2/Change3D/checkpoints/checkpoint_FSC_HRSCD/iter_30000_shuffle/checkpoint_22000.pth \
  --num_class 6 \
  --batch_size 8 \
  --in_height 512 \
  --in_width 512 \
  --gpu_id 1 \
  --save_results \
  --pretrained /home/user/KnowChange/Lab/Lab2/Change3D/X3D_L/X3D_L.pyth
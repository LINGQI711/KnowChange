cd /home/user/KnowChange/Lab/Lab2/Change3D

# 运行 BDA 评估
python /home/user/KnowChange/Lab/Lab2/Change3D/scripts/eval_BDA.py \
  --dataset xBD \
  --file_root /home/user/datasets/xBD/data_Change3D_Format_512 \
  --checkpoint_path /home/user/KnowChange/Lab/Lab2/Change3D/checkpoints/checkpoint_xBD_Custom_512/xBD_Custom_iter_40000_lr_0.0002/best_model.pth \
  --num_class 5 \
  --batch_size 8 \
  --in_height 512 \
  --in_width 512 \
  --gpu_id 1 \
  --save_results

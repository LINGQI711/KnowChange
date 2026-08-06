#!/usr/bin/env bash

#GPUs
gpus=0

#Set paths
data_name=data_Gen_Changen2_BCD_ours
checkpoint_root=/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/checkpoint_${data_name}
vis_root=/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/vis_result_2



img_size=512
batch_size=20
lr=0.0002         
max_epochs=100
embed_dim=256

net_G=ChangeFormerV6        #ChangeFormerV6 is the finalized verion

lr_policy=Cosime
optimizer=adamw                 #Choices: sgd (set lr to 0.01), adam, adamw
loss=ce_dice                      #Choices: ce, fl (Focal Loss), miou,ce_fl
multi_scale_train=True
multi_scale_infer=False
shuffle_AB=False

#Initializing from pretrained weights
pretrain="" 
# 或者 pretrain=None 也可以，配合下面的逻辑

# ... 其他变量设置 ...

# 2. 【核心修改】增加一段逻辑判断
# 如果 pretrain 变量为空，或者等于 None，那么 PRETRAIN_CMD 也是空的
# 否则，PRETRAIN_CMD 就是 "--pretrain 路径"
if [ -z "$pretrain" ] || [ "$pretrain" == "None" ]; then
    PRETRAIN_CMD=""
else
    PRETRAIN_CMD="--pretrain ${pretrain}"
fi


#Train and Validation splits
split=train         #trainval
split_val=test      #test
project_name=CD_${net_G}_${data_name}_b${batch_size}_lr${lr}_${optimizer}_${split}_${split_val}_${max_epochs}_${lr_policy}_${loss}_multi_train_${multi_scale_train}_multi_infer_${multi_scale_infer}_shuffle_AB_${shuffle_AB}_embed_dim_${embed_dim}

CUDA_VISIBLE_DEVICES=4 python  /home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/main_cd.py \
  --img_size ${img_size} \
  --loss ${loss} \
  --checkpoint_root ${checkpoint_root} \
  --vis_root ${vis_root} \
  --lr_policy ${lr_policy} \
  --optimizer ${optimizer} \
  ${PRETRAIN_CMD} \
  --split ${split} \
  --split_val ${split_val} \
  --net_G ${net_G} \
  --multi_scale_train ${multi_scale_train} \
  --multi_scale_infer ${multi_scale_infer} \
  --gpu_ids ${gpus} \
  --max_epochs ${max_epochs} \
  --project_name ${project_name} \
  --batch_size ${batch_size} \
  --shuffle_AB ${shuffle_AB} \
  --data_name ${data_name} \
  --lr ${lr} \
  --embed_dim ${embed_dim}
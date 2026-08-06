# Copyright (c) Duowang Zhu.
# All rights reserved.

import os
import sys
import time
import numpy as np
import argparse
from PIL import Image

import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

# -----------------------------------------------------------------------------------
# 路径设置
# -----------------------------------------------------------------------------------
sys.path.insert(0, '.')

try:
    import data.dataset as RSDataset
    import data.transforms as RSTransforms
    from model.trainer import Trainer
    from model.utils import (
        AverageMeter,
        BCEDiceLoss,
        CrossEntropyLoss2d,
        Evaluator
    )
except ImportError as e:
    print("❌ 导入错误: 请确保 data 和 model 文件夹在当前目录下，或者添加到 PYTHONPATH 中。")
    raise e

# -----------------------------------------------------------------------------------
# 核心评估函数
# -----------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(args, val_loader, model):
    # 定义 Loss (仅用于参考，不影响指标)
    seg_loss_fn = CrossEntropyLoss2d(ignore_index=0).cuda()
    
    # 初始化评估器
    # evaluator_loc: 用于评估定位 (Localization) -> 二分类 (背景 vs 建筑)
    evaluator_loc = Evaluator(num_class=2) 
    # evaluator_cls: 用于评估损伤分类 (Damage Classification)
    evaluator_cls = Evaluator(num_class=args.num_class)

    model.eval()
    
    val_loss = AverageMeter()
    
    # 重置评估器
    evaluator_loc.reset()
    evaluator_cls.reset()
    
    if args.save_results:
        save_dir = os.path.join(os.path.dirname(args.checkpoint_path), 'vis_results_bda')
        os.makedirs(save_dir, exist_ok=True)
        print(f"📂 可视化结果将保存至: {save_dir}")

    print(f"🚀 开始评估 (Total Batches: {len(val_loader)})...")
    start_time = time.time()

    for iter_idx, batched_inputs in enumerate(val_loader):
        # 适配不同的 Dataset 返回格式
        if len(batched_inputs) == 3:
            img, label, filenames = batched_inputs
        else:
            img, label = batched_inputs
            filenames = None
        
        # 数据准备
        pre_img = img[:, 0:3].cuda().float()
        post_img = img[:, 3:6].cuda().float()
        
        # label[:, 0] 通常是定位掩膜 (0/1)
        label_loc = label[:, 0].cuda().float()
        # label 乘积或其他方式合成损伤等级 (具体取决于 Dataset 实现，这里沿用原代码逻辑)
        # 假设 label 是 one-hot 或者多通道的，这里将其转为类别索引
        label_cls = torch.prod(label, dim=1).cuda().long()

        # 模型推理
        # update_bda 返回: pred_cls (损伤分类 logits), pred_loc (定位 logits)
        pred_cls, pred_loc = model.update_bda(pre_img, post_img)

        # 计算 Loss
        segment_loss = seg_loss_fn(pred_cls, label_cls)
        binary_loss = BCEDiceLoss(pred_loc, label_loc.unsqueeze(1))
        loss = segment_loss + binary_loss
        val_loss.update(loss.item())

        # --- 处理预测结果用于评估 ---
        
        # 1. 定位结果二值化
        pred_loc_bin = (pred_loc > 0.5).cpu().numpy().astype(np.uint8).squeeze(1) # [B, H, W]
        label_loc_np = label_loc.cpu().numpy().astype(np.uint8)
        
        evaluator_loc.add_batch(label_loc_np, pred_loc_bin)
        
        # 2. 损伤分类结果 Argmax
        pred_cls_idx = torch.argmax(pred_cls, dim=1).cpu().numpy() # [B, H, W]
        label_cls_np = label_cls.cpu().numpy()

        # 关键逻辑：只在“真实标签为建筑”的区域计算损伤分类精度
        # (这是 xBD / BDA 任务的标准做法)
        mask = label_loc_np > 0
        if mask.sum() > 0:
            pred_cls_masked = pred_cls_idx[mask]
            label_cls_masked = label_cls_np[mask]
            evaluator_cls.add_batch(label_cls_masked, pred_cls_masked)

        # --- 可视化保存 (可选) ---
        if args.save_results:
            batch_size = pre_img.shape[0]
            for i in range(batch_size):
                name = filenames[i] if filenames else f"batch_{iter_idx}_{i}"
                name = os.path.splitext(os.path.basename(name))[0]
                
                # 保存定位预测
                Image.fromarray((pred_loc_bin[i] * 255).astype(np.uint8)).save(
                    os.path.join(save_dir, f"{name}_loc.png")
                )
                # 保存分类预测 (映射到 0-255)
                Image.fromarray((pred_cls_idx[i] * 50).astype(np.uint8)).save(
                    os.path.join(save_dir, f"{name}_cls.png")
                )

        if (iter_idx + 1) % 10 == 0:
            print(f"   Processing batch {iter_idx + 1}/{len(val_loader)}...")

    # -----------------------------------------------------------------------------------
    # 计算最终指标
    # -----------------------------------------------------------------------------------
    print("\n⚡ 计算最终指标...")
    
    # 1. 定位 F1 (Localization F1)
    loc_f1_score = evaluator_loc.Pixel_F1_score()
    
    # 2. 损伤分类 F1 (Damage F1 per class)
    damage_f1_score = evaluator_cls.Damage_F1_socore()
    
    # 3. 调和平均 F1 (Harmonic Mean F1) - xBD 核心指标
    # 防止除以零
    if np.sum(damage_f1_score) > 0 and (0 not in damage_f1_score):
         harmonic_mean_f1 = len(damage_f1_score) / np.sum(1.0 / (damage_f1_score + 1e-6))
    else:
         harmonic_mean_f1 = 0.0

    # 4. 综合 F1 (Overall F1)
    # 通常权重: 0.3 * Loc + 0.7 * Damage
    oaf1 = 0.3 * loc_f1_score + 0.7 * harmonic_mean_f1

    elapsed_time = time.time() - start_time

    print("="*60)
    print(f"⏱️ 耗时: {elapsed_time:.1f}s")
    print(f"📉 Loss: {val_loss.average():.4f}")
    print("-" * 60)
    print("【BDA Metrics (xBD Standard)】")
    print(f"   🏗️ Localization F1: {loc_f1_score:.4f}")
    print(f"   🔥 Damage F1 (Harmonic): {harmonic_mean_f1:.4f}")
    print(f"   🏆 Overall F1 (0.3Loc+0.7Dmg): {oaf1:.4f}")
    print("-" * 60)
    print("【Per-Class Damage F1】")
    # 假设类别顺序通常是: No-Damage, Minor, Major, Destroyed (视具体的 num_class 而定)
    for i, score in enumerate(damage_f1_score):
        print(f"   Class {i}: {score:.4f}")
    print("="*60 + "\n")

# -----------------------------------------------------------------------------------
# 主程序
# -----------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="BDA (Building Damage Assessment) Evaluation Script")
    
    # 数据集参数
    parser.add_argument('--dataset', type=str, default='xBD', help='Dataset name')
    parser.add_argument('--file_root', type=str, required=True, help='Path to test data root')
    
    # 模型参数
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to .pth model file')
    parser.add_argument('--pretrained', type=str, default=None, help='Path to pretrained backbone (optional)')
    parser.add_argument('--num_class', type=int, default=5, help='Number of damage classes (including background)')
    parser.add_argument('--num_perception_frame', type=int, default=2, help='Number of perception frames')
    
    # 输入参数
    parser.add_argument('--in_height', type=int, default=512)
    parser.add_argument('--in_width', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--gpu_id', type=int, default=0)
    
    # 功能开关
    parser.add_argument('--save_results', action='store_true', help='Save prediction masks')

    args = parser.parse_args()

    # 设置 GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    cudnn.benchmark = True

    print(f"📦 Loading dataset from: {args.file_root}")
    
    # 获取 Transform
    # 注意：这里使用 BDATransforms
    _, val_transform = RSTransforms.BDATransforms.get_transform_pipelines(args)
    
    # 加载测试集
    # 注意：split="test"
    test_data = RSDataset.BDADataset(file_root=args.file_root, split="test", transform=val_transform)
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=args.batch_size, shuffle=False, 
        num_workers=args.num_workers, pin_memory=True
    )
    print(f"📊 Test Data Size: {len(test_data)}")

    print("🏗️ Initializing model...")
    # 初始化模型
    model = Trainer(args).cuda().float()

    # 加载权重
    if os.path.isfile(args.checkpoint_path):
        print(f"🔄 Loading checkpoint: {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location='cuda:0')
        
        # 处理 state_dict (兼容带 'state_dict' 键和直接是 dict 的情况)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
            
        # 处理 DataParallel 带来的 'module.' 前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
            
        model.load_state_dict(new_state_dict)
        print("✅ Model loaded successfully.")
    else:
        print(f"❌ Error: Checkpoint not found at {args.checkpoint_path}")
        sys.exit(1)

    # 执行评估
    evaluate(args, test_loader, model)

if __name__ == "__main__":
    main()

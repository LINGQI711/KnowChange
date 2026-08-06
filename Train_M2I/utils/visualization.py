import matplotlib.pyplot as plt
import torch
import numpy as np
from PIL import Image
import os
from typing import List, Optional

def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """将tensor转换为PIL图像"""
    # 确保tensor在CPU上
    if tensor.is_cuda:
        tensor = tensor.cpu()
    
    # 转换范围从[-1, 1]到[0, 1]
    if tensor.min() < 0:
        tensor = (tensor + 1) / 2
    
    # 限制范围到[0, 1]
    tensor = torch.clamp(tensor, 0, 1)
    
    # 转换为numpy数组
    if len(tensor.shape) == 4:  # batch
        tensor = tensor[0]
    
    if tensor.shape[0] == 3:  # CHW格式
        tensor = tensor.permute(1, 2, 0)
    
    numpy_array = (tensor.numpy() * 255).astype(np.uint8)
    
    return Image.fromarray(numpy_array)

def plot_training_curves(metrics: dict, save_path: str):
    """绘制训练曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 绘制epoch损失
    if 'epoch_losses' in metrics and len(metrics['epoch_losses']) > 0:
        axes[0, 0].plot(metrics['epoch_losses'])
        axes[0, 0].set_title('Epoch Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True)
    
    # 绘制步骤损失（取移动平均）
    if 'step_losses' in metrics and len(metrics['step_losses']) > 0:
        step_losses = metrics['step_losses']
        if len(step_losses) > 100:
            # 计算移动平均
            window_size = len(step_losses) // 100
            smoothed_losses = []
            for i in range(0, len(step_losses), window_size):
                smoothed_losses.append(np.mean(step_losses[i:i+window_size]))
            axes[0, 1].plot(smoothed_losses)
        else:
            axes[0, 1].plot(step_losses)
        axes[0, 1].set_title('Step Loss (Smoothed)')
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True)
    
    # 绘制学习率
    if 'learning_rates' in metrics and len(metrics['learning_rates']) > 0:
        axes[1, 0].plot(metrics['learning_rates'])
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].grid(True)
    
    # 损失分布直方图
    if 'step_losses' in metrics and len(metrics['step_losses']) > 0:
        axes[1, 1].hist(metrics['step_losses'], bins=50, alpha=0.7)
        axes[1, 1].set_title('Loss Distribution')
        axes[1, 1].set_xlabel('Loss Value')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def visualize_batch(batch: dict, save_dir: str, batch_idx: int = 0):
    """可视化一个批次的数据"""
    os.makedirs(save_dir, exist_ok=True)
    
    images = batch['images']
    control_images = batch['control_images']
    prompts = batch['prompts']
    img_ids = batch['img_id']
    
    batch_size = images.shape[0]
    
    for i in range(min(batch_size, 4)):  # 最多显示4个样本
        # 转换为PIL图像
        original_img = tensor_to_pil(images[i])
        control_img = tensor_to_pil(control_images[i])
        
        # 创建子图
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # 显示原图
        axes[0].imshow(original_img)
        axes[0].set_title(f'Original Image\nID: {img_ids[i]}')
        axes[0].axis('off')
        
        # 显示控制图
        axes[1].imshow(control_img)
        axes[1].set_title(f'Control Image\nPrompt: {prompts[i][:50]}...')
        axes[1].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, f'batch_{batch_idx}_sample_{i}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # 单独保存图像
        original_img.save(os.path.join(save_dir, f'batch_{batch_idx}_sample_{i}_original.png'))
        control_img.save(os.path.join(save_dir, f'batch_{batch_idx}_sample_{i}_control.png'))

def create_comparison_grid(images: List[Image.Image], titles: List[str], 
                          save_path: str, cols: int = 4):
    """创建图像对比网格"""
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    
    if rows == 1:
        axes = [axes] if cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, (img, title) in enumerate(zip(images, titles)):
        if i < len(axes):
            axes[i].imshow(img)
            axes[i].set_title(title, fontsize=10)
            axes[i].axis('off')
    
    # 隐藏多余的子图
    for i in range(len(images), len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

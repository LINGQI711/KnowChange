import os
import random
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ================= 配置区域 =================

# 数据集根目录 (PDF 将保存在这里)
DATA_ROOT = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V4_Full_Mixed"

# 采样数量
SAMPLE_NUM = 30

# 输出 PDF 文件名
OUTPUT_FILENAME = "Check_Intra_Class_Samples.pdf"

# ===========================================

def overlay_mask(image, mask, color=(255, 0, 0), alpha=0.5):
    """
    将掩码叠加在图像上 (RGB格式)
    color: RGB tuple (默认为红色)
    """
    # 确保 mask 是二值的
    mask_indices = mask > 0
    
    # 创建彩色层
    color_mask = np.zeros_like(image)
    color_mask[mask_indices] = color
    
    # 叠加
    overlay = image.copy()
    overlay[mask_indices] = cv2.addWeighted(image[mask_indices], 1 - alpha, color_mask[mask_indices], alpha, 0)
    
    return overlay

def main():
    # 1. 准备路径
    dir_A = os.path.join(DATA_ROOT, "A")
    dir_B = os.path.join(DATA_ROOT, "B")
    dir_lbl = os.path.join(DATA_ROOT, "label")
    output_pdf_path = os.path.join(DATA_ROOT, OUTPUT_FILENAME)
    
    # 2. 获取文件列表
    files = sorted(glob(os.path.join(dir_lbl, "*.png")))
    total_files = len(files)
    
    if total_files == 0:
        print(f"❌ 错误：在 {dir_lbl} 下未找到 .png 文件")
        return

    print(f"📂 数据集共找到 {total_files} 个样本")
    
    # 3. 随机采样
    if total_files > SAMPLE_NUM:
        sampled_files = random.sample(files, SAMPLE_NUM)
    else:
        sampled_files = files
        
    print(f"📄 正在生成 PDF: {output_pdf_path}")
    print(f"🔍 采样数量: {len(sampled_files)}")

    # 4. 开始生成 PDF
    with PdfPages(output_pdf_path) as pdf:
        # 添加封面页
        plt.figure(figsize=(10, 6))
        plt.text(0.5, 0.5, f"Dataset Check Report\n\nPath: {DATA_ROOT}\nSamples: {len(sampled_files)}\n\nRed Overlay = Generated Label", 
                 ha='center', va='center', fontsize=16)
        plt.axis('off')
        pdf.savefig()
        plt.close()

        for idx, file_path in enumerate(tqdm(sampled_files)):
            fname = os.path.basename(file_path)
            
            # 路径构建
            path_a = os.path.join(dir_A, fname)
            path_b = os.path.join(dir_B, fname)
            path_l = file_path
            
            # 读取并转换颜色空间 (BGR -> RGB)
            if not (os.path.exists(path_a) and os.path.exists(path_b)):
                continue
                
            img_a = cv2.cvtColor(cv2.imread(path_a), cv2.COLOR_BGR2RGB)
            img_b = cv2.cvtColor(cv2.imread(path_b), cv2.COLOR_BGR2RGB)
            img_lbl = cv2.imread(path_l, cv2.IMREAD_GRAYSCALE)
            
            if img_a is None or img_b is None or img_lbl is None:
                continue

            # 制作叠加图 (Overlay)
            img_overlay = overlay_mask(img_b, img_lbl, color=(255, 0, 0), alpha=0.5)
            
            # 创建画布 (1行4列)
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            fig.suptitle(f"Sample {idx+1}: {fname}", fontsize=12)
            
            # Plot A
            axes[0].imshow(img_a)
            axes[0].set_title("Time 1 (A)")
            axes[0].axis('off')
            
            # Plot B
            axes[1].imshow(img_b)
            axes[1].set_title("Time 2 (B)")
            axes[1].axis('off')
            
            # Plot Label
            axes[2].imshow(img_lbl, cmap='gray')
            axes[2].set_title("Label (White=Change)")
            axes[2].axis('off')
            
            # Plot Overlay
            axes[3].imshow(img_overlay)
            axes[3].set_title("B + Label Overlay (Red)")
            axes[3].axis('off')
            
            # 保存当前页
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    print(f"\n✅ PDF 生成完成！")
    print(f"📂 文件位置: {output_pdf_path}")
    print("👉 请下载并打开 PDF，重点检查第 4 列红色区域，确认 A->B 是否发生了建筑物外观变化。")

if __name__ == "__main__":
    main()
import os
import random
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from tqdm import tqdm  # 进度条库

def create_sample_pdf(base_dir, output_pdf_path, sample_count=50):
    # 1. 定义子文件夹路径
    subfolders = {
        't1': 't1',
        'label1': 'label1_rgb',
        't2': 't2',
        'label2': 'label2_rgb',
        'change': 'change'
    }
    
    # 验证基础路径是否存在
    if not os.path.exists(base_dir):
        print(f"错误: 路径不存在 {base_dir}")
        return

    # 2. 获取所有文件夹中的文件名并取交集（确保每组都有对应的5张图）
    file_sets = {}
    for key, folder_name in subfolders.items():
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.exists(folder_path):
            print(f"错误: 子文件夹不存在 {folder_path}")
            return
        # 获取该文件夹下所有文件名 (过滤掉非图片文件)
        files = set(f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')))
        file_sets[key] = files

    # 取所有文件夹文件名的交集
    common_files = set.intersection(*file_sets.values())
    common_files = sorted(list(common_files)) # 排序以保证结果稳定

    print(f"找到 {len(common_files)} 组完整的图片对。")

    # 3. 随机采样
    if len(common_files) < sample_count:
        print(f"警告: 可用图片少于 {sample_count}，将使用所有可用图片。")
        selected_files = common_files
    else:
        # 设置随机种子以便复现 (可选)
        random.seed(42) 
        selected_files = random.sample(common_files, sample_count)

    print(f"开始生成 PDF，共 {len(selected_files)} 页...")

    # 4. 生成 PDF
    with PdfPages(output_pdf_path) as pdf:
        for filename in tqdm(selected_files):
            # 创建画布：宽 12英寸，高 16英寸 (适应A4或更大)
            fig = plt.figure(figsize=(12, 16))
            fig.suptitle(f"File: {filename}", fontsize=16, fontweight='bold')

            # 定义布局：3行 2列
            # Row 1: T1, Label1
            # Row 2: T2, Label2
            # Row 3: Change (居中或占满)

            # --- 第一行: T1 和 Label1 ---
            ax1 = plt.subplot(3, 2, 1)
            img_t1 = Image.open(os.path.join(base_dir, subfolders['t1'], filename))
            ax1.imshow(img_t1)
            ax1.set_title("T1 Image")
            ax1.axis('off')

            ax2 = plt.subplot(3, 2, 2)
            img_l1 = Image.open(os.path.join(base_dir, subfolders['label1'], filename))
            ax2.imshow(img_l1)
            ax2.set_title("Label 1 (RGB)")
            ax2.axis('off')

            # --- 第二行: T2 和 Label2 ---
            ax3 = plt.subplot(3, 2, 3)
            img_t2 = Image.open(os.path.join(base_dir, subfolders['t2'], filename))
            ax3.imshow(img_t2)
            ax3.set_title("T2 Image")
            ax3.axis('off')

            ax4 = plt.subplot(3, 2, 4)
            img_l2 = Image.open(os.path.join(base_dir, subfolders['label2'], filename))
            ax4.imshow(img_l2)
            ax4.set_title("Label 2 (RGB)")
            ax4.axis('off')

            # --- 第三行: Change Mask ---
            # 让 Change 图居中显示
            ax5 = plt.subplot(3, 2, 5) 
            # 或者使用 (3, 1, 3) 让它占满整行，看你喜好，这里放左下角
            # 如果想居中，可以调整 subplot 参数，或者简单地放在 (3,2,5) 位置
            img_change = Image.open(os.path.join(base_dir, subfolders['change'], filename))
            ax5.imshow(img_change, cmap='gray') # Change 通常是单通道，用 gray 显示更清晰
            ax5.set_title("Change Mask")
            ax5.axis('off')

            # 调整间距
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            
            # 保存当前页面到 PDF
            pdf.savefig(fig)
            plt.close(fig) # 关闭图形释放内存

    print(f"✅ 完成！PDF 已保存至: {output_pdf_path}")

# ================= 配置 =================
if __name__ == "__main__":
    # 数据根目录
    ROOT_DIR = "/home/user/Gen/data_Gen_Changen2_Hybrid"
    
    # 输出 PDF 路径
    OUTPUT_PDF = "/home/user/Gen/data_Gen_Changen2_V3/Sampled_Visualization_50_Ours.pdf"
    
    create_sample_pdf(ROOT_DIR, OUTPUT_PDF, sample_count=50)

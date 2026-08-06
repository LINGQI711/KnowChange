import os
import random
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

# ================= 配置区域 =================

# 请修改为你 legend 文件夹下实际的文件名
# 只需要指定这两个文件名，程序会自动去 legend 文件夹加载
FLAIR_LEGEND_NAME = "flair_legend.png"       # Flair 数据的通用图例
OEM_LEGEND_NAME = "openearthmap_legend.png"  # OpenEarthMap 数据的通用图例

# ===========================================

def generate_dataset_pdf(root_dir, output_pdf_path, num_samples=50):
    # 1. 定义要展示的数据文件夹 (不包含 legend，共7个)
    # 布局: 2行4列 (共8个格，第8个格留空)
    plot_folders = [
        "img1", "img2", "label_rgb1", "label_rgb2", 
        "change", "mask_transition", "mask_style"
    ]

    # 检查根目录
    if not os.path.exists(root_dir):
        print(f"❌ 错误: 路径不存在 {root_dir}")
        return

    # 获取文件夹路径
    folder_paths = {name: os.path.join(root_dir, name) for name in plot_folders}
    legend_dir = os.path.join(root_dir, "legend")

    # 2. 找到共有文件 (Intersection)
    base_folder = folder_paths["img1"]
    if not os.path.exists(base_folder):
        print(f"❌ 错误: 基准文件夹不存在 {base_folder}")
        return

    all_files = [f for f in os.listdir(base_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))]
    valid_files = []

    print("🔍 正在校验文件对应关系...")
    for f in all_files:
        exists_in_all = True
        for name in plot_folders:
            if not os.path.exists(os.path.join(folder_paths[name], f)):
                exists_in_all = False
                break
        if exists_in_all:
            valid_files.append(f)

    total_valid = len(valid_files)
    print(f"✅ 共找到 {total_valid} 组完整对应的数据。")

    if total_valid == 0:
        print("❌ 未找到对应的图片文件。")
        return

    # 随机抽取
    sample_count = min(num_samples, total_valid)
    selected_files = random.sample(valid_files, sample_count)
    selected_files.sort()
    
    print(f"📄 即将抽取 {sample_count} 组数据生成 PDF...")
    print(f"📂 输出路径: {output_pdf_path}")

    # 3. 开始绘制 PDF
    try:
        with PdfPages(output_pdf_path) as pdf:
            
            # ==========================================
            # 🔥 第一页：绘制通用图例 (Legend Page)
            # ==========================================
            print("🎨 正在绘制图例页...")
            fig_legend, axes_legend = plt.subplots(1, 2, figsize=(20, 10))
            fig_legend.suptitle("Global Legends", fontsize=20)

            # --- 绘制 Flair 图例 ---
            ax_f = axes_legend[0]
            flair_path = os.path.join(legend_dir, FLAIR_LEGEND_NAME)
            if os.path.exists(flair_path):
                ax_f.imshow(Image.open(flair_path))
                ax_f.set_title("Flair Dataset Legend", fontsize=15)
            else:
                ax_f.text(0.5, 0.5, f"Missing: {FLAIR_LEGEND_NAME}", ha='center', fontsize=15)
            ax_f.axis('off')

            # --- 绘制 OpenEarthMap 图例 ---
            ax_o = axes_legend[1]
            oem_path = os.path.join(legend_dir, OEM_LEGEND_NAME)
            if os.path.exists(oem_path):
                ax_o.imshow(Image.open(oem_path))
                ax_o.set_title("OpenEarthMap Dataset Legend", fontsize=15)
            else:
                ax_o.text(0.5, 0.5, f"Missing: {OEM_LEGEND_NAME}", ha='center', fontsize=15)
            ax_o.axis('off')

            pdf.savefig(fig_legend)
            plt.close(fig_legend)

            # ==========================================
            # 🔥 后续页面：绘制数据样本
            # ==========================================
            for idx, filename in enumerate(selected_files):
                fig, axes = plt.subplots(2, 4, figsize=(20, 10))
                fig.suptitle(f"Sample {idx+1}/{sample_count}: {filename}", fontsize=16)
                
                axes_flat = axes.flatten()

                # 遍历 7 个文件夹
                for i, folder_name in enumerate(plot_folders):
                    ax = axes_flat[i]
                    img_path = os.path.join(folder_paths[folder_name], filename)
                    
                    try:
                        img = Image.open(img_path)
                        ax.imshow(img)
                        ax.set_title(folder_name)
                        ax.axis('off') 
                    except Exception as e:
                        ax.text(0.5, 0.5, "Error Loading", ha='center')
                        print(f"无法读取: {img_path}")

                # 第 8 个格子 (索引7) 是空的，隐藏坐标轴
                axes_flat[7].axis('off')
                axes_flat[7].text(0.5, 0.5, "(See Page 1 for Legend)", ha='center', color='gray')

                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                pdf.savefig(fig)
                plt.close(fig)
                
                if (idx + 1) % 10 == 0:
                    print(f"   已处理 {idx + 1}/{sample_count}...")
        
        print(f"🎉 PDF 生成完毕！已保存至: {output_pdf_path}")
        
    except PermissionError:
        print("❌ 错误: 无法写入文件。请检查是否有权限，或者文件是否已被打开。")
    except Exception as e:
        print(f"❌ 发生未知错误: {e}")

if __name__ == "__main__":
    # 配置路径
    ROOT_PATH = "/home/user/Gen/dataset_GenV4"
    OUTPUT_PDF = os.path.join(ROOT_PATH, "dataset_sample_50.pdf")

    generate_dataset_pdf(ROOT_PATH, OUTPUT_PDF, num_samples=50)
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from PIL import Image
from tqdm import tqdm

# ================= 配置区域 =================

# 1. 数据集类型选择: "SECOND" 或 "HRSCD"
DATASET_TYPE = "SECOND"  # <--- 在这里修改数据集类型

# 2. 数据集根目录 (PDF 将保存在这里)
DATASET_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/Changen2_10000"

# 3. 图片读取目录 (实际数据所在的子文件夹，例如 train)
# 代码会自动拼接: DATASET_ROOT + "/" + SPLIT_NAME
SPLIT_NAME = "train" 
DATA_SOURCE_DIR = os.path.join(DATASET_ROOT, SPLIT_NAME)

# 4. 输出文件名
OUTPUT_FILENAME = f"dataset_sample_check_{DATASET_TYPE}.pdf"
OUTPUT_PATH = os.path.join(DATASET_ROOT, OUTPUT_FILENAME)

# ================= 颜色定义 =================

# SECOND 数据集配置 (7类)
SECOND_COLORS_RGB = {
    0: [255, 255, 255], # Background (通常是白色或黑色，根据数据集实际情况调整)
    1: [144, 238, 144], # Low vegetation
    2: [128, 128, 128], # Surface
    3: [34, 139, 34],   # Tree
    4: [0, 191, 255],   # Water
    5: [255, 0, 0],     # Building
    6: [255, 0, 255]    # Playground
}
SECOND_CLASS_NAMES = {
    0: "Background", 1: "Low Veg", 2: "Surface", 
    3: "Tree", 4: "Water", 5: "Building", 6: "Playground"
}

# HRSCD 数据集配置 (6类)
# 0: No info, 1: Artificial, 2: Agricultural, 3: Forests, 4: Wetlands, 5: Water
HRSCD_COLORS_RGB = {
    0: [0, 0, 0],       # No information (黑色)
    1: [255, 0, 0],     # Artificial surfaces (红色)
    2: [255, 255, 0],   # Agricultural areas (黄色)
    3: [34, 139, 34],   # Forests (深绿)
    4: [0, 255, 255],   # Wetlands (青色)
    5: [0, 0, 255]      # Water (蓝色)
}
HRSCD_CLASS_NAMES = {
    0: "No info", 1: "Artificial", 2: "Agricultural", 
    3: "Forests", 4: "Wetlands", 5: "Water"
}

# 动态选择配置
if DATASET_TYPE == "HRSCD":
    COLORS_RGB = HRSCD_COLORS_RGB
    CLASS_NAMES = HRSCD_CLASS_NAMES
    print("🎨 使用 HRSCD 颜色配置")
else:
    COLORS_RGB = SECOND_COLORS_RGB
    CLASS_NAMES = SECOND_CLASS_NAMES
    print("🎨 使用 SECOND 颜色配置")

# 定义子文件夹映射 (相对于 DATA_SOURCE_DIR)
FOLDERS = {
    # 原始数据
    "t1": "t1",
    "t2": "t2",
    "label1": "label1",
    "label2": "label2",
    "change": "change",
    # 可视化数据 (用于对比)
    "vis_l1": "vis/label1_vis",
    "vis_l2": "vis/label2_vis",
    "vis_ch": "vis/change_vis"
}

# ================= 工具函数 =================

def get_pil_palette():
    """生成 PIL 需要的扁平化调色板列表"""
    palette = []
    # 必须填满 256 个颜色位置，否则 putpalette 会报错
    for i in range(256):
        if i in COLORS_RGB:
            palette.extend(COLORS_RGB[i])
        else:
            palette.extend([0, 0, 0]) # 未定义的索引默认为黑色
    return palette

def colorize_mask(img_path, palette):
    """读取灰度 Label 并上色"""
    try:
        img = Image.open(img_path)
        # 如果已经是 P 模式，直接应用调色板；如果是 L 模式，转换后再应用
        if img.mode != 'P':
            img = img.convert('L') # 确保是单通道
            img_p = img.convert('P')
            img_p.putpalette(palette)
            return img_p.convert('RGB')
        else:
            img.putpalette(palette)
            return img.convert('RGB')
    except Exception:
        return None

def read_and_scale_change(img_path, palette=None): # palette 参数仅为了接口统一，不使用
    """读取 0-1 Change Mask 并拉伸到 0-255"""
    try:
        img = Image.open(img_path).convert('L')
        arr = np.array(img)
        # 如果最大值只有1，说明是二值图，拉伸到255以便可视化
        if arr.max() <= 1:
            arr = arr * 255
        return Image.fromarray(arr.astype(np.uint8))
    except Exception:
        return None

def read_raw_image(img_path, palette=None):
    """普通图片读取"""
    try:
        return Image.open(img_path).convert('RGB')
    except Exception:
        return None

def plot_legend(ax):
    """绘制图例"""
    legend_elements = []
    for cls_id, color in COLORS_RGB.items():
        norm_color = [c/255.0 for c in color]
        name = CLASS_NAMES.get(cls_id, str(cls_id))
        legend_elements.append(Patch(facecolor=norm_color, edgecolor='white', label=f'{cls_id}: {name}'))
    
    ax.legend(handles=legend_elements, loc='center', fontsize='large', title=f"{DATASET_TYPE} Class Legend")
    ax.axis('off')
    ax.set_title("Dataset Legend")

# ================= 主逻辑 =================

def generate_report(source_dir, output_file, sample_num=50):
    # 1. 验证路径
    print(f"📂 读取数据目录: {source_dir}")
    print(f"💾 结果将保存至: {output_file}")

    full_paths = {k: os.path.join(source_dir, v) for k, v in FOLDERS.items()}
    
    # 仅以 t1 为基准，不要求其他文件必须存在
    if not os.path.exists(full_paths['t1']):
        print(f"❌ 错误: 关键路径不存在 {full_paths['t1']}")
        return

    # 获取所有图片文件名
    all_files = sorted([f for f in os.listdir(full_paths['t1']) if f.endswith(('.png', '.jpg', '.tif'))])
    
    total = len(all_files)
    print(f"✅ 基于 T1 文件夹，共找到 {total} 个潜在样本。")
    
    if total == 0:
        print("❌ T1 文件夹为空。")
        return

    # 随机采样 (不再进行严格的 intersection 过滤)
    samples = random.sample(all_files, min(sample_num, total))
    palette = get_pil_palette()

    print(f"📄 正在生成 PDF (采样 {len(samples)} 张)...")

    try:
        with PdfPages(output_file) as pdf:
            # --- 第1页：图例 ---
            fig_leg = plt.figure(figsize=(10, 6))
            ax_leg = fig_leg.add_subplot(111)
            plot_legend(ax_leg)
            pdf.savefig(fig_leg)
            plt.close()

            # --- 后续页：数据采样 ---
            for idx, filename in enumerate(tqdm(samples)):
                fig, axes = plt.subplots(2, 4, figsize=(20, 10))
                fig.suptitle(f"Sample {idx+1}/{len(samples)}: {filename}", fontsize=14)
                
                # 定义每个位置的配置：(Label名称, 文件夹Key, 处理函数)
                # 布局: 
                # Row 1: T1, T2, Label1, Label2
                # Row 2: Change, Vis_L1, Vis_L2, Vis_Ch
                plot_configs = [
                    ("T1 (Raw)", "t1", read_raw_image, 0, 0),
                    ("T2 (Raw)", "t2", read_raw_image, 0, 1),
                    ("Label1 (Colorized)", "label1", colorize_mask, 0, 2),
                    ("Label2 (Colorized)", "label2", colorize_mask, 0, 3),
                    ("Change (Scaled)", "change", read_and_scale_change, 1, 0),
                    ("Vis/L1 (Disk)", "vis_l1", read_raw_image, 1, 1),
                    ("Vis/L2 (Disk)", "vis_l2", read_raw_image, 1, 2),
                    ("Vis/Ch (Disk)", "vis_ch", read_raw_image, 1, 3),
                ]

                for title, folder_key, func, row, col in plot_configs:
                    ax = axes[row, col]
                    file_path = os.path.join(full_paths[folder_key], filename)
                    
                    ax.set_title(title)
                    ax.axis('off')

                    # 检查文件是否存在
                    if os.path.exists(file_path):
                        # 尝试读取和处理
                        img = func(file_path, palette)
                        if img is not None:
                            # change 图用 gray map，其他用默认
                            cmap = 'gray' if folder_key == 'change' else None
                            ax.imshow(img, cmap=cmap)
                        else:
                            # 文件存在但读取失败
                            ax.text(0.5, 0.5, "Load Error", ha='center', va='center', color='red')
                            # 绘制边框显示位置
                            rect = plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor='gray', lw=1, transform=ax.transAxes)
                            ax.add_patch(rect)
                    else:
                        # 文件不存在 -> 空着 (显示 Missing 文字)
                        ax.text(0.5, 0.5, "File Missing", ha='center', va='center', color='gray', alpha=0.5)
                        # 绘制虚线边框
                        rect = plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor='lightgray', ls='--', lw=1, transform=ax.transAxes)
                        ax.add_patch(rect)

                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                pdf.savefig(fig)
                plt.close(fig)

        print(f"🎉 完成！请查看: {output_file}")
        
    except PermissionError:
        print("❌ 错误：无法写入文件，请检查文件是否被占用或权限不足。")
    except Exception as e:
        print(f"❌ 发生未知错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    generate_report(DATA_SOURCE_DIR, OUTPUT_PATH)

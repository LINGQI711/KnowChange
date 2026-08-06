import os
import random
import numpy as np
from PIL import Image
from io import BytesIO
from fpdf import FPDF

# --- 1. 定义颜色字典 (保持不变) ---
CLASS_INFO_OPENEARTHMAP = {
    0: {'name': 'Unknown', 'color': [0, 0, 0]},
    1: {'name': 'Bareland', 'color': [128, 0, 0]},
    2: {'name': 'Rangeland', 'color': [0, 255, 36]},
    3: {'name': 'Developedspace', 'color': [148, 148, 148]},
    4: {'name': 'Road', 'color': [255, 255, 255]},
    5: {'name': 'Tree', 'color': [34, 97, 38]},
    6: {'name': 'Water', 'color': [0, 69, 255]},
    7: {'name': 'Agricultureland', 'color': [75, 181, 73]},
    8: {'name': 'Building', 'color': [222, 31, 7]},
    9: {'name': 'Unknown', 'color': [0, 0, 0]}
}

CLASS_INFO_FLAIR = {
    0: {'name': 'background', 'color': [0, 0, 0]},
    1: {'name': 'building', 'color': [219, 14, 154]},
    2: {'name': 'pervious surface', 'color': [147, 142, 123]},
    3: {'name': 'road', 'color': [248, 12, 0]},
    4: {'name': 'bare soil', 'color': [169, 113, 1]},
    5: {'name': 'water', 'color': [21, 83, 174]},
    6: {'name': 'coniferous trees', 'color': [25, 74, 38]},
    7: {'name': 'deciduous trees', 'color': [70, 228, 131]},
    8: {'name': 'brushwood', 'color': [243, 166, 13]},
    9: {'name': 'vineyard', 'color': [102, 0, 130]},
    10: {'name': 'grass', 'color': [85, 255, 0]},
    11: {'name': 'agricultural vegetation', 'color': [255, 243, 13]},
    12: {'name': 'plowed land', 'color': [228, 223, 124]},
    13: {'name': 'swimming pool', 'color': [61, 230, 235]},
    14: {'name': 'snow', 'color': [255, 255, 255]},
    15: {'name': 'cut', 'color': [138, 179, 160]},
    16: {'name': 'mixed', 'color': [107, 113, 79]},
    17: {'name': 'lignous', 'color': [197, 220, 66]},
    18: {'name': 'greenhouse', 'color': [153, 153, 255]},
    19: {'name': 'other', 'color': [0, 0, 0]}
}

def get_dataset_info(filename):
    filename_lower = filename.lower()
    if 'flair' in filename_lower:
        return 'Flair', CLASS_INFO_FLAIR
    else:
        return 'OpenEarthMap', CLASS_INFO_OPENEARTHMAP

def colorize_mask_to_pil(image_path, class_info):
    """
    读取灰度掩码并将其转换为 PIL Image 对象 (RGB)
    """
    if not os.path.exists(image_path):
        return None
    img = Image.open(image_path).convert('L')
    mask = np.array(img)
    h, w = mask.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, info in class_info.items():
        color_img[mask == idx] = info['color']
    return Image.fromarray(color_img)

class PDFReport(FPDF):
    def header(self):
        # 可以在这里添加页眉
        pass

def generate_pdf_report(root_dir, output_file="comparison.pdf", sample_num=10, random_sample=False):
    
    # 1. 准备文件
    subfolders = ['img1', 'img2', 'label1', 'label2', 'change', 'mask_style', 'mask_transition']
    img1_dir = os.path.join(root_dir, 'img1')
    
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    if os.path.exists(img1_dir):
        all_files = [f for f in os.listdir(img1_dir) if f.lower().endswith(valid_extensions)]
    else:
        print("错误: img1 文件夹不存在。")
        return

    total_files = len(all_files)
    if sample_num > total_files: sample_num = total_files
    
    if random_sample:
        selected_files = random.sample(all_files, sample_num)
    else:
        all_files.sort()
        selected_files = all_files[:sample_num]

    # 2. 初始化 PDF (横向 Landscape, 单位 mm, 格式 A4)
    # A4 Landscape 约为 297mm x 210mm
    # 为了容纳更多内容，我们自定义一个宽一点的尺寸，类似 16:9
    # 宽 340mm, 高 190mm
    pdf = FPDF(orientation='L', unit='mm', format=(190, 340))
    pdf.set_auto_page_break(False)
    
    # 布局参数 (单位 mm)
    margin_x = 10
    margin_y = 25 # 留给标题
    gap = 5
    img_size = 75 # 正方形图片边长
    
    def get_pos(row, col):
        x = margin_x + col * (img_size + gap)
        y = margin_y + row * (img_size + gap)
        return x, y

    print(f"开始生成 PDF，共 {len(selected_files)} 页...")

    for idx, filename in enumerate(selected_files):
        pdf.add_page()
        dataset_name, current_class_info = get_dataset_info(filename)
        
        # --- A. 标题 ---
        pdf.set_font("Helvetica", 'B', 16)
        pdf.set_xy(margin_x, 10)
        pdf.cell(0, 10, f"Index: {idx+1} | File: {filename} | Dataset: {dataset_name}", align='L')
        
        # --- B. 放置图片 ---
        # 布局映射: (文件夹, 行, 列, 是否上色)
        layout_map = [
            ('img1', 0, 0, False),
            ('label1', 0, 1, True),
            ('mask_style', 0, 2, False),
            ('change', 0, 3, False),
            
            ('img2', 1, 0, False),
            ('label2', 1, 1, True),
            ('mask_transition', 1, 2, False)
        ]
        
        pdf.set_font("Helvetica", '', 10)
        
        for folder, row, col, need_color in layout_map:
            file_path = os.path.join(root_dir, folder, filename)
            x, y = get_pos(row, col)
            
            # 绘制标签文字
            pdf.set_xy(x, y - 6)
            pdf.cell(img_size, 5, folder, align='C')
            
            if os.path.exists(file_path):
                try:
                    if need_color:
                        # 上色并获取 PIL Image
                        pil_img = colorize_mask_to_pil(file_path, current_class_info)
                        if pil_img:
                            pdf.image(pil_img, x=x, y=y, w=img_size, h=img_size)
                    else:
                        # 直接加载文件
                        pdf.image(file_path, x=x, y=y, w=img_size, h=img_size)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
            else:
                # 缺失占位
                pdf.rect(x, y, img_size, img_size)
                pdf.set_xy(x, y + img_size/2 - 2)
                pdf.cell(img_size, 5, "Missing", align='C')

        # --- C. 绘制图例 (Row 1, Col 3 -> 右下角) ---
        lx, ly = get_pos(1, 3)
        
        # 图例标题
        pdf.set_xy(lx, ly)
        pdf.set_font("Helvetica", 'B', 10)
        pdf.cell(img_size, 8, f"Legend: {dataset_name}", ln=1)
        
        # 图例内容
        pdf.set_font("Helvetica", '', 8)
        keys = list(current_class_info.keys())
        half = (len(keys) + 1) // 2
        
        item_h = 6
        col_w = img_size / 2
        
        start_y = pdf.get_y()
        
        for i, k in enumerate(keys):
            info = current_class_info[k]
            color = info['color'] # [R, G, B]
            name = info['name']
            
            # 计算局部坐标
            if i < half:
                cur_x = lx
                cur_y = start_y + i * item_h
            else:
                cur_x = lx + col_w
                cur_y = start_y + (i - half) * item_h
            
            # 绘制色块
            pdf.set_fill_color(color[0], color[1], color[2])
            pdf.rect(cur_x, cur_y + 1, 4, 4, 'FD') # F=Fill, D=Draw border
            
            # 绘制文字
            pdf.set_xy(cur_x + 6, cur_y)
            pdf.cell(col_w - 6, 6, f"{k}: {name}")

    # 3. 保存
    pdf.output(output_file)
    print(f"成功！PDF已保存为: {output_file}")

# --- 🚀 运行入口 ---
if __name__ == "__main__":
    DATASET_ROOT = "dataset_GenV4" 
    
    generate_pdf_report(
        root_dir=DATASET_ROOT, 
        output_file="Dataset_Visualization.pdf", 
        sample_num=10000,
        random_sample=False
    )

import os
import sys
from PIL import Image, ImageDraw
from fpdf import FPDF
from matplotlib.colors import hex2color
import numpy as np
import random
# ==========================================
# 配置区域
# ==========================================
CONFIG = {
    "data_root": "/home/user/Gen/data_Gen_FSC",
    "output_pdf": "/home/user/Gen/data_Gen_FSC/visualization_report.pdf",
    "sample_num": 10,
    "valid_extensions": ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
}

# ==========================================
# FLAIR 颜色映射定义
# ==========================================
lut_colors = {
    0   : '#000000',
    1   : '#db0e9a',
    2   : '#938e7b',
    3   : '#f80c00',
    4   : '#a97101',
    5   : '#1553ae',
    6   : '#194a26',
    7   : '#46e483',
    8   : '#f3a60d',
    9   : '#660082',
    10  : '#55ff00',
    11  : '#fff30d',
    12  : '#e4df7c',
    13  : '#3de6eb',
    14  : '#ffffff',
    15  : '#8ab3a0',
    16  : '#6b714f',
    17  : '#c5dc42',
    18  : '#9999ff',
    19  : '#000000'
}

lut_classes = {
    0   : 'background',
    1   : 'building',
    2   : 'pervious surface',
    3   : 'impervious surface',
    4   : 'bare soil',
    5   : 'water',
    6   : 'coniferous',
    7   : 'deciduous',
    8   : 'brushwood',
    9   : 'vineyard',
    10  : 'herbaceous vegetation',
    11  : 'agricultural land',
    12  : 'plowed land',
    13  : 'swimming_pool',
    14  : 'snow',
    15  : 'clear cut',
    16  : 'mixed',
    17  : 'ligneous',
    18  : 'greenhouse',
    19  : 'other'
}

def get_class_info():
    """获取类别信息"""
    class_info = {}
    for idx in range(20):
        class_info[idx] = {
            'name': lut_classes.get(idx, 'unknown'),
            'color': list(hex2color(lut_colors.get(idx, '#000000')))
        }
        class_info[idx]['color'] = [int(c * 255) for c in class_info[idx]['color']]
    return class_info

def convert_to_color(arr_2d: np.ndarray, palette: dict = lut_colors) -> np.ndarray:
    """将标签图转换为RGB颜色图"""
    rgb_palette = {k: tuple(int(i * 255) for i in hex2color(v)) for k, v in palette.items()}
    
    if arr_2d.ndim == 3:
        arr_2d = np.squeeze(arr_2d)
    if arr_2d.ndim == 3:
        arr_2d = arr_2d[0]
    
    arr_3d = np.zeros((arr_2d.shape[0], arr_2d.shape[1], 3), dtype=np.uint8)
    for c, i in rgb_palette.items():
        m = arr_2d == c
        arr_3d[m] = i
    return arr_3d

def colorize_mask_to_pil(image_path, class_info):
    """读取灰度掩码并将其转换为 PIL Image 对象 (RGB)"""
    if not os.path.exists(image_path):
        return None
    img = Image.open(image_path).convert('L')
    mask = np.array(img)
    color_img = convert_to_color(mask, lut_colors)
    return Image.fromarray(color_img)

def analyze_changes(data_root):
    """分析数据集中的变化类别比例和变化区域占比"""
    print("📊 正在分析数据集变化统计...")
    
    label1_dir = os.path.join(data_root, 'label1')
    label2_dir = os.path.join(data_root, 'label2')
    
    if not os.path.exists(label1_dir) or not os.path.exists(label2_dir):
        print("⚠️ 标签文件夹不存在，无法分析变化")
        return None
    
    # 获取所有文件
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    all_files = [f for f in os.listdir(label1_dir) if f.lower().endswith(valid_extensions)]
    
    if len(all_files) == 0:
        print("⚠️ 没有找到标签文件")
        return None
    
    # 统计每个类别的变化次数
    change_counts = {i: 0 for i in range(20)}  # 0-19 类别
    total_changes = 0
    analyzed_files = 0
    
    # 新增：变化区域统计
    total_pixels_all = 0
    changed_pixels_all = 0
    change_ratio_per_file = []
    
    for filename in all_files[:]:  # 分析前1000个文件，避免太慢
        label1_path = os.path.join(label1_dir, filename)
        label2_path = os.path.join(label2_dir, filename)
        
        if not os.path.exists(label2_path):
            continue
            
        try:
            # 读取标签文件
            label1 = np.array(Image.open(label1_path).convert('L'))
            label2 = np.array(Image.open(label2_path).convert('L'))
            
            # 计算总像素数（排除背景）
            total_pixels = np.sum(label1 != 0)  # 只计算非背景区域
            total_pixels_all += total_pixels
            
            # 计算变化区域
            changed_mask = (label1 != label2) & (label2 != 0)  # 排除背景变化
            changed_pixels = np.sum(changed_mask)
            changed_pixels_all += changed_pixels
            
            if changed_pixels > 0:
                # 计算当前文件的变化比例
                if total_pixels > 0:
                    file_change_ratio = changed_pixels / total_pixels
                    change_ratio_per_file.append(file_change_ratio)
                
                # 统计变化区域中的类别
                changed_classes = label2[changed_mask]
                unique_classes, counts = np.unique(changed_classes, return_counts=True)
                
                for cls, cnt in zip(unique_classes, counts):
                    if cls in change_counts:
                        change_counts[cls] += cnt
                        total_changes += cnt
                
                analyzed_files += 1
                
        except Exception as e:
            print(f"⚠️ 分析文件 {filename} 时出错: {e}")
    
    # 计算类别变化比例
    change_ratios = {}
    for cls in range(20):
        if change_counts[cls] > 0:
            ratio = change_counts[cls] / total_changes
            change_ratios[cls] = ratio
    
    # 计算总体变化比例
    overall_change_ratio = 0
    if total_pixels_all > 0:
        overall_change_ratio = changed_pixels_all / total_pixels_all
    
    # 计算文件级别的变化比例统计
    if len(change_ratio_per_file) > 0:
        avg_change_ratio = np.mean(change_ratio_per_file)
        max_change_ratio = np.max(change_ratio_per_file)
        min_change_ratio = np.min(change_ratio_per_file)
        median_change_ratio = np.median(change_ratio_per_file)
    else:
        avg_change_ratio = max_change_ratio = min_change_ratio = median_change_ratio = 0
    
    # 打印分析结果
    print(f"📊 分析完成！共分析 {analyzed_files} 个文件")
    print(f"📊 总体变化统计:")
    print(f"  - 总变化像素: {changed_pixels_all:,}")
    print(f"  - 总非背景像素: {total_pixels_all:,}")
    print(f"  - 总体变化比例: {overall_change_ratio:.3f} ({overall_change_ratio*100:.1f}%)")
    print(f"📊 文件级别变化比例统计:")
    print(f"  - 平均变化比例: {avg_change_ratio:.3f} ({avg_change_ratio*100:.1f}%)")
    print(f"  - 最大变化比例: {max_change_ratio:.3f} ({max_change_ratio*100:.1f}%)")
    print(f"  - 最小变化比例: {min_change_ratio:.3f} ({min_change_ratio*100:.1f}%)")
    print(f"  - 中位数变化比例: {median_change_ratio:.3f} ({median_change_ratio*100:.1f}%)")
    print(f"📊 变化类别比例统计:")
    for cls, ratio in sorted(change_ratios.items(), key=lambda x: x[1], reverse=True):
        class_name = lut_classes.get(cls, f'unknown_{cls}')
        print(f"  {cls:2d}: {class_name:20s} - {ratio:.3f} ({change_counts[cls]} 像素)")
    
    return {
        'change_ratios': change_ratios,
        'overall_change_ratio': overall_change_ratio,
        'file_stats': {
            'avg': avg_change_ratio,
            'max': max_change_ratio,
            'min': min_change_ratio,
            'median': median_change_ratio
        },
        'total_changes': changed_pixels_all,
        'total_pixels': total_pixels_all
    }

def generate_pdf_report():
    """生成PDF可视化报告"""
    data_root = CONFIG['data_root']
    output_file = CONFIG['output_pdf']
    sample_num = CONFIG['sample_num']
    
    # 定义所有文件夹
    folders = {
        't1': 'T1 (Original Image)',
        't2': 'T2 (Generated Image)',
        'label1': 'Label1 (Original Label)',
        'label2': 'Label2 (Generated Label)',
        'label1_colored': 'Label1 Colored (RGB)',
        'label2_colored': 'Label2 Colored (RGB)',
        'mask': 'Mask (Generated)'
    }
    
    # 获取文件列表（以 t1 文件夹为基准）
    t1_dir = os.path.join(data_root, 't1')
    if not os.path.exists(t1_dir):
        print(f"错误: t1 文件夹不存在: {t1_dir}")
        return
    
    all_files = [f for f in os.listdir(t1_dir) if f.lower().endswith(CONFIG['valid_extensions'])]
    total_files = len(all_files)
    
    if sample_num > total_files:
        sample_num = total_files
    
    # 分析变化统计
    change_stats = analyze_changes(data_root)
    
    # 按修改时间排序，优先选择最新生成的文件
    file_times = []
    for filename in all_files:
        file_path = os.path.join(t1_dir, filename)
        # 检查对应的 t2 文件是否存在（表示已生成）
        t2_file_path = os.path.join(data_root, 't2', filename)
        if os.path.exists(t2_file_path):
            # 使用 t2 文件的修改时间（生成时间）
            mtime = os.path.getmtime(t2_file_path)
        else:
            # 如果没有 t2 文件，使用 t1 文件的修改时间
            mtime = os.path.getmtime(file_path)
        file_times.append((filename, mtime))
    
    # 按修改时间降序排序（最新的在前）
    file_times.sort(key=lambda x: x[1], reverse=True)
    
    # 优先选择最新的文件
    latest_files = [f[0] for f in file_times[:sample_num]]
    
    print(f"找到 {total_files} 个文件，选择最新的 {sample_num} 个生成 PDF")
    
    # 如果需要，可以混合一些随机文件以增加多样性
    if sample_num > 10:
        # 保留前 70% 为最新文件，后 30% 为随机文件
        latest_count = int(sample_num * 0.7)
        random_count = sample_num - latest_count
        
        # 从剩余文件中随机选择
        remaining_files = [f[0] for f in file_times[latest_count:]]
        if len(remaining_files) >= random_count:
            random.seed(42)
            random_files = random.sample(remaining_files, random_count)
            selected_files = latest_files[:latest_count] + random_files
            print(f"   - 最新文件: {latest_count} 个")
            print(f"   - 随机文件: {random_count} 个")
        else:
            selected_files = latest_files
    else:
        selected_files = latest_files
    
    # 如果分析到了变化统计，可以进一步优化采样策略
    if change_stats and change_stats['change_ratios']:
        print("📊 基于变化统计优化采样策略...")
        
        # 根据变化比例选择样本
        if change_stats['overall_change_ratio'] > 0:
            print(f"  总体变化比例: {change_stats['overall_change_ratio']:.3f}")
            
            # 可以添加基于变化比例的采样逻辑
            # 例如：优先选择变化比例适中的样本（避免过大或过小的变化）
            # 或者：优先选择包含高频变化类别的样本
    
    # 初始化 PDF
    pdf = FPDF(orientation='L', unit='mm', format=(297, 210))
    pdf.set_auto_page_break(False)
    
    # 布局参数
    margin_x = 10
    margin_y = 30
    gap = 5
    img_size = 55
    cols_per_row = 4  # 每行4张图片
    
    def get_pos(row, col):
        x = margin_x + col * (img_size + gap)
        y = margin_y + row * (img_size + gap)
        return x, y
    
    # 获取类别信息
    class_info = get_class_info()
    
    print(f"开始生成 PDF，共 {len(selected_files)} 页...")
    
    for idx, filename in enumerate(selected_files):
        pdf.add_page()
        
        # 标题
        pdf.set_font("Helvetica", 'B', 14)
        pdf.set_xy(margin_x, 10)
        pdf.cell(0, 8, f"Sample {idx+1}/{sample_num} | {filename}", align='L')
        
        # 放置图片
        row = 0
        col = 0
        
        for folder, folder_name in folders.items():
            folder_path = os.path.join(data_root, folder)
            
            # 处理文件名：colored 和 mask 文件夹的文件名带有后缀
            if 'colored' in folder:
                base_name = os.path.splitext(filename)[0]
                actual_filename = base_name + '_colored.png'
            elif 'mask' in folder:
                base_name = os.path.splitext(filename)[0]
                actual_filename = base_name + '_mask.png'
            else:
                actual_filename = filename
            
            file_path = os.path.join(folder_path, actual_filename)
            
            x, y = get_pos(row, col)
            
            # 绘制标签文字
            pdf.set_font("Helvetica", '', 8)
            pdf.set_xy(x, y - 5)
            pdf.cell(img_size, 4, folder_name, align='C')
            
            if os.path.exists(file_path):
                try:
                    if 'colored' in folder:
                        # 彩色标签已经是RGB格式，直接读取
                        pil_img = Image.open(file_path).convert('RGB')
                        pdf.image(pil_img, x=x, y=y, w=img_size, h=img_size)
                    elif 'mask' in folder:
                        # Mask是灰度图，直接读取
                        pil_img = Image.open(file_path).convert('L')
                        pdf.image(pil_img, x=x, y=y, w=img_size, h=img_size)
                    else:
                        # 其他图片直接读取
                        pdf.image(file_path, x=x, y=y, w=img_size, h=img_size)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    pdf.rect(x, y, img_size, img_size)
                    pdf.set_xy(x + 5, y + img_size/2 - 2)
                    pdf.cell(img_size - 10, 5, "Error", align='C')
            else:
                print(f"Missing: {file_path}")
                pdf.rect(x, y, img_size, img_size)
                pdf.set_xy(x + 5, y + img_size/2 - 2)
                pdf.cell(img_size - 10, 5, "Missing", align='C')
            
            col += 1
            if col >= cols_per_row:
                col = 0
                row += 1
        
        # 绘制图例（放在右侧）
        lx, ly = margin_x + cols_per_row * (img_size + gap) + 15, margin_y
        pdf.set_xy(lx, ly)
        pdf.set_font("Helvetica", 'B', 10)
        pdf.cell(70, 8, "Class Legend", ln=1)
        
        pdf.set_font("Helvetica", '', 7)
        keys = list(class_info.keys())
        
        item_h = 5
        legend_w = 70
        
        start_y = pdf.get_y()
        
        for i, k in enumerate(keys):
            info = class_info[k]
            color = info['color']
            name = info['name']
            
            cur_x = lx
            cur_y = start_y + i * item_h
            
            # 色块
            pdf.set_fill_color(color[0], color[1], color[2])
            pdf.rect(cur_x, cur_y + 1, 4, 3, 'FD')
            
            # 文字
            pdf.set_xy(cur_x + 6, cur_y)
            pdf.cell(legend_w - 6, 5, f"{k}: {name}")
    
    pdf.output(output_file)
    print(f"✅ PDF 已保存: {output_file}")

if __name__ == "__main__":
    generate_pdf_report()
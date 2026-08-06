import os
import cv2
import numpy as np
import shutil
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ================= 配置区域 =================

# 原始数据输入根目录
INPUT_ROOT = "/home/user/Gen/dataset_Gen"

# 输出根目录
OUTPUT_SUPPLEMENT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/Building_Supplement"

# 水体的类别 ID (映射后的 ID)
WATER_CLASS_ID = 5  # 4: Water

# 筛选阈值：水体变化的像素数量占整张图像素总数的最小比例 (0.05 = 5%)
CHANGE_RATIO_THRESHOLD = 0.15

# 并行进程数
NUM_WORKERS = 16

# ================= 🎨 颜色定义与可视化逻辑 =================

def get_palette():
    """定义类别颜色 (BGR格式)"""
    palette = np.zeros((256, 3), dtype=np.uint8)
    # 格式: {id: [R, G, B]}
    colors_rgb = {
        0: [0, 0, 0],       # non-change (黑)
        1: [0, 255, 0],     # low vegetation (亮绿)
        2: [128, 128, 128], # non-vegetated ground (灰)
        3: [0, 100, 0],     # tree (深绿)
        4: [0, 0, 255],     # water (蓝) - 本次筛选的重点
        5: [255, 0, 0],     # building (红)
        6: [255, 0, 255]    # playground (紫红)
    }
    for cls_id, rgb in colors_rgb.items():
        palette[cls_id] = rgb[::-1] # RGB -> BGR
    return palette

def apply_colorize(mask, palette):
    """利用索引快速上色"""
    return palette[mask]

# ================= 映射逻辑 =================

def dataset_type_get(img_path):
    filename = os.path.basename(img_path).lower()
    if filename.startswith("flair"):
        return "flair"
    return "openearthmap"

def get_lut_flair_to_second():
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0, 1: 5, 2: 2, 3: 2, 4: 2, 5: 4, 6: 3, 7: 3, 8: 1, 9: 1,
        10: 1, 11: 1, 12: 2, 13: 4, 14: 0, 15: 1, 16: 1, 17: 3, 18: 5, 19: 0
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def get_lut_oem_to_second():
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0, 1: 2, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 1, 8: 5, 9: 0
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def apply_mapping(label_img, lut):
    if len(label_img.shape) == 3:
        label_img = label_img[:, :, 0]
    return cv2.LUT(label_img, lut)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# ================= 核心筛选与处理函数 =================

def process_and_filter_file(args):
    """
    1. 读取并映射语义
    2. 计算水体变化比例
    3. 如果满足条件 -> 保存处理后的标签、复制原图、生成可视化图
    """
    (filename, input_dirs, out_dirs, lut_flair, lut_oem, palette, water_id, threshold) = args

    p_l1 = os.path.join(input_dirs['label1'], filename)
    p_l2 = os.path.join(input_dirs['label2'], filename)
    p_i1 = os.path.join(input_dirs['img1'], filename)
    p_i2 = os.path.join(input_dirs['img2'], filename)

    if not (os.path.exists(p_l1) and os.path.exists(p_l2)):
        return False

    # 读取标签
    l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
    l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)
    if l1 is None or l2 is None:
        return False

    # 1. 语义映射
    dtype = dataset_type_get(filename)
    current_lut = lut_flair if dtype == 'flair' else lut_oem
    l1_new = apply_mapping(l1, current_lut)
    l2_new = apply_mapping(l2, current_lut)

    # 2. 生成变化掩膜
    change_mask = (l1_new != l2_new) # bool mask

    # 3. 筛选逻辑：检测水体变化
    # 逻辑：(发生了变化) AND ((l1是水) OR (l2是水))
    water_change_mask = change_mask & ((l1_new == water_id) | (l2_new == water_id))
    
    num_water_change_pixels = np.sum(water_change_mask)
    total_pixels = l1_new.shape[0] * l1_new.shape[1]
    change_ratio = num_water_change_pixels / total_pixels

    # 4. 判断是否满足阈值
    if change_ratio >= threshold:
        # === 满足条件，开始保存数据 ===
        
        # A. 准备最终标签 (非变化区域置0)
        change_map_uint8 = change_mask.astype(np.uint8)
        l1_final = l1_new * change_map_uint8
        l2_final = l2_new * change_map_uint8

        # B. 保存训练用标签 (单通道 ID)
        # 注意：这里保存的是处理后的标签，方便直接用于训练
        cv2.imwrite(os.path.join(out_dirs['label1'], filename), l1_final)
        cv2.imwrite(os.path.join(out_dirs['label2'], filename), l2_final)
        cv2.imwrite(os.path.join(out_dirs['change'], filename), change_map_uint8)

        # C. 复制原始影像
        if os.path.exists(p_i1): shutil.copy2(p_i1, os.path.join(out_dirs['img1'], filename))
        if os.path.exists(p_i2): shutil.copy2(p_i2, os.path.join(out_dirs['img2'], filename))

        # D. 生成并保存可视化 (RGB)
        vis_l1 = apply_colorize(l1_final, palette)
        vis_l2 = apply_colorize(l2_final, palette)
        vis_ch = change_map_uint8 * 255

        cv2.imwrite(os.path.join(out_dirs['vis_l1'], filename), vis_l1)
        cv2.imwrite(os.path.join(out_dirs['vis_l2'], filename), vis_l2)
        cv2.imwrite(os.path.join(out_dirs['vis_ch'], filename), vis_ch)

        return True # 选中
    else:
        return False # 未选中

# ================= 主程序 =================

def run_filter_and_vis():
    # 准备 LUT 和 Palette
    lut_flair = get_lut_flair_to_second()
    lut_oem = get_lut_oem_to_second()
    palette = get_palette()

    input_dirs = {
        'img1': os.path.join(INPUT_ROOT, 'img1'),
        'img2': os.path.join(INPUT_ROOT, 'img2'),
        'label1': os.path.join(INPUT_ROOT, 'label1'),
        'label2': os.path.join(INPUT_ROOT, 'label2')
    }
    
    if not os.path.exists(input_dirs['label1']):
        print(f"❌ 错误: 输入目录不存在 {input_dirs['label1']}")
        return

    # 准备输出目录
    out_dirs = {
        'img1': os.path.join(OUTPUT_SUPPLEMENT_ROOT, 't1'), # 保持 t1/t2 命名习惯
        'img2': os.path.join(OUTPUT_SUPPLEMENT_ROOT, 't2'),
        'label1': os.path.join(OUTPUT_SUPPLEMENT_ROOT, 'label1'),
        'label2': os.path.join(OUTPUT_SUPPLEMENT_ROOT, 'label2'),
        'change': os.path.join(OUTPUT_SUPPLEMENT_ROOT, 'change'),
        # 可视化目录
        'vis_l1': os.path.join(OUTPUT_SUPPLEMENT_ROOT, 'vis', 'label1_vis'),
        'vis_l2': os.path.join(OUTPUT_SUPPLEMENT_ROOT, 'vis', 'label2_vis'),
        'vis_ch': os.path.join(OUTPUT_SUPPLEMENT_ROOT, 'vis', 'change_vis')
    }
    for d in out_dirs.values():
        ensure_dir(d)

    # 获取文件列表
    files = [f for f in os.listdir(input_dirs['label1']) if f.endswith(('.png', '.jpg', '.tif'))]
    print(f"📂 扫描源目录，共 {len(files)} 个文件...")

    # 构建并行任务
    tasks = []
    for filename in files:
        tasks.append((
            filename,
            input_dirs,
            out_dirs,
            lut_flair,
            lut_oem,
            palette,
            WATER_CLASS_ID,
            CHANGE_RATIO_THRESHOLD
        ))

    print(f"🚀 开始并行筛选与生成 (Workers: {NUM_WORKERS})...")
    print(f"ℹ️  筛选条件: 水体变化区域占比 >= {CHANGE_RATIO_THRESHOLD*100}%")

    # 执行并行
    count_selected = 0
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(
            executor.map(process_and_filter_file, tasks, chunksize=max(1, len(tasks)//(NUM_WORKERS*4))),
            total=len(tasks),
            desc="Processing"
        ))
        count_selected = sum(results)

    print(f"\n🎉 处理完成！")
    print(f"📊 筛选结果: {count_selected} / {len(files)} (选中率: {count_selected/len(files)*100:.2f}%)")
    print(f"✅ 数据已保存至: {OUTPUT_SUPPLEMENT_ROOT}")
    print(f"   - 包含: t1, t2, label1(0-6), label2(0-6), change(0/1)")
    print(f"   - 可视化: vis/label1_vis (彩色), vis/change_vis (黑白)")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_filter_and_vis()
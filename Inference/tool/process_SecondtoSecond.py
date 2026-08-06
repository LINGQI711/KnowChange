import os
import cv2
import numpy as np
import shutil
import random
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ================= 配置区域 =================

# 基础数据集路径
INPUT_ROOT = "/home/user/Gen/data_Gen_BasedSecond_T2_to_T2prime"

# 输出路径
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SCD_SecondBased_V4"

# 比例配置
SPLIT_RATIO = (0.8, 0.1, 0.1)  # (train, val, test) - val和test从train中抽取
RANDOM_SEED = 42
NUM_WORKERS = 16
TARGET_HW = (512, 512)  # 强制尺寸，不符合直接剔除

# ================= 🎨 颜色定义 =================

def get_palette():
    """SECOND 数据集标准配色"""
    palette = np.zeros((256, 3), dtype=np.uint8)
    colors_rgb = {
        0: [0, 0, 0],       # 0: Non-change
        1: [0, 255, 0],     # 1: Low vegetation
        2: [128, 128, 128], # 2: Ground
        3: [0, 100, 0],     # 3: Tree
        4: [0, 0, 255],     # 4: Water
        5: [255, 0, 0],     # 5: Building
        6: [255, 0, 255]    # 6: Playground
    }
    for cls_id, rgb in colors_rgb.items():
        palette[cls_id] = rgb[::-1]  # RGB -> BGR
    return palette

def apply_colorize(mask, palette):
    """将单通道标签映射为彩色可视化"""
    return palette[mask]

def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)

# ================= 核心处理逻辑 =================

def process_single_file(args):
    """
    处理单个文件
    
    返回状态码：
    0: 失败/跳过 (尺寸不对或文件缺失)
    1: 成功 (无黑边需修复)
    2: 成功 (包含黑边，且已修复T2和Label)
    """
    (filename, input_dirs, out_dirs, palette) = args

    # --- 1. 路径构建 ---
    p_l1 = os.path.join(input_dirs['label1'], filename)
    p_l2 = os.path.join(input_dirs['label2'], filename)
    p_i1 = os.path.join(input_dirs['img1'], filename)
    p_i2 = os.path.join(input_dirs['img2'], filename)
    
    # --- 2. 基础读取与尺寸检查 ---
    if not (os.path.exists(p_l1) and os.path.exists(p_l2) and 
            os.path.exists(p_i1) and os.path.exists(p_i2)):
        return 0

    l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
    l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)
    img1 = cv2.imread(p_i1)
    img2 = cv2.imread(p_i2)

    if l1 is None or l2 is None or img1 is None or img2 is None:
        return 0
    
    # 🔥 严格尺寸检查
    if img1.shape[:2] != TARGET_HW or img2.shape[:2] != TARGET_HW:
        return 0
    if l1.shape[:2] != TARGET_HW or l2.shape[:2] != TARGET_HW:
        return 0

    # --- 3. 确保标签为单通道 ---
    if len(l1.shape) == 3:
        l1 = l1[:, :, 0]
    if len(l2.shape) == 3:
        l2 = l2[:, :, 0]

    # ================= 4. 生成变化逻辑 (仅语义不同) =================
    
    # 基础语义变化 (不同类)
    is_diff = (l1 != l2)
    is_valid = (l1 > 0) & (l2 > 0)  # 排除背景
    
    # 🔥 只考虑语义不同
    final_change_mask_bool = is_diff & is_valid
    final_change_map = final_change_mask_bool.astype(np.uint8)

    # 过滤 Label (只保留变化区域的标签)
    l1_final = l1 * final_change_map
    l2_final = l2 * final_change_map

    # ================= 🔥 5. T1 黑边处理 (抹除痕迹，保留黑边) 🔥 =================
    
    # 1. 识别 T1 的有效区域 (非纯黑区域)
    # valid_mask: 1=有效, 0=无效(黑边)
    valid_mask = np.any(img1 > 0, axis=-1).astype(np.uint8)

    # 统计有多少像素被清洗了
    cleaned_pixel_count = np.sum(valid_mask == 0)
    is_cleaned = 2 if cleaned_pixel_count > 0 else 1

    # 2. 强制清洗所有输出 (将 T1 为黑的地方，T2/Label/Change 全部置为 0)
    l1_final = l1_final * valid_mask
    l2_final = l2_final * valid_mask
    final_change_map = final_change_map * valid_mask
    
    # 3. 清洗 T2 图片 (防止模型在 T1 缺失的地方生成内容)
    img2_masked = cv2.bitwise_and(img2, img2, mask=valid_mask)

    # ================= 6. 保存 =================
    try:
        cv2.imwrite(os.path.join(out_dirs['label1'], filename), l1_final)
        cv2.imwrite(os.path.join(out_dirs['label2'], filename), l2_final)
        cv2.imwrite(os.path.join(out_dirs['change'], filename), final_change_map)
        
        # T1 直接复制 (T1 本身就有黑边，不需要改)
        shutil.copy2(p_i1, os.path.join(out_dirs['t1'], filename))
        
        # 🔥 T2 必须保存 Mask 后的版本 (保留了黑边，去掉了痕迹)
        cv2.imwrite(os.path.join(out_dirs['t2'], filename), img2_masked)

        # 7. 可视化
        vis_l1 = apply_colorize(l1_final, palette)
        vis_l2 = apply_colorize(l2_final, palette)
        cv2.imwrite(os.path.join(out_dirs['vis_l1'], filename), vis_l1)
        cv2.imwrite(os.path.join(out_dirs['vis_l2'], filename), vis_l2)
        
        # 变化图可视化 (白色表示变化)
        vis_ch_color = cv2.cvtColor(final_change_map * 255, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(out_dirs['vis_ch'], filename), vis_ch_color)
        
        return is_cleaned
    except Exception as e:
        print(f"❌ Error saving {filename}: {e}")
        return 0

# ================= 主程序 =================

def process_dataset():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    palette = get_palette()

    input_dirs = {
        'img1': os.path.join(INPUT_ROOT, 'img1'),
        'img2': os.path.join(INPUT_ROOT, 'img2'),
        'label1': os.path.join(INPUT_ROOT, 'label1'),
        'label2': os.path.join(INPUT_ROOT, 'label2')
    }
    
    # 检查输入目录
    if not os.path.exists(input_dirs['label1']):
        print(f"❌ 错误: 输入目录不存在 {input_dirs['label1']}")
        return
    
    # 获取文件列表
    files = [f for f in os.listdir(input_dirs['label1']) 
             if f.endswith(('.png', '.jpg', '.tif'))]
    total_files = len(files)
    
    if total_files == 0:
        print(f"❌ 错误: 未找到任何图像文件")
        return
    
    random.shuffle(files)

    # ================= 🔥 新的划分逻辑 🔥 =================
    # Train: 所有数据
    # Val: 从所有数据中随机抽取 10%
    # Test: 从所有数据中随机抽取 10% (与 Val 不重叠)
    
    files_train = files  # Train 包含所有数据
    
    # 从所有数据中抽取 Val 和 Test
    n_val = int(total_files * SPLIT_RATIO[1])
    n_test = int(total_files * SPLIT_RATIO[2])
    
    # 创建索引列表用于抽样
    indices = list(range(total_files))
    random.shuffle(indices)
    
    # Val: 前 n_val 个索引
    val_indices = set(indices[:n_val])
    files_val = [files[i] for i in val_indices]
    
    # Test: 接下来 n_test 个索引 (确保与 Val 不重叠)
    test_indices = set(indices[n_val:n_val + n_test])
    files_test = [files[i] for i in test_indices]

    splits = {
        'train': files_train,  # 所有数据
        'val': files_val,      # 从 train 中抽取
        'test': files_test     # 从 train 中抽取
    }

    print(f"\n{'='*80}")
    print(f"🚀 数据集处理工具 (SECOND 标准格式)")
    print(f"{'='*80}")
    print(f"📂 输入路径: {INPUT_ROOT}")
    print(f"📂 输出路径: {OUTPUT_ROOT}")
    print(f"👷 并行进程: {NUM_WORKERS}")
    print(f"📏 强制尺寸: {TARGET_HW}")
    print(f"🧹 T1 黑边修复: ON")
    print(f"ℹ️  变化逻辑: 仅语义不同 (Diff Class Only)")
    print(f"📊 数据划分策略:")
    print(f"   ⚠️  Train: 包含所有数据 ({len(files_train)} 张)")
    print(f"   📌 Val:   从 Train 中随机抽取 ({len(files_val)} 张, {len(files_val)/total_files*100:.1f}%)")
    print(f"   📌 Test:  从 Train 中随机抽取 ({len(files_test)} 张, {len(files_test)/total_files*100:.1f}%)")
    print(f"   💡 注意: Val 和 Test 不重叠，但都包含在 Train 中")
    print(f"{'='*80}\n")

    # 处理每个数据集
    for split_name, split_files in splits.items():
        if len(split_files) == 0:
            continue

        print(f"📂 处理集: {split_name.upper()} ({len(split_files)} 张)")
        
        base_out = os.path.join(OUTPUT_ROOT, split_name)
        out_dirs = {
            't1': os.path.join(base_out, 't1'),
            't2': os.path.join(base_out, 't2'),
            'label1': os.path.join(base_out, 'label1'),
            'label2': os.path.join(base_out, 'label2'),
            'change': os.path.join(base_out, 'change'),
            'vis_l1': os.path.join(base_out, 'vis', 'label1_vis'),
            'vis_l2': os.path.join(base_out, 'vis', 'label2_vis'),
            'vis_ch': os.path.join(base_out, 'vis', 'change_vis')
        }
        for d in out_dirs.values():
            ensure_dir(d)

        # 准备任务
        tasks = [(filename, input_dirs, out_dirs, palette) 
                 for filename in split_files]

        chunk_size = max(1, len(tasks) // (NUM_WORKERS * 4))
        
        # 多进程处理
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            results = list(tqdm(
                executor.map(process_single_file, tasks, chunksize=chunk_size), 
                total=len(tasks),
                desc=f"Processing {split_name}",
                unit="img"
            ))
            
            # 统计结果
            count_fail = results.count(0)
            count_clean = results.count(1)
            count_dirty_fixed = results.count(2)
            total_valid = count_clean + count_dirty_fixed
            
            print(f"   ↳ {split_name.upper()} 统计:")
            print(f"     ✅ 有效生成: {total_valid} 张")
            print(f"     ✨ 包含黑边修复: {count_dirty_fixed} 张")
            print(f"     🗑️  剔除(尺寸/缺失): {count_fail} 张")
            
            if len(split_files) > 0:
                print(f"     📈 有效率: {total_valid/len(split_files)*100:.1f}%")
            print()

    print(f"{'='*80}")
    print(f"✅ 全部处理完毕！")
    print(f"📂 输出目录: {OUTPUT_ROOT}")
    print(f"📊 最终统计:")
    print(f"   Train: {len(files_train)} 张 (100%)")
    print(f"   Val:   {len(files_val)} 张 ({len(files_val)/total_files*100:.1f}%) - 从 Train 抽取")
    print(f"   Test:  {len(files_test)} 张 ({len(files_test)/total_files*100:.1f}%) - 从 Train 抽取")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    process_dataset()

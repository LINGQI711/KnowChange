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
INPUT_ROOT = "/home/user/Gen/data_Gen_nofakechangeV3"

# 外部 VLM 掩码路径 (虽然逻辑去掉了，但为了兼容参数传递保留路径定义)
VLM_ROOT = "/home/user/Gen/Gen_Temp_V4"

# 输出路径
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SCD_V13"

# 比例配置
SPLIT_RATIO = (0.8, 0.1, 0.1) 
RANDOM_SEED = 42
NUM_WORKERS = 16
BUILDING_ID = 5  # 建筑物的 ID
TARGET_HW = (512, 512) # 强制尺寸，不符合直接剔除

# ================= 🎨 颜色定义 =================

def get_palette():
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
        palette[cls_id] = rgb[::-1] 
    return palette

def apply_colorize(mask, palette):
    return palette[mask]

# ================= 映射逻辑 =================

def get_lut_flair_to_second():
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0, 1: 5, 2: 2, 3: 2, 4: 2, 5: 4, 6: 3, 7: 3, 8: 1, 9: 1,
        10: 1, 11: 1, 12: 2, 13: 4, 14: 4, 15: 1, 16: 1, 17: 3, 18: 1, 19: 0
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

def dataset_type_get(img_path):
    filename = os.path.basename(img_path).lower()
    if filename.startswith("flair"):
        return "flair"
    return "openearthmap"

def apply_mapping(label_img, lut):
    if len(label_img.shape) == 3:
        label_img = label_img[:, :, 0]
    return cv2.LUT(label_img, lut)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# ================= 文件名转换逻辑 =================

def convert_filename_to_vlm(filename):
    """直接去除后缀，加上 _vlm_mask.png"""
    name_no_ext = os.path.splitext(filename)[0]
    return f"{name_no_ext}_vlm_mask.png"

# ================= 核心处理逻辑 =================

def process_single_file(args):
    """
    返回状态码：
    0: 失败/跳过 (尺寸不对或文件缺失)
    1: 成功 (无黑边需修复)
    2: 成功 (包含黑边，且已修复T2和Label)
    """
    (filename, input_dirs, out_dirs, vlm_root, lut_flair, lut_oem, palette) = args

    # --- 1. 路径构建 ---
    p_l1 = os.path.join(input_dirs['label1'], filename)
    p_l2 = os.path.join(input_dirs['label2'], filename)
    p_i1 = os.path.join(input_dirs['img1'], filename)
    p_i2 = os.path.join(input_dirs['img2'], filename)
    
    # (注意：虽然不需要同类变化，但为了保持逻辑一致性，不修改参数传递结构，只是这里不读取了)
    
    # --- 2. 基础读取与尺寸检查 ---
    if not (os.path.exists(p_l1) and os.path.exists(p_l2) and os.path.exists(p_i1) and os.path.exists(p_i2)):
        return 0

    l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
    l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)
    img1 = cv2.imread(p_i1)
    img2 = cv2.imread(p_i2)

    if l1 is None or l2 is None or img1 is None or img2 is None: return 0
    
    # 🔥 严格尺寸检查 (Target HW)
    if img1.shape[:2] != TARGET_HW or img2.shape[:2] != TARGET_HW: return 0
    if l1.shape[:2] != TARGET_HW or l2.shape[:2] != TARGET_HW: return 0

    # --- 3. 语义映射 ---
    dtype = dataset_type_get(filename)
    current_lut = lut_flair if dtype == 'flair' else lut_oem
    l1_new = apply_mapping(l1, current_lut)
    l2_new = apply_mapping(l2, current_lut)

    # ================= 4. 生成变化逻辑 (仅语义不同) =================
    
    # A. 基础语义变化 (不同类)
    is_diff = (l1_new != l2_new)
    is_valid = (l1_new > 0) & (l2_new > 0)
    
    # 🔥 [修改] 只考虑语义不同，不再考虑建筑物同类变化
    mask_diff_semantic = is_diff & is_valid

    # B. 合并 (直接等于语义差异)
    final_change_mask_bool = mask_diff_semantic
    final_change_map = final_change_mask_bool.astype(np.uint8)

    # D. 过滤 Label 
    l1_final = l1_new * final_change_map
    l2_final = l2_new * final_change_map

    # ================= 🔥 5. T1 黑边处理 (抹除痕迹，保留黑边) 🔥 =================
    
    # 1. 识别 T1 的有效区域 (非纯黑区域)
    # valid_mask: 1=有效, 0=无效(黑边)
    valid_mask = np.any(img1 > 0, axis=-1).astype(np.uint8)

    # 统计有多少像素被清洗了 (用于打印)
    cleaned_pixel_count = np.sum(valid_mask == 0)
    is_cleaned = 2 if cleaned_pixel_count > 0 else 1

    # 2. 强制清洗所有输出 (将 T1 为黑的地方，T2/Label/Change 全部置为 0)
    # 这就是您要求的“去掉模型修改痕迹”，保留原始黑边状态
    l1_final = l1_final * valid_mask
    l2_final = l2_final * valid_mask
    final_change_map = final_change_map * valid_mask
    
    # 3. 清洗 T2 图片 (防止模型在 T1 缺失的地方生成内容)
    # 使用位运算：img2 AND valid_mask，mask为0的地方 img2 也会变0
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
        
        # 变化图可视化 (现在只显示白色，因为只有一类变化)
        vis_ch_color = cv2.cvtColor(final_change_map * 255, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(out_dirs['vis_ch'], filename), vis_ch_color)
        
        return is_cleaned
    except Exception as e:
        print(f"Error saving {filename}: {e}")
        return 0

# ================= 主程序 =================

def process_dataset():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    palette = get_palette()
    lut_flair = get_lut_flair_to_second()
    lut_oem = get_lut_oem_to_second()

    input_dirs = {
        'img1': os.path.join(INPUT_ROOT, 'img1'),
        'img2': os.path.join(INPUT_ROOT, 'img2'),
        'label1': os.path.join(INPUT_ROOT, 'label1'),
        'label2': os.path.join(INPUT_ROOT, 'label2'),
        # 掩码路径保留，但不强制要求存在
        'mask_transition': os.path.join(INPUT_ROOT, 'mask_transition'),
        'mask_style': os.path.join(INPUT_ROOT, 'mask_style')
    }
    
    if not os.path.exists(input_dirs['label1']):
        print(f"❌ 错误: 输入目录不存在 {input_dirs['label1']}")
        return
    
    # 移除 VLM 路径检查，因为逻辑上不需要了

    files = [f for f in os.listdir(input_dirs['label1']) if f.endswith(('.png', '.jpg', '.tif'))]
    total_files = len(files)
    random.shuffle(files)

    n_train = int(total_files * SPLIT_RATIO[0])
    n_val = int(total_files * SPLIT_RATIO[1])
    
    files_train_part = files[:n_train]
    files_val_part = files[n_train : n_train + n_val]
    files_test_part = files[n_train + n_val :]

    splits = {
        'train': files_train_part + files_val_part, 
        'val': files_val_part,
        'test': files_test_part
    }

    print(f"🚀 启动处理 | Workers: {NUM_WORKERS}")
    print(f"📏 强制尺寸: {TARGET_HW} | 🧹 T1 黑边修复: ON")
    print(f"ℹ️  [Change Logic] 仅语义不同 (Diff Class Only)")

    for split_name, split_files in splits.items():
        if len(split_files) == 0: continue

        print(f"\n📂 处理集: {split_name} ({len(split_files)})")
        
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
        for d in out_dirs.values(): ensure_dir(d)

        tasks = []
        for filename in split_files:
            # 参数: filename, input_dirs, out_dirs, vlm_root, lut_flair, lut_oem, palette
            tasks.append((filename, input_dirs, out_dirs, VLM_ROOT, lut_flair, lut_oem, palette))

        chunk_size = max(1, len(tasks) // (NUM_WORKERS * 4))
        
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            results = list(tqdm(
                executor.map(process_single_file, tasks, chunksize=chunk_size), 
                total=len(tasks),
                desc=f"Processing {split_name}"
            ))
            
            # 统计
            count_fail = results.count(0)
            count_clean = results.count(1)
            count_dirty_fixed = results.count(2)
            total_valid = count_clean + count_dirty_fixed
            
            print(f"   ↳ {split_name} 统计:")
            print(f"     ✅ 有效生成: {total_valid}")
            print(f"     ✨ 包含黑边修复: {count_dirty_fixed} 张 (已将T2黑边涂黑)")
            print(f"     🗑️  剔除(尺寸错误): {count_fail} 张")

    print(f"\n✅ 全部处理完毕！输出目录: {OUTPUT_ROOT}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    process_dataset()
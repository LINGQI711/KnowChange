import os
import cv2
import numpy as np
import shutil
import random
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ================= 配置区域 =================

# 基础数据集路径 (包含 img1, img2, label1, label2, mask_transition, mask_style)
INPUT_ROOT = "/home/user/Gen/dataset_GenV4"

# 外部 VLM 掩码路径 (Gen_Temp_V4)
VLM_ROOT = "/home/user/Gen/Gen_Temp_V4"

# 输出路径
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SCD_V1"

# 尺寸检查 (可选)
TARGET_HW = (512, 512) 

# 切分比例
SPLIT_RATIO = (0.8, 0.1, 0.1) 
RANDOM_SEED = 42
NUM_WORKERS = 16
BUILDING_ID = 5  # 建筑物的 ID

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
        10: 1, 11: 1, 12: 2, 13: 4, 14: 4, 15: 1, 16: 1, 17: 3, 18: 5, 19: 0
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

# ================= 文件名转换逻辑 (已修正) =================

def convert_filename_to_vlm(filename):
    """
    将标准数据集文件名转换为 Gen_Temp_V4 的 VLM 掩码文件名。
    逻辑：直接去除后缀，加上 _vlm_mask.png
    """
    name_no_ext = os.path.splitext(filename)[0]
    return f"{name_no_ext}_vlm_mask.png"

# ================= 核心处理逻辑 =================

def process_single_file(args):
    (filename, input_dirs, out_dirs, vlm_root, lut_flair, lut_oem, palette, target_hw) = args

    # 1. 路径构建
    p_l1 = os.path.join(input_dirs['label1'], filename)
    p_l2 = os.path.join(input_dirs['label2'], filename)
    p_i1 = os.path.join(input_dirs['img1'], filename)
    p_i2 = os.path.join(input_dirs['img2'], filename)
    
    # 额外掩码路径
    p_trans = os.path.join(input_dirs['mask_transition'], filename)
    p_style = os.path.join(input_dirs['mask_style'], filename)
    
    # VLM 掩码路径 (使用修正后的转换逻辑)
    vlm_filename = convert_filename_to_vlm(filename)
    p_vlm = os.path.join(vlm_root, vlm_filename)

    # 2. 基础存在性检查
    if not (os.path.exists(p_l1) and os.path.exists(p_l2) and os.path.exists(p_i1) and os.path.exists(p_i2)):
        return False

    # 3. 读取数据 & 尺寸检查
    l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
    l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)
    
    if l1 is None or l2 is None: return False
    # 如果不做 resize，严格检查尺寸
    if l1.shape[:2] != target_hw or l2.shape[:2] != target_hw: return False

    # 读取额外掩码 (如果文件不存在，则视为全黑/无变化)
    def read_mask_safe(path):
        if path and os.path.exists(path):
            m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if m is not None:
                # 再次检查尺寸，如果不匹配，可能是生成时的问题，此时只能视为全黑避免报错
                if m.shape[:2] == target_hw:
                    return m
                else:
                    # print(f"⚠️ Size mismatch for mask: {os.path.basename(path)}")
                    pass
        return np.zeros(target_hw, dtype=np.uint8)

    mask_trans = read_mask_safe(p_trans)
    mask_style = read_mask_safe(p_style)
    mask_vlm = read_mask_safe(p_vlm) # 现在应该能正确读取到了

    # 4. 语义映射
    dtype = dataset_type_get(filename)
    current_lut = lut_flair if dtype == 'flair' else lut_oem
    l1_new = apply_mapping(l1, current_lut)
    l2_new = apply_mapping(l2, current_lut)

    # ================= 5. 生成最终变化掩膜 =================
    
    # --- 逻辑 A: 普通严格过滤 (非同类变化) ---
    is_diff = (l1_new != l2_new)
    is_valid = (l1_new > 0) & (l2_new > 0)
    mask_diff_semantic = is_diff & is_valid

    # --- 逻辑 B: 建筑物同类变化特权 (5->5) ---
    # 条件: 前后都是建筑物 AND (Trans为白 OR Style为白 OR VLM为白)
    # 假设白色对应值 > 127
    union_masks = (mask_trans > 127) | (mask_style > 127) | (mask_vlm > 127)
    
    is_5_to_5 = (l1_new == BUILDING_ID) & (l2_new == BUILDING_ID)
    mask_building_change = is_5_to_5 & union_masks

    # --- 合并 ---
    final_change_mask_bool = mask_diff_semantic | mask_building_change
    final_change_map = final_change_mask_bool.astype(np.uint8)

    # 6. 过滤语义 (根据最终变化掩码)
    l1_final = l1_new * final_change_map
    l2_final = l2_new * final_change_map

    # 7. 保存
    try:
        cv2.imwrite(os.path.join(out_dirs['label1'], filename), l1_final)
        cv2.imwrite(os.path.join(out_dirs['label2'], filename), l2_final)
        cv2.imwrite(os.path.join(out_dirs['change'], filename), final_change_map)
        shutil.copy2(p_i1, os.path.join(out_dirs['t1'], filename))
        shutil.copy2(p_i2, os.path.join(out_dirs['t2'], filename))

        # 8. 可视化
        vis_l1 = apply_colorize(l1_final, palette)
        vis_l2 = apply_colorize(l2_final, palette)
        cv2.imwrite(os.path.join(out_dirs['vis_l1'], filename), vis_l1)
        cv2.imwrite(os.path.join(out_dirs['vis_l2'], filename), vis_l2)
        
        # --- 变化图高级可视化 ---
        vis_ch_color = cv2.cvtColor(final_change_map * 255, cv2.COLOR_GRAY2BGR)
        # 用绿色标记出 Building 同类变化区域，方便 debug
        vis_ch_color[mask_building_change] = [0, 255, 0] 
        cv2.imwrite(os.path.join(out_dirs['vis_ch'], filename), vis_ch_color)
        
        return True
    except Exception as e:
        print(f"Error processing {filename}: {e}")
        return False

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
        'mask_transition': os.path.join(INPUT_ROOT, 'mask_transition'),
        'mask_style': os.path.join(INPUT_ROOT, 'mask_style')
    }
    
    if not os.path.exists(input_dirs['label1']):
        print(f"❌ 错误: 输入目录不存在 {input_dirs['label1']}")
        return
    
    if not os.path.exists(VLM_ROOT):
        print(f"⚠️ 警告: VLM 目录不存在 {VLM_ROOT}，VLM 掩码将全部视为黑色！")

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
    print(f"📏 [尺寸检查] 目标尺寸: {TARGET_HW}")
    print(f"ℹ️  [同类变化检测] Building(5->5) + (Trans OR Style OR VLM)")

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
            # 传递 VLM_ROOT
            tasks.append((filename, input_dirs, out_dirs, VLM_ROOT, lut_flair, lut_oem, palette, TARGET_HW))

        chunk_size = max(1, len(tasks) // (NUM_WORKERS * 4))
        
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            results = list(tqdm(
                executor.map(process_single_file, tasks, chunksize=chunk_size), 
                total=len(tasks),
                desc=f"Processing {split_name}"
            ))
            
            valid_count = sum(results)
            print(f"   ↳ {split_name} 完成: 有效 {valid_count} / {len(tasks)}")

    print(f"\n✅ 全部处理完毕！输出目录: {OUTPUT_ROOT}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    process_dataset()
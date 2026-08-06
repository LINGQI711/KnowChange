import os
import cv2
import numpy as np
import shutil
import random
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ================= 配置区域 =================

# 基础数据集路径 (已更新为 V4)
INPUT_ROOT = "/home/user/Gen/dataset_Gen_nofakechange_noFlux_Flair"

# 输出路径
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/HRSCD_V8"

# 尺寸检查
TARGET_HW = (512, 512) 

# 切分比例
SPLIT_RATIO = (0.8, 0.1, 0.1) 
RANDOM_SEED = 42
NUM_WORKERS = 16

# ================= 🎨 颜色定义 (HRSCD) =================

def get_palette():
    """
    HRSCD Color Palette
    0: No Info      (0, 0, 0)
    1: Artificial   (255, 0, 0)   -> Red
    2: Agricultural (255, 255, 0) -> Yellow
    3: Forests      (34, 139, 34) -> ForestGreen
    4: Wetlands     (0, 255, 255) -> Cyan
    5: Water        (0, 0, 255)   -> Blue
    """
    palette = np.zeros((256, 3), dtype=np.uint8)
    
    # Format: ID: [R, G, B]
    colors_rgb = {
        0: [0, 0, 0],       # No Info
        1: [255, 0, 0],     # Artificial
        2: [255, 255, 0],   # Agricultural
        3: [34, 139, 34],   # Forests
        4: [0, 255, 255],   # Wetlands
        5: [0, 0, 255]      # Water
    }
    
    for cls_id, rgb in colors_rgb.items():
        # OpenCV uses BGR, so we reverse the list
        palette[cls_id] = rgb[::-1] 
    return palette

def apply_colorize(mask, palette):
    return palette[mask]

# ================= 映射逻辑 (To HRSCD) =================

def get_lut_flair_to_hrscd():
    """
    FLAIR -> HRSCD Mapping
    Target IDs: 0:NoInfo, 1:Artificial, 2:Agri, 3:Forest, 4:Wetland, 5:Water
    """
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        # --- Artificial (1) ---
        1: 1,   # building
        2: 1,   # pervious surface (concrete/gravel)
        3: 1,   # road
        13: 1,  # swimming pool
        18: 1,  # greenhouse
        
        # --- Agricultural / Low Veg (2) ---
        4: 2,   # bare soil
        9: 2,   # vineyard
        10: 2,  # grass
        11: 2,  # agricultural vegetation
        12: 2,  # plowed land
        15: 2,  # cut (felled trees)
        
        # --- Forests (3) ---
        6: 3,   # coniferous trees
        7: 3,   # deciduous trees
        8: 3,   # brushwood
        17: 3,  # lignous
        
        # --- Wetlands (4) ---
        14: 4,  # snow -> wetland (proxy)
        16: 4,  # mixed -> wetland (proxy)
        
        # --- Water (5) ---
        5: 5,   # water
        
        # --- No Info (0) ---
        19: 0   # others
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def get_lut_oem_to_hrscd():
    """
    OpenEarthMap -> HRSCD Mapping
    Target IDs: 0:NoInfo, 1:Artificial, 2:Agri, 3:Forest, 4:Wetland, 5:Water
    """
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0,   # Unknown
        
        # --- Artificial (1) ---
        3: 1,   # developed space
        4: 1,   # road
        8: 1,   # building
        
        # --- Agricultural / Natural Ground (2) ---
        1: 2,   # bareland
        2: 2,   # rangeland
        7: 2,   # agriculture land
        
        # --- Forests (3) ---
        5: 3,   # tree
        
        # --- Water (5) ---
        6: 5,   # water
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

# ================= 核心处理逻辑 =================

def process_single_file(args):
    (filename, input_dirs, out_dirs, lut_flair, lut_oem, palette, target_hw) = args

    # 1. 路径构建
    p_l1 = os.path.join(input_dirs['label1'], filename)
    p_l2 = os.path.join(input_dirs['label2'], filename)
    p_i1 = os.path.join(input_dirs['img1'], filename)
    p_i2 = os.path.join(input_dirs['img2'], filename)
    
    # 2. 基础存在性检查
    if not (os.path.exists(p_l1) and os.path.exists(p_l2) and os.path.exists(p_i1) and os.path.exists(p_i2)):
        return False

    # 3. 读取数据 & 尺寸检查
    l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
    l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)
    
    if l1 is None or l2 is None: return False
    
    # Resize
    if l1.shape[:2] != target_hw:
        l1 = cv2.resize(l1, target_hw, interpolation=cv2.INTER_NEAREST)
    if l2.shape[:2] != target_hw:
        l2 = cv2.resize(l2, target_hw, interpolation=cv2.INTER_NEAREST)

    # 4. 语义映射 (To HRSCD)
    dtype = dataset_type_get(filename)
    current_lut = lut_flair if dtype == 'flair' else lut_oem
    l1_new = apply_mapping(l1, current_lut)
    l2_new = apply_mapping(l2, current_lut)

    # ================= 5. 生成最终变化掩膜 =================
    
    # 仅检测语义变化 (Strict Semantic Change)
    is_diff = (l1_new != l2_new)
    is_valid = (l1_new > 0) & (l2_new > 0) 
    
    final_change_mask_bool = is_diff & is_valid
    final_change_map = final_change_mask_bool.astype(np.uint8)

    # ================= 6. 过滤语义 (关键修改) =================
    # 🔥 修改: 保留全图语义，不再将非变化区域置为0
    l1_final = l1_new
    l2_final = l2_new

    # 7. 保存
    try:
        cv2.imwrite(os.path.join(out_dirs['label1'], filename), l1_final)
        cv2.imwrite(os.path.join(out_dirs['label2'], filename), l2_final)
        cv2.imwrite(os.path.join(out_dirs['change'], filename), final_change_map)
        
        if os.path.getsize(p_i1) > 0:
            shutil.copy2(p_i1, os.path.join(out_dirs['t1'], filename))
            shutil.copy2(p_i2, os.path.join(out_dirs['t2'], filename))

        # 8. 可视化 (现在显示的是全图语义)
        vis_l1 = apply_colorize(l1_final, palette)
        vis_l2 = apply_colorize(l2_final, palette)
        cv2.imwrite(os.path.join(out_dirs['vis_l1'], filename), vis_l1)
        cv2.imwrite(os.path.join(out_dirs['vis_l2'], filename), vis_l2)
        
        # --- 变化图高级可视化 ---
        vis_ch_color = cv2.cvtColor(final_change_map * 255, cv2.COLOR_GRAY2BGR)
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
    lut_flair = get_lut_flair_to_hrscd()
    lut_oem = get_lut_oem_to_hrscd()

    input_dirs = {
        'img1': os.path.join(INPUT_ROOT, 'img1'),
        'img2': os.path.join(INPUT_ROOT, 'img2'),
        'label1': os.path.join(INPUT_ROOT, 'label1'),
        'label2': os.path.join(INPUT_ROOT, 'label2')
    }
    
    if not os.path.exists(input_dirs['label1']):
        print(f"❌ 错误: 输入目录不存在 {input_dirs['label1']}")
        return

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

    print(f"🚀 启动处理 (Target: HRSCD) | Workers: {NUM_WORKERS}")
    print(f"🎨 映射目标: 0:NoInfo, 1:Artificial, 2:Agri, 3:Forest, 4:Wetland, 5:Water")
    print(f"ℹ️  [模式] 保留全图语义 (Full Semantics) + 变化掩膜") 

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
            tasks.append((filename, input_dirs, out_dirs, lut_flair, lut_oem, palette, TARGET_HW))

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

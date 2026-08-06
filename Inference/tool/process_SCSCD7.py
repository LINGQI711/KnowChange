import os
import cv2
import numpy as np
import shutil
import random
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ================= 配置区域 =================

# 基础数据集路径 (输入)
INPUT_ROOT = "/home/user/Gen/data_Gen_Final/dataset_Gen_FinalV2"

# 外部 VLM 掩码路径 (保留定义)
VLM_ROOT = "/home/user/Gen/Gen_Temp_V4"

# 输出路径 (修改为适配 SCSCD7 的命名)
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SCSCD7_V1"

# 比例配置 (仅用于从train集中抽取val/test)
SPLIT_RATIO = (0.8, 0.1, 0.1) 
# 核心配置：train集固定数量
TRAIN_FIXED_NUM = 10000  
RANDOM_SEED = 42
NUM_WORKERS = 16
TARGET_HW = (512, 512) # 强制尺寸

# SCSCD7 中 Building 的 ID 是 2
BUILDING_ID = 2  

# ================= 🎨 颜色定义 (适配 SCSCD7) =================

def get_palette():
    """
    SCSCD7 颜色定义:
    0: Bareland   (219, 211, 175)
    1: Water      (0, 0, 255)
    2: Building   (220, 20, 60)
    3: Structure  (128, 0, 128)
    4: Farmland   (255, 215, 0)
    5: Vegetation (34, 139, 34)
    6: Road       (119, 136, 153)
    """
    palette = np.zeros((256, 3), dtype=np.uint8)
    
    # 格式: ID: [R, G, B]
    colors_rgb = {
        0: [219, 211, 175], # Bareland
        1: [0, 0, 255],     # Water
        2: [220, 20, 60],   # Building
        3: [128, 0, 128],   # Structure
        4: [255, 215, 0],   # Farmland
        5: [34, 139, 34],   # Vegetation
        6: [119, 136, 153]  # Road
    }
    
    for cls_id, rgb in colors_rgb.items():
        # OpenCV 使用 BGR，所以这里需要反转 rgb[::-1]
        palette[cls_id] = rgb[::-1] 
    return palette

def apply_colorize(mask, palette):
    return palette[mask]

# ================= 映射逻辑 (Source -> SCSCD7) =================

def get_lut_flair_to_second():
    """
    将 Flair 数据集的类别映射到 SCSCD7 (0-6)
    Flair Standard: 
    1:Building, 2:Pervious, 3:Impervious, 4:BareSoil, 5:Water, 
    6-12:Veg/Agri, 13:Pool, etc.
    """
    lut = np.zeros(256, dtype=np.uint8)
    
    # 默认映射到 0 (Bareland) 或其他背景
    lut[:] = 0 
    
    mapping = {
        # Building -> Building (2)
        1: 2,  
        
        # Pervious (Grass) -> Vegetation (5)
        2: 5,  
        
        # Impervious (Concrete) -> Structure (3) (或者 Road 6，视情况而定)
        3: 3,  
        
        # Bare Soil -> Bareland (0)
        4: 0,  
        
        # Water -> Water (1)
        5: 1,  
        
        # Coniferous, Deciduous, Brush -> Vegetation (5)
        6: 5, 7: 5, 8: 5, 
        
        # Vineyard -> Farmland (4)
        9: 4,  
        
        # Herbaceous Veg -> Vegetation (5)
        10: 5, 
        
        # Agricultural -> Farmland (4)
        11: 4, 12: 4, 
        
        # Swimming Pool -> Water (1) (或者 Structure 3)
        13: 1, 
        
        # 其他通常归类为 Vegetation 或 Bareland
        14: 5, 15: 5, 16: 5, 17: 5, 18: 4
    }
    
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def get_lut_oem_to_second():
    """
    将 OpenEarthMap (OEM) 数据集的类别映射到 SCSCD7 (0-6)
    OEM Standard:
    1:Bareland, 2:Rangeland, 3:Developed, 4:Road, 
    5:Tree, 6:Water, 7:Agriculture, 8:Building
    """
    lut = np.zeros(256, dtype=np.uint8)
    lut[:] = 0
    
    mapping = {
        # Bareland -> Bareland (0)
        1: 0,
        
        # Rangeland (Grass) -> Vegetation (5)
        2: 5,
        
        # Developed Space -> Structure (3)
        3: 3,
        
        # Road -> Road (6)
        4: 6,
        
        # Tree -> Vegetation (5)
        5: 5,
        
        # Water -> Water (1)
        6: 1,
        
        # Agriculture -> Farmland (4)
        7: 4,
        
        # Building -> Building (2)
        8: 2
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
    """
    返回状态码：
    0: 失败/跳过
    1: 成功 (无黑边需修复)
    2: 成功 (包含黑边，且已修复T2和Label)
    """
    (filename, input_dirs, out_dirs, vlm_root, lut_flair, lut_oem, palette) = args

    # --- 1. 路径构建 ---
    p_l1 = os.path.join(input_dirs['label1'], filename)
    p_l2 = os.path.join(input_dirs['label2'], filename)
    p_i1 = os.path.join(input_dirs['img1'], filename)
    p_i2 = os.path.join(input_dirs['img2'], filename)
    
    # --- 2. 基础读取与尺寸检查 ---
    if not (os.path.exists(p_l1) and os.path.exists(p_l2) and os.path.exists(p_i1) and os.path.exists(p_i2)):
        return 0

    l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
    l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)
    img1 = cv2.imread(p_i1)
    img2 = cv2.imread(p_i2)

    if l1 is None or l2 is None or img1 is None or img2 is None: return 0
    
    # 🔥 严格尺寸检查
    if img1.shape[:2] != TARGET_HW or img2.shape[:2] != TARGET_HW: return 0
    if l1.shape[:2] != TARGET_HW or l2.shape[:2] != TARGET_HW: return 0

    # --- 3. 语义映射 (Mapping to SCSCD7 0-6) ---
    dtype = dataset_type_get(filename)
    current_lut = lut_flair if dtype == 'flair' else lut_oem
    l1_new = apply_mapping(l1, current_lut)
    l2_new = apply_mapping(l2, current_lut)

    # ================= 4. 生成变化逻辑 =================
    
    # A. 基础语义变化 (不同类即变化)
    is_diff = (l1_new != l2_new)
    # 排除背景 0 变 0 的情况(虽然上面!=已经排除了，但加上 >0 确保只计算有效类)
    # 注意：SCSCD7 中 0 是 Bareland，是有效类。
    # 所以这里只要 ID 不同就是变化。
    # 为了保险，假设原数据中可能有 255 之类的无效值，可以加一个 mask
    is_valid = (l1_new < 255) & (l2_new < 255)
    
    mask_diff_semantic = is_diff & is_valid

    # B. 生成最终变化掩码
    final_change_mask_bool = mask_diff_semantic
    final_change_map = final_change_mask_bool.astype(np.uint8)

    # D. 过滤 Label (非变化区域保持一致，或者只保留变化区域的 Label? 
    # 通常语义分割数据集是全图 Label。这里保留全图 Label，Change map 标记变化)
    l1_final = l1_new 
    l2_final = l2_new 

    # ================= 🔥 5. T1 黑边处理 (保留黑边状态) 🔥 =================
    
    # 1. 识别 T1 的有效区域 (非纯黑区域)
    valid_mask = np.any(img1 > 0, axis=-1).astype(np.uint8)

    cleaned_pixel_count = np.sum(valid_mask == 0)
    is_cleaned = 2 if cleaned_pixel_count > 0 else 1

    # 2. 强制清洗所有输出 (将 T1 为黑的地方，T2/Label/Change 全部置为 0)
    # 注意：SCSCD7 中 0 是 Bareland。
    # 如果我们将黑边置为 0，会被误认为是 Bareland。
    # 但通常训练时会忽略黑边，或者黑边就是背景。
    # 这里保持置 0 逻辑，因为可视化时 0 (Bareland) 和 纯黑 (RGB 0,0,0) 可能混淆。
    # 但为了训练一致性，Mask 掉的区域通常设为 0 或 255 (ignore)。
    # 这里设为 0 (Bareland)，因为可视化调色板 0 是浅褐色。
    # 如果希望黑边是纯黑，可视化时需要特殊处理，但 Label 文件里存 0 是合理的。
    
    l1_final = l1_final * valid_mask
    l2_final = l2_final * valid_mask
    final_change_map = final_change_map * valid_mask
    
    # 3. 清洗 T2 图片
    img2_masked = cv2.bitwise_and(img2, img2, mask=valid_mask)

    # ================= 6. 保存 =================
    try:
        cv2.imwrite(os.path.join(out_dirs['label1'], filename), l1_final)
        cv2.imwrite(os.path.join(out_dirs['label2'], filename), l2_final)
        cv2.imwrite(os.path.join(out_dirs['change'], filename), final_change_map)
        
        # T1 直接复制
        shutil.copy2(p_i1, os.path.join(out_dirs['t1'], filename))
        
        # T2 保存 Mask 后的版本
        cv2.imwrite(os.path.join(out_dirs['t2'], filename), img2_masked)

        # 7. 可视化 (使用 SCSCD7 调色板)
        vis_l1 = apply_colorize(l1_final, palette)
        vis_l2 = apply_colorize(l2_final, palette)
        
        # 再次处理可视化中的黑边：将 valid_mask 为 0 的区域设为纯黑 (0,0,0)
        # 否则 0 (Bareland) 会显示为浅褐色
        vis_l1[valid_mask == 0] = [0, 0, 0]
        vis_l2[valid_mask == 0] = [0, 0, 0]
        
        cv2.imwrite(os.path.join(out_dirs['vis_l1'], filename), vis_l1)
        cv2.imwrite(os.path.join(out_dirs['vis_l2'], filename), vis_l2)
        
        # 变化图可视化 (白色变化，黑色不变)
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
    }
    
    if not os.path.exists(input_dirs['label1']):
        print(f"❌ 错误: 输入目录不存在 {input_dirs['label1']}")
        return
    
    files = [f for f in os.listdir(input_dirs['label1']) if f.endswith(('.png', '.jpg', '.tif'))]
    total_files = len(files)
    random.shuffle(files)

    # ================= 核心修改：固定train集数量 =================
    # 1. 先取固定数量的train集 (优先10000张，若总数不足则取全部)
    if total_files < TRAIN_FIXED_NUM:
        print(f"⚠️ 警告：输入文件总数 {total_files} 小于指定的train数量 {TRAIN_FIXED_NUM}，将使用全部文件作为train集")
        files_train = files  # 总数不足时取全部
    else:
        files_train = files[:TRAIN_FIXED_NUM]  # 取前10000张作为train集
    
    # 2. 从train集中抽取val和test (按SPLIT_RATIO的后两位比例)
    train_num = len(files_train)
    val_num = int(train_num * SPLIT_RATIO[1])
    test_num = int(train_num * SPLIT_RATIO[2])
    
    # 确保val+test不超过train总数
    val_num = min(val_num, train_num - test_num)
    test_num = min(test_num, train_num - val_num)
    
    # 分割val和test (从train集中随机抽取)
    files_val = random.sample(files_train, val_num)
    # 从train集中排除val后再抽test
    files_train_remaining = [f for f in files_train if f not in files_val]
    files_test = random.sample(files_train_remaining, test_num)

    # 定义数据集分割 (train是全量10000张，val/test是train的子集)
    splits = {
        'train': files_train,       # 固定10000张
        'val': files_val,           # 从train中抽取
        'test': files_test          # 从train中抽取
    }

    print(f"🚀 启动处理 (Target: SCSCD7) | Workers: {NUM_WORKERS}")
    print(f"📏 强制尺寸: {TARGET_HW}")
    print(f"🎨 类别映射: Flair/OEM -> SCSCD7 (0-6)")
    print(f"📊 数据集分割：train={len(files_train)} | val={len(files_val)} | test={len(files_test)}")

    for split_name, split_files in splits.items():
        if len(split_files) == 0: 
            print(f"⚠️ 警告：{split_name}集为空，跳过处理")
            continue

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
            tasks.append((filename, input_dirs, out_dirs, VLM_ROOT, lut_flair, lut_oem, palette))

        chunk_size = max(1, len(tasks) // (NUM_WORKERS * 4))
        
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            results = list(tqdm(
                executor.map(process_single_file, tasks, chunksize=chunk_size), 
                total=len(tasks),
                desc=f"Processing {split_name}"
            ))
            
            count_fail = results.count(0)
            count_clean = results.count(1)
            count_dirty_fixed = results.count(2)
            total_valid = count_clean + count_dirty_fixed
            
            print(f"   ↳ {split_name} 统计:")
            print(f"     ✅ 有效生成: {total_valid}")
            print(f"     ✨ 黑边修复: {count_dirty_fixed}")
            print(f"     🗑️  剔除: {count_fail}")

    print(f"\n✅ 全部处理完毕！输出目录: {OUTPUT_ROOT}")
    print(f"📊 最终输出数量：")
    print(f"   train: {len(os.listdir(os.path.join(OUTPUT_ROOT, 'train', 't1')))} 张")
    print(f"   val: {len(os.listdir(os.path.join(OUTPUT_ROOT, 'val', 't1')))} 张")
    print(f"   test: {len(os.listdir(os.path.join(OUTPUT_ROOT, 'test', 't1')))} 张")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    process_dataset()
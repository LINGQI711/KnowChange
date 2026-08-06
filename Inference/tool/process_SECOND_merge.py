import os
import cv2
import numpy as np
import shutil
import random
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ================= 配置区域 =================

# 1. 多输入源配置 (路径 + 后缀 + 数量限制)
INPUT_CONFIGS = [
    {
        "root": "/home/user/Gen/data_Gen_Final/dataset_Gen_FinalV1",
        "suffix": "_Final",
        "max_count": 9000  # 🔥 只取 9000 个
    },
    {
        "root": "/home/user/Gen/dataset_Gen_Playground_V5_Random",
        "suffix": "_PlayGround",
        "max_count": 1000  # 🔥 只取 1000 个
    }
]

# 2. 输出路径
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SCD_PlayGround_V1"

# 3. 数据集划分策略
FIXED_TRAIN_COUNT = 10000  # 🔥 固定 Train 的数量为 10000

# 🔥 Val 和 Test 从 Train 中随机抽取（用于迁移实验）
VAL_COUNT_FROM_TRAIN = 500   # 从 Train 中抽取 500 个作为 Val
TEST_COUNT_FROM_TRAIN = 500  # 从 Train 中抽取 500 个作为 Test

# 4. 其他参数
TARGET_HW = (512, 512) 
RANDOM_SEED = 42
NUM_WORKERS = 16

# ================= 🎨 颜色定义 (SECOND) =================

def get_palette():
    """
    SECOND Color Palette
    0: Non-change           (0, 0, 0)       -> Black
    1: Low vegetation       (0, 255, 0)     -> Green
    2: Ground               (128, 128, 128) -> Gray
    3: Tree                 (0, 100, 0)     -> Dark Green
    4: Water                (0, 0, 255)     -> Blue
    5: Building             (255, 0, 0)     -> Red
    6: Playground           (255, 0, 255)   -> Magenta
    """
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
        palette[cls_id] = rgb[::-1]  # RGB -> BGR for OpenCV
    return palette

def apply_colorize(mask, palette):
    """应用调色板进行可视化"""
    return palette[mask]

# ================= 映射逻辑 (To SECOND) =================

def get_lut_flair_to_second():
    """FLAIR 到 SECOND 的映射规则"""
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0,   # No Info -> Non-change
        1: 5,   # Building -> Building
        2: 2,   # Pervious surface -> Ground
        3: 2,   # Impervious surface -> Ground
        4: 2,   # Bare soil -> Ground
        5: 4,   # Water -> Water
        6: 3,   # Coniferous -> Tree
        7: 3,   # Deciduous -> Tree
        8: 1,   # Brushwood -> Low vegetation
        9: 1,   # Vineyard -> Low vegetation
        10: 1,  # Herbaceous vegetation -> Low vegetation
        11: 1,  # Agricultural land -> Low vegetation
        12: 2,  # Plowed land -> Ground
        13: 4,  # Swimming pool -> Water
        14: 4,  # Snow -> Water
        15: 1,  # Clear cut -> Low vegetation
        16: 1,  # Mixed -> Low vegetation
        17: 3,  # Ligneous -> Tree
        18: 1,  # Greenhouse -> Low vegetation
        19: 0   # Other -> Non-change
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def get_lut_oem_to_second():
    """OpenEarthMap 到 SECOND 的映射规则"""
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0,   # Background -> Non-change
        1: 2,   # Bareland -> Ground
        2: 1,   # Grass -> Low vegetation
        3: 2,   # Pavement -> Ground
        4: 2,   # Road -> Ground
        5: 3,   # Tree -> Tree
        6: 4,   # Water -> Water
        7: 1,   # Cropland -> Low vegetation
        8: 5,   # Building -> Building
        9: 0,   # 其他 -> Non-change
        10: 6   # Playground -> Playground
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def dataset_type_get(original_filename):
    """根据文件名判断数据集类型"""
    filename = os.path.basename(original_filename).lower()
    if filename.startswith("flair"):
        return "flair"
    return "openearthmap"

def apply_mapping(label_img, lut):
    """应用 LUT 映射"""
    if len(label_img.shape) == 3:
        label_img = label_img[:, :, 0]
    return cv2.LUT(label_img, lut)

def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)

# ================= 核心处理逻辑 =================

def process_single_file(args):
    """处理单个文件的核心函数"""
    (source_root, original_filename, new_filename, out_dirs, lut_flair, lut_oem, palette, target_hw) = args

    # 1. 路径构建
    p_l1 = os.path.join(source_root, 'label1', original_filename)
    p_l2 = os.path.join(source_root, 'label2', original_filename)
    p_i1 = os.path.join(source_root, 'img1', original_filename)
    p_i2 = os.path.join(source_root, 'img2', original_filename)
    
    # 2. 基础存在性检查
    if not (os.path.exists(p_l1) and os.path.exists(p_l2) and os.path.exists(p_i1) and os.path.exists(p_i2)):
        return False

    # 3. 读取数据 & 尺寸检查
    l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
    l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)
    
    if l1 is None or l2 is None: 
        return False
    
    # Resize
    if l1.shape[:2] != target_hw:
        l1 = cv2.resize(l1, target_hw, interpolation=cv2.INTER_NEAREST)
    if l2.shape[:2] != target_hw:
        l2 = cv2.resize(l2, target_hw, interpolation=cv2.INTER_NEAREST)

    # 4. 语义映射 (To SECOND)
    dtype = dataset_type_get(original_filename)
    current_lut = lut_flair if dtype == 'flair' else lut_oem
    l1_new = apply_mapping(l1, current_lut)
    l2_new = apply_mapping(l2, current_lut)

    # 5. 生成最终变化掩膜
    is_diff = (l1_new != l2_new)
    is_valid = (l1_new > 0) & (l2_new > 0)  # 排除 Class 0 (Non-change)
    final_change_mask_bool = is_diff & is_valid
    final_change_map = final_change_mask_bool.astype(np.uint8)

    # 6. 准备保存 (使用 new_filename)
    try:
        cv2.imwrite(os.path.join(out_dirs['label1'], new_filename), l1_new)
        cv2.imwrite(os.path.join(out_dirs['label2'], new_filename), l2_new)
        cv2.imwrite(os.path.join(out_dirs['change'], new_filename), final_change_map)
        
        # 7. 复制图像
        if os.path.getsize(p_i1) > 0:
            shutil.copy2(p_i1, os.path.join(out_dirs['t1'], new_filename))
            shutil.copy2(p_i2, os.path.join(out_dirs['t2'], new_filename))

        # 8. 可视化
        vis_l1 = apply_colorize(l1_new, palette)
        vis_l2 = apply_colorize(l2_new, palette)
        cv2.imwrite(os.path.join(out_dirs['vis_l1'], new_filename), vis_l1)
        cv2.imwrite(os.path.join(out_dirs['vis_l2'], new_filename), vis_l2)
        
        # 变化掩膜可视化 (白色表示变化)
        vis_ch_color = cv2.cvtColor(final_change_map * 255, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(out_dirs['vis_ch'], new_filename), vis_ch_color)
        
        return True
    except Exception as e:
        print(f"❌ Error processing {original_filename} from {source_root}: {e}")
        return False

# ================= 主程序 =================

def process_dataset():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    palette = get_palette()
    lut_flair = get_lut_flair_to_second()
    lut_oem = get_lut_oem_to_second()

    # 1. 收集所有文件任务 (带数量限制)
    all_file_tasks = []
    
    print(f"🚀 开始扫描输入源...")
    
    for config in INPUT_CONFIGS:
        src_root = config['root']
        suffix = config['suffix']
        max_count = config.get('max_count', None)
        label1_dir = os.path.join(src_root, 'label1')
        
        if not os.path.exists(label1_dir):
            print(f"⚠️ 跳过不存在的路径: {label1_dir}")
            continue
            
        # 获取所有文件
        files = [f for f in os.listdir(label1_dir) if f.endswith(('.png', '.jpg', '.tif'))]
        
        # 🔥 随机打乱后取指定数量
        random.shuffle(files)
        if max_count is not None and max_count < len(files):
            files = files[:max_count]
            print(f"   -> 从 {src_root} 随机选取 {len(files)}/{max_count} 个文件 (后缀: {suffix})")
        else:
            print(f"   -> 发现 {len(files)} 个文件在: {src_root} (后缀: {suffix})")
        
        for f in files:
            name, ext = os.path.splitext(f)
            new_name = f"{name}{suffix}{ext}"
            all_file_tasks.append({
                "source_root": src_root,
                "original_filename": f,
                "new_filename": new_name,
                "source_suffix": suffix
            })

    total_files = len(all_file_tasks)
    print(f"\n📊 总计收集到 {total_files} 个文件。")
    
    # 统计每个源的数量
    print(f"\n📋 各源文件统计:")
    for config in INPUT_CONFIGS:
        suffix = config['suffix']
        count = sum(1 for task in all_file_tasks if task['source_suffix'] == suffix)
        print(f"   - {suffix}: {count} 个")
    
    if total_files == 0:
        print("❌ 没有找到任何文件，退出。")
        return

    # 🔥 2. 检查是否满足 Train 数量要求
    if total_files < FIXED_TRAIN_COUNT:
        print(f"\n⚠️  警告: 总文件数 ({total_files}) 少于目标 Train 数量 ({FIXED_TRAIN_COUNT})")
        print(f"   将使用全部 {total_files} 个文件作为 Train 集\n")
        train_count = total_files
    else:
        train_count = FIXED_TRAIN_COUNT
        print(f"\n✅ 文件数量充足，将使用 {train_count} 个作为 Train 集\n")

    # 3. 随机打乱所有任务
    random.shuffle(all_file_tasks)

    # 4. 划分 Train 集
    files_train = all_file_tasks[:train_count]
    
    # 🔥 5. 从 Train 中随机抽取 Val 和 Test（用于迁移实验）
    train_indices = list(range(len(files_train)))
    random.shuffle(train_indices)
    
    val_indices = train_indices[:VAL_COUNT_FROM_TRAIN]
    test_indices = train_indices[VAL_COUNT_FROM_TRAIN:VAL_COUNT_FROM_TRAIN + TEST_COUNT_FROM_TRAIN]
    
    files_val = [files_train[i] for i in val_indices]
    files_test = [files_train[i] for i in test_indices]

    splits = {
        'train': files_train, 
        'val': files_val,
        'test': files_test
    }

    print(f"✂️ 数据集划分结果 (迁移实验模式):")
    print(f"   - Train: {len(files_train)} (目标: {FIXED_TRAIN_COUNT})")
    print(f"   - Val:   {len(files_val)} (从 Train 中抽取)")
    print(f"   - Test:  {len(files_test)} (从 Train 中抽取)")
    print(f"\n   💡 注意: Val 和 Test 是 Train 的子集，用于迁移实验验证")
    
    # 统计每个 split 中各源的分布
    for split_name, split_tasks in splits.items():
        if len(split_tasks) == 0:
            continue
        print(f"\n   {split_name.upper()} 集来源分布:")
        for config in INPUT_CONFIGS:
            suffix = config['suffix']
            count = sum(1 for task in split_tasks if task['source_suffix'] == suffix)
            if count > 0:
                percentage = (count / len(split_tasks)) * 100
                print(f"      - {suffix}: {count} 个 ({percentage:.1f}%)")

    # 6. 执行处理
    print(f"\n🚀 启动多进程处理 | Workers: {NUM_WORKERS}")
    
    for split_name, split_tasks_data in splits.items():
        if len(split_tasks_data) == 0: 
            print(f"\n⏭️  跳过空集: {split_name}")
            continue

        print(f"\n📂 处理集: {split_name} ({len(split_tasks_data)} 个)")
        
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

        # 构造 Worker 需要的参数元组
        worker_args = []
        for item in split_tasks_data:
            worker_args.append((
                item['source_root'],
                item['original_filename'],
                item['new_filename'],
                out_dirs,
                lut_flair,
                lut_oem,
                palette,
                TARGET_HW
            ))

        chunk_size = max(1, len(worker_args) // (NUM_WORKERS * 4))
        
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            results = list(tqdm(
                executor.map(process_single_file, worker_args, chunksize=chunk_size), 
                total=len(worker_args),
                desc=f"Processing {split_name}"
            ))
            
            valid_count = sum(results)
            success_rate = (valid_count / len(worker_args)) * 100 if len(worker_args) > 0 else 0
            print(f"   ↳ {split_name} 完成: 有效 {valid_count}/{len(worker_args)} ({success_rate:.1f}%)")

    print(f"\n✅ 全部处理完毕！输出目录: {OUTPUT_ROOT}")
    print(f"\n📊 数据集结构:")
    print(f"   - Train: {len(files_train)} 个独立样本")
    print(f"   - Val:   {len(files_val)} 个 (Train 子集)")
    print(f"   - Test:  {len(files_test)} 个 (Train 子集)")
    print(f"\n📊 SECOND 数据集类别:")
    print("   0: Non-change (黑色)")
    print("   1: Low vegetation (绿色)")
    print("   2: Ground (灰色)")
    print("   3: Tree (深绿)")
    print("   4: Water (蓝色)")
    print("   5: Building (红色)")
    print("   6: Playground (品红)")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    process_dataset()

import os
import cv2
import numpy as np
import shutil
import random
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ================= 配置区域 =================

# 1. 多输入源配置 (路径 + 后缀)
# 格式: {"root": "数据集路径", "suffix": "_后缀名"}
INPUT_CONFIGS = [
    {
        "root": "/home/user/Gen/dataset_Gen_nofakechange_noFlux_V2",
        "suffix": "_nofakechange_noFlux_V2"  # 例如: image.png -> image_srcA.png
    },
    {
        "root": "/home/user/Gen/dataset_Gen_nofakechange_noFlux",
        "suffix": "_nofakechange_noFlux_V1"  # 例如: image.png -> image_srcB.png
    }
]

# 2. 输出路径
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/HRSCD_V9"

# 3. 数据集划分策略
FIXED_TRAIN_COUNT = 20000  # 🔥 固定 Train 的数量
# 剩余的数据将按此比例分配给 Val 和 Test (例如 0.5, 0.5 表示剩余的一半一半)
REMAINDER_SPLIT_RATIO = (0.5, 0.5) 

# 4. 其他参数
TARGET_HW = (512, 512) 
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
    colors_rgb = {
        0: [0, 0, 0],       1: [255, 0, 0],     2: [255, 255, 0],
        3: [34, 139, 34],   4: [0, 255, 255],   5: [0, 0, 255]
    }
    for cls_id, rgb in colors_rgb.items():
        palette[cls_id] = rgb[::-1] 
    return palette

def apply_colorize(mask, palette):
    return palette[mask]

# ================= 映射逻辑 (To HRSCD) =================

def get_lut_flair_to_hrscd():
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        1: 1, 2: 1, 3: 1, 13: 1, 18: 1, # Artificial
        4: 2, 9: 2, 10: 2, 11: 2, 12: 2, 15: 2, # Agri
        6: 3, 7: 3, 8: 3, 17: 3, # Forest
        14: 4, 16: 4, # Wetland
        5: 5, # Water
        19: 0 # No Info
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def get_lut_oem_to_hrscd():
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0, 3: 1, 4: 1, 8: 1, 1: 2, 2: 2, 7: 2, 5: 3, 6: 5
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def dataset_type_get(original_filename):
    # 即使加了后缀，只要原文件名开头没变，逻辑依然有效
    filename = os.path.basename(original_filename).lower()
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
    # 🔥 参数解包变化：接收具体的源路径和新文件名
    (source_root, original_filename, new_filename, out_dirs, lut_flair, lut_oem, palette, target_hw) = args

    # 1. 路径构建 (基于源路径)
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
    
    if l1 is None or l2 is None: return False
    
    # Resize
    if l1.shape[:2] != target_hw:
        l1 = cv2.resize(l1, target_hw, interpolation=cv2.INTER_NEAREST)
    if l2.shape[:2] != target_hw:
        l2 = cv2.resize(l2, target_hw, interpolation=cv2.INTER_NEAREST)

    # 4. 语义映射 (To HRSCD)
    dtype = dataset_type_get(original_filename)
    current_lut = lut_flair if dtype == 'flair' else lut_oem
    l1_new = apply_mapping(l1, current_lut)
    l2_new = apply_mapping(l2, current_lut)

    # 5. 生成最终变化掩膜
    is_diff = (l1_new != l2_new)
    is_valid = (l1_new > 0) & (l2_new > 0) 
    final_change_mask_bool = is_diff & is_valid
    final_change_map = final_change_mask_bool.astype(np.uint8)

    # 6. 准备保存 (使用 new_filename)
    try:
        cv2.imwrite(os.path.join(out_dirs['label1'], new_filename), l1_new)
        cv2.imwrite(os.path.join(out_dirs['label2'], new_filename), l2_new)
        cv2.imwrite(os.path.join(out_dirs['change'], new_filename), final_change_map)
        
        if os.path.getsize(p_i1) > 0:
            shutil.copy2(p_i1, os.path.join(out_dirs['t1'], new_filename))
            shutil.copy2(p_i2, os.path.join(out_dirs['t2'], new_filename))

        # 8. 可视化
        vis_l1 = apply_colorize(l1_new, palette)
        vis_l2 = apply_colorize(l2_new, palette)
        cv2.imwrite(os.path.join(out_dirs['vis_l1'], new_filename), vis_l1)
        cv2.imwrite(os.path.join(out_dirs['vis_l2'], new_filename), vis_l2)
        
        vis_ch_color = cv2.cvtColor(final_change_map * 255, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(out_dirs['vis_ch'], new_filename), vis_ch_color)
        
        return True
    except Exception as e:
        print(f"Error processing {original_filename} from {source_root}: {e}")
        return False

# ================= 主程序 =================

def process_dataset():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    palette = get_palette()
    lut_flair = get_lut_flair_to_hrscd()
    lut_oem = get_lut_oem_to_hrscd()

    # 1. 收集所有文件任务
    all_file_tasks = [] # 存储元组: (source_root, original_filename, new_filename)
    
    print(f"🚀 开始扫描输入源...")
    
    for config in INPUT_CONFIGS:
        src_root = config['root']
        suffix = config['suffix']
        label1_dir = os.path.join(src_root, 'label1')
        
        if not os.path.exists(label1_dir):
            print(f"⚠️ 跳过不存在的路径: {label1_dir}")
            continue
            
        files = [f for f in os.listdir(label1_dir) if f.endswith(('.png', '.jpg', '.tif'))]
        print(f"   -> 发现 {len(files)} 个文件在: {src_root} (后缀: {suffix})")
        
        for f in files:
            name, ext = os.path.splitext(f)
            new_name = f"{name}{suffix}{ext}" # 构造带后缀的新文件名
            all_file_tasks.append({
                "source_root": src_root,
                "original_filename": f,
                "new_filename": new_name
            })

    total_files = len(all_file_tasks)
    print(f"📊 总计收集到 {total_files} 个文件。")
    
    if total_files == 0:
        print("❌ 没有找到任何文件，退出。")
        return

    # 2. 随机打乱
    random.shuffle(all_file_tasks)

    # 3. 按数量划分 (Fixed Train Count)
    train_count = min(FIXED_TRAIN_COUNT, total_files)
    remainder_count = total_files - train_count
    
    files_train = all_file_tasks[:train_count]
    files_remainder = all_file_tasks[train_count:]
    
    # 划分剩余部分给 Val 和 Test
    val_count = int(remainder_count * (REMAINDER_SPLIT_RATIO[0] / sum(REMAINDER_SPLIT_RATIO)))
    # 剩下的全给 test，防止舍入误差丢数据
    
    files_val = files_remainder[:val_count]
    files_test = files_remainder[val_count:]

    splits = {
        'train': files_train, 
        'val': files_val,
        'test': files_test
    }

    print(f"\n✂️ 数据集划分结果:")
    print(f"   - Train: {len(files_train)} (Fixed Target: {FIXED_TRAIN_COUNT})")
    print(f"   - Val:   {len(files_val)}")
    print(f"   - Test:  {len(files_test)}")
    print(f"   - Total: {len(files_train) + len(files_val) + len(files_test)}")

    # 4. 执行处理
    print(f"\n🚀 启动多进程处理 | Workers: {NUM_WORKERS}")
    
    for split_name, split_tasks_data in splits.items():
        if len(split_tasks_data) == 0: continue

        print(f"\n📂 处理集: {split_name} ({len(split_tasks_data)})")
        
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
            print(f"   ↳ {split_name} 完成: 有效 {valid_count} / {len(worker_args)}")

    print(f"\n✅ 全部处理完毕！输出目录: {OUTPUT_ROOT}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    process_dataset()

import os
import cv2
import numpy as np
import shutil
import random
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ================= 配置区域 =================

# FSC 数据路径
INPUT_ROOT = "/home/user/Gen/data_Gen_FSC"

# 输出路径
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/data_Gen_FSC_SECOND_Ours"

# 比例配置
SPLIT_RATIO = (1.0, 0.1, 0.1)  # train包含所有图片，val和test也有随机图片
RANDOM_SEED = 42
NUM_WORKERS = 16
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

# ================= FSC 到 SECOND 映射逻辑 =================

def get_lut_fsc_to_second():
    """
    FSC 类别映射到 SECOND 数据集标注
    FSC 类别结构参考 FLAIR 数据集
    """
    lut = np.zeros(256, dtype=np.uint8)
    
    # FSC/FLAIR 类别到 SECOND 类别的映射
    mapping = {
        # 背景 -> Non-change
        0: 0,   # background -> Non-change
        19: 0,  # other -> Non-change
        
        # 建筑物 -> Building
        1: 5,   # building -> Building
        
        # 裸地/土壤 -> Ground
        2: 2,   # pervious surface -> Ground
        3: 2,   # road -> Ground
        4: 2,   # bare soil -> Ground
        12: 2,  # plowed land -> Ground
        
        # 水体 -> Water
        5: 4,   # water -> Water
        13: 4,  # swimming pool -> Water
        
        # 树木 -> Tree
        6: 3,   # coniferous trees -> Tree
        7: 3,   # deciduous trees -> Tree
        8: 3,   # brushwood -> Tree
        17: 3,  # lignous -> Tree
        
        # 低矮植被 -> Low vegetation
        9: 1,   # vineyard -> Low vegetation
        10: 1,  # grass -> Low vegetation
        11: 1,  # agricultural vegetation -> Low vegetation
        15: 1,  # cut -> Low vegetation
        16: 1,  # mixed -> Low vegetation
        18: 1,  # greenhouse -> Low vegetation
        
        # 雪 -> Non-change (SECOND 无雪类别)
        14: 0,  # snow -> Non-change
    }
    
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def apply_mapping(label_img, lut):
    """应用类别映射"""
    if len(label_img.shape) == 3:
        label_img = label_img[:, :, 0]
    return cv2.LUT(label_img, lut)

def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)

# ================= 核心处理逻辑 =================

def process_single_file(args):
    """
    处理单个文件：
    - 读取 FSC 数据
    - 映射到 SECOND 类别
    - 生成变化图（灰度0-1）
    - 保存结果
    """
    (filename, input_dirs, out_dirs, lut_fsc, palette) = args

    # --- 1. 路径构建 ---
    p_t1 = os.path.join(input_dirs['t1'], filename)
    p_t2 = os.path.join(input_dirs['t2'], filename)
    p_l1 = os.path.join(input_dirs['label1'], filename)
    p_l2 = os.path.join(input_dirs['label2'], filename)
    
    # --- 2. 基础读取与尺寸检查 ---
    if not (os.path.exists(p_t1) and os.path.exists(p_t2) and 
            os.path.exists(p_l1) and os.path.exists(p_l2)):
        return 0

    t1 = cv2.imread(p_t1)
    t2 = cv2.imread(p_t2)
    l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
    l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)

    if t1 is None or t2 is None or l1 is None or l2 is None: 
        return 0
    
    # 🔥 严格尺寸检查 (Target HW)
    if t1.shape[:2] != TARGET_HW or t2.shape[:2] != TARGET_HW: 
        return 0
    if l1.shape[:2] != TARGET_HW or l2.shape[:2] != TARGET_HW: 
        return 0

    # --- 3. 语义映射 (FSC → SECOND) ---
    l1_second = apply_mapping(l1, lut_fsc)
    l2_second = apply_mapping(l2, lut_fsc)

    # ================= 4. 生成变化图 (灰度0-1) =================
    
    # A. 基础语义变化
    is_diff = (l1_second != l2_second)
    is_valid = (l1_second > 0) & (l2_second > 0)
    
    # 只考虑语义不同的有效区域
    mask_diff_semantic = is_diff & is_valid
    
    # B. 生成灰度0-1的变化图
    final_change_map = mask_diff_semantic.astype(np.uint8)  # 0-1 灰度图

    # C. 过滤 Label (只保留变化区域的标签)
    l1_final = l1_second * final_change_map
    l2_final = l2_second * final_change_map

    # ================= 5. 黑边处理 =================
    
    # 识别 T1 的有效区域 (非纯黑区域)
    valid_mask = np.any(t1 > 0, axis=-1).astype(np.uint8)
    
    # 强制清洗所有输出 (将 T1 为黑的地方，T2/Label/Change 全部置为 0)
    l1_final = l1_final * valid_mask
    l2_final = l2_final * valid_mask
    final_change_map = final_change_map * valid_mask
    
    # 清洗 T2 图片 (防止模型在 T1 缺失的地方生成内容)
    t2_masked = cv2.bitwise_and(t2, t2, mask=valid_mask)

    # ================= 6. 保存 =================
    try:
        # 保存映射后的标签
        cv2.imwrite(os.path.join(out_dirs['label1'], filename), l1_final)
        cv2.imwrite(os.path.join(out_dirs['label2'], filename), l2_final)
        
        # 保存变化图 (灰度0-1)
        cv2.imwrite(os.path.join(out_dirs['change'], filename), final_change_map)
        
        # 保存图像
        cv2.imwrite(os.path.join(out_dirs['t1'], filename), t1)
        cv2.imwrite(os.path.join(out_dirs['t2'], filename), t2_masked)

        # 可视化
        vis_l1 = apply_colorize(l1_final, palette)
        vis_l2 = apply_colorize(l2_final, palette)
        cv2.imwrite(os.path.join(out_dirs['vis_l1'], filename), vis_l1)
        cv2.imwrite(os.path.join(out_dirs['vis_l2'], filename), vis_l2)
        
        # 变化图可视化
        vis_ch_color = cv2.cvtColor(final_change_map * 255, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(out_dirs['vis_ch'], filename), vis_ch_color)
        
        return 1
    except Exception as e:
        print(f"Error saving {filename}: {e}")
        return 0

# ================= 主程序 =================

def process_dataset():
    """主处理函数"""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # 准备 LUT 和调色板
    lut_fsc = get_lut_fsc_to_second()
    palette = get_palette()
    
    # 输入目录结构
    input_dirs = {
        't1': os.path.join(INPUT_ROOT, 't1'),
        't2': os.path.join(INPUT_ROOT, 't2'),
        'label1': os.path.join(INPUT_ROOT, 'label1'),
        'label2': os.path.join(INPUT_ROOT, 'label2')
    }
    
    # 检查输入目录是否存在
    for dir_name, dir_path in input_dirs.items():
        if not os.path.exists(dir_path):
            print(f"❌ 输入目录不存在: {dir_path}")
            return
    
    # 输出目录结构
    out_dirs = {}
    for split in ['train', 'val', 'test']:
        out_dirs[split] = {
            't1': os.path.join(OUTPUT_ROOT, split, 't1'),
            't2': os.path.join(OUTPUT_ROOT, split, 't2'),
            'label1': os.path.join(OUTPUT_ROOT, split, 'label1'),
            'label2': os.path.join(OUTPUT_ROOT, split, 'label2'),
            'change': os.path.join(OUTPUT_ROOT, split, 'change'),
            'vis_l1': os.path.join(OUTPUT_ROOT, split, 'vis_l1'),
            'vis_l2': os.path.join(OUTPUT_ROOT, split, 'vis_l2'),
            'vis_ch': os.path.join(OUTPUT_ROOT, split, 'vis_ch')
        }
        
        # 创建所有输出目录
        for dir_path in out_dirs[split].values():
            ensure_dir(dir_path)
    
    # 获取所有文件
    all_files = []
    for filename in os.listdir(input_dirs['t1']):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
            all_files.append(filename)
    
    print(f"📂 找到 {len(all_files)} 个文件")
    
    # 随机打乱并分割
    random.shuffle(all_files)
    
    # train包含所有图片，val和test也有随机图片
    total_files = len(all_files)
    val_count = max(1, int(total_files * SPLIT_RATIO[1]))  # 至少1个文件
    test_count = max(1, int(total_files * SPLIT_RATIO[2]))  # 至少1个文件
    
    # 确保val和test有足够的文件，但不超过总数
    val_count = min(val_count, total_files // 3)
    test_count = min(test_count, total_files // 3)
    
    # 分配文件：train包含所有文件，val和test有随机选择的文件
    train_files = all_files.copy()  # train包含所有文件
    
    # 从所有文件中随机选择val和test文件（这些文件也会在train中）
    val_files = random.sample(all_files, min(val_count, total_files))
    test_files = random.sample([f for f in all_files if f not in val_files], 
                              min(test_count, total_files - len(val_files)))
    
    print(f"📊 数据集分割: train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")
    print("💡 注意：train包含所有图片，val和test包含随机选择的图片用于验证和测试")
    print(f"💡 重叠情况：val中有{len(val_files)}个文件，test中有{len(test_files)}个文件，这些文件也会在train中")
    
    # 处理每个分割
    for split_name, file_list in [('train', train_files), ('val', val_files), ('test', test_files)]:
        if not file_list:
            # 如果某个分割没有文件，创建空目录
            for dir_path in out_dirs[split_name].values():
                ensure_dir(dir_path)
            print(f"💡 {split_name} 分割为空，创建空目录")
            continue
            
        print(f"\n🔄 处理 {split_name} 分割 ({len(file_list)} 个文件)...")
        
        # 准备参数
        args_list = []
        for filename in file_list:
            args_list.append((filename, input_dirs, out_dirs[split_name], lut_fsc, palette))
        
        # 多进程处理
        success_count = 0
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            results = list(tqdm(executor.map(process_single_file, args_list), 
                              total=len(args_list), desc=f"处理 {split_name}"))
            success_count = sum(results)
        
        print(f"✅ {split_name} 完成: {success_count}/{len(file_list)} 成功")
        
        # 如果是val或test分割，显示凑数提示
        if split_name in ['val', 'test']:
            print(f"💡 {split_name} 分割为凑数文件，实际训练请使用train分割")

if __name__ == "__main__":
    process_dataset()
    print("\n🎉 FSC 到 SECOND 映射处理完成！")
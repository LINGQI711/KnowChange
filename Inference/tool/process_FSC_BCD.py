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
OUTPUT_ROOT = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/data_Gen_FSC_BCD"

# 比例配置
SPLIT_RATIO = (1.0, 0.1, 0.1)  # train包含所有图片，val和test也有随机图片
RANDOM_SEED = 42
NUM_WORKERS = 16
TARGET_HW = (512, 512) # 强制尺寸，不符合直接剔除
BUILDING_ID = 1  # FSC数据集中建筑物的ID

# ================= BCD格式处理逻辑 =================

def get_building_change_mask(label1, label2):
    """
    生成建筑物变化掩码（0-255）
    - 0: 无变化（非建筑物区域或建筑物不变区域）
    - 255: 建筑物变化（新建或拆除）
    """
    if len(label1.shape) == 3:
        label1 = label1[:, :, 0]
    if len(label2.shape) == 3:
        label2 = label2[:, :, 0]
    
    # 只关注建筑物类别
    building_mask1 = (label1 == BUILDING_ID).astype(np.uint8)
    building_mask2 = (label2 == BUILDING_ID).astype(np.uint8)
    
    change_mask = np.zeros_like(label1, dtype=np.uint8)
    
    # 只标记建筑物变化的区域为255，其他区域（包括非建筑物区域和建筑物不变区域）都为0
    building_changes = (building_mask1 != building_mask2) & ((building_mask1 == 1) | (building_mask2 == 1))
    change_mask[building_changes] = 255
    
    return change_mask

def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)

# ================= 核心处理逻辑 =================

def process_single_file(args):
    """
    处理单个文件：
    - 读取FSC数据
    - 生成建筑物变化标签（0-255）
    - 保存BCD格式
    """
    (filename, input_dirs, out_dirs) = args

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

    # ================= 3. 生成建筑物变化标签 =================
    
    # 生成建筑物变化掩码（0-255）
    building_change_mask = get_building_change_mask(l1, l2)
    
    # ================= 4. 黑边处理 =================
    
    # 识别 T1 的有效区域 (非纯黑区域)
    valid_mask = np.any(t1 > 0, axis=-1).astype(np.uint8)
    
    # 强制清洗所有输出 (将 T1 为黑的地方，T2/Label 全部置为 0)
    building_change_mask = building_change_mask * valid_mask
    
    # 清洗 T2 图片 (防止模型在 T1 缺失的地方生成内容)
    t2_masked = cv2.bitwise_and(t2, t2, mask=valid_mask)

    # ================= 5. 保存BCD格式 =================
    try:
        # 保存A时期图像（T1）
        cv2.imwrite(os.path.join(out_dirs['A'], filename), t1)
        
        # 保存B时期图像（T2）
        cv2.imwrite(os.path.join(out_dirs['B'], filename), t2_masked)
        
        # 保存建筑物变化标签（0-255）
        cv2.imwrite(os.path.join(out_dirs['label'], filename), building_change_mask)
        
        return 1
    except Exception as e:
        print(f"Error saving {filename}: {e}")
        return 0

# ================= 生成txt文件 =================

def generate_txt_files(out_dirs, train_files, val_files, test_files):
    """生成train.txt, val.txt, test.txt文件，放在list文件夹"""
    
    # 写文件名（包含.png扩展名）
    def write_txt_file(filepath, filenames):
        with open(filepath, 'w') as f:
            for filename in filenames:
                # 确保文件名有.png扩展名
                if not filename.lower().endswith('.png'):
                    filename = os.path.splitext(filename)[0] + '.png'
                f.write(f"{filename}\n")
    
    # 生成train.txt（包含所有文件）
    train_txt_path = os.path.join(out_dirs['list'], 'train.txt')
    write_txt_file(train_txt_path, train_files)
    
    # 生成val.txt（凑数文件）
    val_txt_path = os.path.join(out_dirs['list'], 'val.txt')
    write_txt_file(val_txt_path, val_files)
    
    # 生成test.txt（凑数文件）
    test_txt_path = os.path.join(out_dirs['list'], 'test.txt')
    write_txt_file(test_txt_path, test_files)
    
    print(f"📝 生成txt文件: train.txt ({len(train_files)}), val.txt ({len(val_files)}), test.txt ({len(test_files)})")
    print(f"💡 txt文件保存在: {out_dirs['list']}")
    print("💡 txt文件中的文件名包含.png扩展名")

# ================= 主程序 =================

def process_dataset():
    """主处理函数"""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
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
    
    # 输出目录结构（BCD格式）- A、B、label、list四个文件夹
    out_dirs = {
        'A': os.path.join(OUTPUT_ROOT, 'A'),      # A时期图像
        'B': os.path.join(OUTPUT_ROOT, 'B'),      # B时期图像
        'label': os.path.join(OUTPUT_ROOT, 'label'),  # 建筑物变化标签
        'list': os.path.join(OUTPUT_ROOT, 'list')     # 存放txt文件
    }
    
    # 创建所有输出目录
    for dir_path in out_dirs.values():
        ensure_dir(dir_path)
    
    # 获取所有文件，并检查文件完整性
    all_files = []
    for filename in os.listdir(input_dirs['t1']):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
            # 检查所有必需的文件是否存在
            p_t1 = os.path.join(input_dirs['t1'], filename)
            p_t2 = os.path.join(input_dirs['t2'], filename)
            p_l1 = os.path.join(input_dirs['label1'], filename)
            p_l2 = os.path.join(input_dirs['label2'], filename)
            
            if (os.path.exists(p_t1) and os.path.exists(p_t2) and 
                os.path.exists(p_l1) and os.path.exists(p_l2)):
                all_files.append(filename)
            else:
                print(f"⚠️ 文件不完整，跳过: {filename}")
    
    print(f"📂 找到 {len(all_files)} 个完整文件")
    
    # train包含所有图片，val和test也有随机图片
    random.shuffle(all_files)
    
    # 计算val和test需要的文件数量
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
    
    # 验证文件完整性
    print("🔍 验证文件完整性...")
    missing_files = []
    
    # 检查所有文件是否都能在输入目录中找到
    for filename in all_files:
        p_t1 = os.path.join(input_dirs['t1'], filename)
        p_t2 = os.path.join(input_dirs['t2'], filename)
        p_l1 = os.path.join(input_dirs['label1'], filename)
        p_l2 = os.path.join(input_dirs['label2'], filename)
        
        if not (os.path.exists(p_t1) and os.path.exists(p_t2) and 
                os.path.exists(p_l1) and os.path.exists(p_l2)):
            missing_files.append(filename)
    
    if missing_files:
        print(f"❌ 发现 {len(missing_files)} 个文件不完整:")
        for f in missing_files[:5]:  # 只显示前5个
            print(f"  - {f}")
        if len(missing_files) > 5:
            print(f"  ... 还有 {len(missing_files) - 5} 个文件")
        
        # 从不完整的文件中移除
        all_files = [f for f in all_files if f not in missing_files]
        train_files = [f for f in train_files if f not in missing_files]
        val_files = [f for f in val_files if f not in missing_files]
        test_files = [f for f in test_files if f not in missing_files]
        
        print(f"✅ 清理后剩余 {len(all_files)} 个完整文件")
    else:
        print("✅ 所有文件完整")
    
    print(f"📊 数据集分割: train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")
    print("💡 注意：train包含所有图片，val和test包含随机选择的图片用于验证和测试")
    print(f"💡 重叠情况：val中有{len(val_files)}个文件，test中有{len(test_files)}个文件，这些文件也会在train中")
    
    # 处理所有文件（不分分割，都放在同一目录下）
    print(f"\n🔄 处理所有文件 ({len(all_files)} 个文件)...")
    
    # 准备参数
    args_list = []
    for filename in all_files:
        args_list.append((filename, input_dirs, out_dirs))
    
    # 多进程处理
    success_count = 0
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_single_file, args_list), 
                          total=len(args_list), desc="处理所有文件"))
        success_count = sum(results)
    
    print(f"✅ 所有文件处理完成: {success_count}/{len(all_files)} 成功")
    
    # 最终检查：确保A文件夹中的文件与list中的文件名一致
    print("🔍 最终检查：验证A文件夹与list文件的一致性...")
    
    # 获取A文件夹中的所有文件（带扩展名）
    a_files_with_ext = set([f for f in os.listdir(out_dirs['A']) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))])
    
    # 检查train.txt中的文件是否都在A文件夹中
    train_txt_path = os.path.join(out_dirs['list'], 'train.txt')
    if os.path.exists(train_txt_path):
        with open(train_txt_path, 'r') as f:
            train_names = set([line.strip() for line in f if line.strip()])
        
        missing_in_a = train_names - a_files_with_ext
        if missing_in_a:
            print(f"⚠️ train.txt中有 {len(missing_in_a)} 个文件在A文件夹中不存在:")
            for f in list(missing_in_a)[:3]:
                print(f"  - {f} (在A文件夹中找不到)")
        else:
            print("✅ train.txt与A文件夹文件一致")
            
        # 额外检查：A文件夹中有但train.txt中没有的文件
        extra_in_a = a_files_with_ext - train_names
        if extra_in_a:
            print(f"💡 A文件夹中有 {len(extra_in_a)} 个文件不在train.txt中:")
            for f in list(extra_in_a)[:3]:
                print(f"  - {f}")
    
    # 检查val.txt和test.txt
    for txt_name in ['val.txt', 'test.txt']:
        txt_path = os.path.join(out_dirs['list'], txt_name)
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                txt_names = set([line.strip() for line in f if line.strip()])
            
            missing_in_a = txt_names - a_files_with_ext
            if missing_in_a:
                print(f"⚠️ {txt_name}中有 {len(missing_in_a)} 个文件在A文件夹中不存在:")
                for f in list(missing_in_a)[:3]:
                    print(f"  - {f} (在A文件夹中找不到)")
            else:
                print(f"✅ {txt_name}与A文件夹文件一致")
                
            # 检查val/test文件是否都在train.txt中
            if os.path.exists(train_txt_path):
                with open(train_txt_path, 'r') as f:
                    train_names = set([line.strip() for line in f if line.strip()])
                
                not_in_train = txt_names - train_names
                if not_in_train:
                    print(f"💡 {txt_name}中有 {len(not_in_train)} 个文件不在train.txt中:")
                    for f in list(not_in_train)[:3]:
                        print(f"  - {f}")
                else:
                    print(f"💡 {txt_name}中的所有文件都在train.txt中")
    
    # 生成txt文件（在label目录下）
    print(f"\n📝 生成txt文件...")
    generate_txt_files(out_dirs, train_files, val_files, test_files)

if __name__ == "__main__":
    process_dataset()
    print("\n🎉 FSC 到 BCD 格式处理完成！")
    print("📁 输出目录结构:")
    print(f"  {OUTPUT_ROOT}/")
    print("  ├── A/              # A时期图像（所有文件）")
    print("  ├── B/              # B时期图像（所有文件）") 
    print("  ├── label/          # 建筑物变化标签 (0-255)")
    print("  │   └── *.png       # 所有标签文件")
    print("  └── list/           # 存放txt文件")
    print("      ├── train.txt   # 训练集文件列表（所有文件）")
    print("      ├── val.txt     # 验证集文件列表（凑数文件）")
    print("      └── test.txt    # 测试集文件列表（凑数文件）")
    print("\n💡 数据已保存到 ChangeFormer 数据目录，可用于建筑物变化检测训练")
    print("💡 train.txt包含所有文件，val.txt和test.txt用于验证和测试")
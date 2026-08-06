import os
import cv2
import numpy as np
import shutil
import random
from tqdm import tqdm

# ================= 配置区域 =================

# 输入根目录
INPUT_ROOT = "/home/qiyaoyi/qyy/qyy/Gen/dataset_GenV2"

# 输出根目录
OUTPUT_ROOT = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab2/Change3D/datas/VLMV2"

# 数据集划分比例 (Train, Val, Test)
# 请确保加起来近似为 1.0
SPLIT_RATIO = (0.8, 0.1, 0.1)

# 随机种子 (保证每次运行划分结果一致)
RANDOM_SEED = 42

# ================= 映射逻辑 (保持不变) =================

def get_lut_flair_to_second():
    """Flair (0-19) -> SECOND (0-6)"""
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0, 1: 5, 2: 2, 3: 2, 4: 2, 5: 4, 6: 3, 7: 3, 8: 1, 9: 1,
        10: 1, 11: 1, 12: 2, 13: 4, 14: 0, 15: 1, 16: 1, 17: 3, 18: 5, 19: 0
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

def get_lut_oem_to_second():
    """OpenEarthMap (0-9) -> SECOND (0-6)"""
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        0: 0, 1: 2, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 1, 8: 5, 9: 0
    }
    for src, dst in mapping.items():
        lut[src] = dst
    return lut

# ================= 辅助函数 =================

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

# ================= 主程序 =================

def process_dataset():
    # 设置随机种子
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # 1. 准备输入路径
    input_dirs = {
        'img1': os.path.join(INPUT_ROOT, 'img1'),
        'img2': os.path.join(INPUT_ROOT, 'img2'),
        'label1': os.path.join(INPUT_ROOT, 'label1'),
        'label2': os.path.join(INPUT_ROOT, 'label2')
    }
    
    if not os.path.exists(input_dirs['label1']):
        print(f"❌ 错误: 输入目录不存在 {input_dirs['label1']}")
        return

    # 2. 获取所有文件并打乱
    files = [f for f in os.listdir(input_dirs['label1']) if f.endswith(('.png', '.jpg', '.tif'))]
    total_files = len(files)
    
    if total_files == 0:
        print("❌ 未找到任何文件")
        return

    print(f"📦 找到总样本数: {total_files}，正在打乱并划分...")
    random.shuffle(files) # 原地打乱

    # 3. 计算划分索引
    n_train = int(total_files * SPLIT_RATIO[0])
    n_val = int(total_files * SPLIT_RATIO[1])
    # 剩下的全给 test，避免因取整导致丢失文件
    
    splits = {
        'train': files[:n_train],
        'val': files[n_train : n_train + n_val],
        'test': files[n_train + n_val :]
    }

    print(f"📊 划分详情: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")

    # 4. 准备 LUT
    lut_flair = get_lut_flair_to_second()
    lut_oem = get_lut_oem_to_second()

    # 5. 遍历每个 Split 进行处理
    for split_name, split_files in splits.items():
        if len(split_files) == 0:
            continue

        print(f"\n🚀 正在处理集: {split_name} ...")
        
        # 定义该 split 的输出路径
        base_out = os.path.join(OUTPUT_ROOT, split_name)
        out_dirs = {
            't1': os.path.join(base_out, 't1'),
            't2': os.path.join(base_out, 't2'),
            'label1': os.path.join(base_out, 'label1'),
            'label2': os.path.join(base_out, 'label2'),
            'change': os.path.join(base_out, 'change')
        }
        
        # 创建目录
        for d in out_dirs.values():
            ensure_dir(d)

        # 处理文件
        for filename in tqdm(split_files):
            # 构建源文件路径
            p_l1 = os.path.join(input_dirs['label1'], filename)
            p_l2 = os.path.join(input_dirs['label2'], filename)
            p_i1 = os.path.join(input_dirs['img1'], filename)
            p_i2 = os.path.join(input_dirs['img2'], filename)

            # 检查完整性
            if not (os.path.exists(p_l2) and os.path.exists(p_i1) and os.path.exists(p_i2)):
                continue

            # 读取标签
            l1 = cv2.imread(p_l1, cv2.IMREAD_UNCHANGED)
            l2 = cv2.imread(p_l2, cv2.IMREAD_UNCHANGED)

            if l1 is None or l2 is None:
                continue

            # --- 核心处理逻辑 ---

            # A. 语义映射
            dtype = dataset_type_get(filename)
            current_lut = lut_flair if dtype == 'flair' else lut_oem
            
            l1_new = apply_mapping(l1, current_lut)
            l2_new = apply_mapping(l2, current_lut)

            # B. 生成 Change Map (二值化: 变化=1, 不变=0)
            change_map = np.zeros_like(l1_new, dtype=np.uint8)
            change_map[l1_new != l2_new] = 1 

            # --- 保存文件 ---
            # 1. 保存语义标签
            cv2.imwrite(os.path.join(out_dirs['label1'], filename), l1_new)
            cv2.imwrite(os.path.join(out_dirs['label2'], filename), l2_new)

            # 2. 保存变化标签
            cv2.imwrite(os.path.join(out_dirs['change'], filename), change_map)

            # 3. 复制原始图片
            shutil.copy2(p_i1, os.path.join(out_dirs['t1'], filename))
            shutil.copy2(p_i2, os.path.join(out_dirs['t2'], filename))

    print(f"\n✅ 全部处理完毕！数据已保存至: {OUTPUT_ROOT}")
    print(f"   结构示例: {OUTPUT_ROOT}/train/change/...")

if __name__ == "__main__":
    process_dataset()

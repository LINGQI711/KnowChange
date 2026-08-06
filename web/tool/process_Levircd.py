import os
import random
import numpy as np
from glob import glob
from tqdm import tqdm
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

# ================= 配置区域 =================

# 1. 源数据路径
SOURCE_ROOT = "/home/qiyaoyi/qyy/qyy/Gen/dataset_GenV4"
SRC_IMG1 = os.path.join(SOURCE_ROOT, "img1")             
SRC_IMG2 = os.path.join(SOURCE_ROOT, "img2")             
SRC_LABEL = os.path.join(SOURCE_ROOT, "change_building") 

# 2. 目标输出路径
TARGET_ROOT = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V4"

TARGET_DIRS = {
    "A": os.path.join(TARGET_ROOT, "A"),
    "B": os.path.join(TARGET_ROOT, "B"),
    "label": os.path.join(TARGET_ROOT, "label"),
    "list": os.path.join(TARGET_ROOT, "list")
}

# 3. 限制参数
TARGET_SIZE = (512, 512)
TRAIN_RATIO = 0.85
VAL_RATIO = 0.05
NUM_WORKERS = 8 # 自动使用所有可用CPU核心

# ===========================================

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def process_single_entry(fname):
    """
    单个文件的处理函数，设计为独立运行以便并行化。
    返回: fname (成功) 或 None (失败)
    """
    # 构建源路径
    src_a = os.path.join(SRC_IMG1, fname)
    src_b = os.path.join(SRC_IMG2, fname)
    src_lbl = os.path.join(SRC_LABEL, fname)
    
    # 快速检查文件存在性
    if not (os.path.exists(src_a) and os.path.exists(src_b) and os.path.exists(src_lbl)):
        return None

    # 构建目标路径
    dst_a = os.path.join(TARGET_DIRS["A"], fname)
    dst_b = os.path.join(TARGET_DIRS["B"], fname)
    dst_lbl = os.path.join(TARGET_DIRS["label"], fname)

    try:
        # --- 处理 A ---
        with Image.open(src_a) as img_a:
            if img_a.size != TARGET_SIZE: return None
            img_a = img_a.convert('RGB')
            # compress_level=1: 压缩最少，速度最快
            img_a.save(dst_a, optimize=False, compress_level=1)

        # --- 处理 B ---
        with Image.open(src_b) as img_b:
            if img_b.size != TARGET_SIZE: 
                if os.path.exists(dst_a): os.remove(dst_a)
                return None
            img_b = img_b.convert('RGB')
            img_b.save(dst_b, optimize=False, compress_level=1)

        # --- 处理 Label ---
        with Image.open(src_lbl) as img_lbl:
            if img_lbl.size != TARGET_SIZE:
                if os.path.exists(dst_a): os.remove(dst_a)
                if os.path.exists(dst_b): os.remove(dst_b)
                return None
            
            # 转灰度并转 numpy
            img_lbl = img_lbl.convert('L')
            np_lbl = np.array(img_lbl)

            # 数值处理: 0/1 -> 0/255
            if np_lbl.max() <= 1:
                np_lbl = np_lbl * 255
            
            # 严格二值化 (Threshold at 127)
            np_lbl = np.where(np_lbl > 127, 255, 0).astype(np.uint8)
            
            # 保存
            Image.fromarray(np_lbl).save(dst_lbl, optimize=False, compress_level=1)
            
        return fname

    except Exception:
        # 发生任何错误（如坏文件、一维数组），回滚已保存的文件
        if os.path.exists(dst_a): os.remove(dst_a)
        if os.path.exists(dst_b): os.remove(dst_b)
        if os.path.exists(dst_lbl): os.remove(dst_lbl)
        return None

def main():
    # 1. 创建目录
    print(f"创建目标文件夹... (使用 {NUM_WORKERS} 个CPU核心加速)")
    for key, path in TARGET_DIRS.items():
        ensure_dir(path)

    # 2. 获取文件列表
    valid_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp']
    label_files = []
    print("正在扫描文件列表...")
    for ext in valid_extensions:
        label_files.extend(glob(os.path.join(SRC_LABEL, ext)))
    
    filenames = [os.path.basename(f) for f in label_files]
    
    success_list = []
    
    # 3. 多进程并行处理
    print(f"开始并行处理 {len(filenames)} 张图片...")
    
    # 使用 ProcessPoolExecutor 进行并行
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        # 使用 tqdm 显示进度条
        results = list(tqdm(executor.map(process_single_entry, filenames), total=len(filenames)))

    # 过滤掉 None (处理失败的文件)
    success_list = [r for r in results if r is not None]

    print("-" * 30)
    print(f"处理完成！成功: {len(success_list)} | 失败/跳过: {len(filenames) - len(success_list)}")

    # 4. 生成 list 划分文件
    print("正在生成数据集划分 list...")
    random.seed(42)
    random.shuffle(success_list)

    total = len(success_list)
    train_end = int(total * TRAIN_RATIO)
    val_end = int(total * (TRAIN_RATIO + VAL_RATIO))

    train_list = success_list[:train_end]
    val_list = success_list[train_end:val_end]
    test_list = success_list[val_end:]
    train_val_list = train_list + val_list

    def write_list(filename, data_list):
        path = os.path.join(TARGET_DIRS["list"], filename)
        with open(path, 'w') as f:
            for item in data_list:
                f.write(item + '\n')
    
    write_list('train.txt', train_list)
    write_list('val.txt', val_list)
    write_list('test.txt', test_list)
    write_list('train_val.txt', train_val_list)

    print(f"List 生成完毕: {TARGET_DIRS['list']}")

if __name__ == "__main__":
    # Windows 下多进程必须在 if __name__ == "__main__": 下运行，Linux 建议也保留
    main()
import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

# ================= 配置区域 =================

# 你的数据集 Train 文件夹路径
DATASET_DIR = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/FSC-180K/train"
 
# 并行进程数
NUM_WORKERS = 16

# 类别定义 (0-6)
CLASSES = {
    0: "Non-change", 
    1: "Low Vegetation",
    2: "Ground",
    3: "Tree",
    4: "Water",
    5: "Building",
    6: "Playground"
}

# ================= 路径处理函数 =================

def get_output_path(dataset_path):
    clean_path = os.path.normpath(dataset_path)
    current_dir_name = os.path.basename(clean_path)      # e.g., 'train'
    parent_dir_path = os.path.dirname(clean_path)        # e.g., '.../SCD_V1'
    parent_dir_name = os.path.basename(parent_dir_path)  # e.g., 'SCD_V1'
    filename = f"Analysis_Report_MatrixNorm_{parent_dir_name}_{current_dir_name}.txt"
    full_save_path = os.path.join(parent_dir_path, filename)
    return full_save_path

# ================= 核心计算函数 =================

def compute_transition_single(args):
    (filename, label1_dir, label2_dir, num_classes) = args
    p_l1 = os.path.join(label1_dir, filename)
    p_l2 = os.path.join(label2_dir, filename)
    
    l1 = cv2.imread(p_l1, cv2.IMREAD_GRAYSCALE)
    l2 = cv2.imread(p_l2, cv2.IMREAD_GRAYSCALE)
    
    if l1 is None or l2 is None: return None

    flat_l1 = l1.flatten().astype(np.int32)
    flat_l2 = l2.flatten().astype(np.int32)
    
    mask = (flat_l1 < num_classes) & (flat_l2 < num_classes)
    flat_l1 = flat_l1[mask]
    flat_l2 = flat_l2[mask]
    
    transition_ids = flat_l1 * num_classes + flat_l2
    counts = np.bincount(transition_ids, minlength=num_classes**2)
    return counts

# ================= 主程序 =================

def analyze_dataset():
    label1_dir = os.path.join(DATASET_DIR, "label1")
    label2_dir = os.path.join(DATASET_DIR, "label2")
    
    if not os.path.exists(label1_dir) or not os.path.exists(label2_dir):
        print(f"❌ 错误: 找不到 label1 或 label2 文件夹: {DATASET_DIR}")
        return

    output_file_path = get_output_path(DATASET_DIR)
    files = [f for f in os.listdir(label1_dir) if f.endswith(('.png', '.jpg', '.tif'))]
    
    print(f"📂 正在分析数据集: {DATASET_DIR}")
    print(f"📄 共找到 {len(files)} 张图片，开始计算转移矩阵...")
    
    num_classes = len(CLASSES)
    tasks = [(f, label1_dir, label2_dir, num_classes) for f in files]
    
    total_counts = np.zeros(num_classes**2, dtype=np.int64)
    
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(
            executor.map(compute_transition_single, tasks, chunksize=max(1, len(tasks)//(NUM_WORKERS*4))),
            total=len(tasks),
            desc="Calculating"
        ))
        for res in results:
            if res is not None:
                total_counts += res
                
    # 原始混淆矩阵 (Counts)
    confusion_matrix = total_counts.reshape(num_classes, num_classes)
    total_valid_pixels = np.sum(confusion_matrix)
    
    # 1. 全局百分比矩阵 (Global %) -> 用于看数据集构成
    # 每个格子 / 总像素
    matrix_global_pct = (confusion_matrix / total_valid_pixels) * 100
    
    # 2. 行归一化矩阵 (Row %) -> 用于看转移概率
    # 每个格子 / 该行总像素 (T1该类别的总像素)
    row_sums = confusion_matrix.sum(axis=1, keepdims=True)
    # 避免除以0
    matrix_row_pct = np.divide(
        confusion_matrix, 
        row_sums, 
        out=np.zeros_like(confusion_matrix, dtype=float), 
        where=row_sums!=0
    ) * 100
    
    # ================= 列表生成 =================
    
    changes = []
    for i in range(num_classes):
        for j in range(num_classes):
            count = confusion_matrix[i, j]
            
            # 🔥 不再跳过 0->0，全部统计 🔥
            if count == 0: continue
            
            is_change = (i != j)
            
            changes.append({
                'from': CLASSES[i],
                'to': CLASSES[j],
                'count': count,
                'ratio_global': matrix_global_pct[i, j], # 占全数据集的比例
                'ratio_row': matrix_row_pct[i, j],       # 占T1该类别的比例 (转移率)
                'type': "[Change]" if is_change else "[Same]"
            })
    
    # 排序 (按全局占比降序)
    changes.sort(key=lambda x: x['count'], reverse=True)
    
    # ================= 写入报告 =================
    
    print(f"\n📝 正在生成归一化分析报告...")
    
    class_names = [f"{k}:{v}" for k, v in CLASSES.items()]
    
    with open(output_file_path, "w", encoding="utf-8") as f:
        # Header
        f.write("="*100 + "\n")
        f.write(f"变化检测数据集分析报告 (百分比归一化版)\n")
        f.write("="*100 + "\n")
        f.write(f"数据集路径: {DATASET_DIR}\n")
        f.write(f"包含图片数: {len(files)}\n")
        f.write(f"总像素数量: {total_valid_pixels:,d}\n")
        f.write("\n")
        
        # --- 1. 原始数量矩阵 ---
        f.write("【1. 原始混淆矩阵 (Pixel Counts)】 (Rows: T1 / Cols: T2)\n")
        f.write("-" * 100 + "\n")
        df_raw = pd.DataFrame(confusion_matrix, index=class_names, columns=class_names)
        pd.options.display.float_format = '{:,.0f}'.format
        f.write(df_raw.to_string())
        f.write("\n\n")
        
        # --- 2. 全局百分比矩阵 ---
        f.write("【2. 全局占比矩阵 (Global %)】 (Cell / Total Pixels)\n")
        f.write("* 反映该转移类型在整个数据集中的分布权重\n")
        f.write("-" * 100 + "\n")
        df_global = pd.DataFrame(matrix_global_pct, index=class_names, columns=class_names)
        # 设置显示精度
        pd.options.display.float_format = '{:.4f}%'.format 
        f.write(df_global.to_string())
        f.write("\n\n")
        
        # --- 3. 行归一化矩阵 ---
        f.write("【3. 转移概率矩阵 (Row Norm %)】 (Cell / Row Sum)\n")
        f.write("* 反映给定T1类别，转移到T2各类别的概率 (例如：多少比例的Building变成了Ground?)\n")
        f.write("-" * 100 + "\n")
        df_row = pd.DataFrame(matrix_row_pct, index=class_names, columns=class_names)
        pd.options.display.float_format = '{:.2f}%'.format
        f.write(df_row.to_string())
        f.write("\n\n")
        
        # --- 4. 详细排名列表 ---
        f.write("【4. 全类别转移排名列表】 (含 Non-change -> Non-change)\n")
        f.write("-" * 130 + "\n")
        f.write(f"{'类型':<10} {'从 (From)':<20} {'变成 (To)':<20} {'像素数量':<15} {'全局占比(%)':<15} {'类内转移率(%)':<15}\n")
        f.write("-" * 130 + "\n")
        
        for item in changes:
            line = (f"{item['type']:<10} "
                    f"{item['from']:<20} -> {item['to']:<20} "
                    f"{item['count']:<15,d} "
                    f"{item['ratio_global']:<15.4f} "
                    f"{item['ratio_row']:<15.2f}\n")
            f.write(line)
            
        f.write("-" * 130 + "\n")
        f.write("说明:\n")
        f.write("1. 全局占比(Global %): 该类型占图像总像素的比例。所有项之和为 100%。\n")
        f.write("2. 类内转移率(Row %): 给定 From 类别，变成 To 类别的概率。例如 'Building->Ground' 为 10%，意味着 10% 的建筑变成了地面。\n")

    print("\n" + "="*50)
    print(f"✅ 成功保存报告！")
    print(f"📄 文件路径: {output_file_path}")
    print("="*50)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    analyze_dataset()
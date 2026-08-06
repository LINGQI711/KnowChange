import os
import shutil
from tqdm import tqdm  # 如果没有安装，请 pip install tqdm

# ================= 配置区域 =================

# 1. 主数据集路径 (保留其 val 和 test)
SOURCE_1_PATH = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND_5%"

# 2. 辅助数据集路径 (只取其 train 部分混合进来)
SOURCE_2_PATH = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/FSC-180K"  # <--- 请修改这里为第二个数据集的路径

# 3. 输出路径 (合并后的新数据集存放位置)
OUTPUT_PATH = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/FSC_with_SECOND_5%"

# 4. 子文件夹结构
SUB_DIRS = ['t1', 't2', 'change', 'label1', 'label2']

# 5. 第二个数据集的文件名前缀 (防止重名覆盖)
SRC2_PREFIX = "extra_" 

# ===========================================

def copy_files(src_dir, dst_dir, prefix="", desc="Copying"):
    """
    复制文件并添加前缀
    """
    if not os.path.exists(src_dir):
        print(f"⚠️ 源目录不存在，跳过: {src_dir}")
        return

    os.makedirs(dst_dir, exist_ok=True)
    
    files = [f for f in os.listdir(src_dir) if os.path.isfile(os.path.join(src_dir, f))]
    
    for filename in tqdm(files, desc=desc, unit="file"):
        src_file = os.path.join(src_dir, filename)
        
        # 如果有前缀，重命名目标文件
        new_filename = prefix + filename
        dst_file = os.path.join(dst_dir, new_filename)
        
        shutil.copy2(src_file, dst_file)

def main():
    print("🚀 开始合并数据集...")
    print(f"   源1 (Base): {SOURCE_1_PATH}")
    print(f"   源2 (Add):  {SOURCE_2_PATH}")
    print(f"   目标:       {OUTPUT_PATH}")
    print("-" * 50)

    # 1. 处理 Train (混合 Source 1 和 Source 2)
    print("\n📦 处理 TRAIN 集 (混合)...")
    for sub in SUB_DIRS:
        # 1.1 复制 Source 1 的 train (原样复制)
        src1_sub = os.path.join(SOURCE_1_PATH, 'train', sub)
        dst_sub = os.path.join(OUTPUT_PATH, 'train', sub)
        copy_files(src1_sub, dst_sub, prefix="", desc=f"Train Src1 [{sub}]")
        
        # 1.2 复制 Source 2 的 train (添加前缀)
        src2_sub = os.path.join(SOURCE_2_PATH, 'train', sub)
        # 目标路径不变，还是同一个 train 文件夹
        copy_files(src2_sub, dst_sub, prefix=SRC2_PREFIX, desc=f"Train Src2 [{sub}]")

    # 2. 处理 Val (只复制 Source 1)
    print("\n📦 处理 VAL 集 (仅保留 Source 1)...")
    for sub in SUB_DIRS:
        src1_sub = os.path.join(SOURCE_1_PATH, 'val', sub)
        dst_sub = os.path.join(OUTPUT_PATH, 'val', sub)
        copy_files(src1_sub, dst_sub, prefix="", desc=f"Val [{sub}]")

    # 3. 处理 Test (只复制 Source 1)
    print("\n📦 处理 TEST 集 (仅保留 Source 1)...")
    for sub in SUB_DIRS:
        src1_sub = os.path.join(SOURCE_1_PATH, 'test', sub)
        dst_sub = os.path.join(OUTPUT_PATH, 'test', sub)
        copy_files(src1_sub, dst_sub, prefix="", desc=f"Test [{sub}]")

    print("\n" + "="*50)
    print(f"✅ 合并完成！新数据集位于: {OUTPUT_PATH}")
    print(f"   注意: 来自第二个数据集的训练文件已添加前缀 '{SRC2_PREFIX}' 以避免冲突。")

if __name__ == "__main__":
    # 简单的安全检查
    if not os.path.exists(SOURCE_1_PATH):
        print(f"❌ 错误: 主数据集路径不存在: {SOURCE_1_PATH}")
    elif not os.path.exists(SOURCE_2_PATH):
        print(f"❌ 错误: 第二个数据集路径不存在: {SOURCE_2_PATH}")
    else:
        main()

import os
import shutil
import random
from tqdm import tqdm

# ================= ⚙️ 配置区域 =================

# 1. 混合倍数 (例如: 1.0, 2.0, 0.5)
# 如果 Base 有 1000 张，Ratio=2.0，则从 Aux 抽取 2000 张，混合后共 3000 张。
MIX_RATIO = 4.0 

# 2. 路径配置
# 基准数据集 (SECOND_5%)
BASE_ROOT = '/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND_1%'

# 辅助数据集 (提供额外数据的源头，例如 HRSCD 全量)
AUX_ROOT = '/home/user/KnowChange/Lab/Lab2/Change3D/datas/SCD_V15'

# 输出数据集路径 (自动加上倍数后缀，方便区分)
OUTPUT_ROOT = f'/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND_1%_{MIX_RATIO}x_V3'

# SCD 文件夹结构
SUB_DIRS = ['t1', 't2', 'label1', 'label2', 'change']
IMG_EXTENSIONS = ('.png', '.jpg', '.tif')

# =================================================

def get_filenames(folder_path):
    """获取文件夹下所有图片的文件名（不含路径）"""
    if not os.path.exists(folder_path):
        return []
    return [f for f in os.listdir(folder_path) if f.lower().endswith(IMG_EXTENSIONS)]

def copy_files(file_list, src_root, dst_root, prefix="", desc="Copying"):
    """
    复制文件函数
    :param prefix: 给文件名加前缀，防止 Base 和 Aux 文件名冲突
    """
    # 确保目标的所有子目录存在
    for sub in SUB_DIRS:
        os.makedirs(os.path.join(dst_root, sub), exist_ok=True)

    for fname in tqdm(file_list, desc=desc, unit="img"):
        # 针对每个子文件夹 (t1, t2, label1...) 进行复制
        for sub in SUB_DIRS:
            src_file = os.path.join(src_root, sub, fname)
            
            # 如果有前缀，重命名目标文件 (例如: aug_scd_0001.png)
            dst_fname = f"{prefix}{fname}" if prefix else fname
            dst_file = os.path.join(dst_root, sub, dst_fname)

            if os.path.exists(src_file):
                shutil.copy2(src_file, dst_file)
            else:
                # 容错：如果某个子文件夹缺文件（比如 label2 缺失），打印警告
                # print(f"⚠️ Warning: Missing {src_file}")
                pass

def main():
    print(f"🚀 开始生成混合数据集 | 倍率: {MIX_RATIO}x")
    print(f"📂 基准: {BASE_ROOT}")
    print(f"📂 来源: {AUX_ROOT}")
    print(f"📂 目标: {OUTPUT_ROOT}")

    # 0. 清理旧数据
    if os.path.exists(OUTPUT_ROOT):
        print("🧹 目标目录已存在，正在删除...")
        shutil.rmtree(OUTPUT_ROOT)
    os.makedirs(OUTPUT_ROOT)

    # =================================================
    # 1. 分析基准数据集 (Base)
    # =================================================
    base_train_path = os.path.join(BASE_ROOT, 'train', 't1')
    base_train_files = get_filenames(base_train_path)
    base_count = len(base_train_files)
    
    if base_count == 0:
        print("❌ 错误：基准数据集 Train 文件夹为空！")
        return

    print(f"\n📊 基准 Train 数量: {base_count}")

    # =================================================
    # 2. 计算并抽取辅助数据 (Aux)
    # =================================================
    target_aux_count = int(base_count * MIX_RATIO)
    print(f"🎯 计划抽取 Aux 数量: {target_aux_count} (Ratio {MIX_RATIO})")

    aux_train_path = os.path.join(AUX_ROOT, 'train', 't1')
    aux_train_files = get_filenames(aux_train_path)
    
    if len(aux_train_files) < target_aux_count:
        print(f"⚠️ 警告：辅助数据集总数 ({len(aux_train_files)}) 少于需求 ({target_aux_count})！")
        print("   -> 将使用辅助数据集的全部图片。")
        sampled_aux_files = aux_train_files
    else:
        # 随机抽样
        random.seed(42) # 固定种子，保证每次 1x 抽取的都是同一批
        sampled_aux_files = random.sample(aux_train_files, target_aux_count)

    print(f"✅ 实际抽取 Aux 数量: {len(sampled_aux_files)}")

    # =================================================
    # 3. 执行复制 - Train (混合)
    # =================================================
    dst_train_root = os.path.join(OUTPUT_ROOT, 'train')
    
    # 3.1 复制 Base -> New Train (原样复制)
    copy_files(base_train_files, 
               os.path.join(BASE_ROOT, 'train'), 
               dst_train_root, 
               prefix="", 
               desc="[1/4] Copying Base Train")

    # 3.2 复制 Aux -> New Train (加前缀 mix_)
    # ⚠️ 关键：加前缀防止文件名重复 (如 scd_001 和 scd_001)
    copy_files(sampled_aux_files, 
               os.path.join(AUX_ROOT, 'train'), 
               dst_train_root, 
               prefix="mix_", 
               desc="[2/4] Copying Aux Train")

    # =================================================
    # 4. 执行复制 - Val / Test (保持基准不变)
    # =================================================
    # 通常做实验时，验证集和测试集必须固定为 Benchmark 的集合，不能混入其他数据
    
    # 4.1 Val
    val_files = get_filenames(os.path.join(BASE_ROOT, 'val', 't1'))
    if val_files:
        copy_files(val_files, 
                   os.path.join(BASE_ROOT, 'val'), 
                   os.path.join(OUTPUT_ROOT, 'val'), 
                   desc="[3/4] Copying Val Set")
    
    # 4.2 Test
    test_files = get_filenames(os.path.join(BASE_ROOT, 'test', 't1'))
    if test_files:
        copy_files(test_files, 
                   os.path.join(BASE_ROOT, 'test'), 
                   os.path.join(OUTPUT_ROOT, 'test'), 
                   desc="[4/4] Copying Test Set")

    # =================================================
    # 结束
    # =================================================
    total_train = len(base_train_files) + len(sampled_aux_files)
    print("\n🎉 混合数据集构建完成！")
    print(f"📁 输出路径: {OUTPUT_ROOT}")
    print(f"📈 最终 Train 总数: {total_train} (Base: {len(base_train_files)} + Aux: {len(sampled_aux_files)})")

if __name__ == '__main__':
    main()

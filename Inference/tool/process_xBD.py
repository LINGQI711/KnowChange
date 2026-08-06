import os
import numpy as np
import random
import functools
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image  # 替换 cv2

# ================= ⚙️ 配置区域 =================

# 1. 输入根目录
INPUT_ROOT = Path("/home/user/Gen/Test_xBD_MultiProcess")

# 2. 输出保存目录
OUTPUT_ROOT = Path("/home/user/KnowChange/Lab/Lab2/Change3D/datas/xBD_Custom_512")

# 3. 裁剪参数
CROP_SIZE = 512

# 4. 进程数量
NUM_WORKERS = 24

# 5. 划分比例
SPLIT_RATIO = (0.8, 0.1, 0.1)
RANDOM_SEED = 42

# 增加 PIL 读取大图的限制 (防止报错)
Image.MAX_IMAGE_PIXELS = None 

# ================= 🛠️ 独立工作函数 (PIL 版本) =================

def process_single_file(filename, src_dirs, dst_paths, crop_size):
    """
    单文件处理逻辑 (PIL版)：
    1. 读取原始 label (0-4)
    2. 生成 loc (0/1) 和 dmg (0-4)
    3. 裁剪并保存
    """
    try:
        # --- 构建路径 ---
        p_i1 = src_dirs['img1'] / filename
        p_i2 = src_dirs['img2'] / filename
        p_l1 = src_dirs['label1'] / filename
        p_l2 = src_dirs['label2'] / filename

        # 检查文件
        if not (p_i1.exists() and p_i2.exists() and p_l1.exists() and p_l2.exists()):
            return

        # --- 读取数据 (使用 PIL) ---
        try:
            # convert('RGB') 确保图片是 3 通道
            img_t1 = Image.open(p_i1).convert('RGB')
            img_t2 = Image.open(p_i2).convert('RGB')
            
            # 标签不转换颜色空间，直接读取原始值，转为 Numpy
            # 这里的 np.array 会直接拿到像素值 (0-4)
            lbl1_raw = np.array(Image.open(p_l1))
            lbl2_raw = np.array(Image.open(p_l2))
        except Exception as e:
            # print(f"Read Error: {filename} - {e}")
            return

        # 转为 Numpy 数组进行切片
        arr_t1 = np.array(img_t1)
        arr_t2 = np.array(img_t2)

        # 处理多通道 Label (防止 PIL 读入为 'P' 模式或 RGB 模式)
        if len(lbl1_raw.shape) == 3:
            lbl1_raw = lbl1_raw[:, :, 0]
        if len(lbl2_raw.shape) == 3:
            lbl2_raw = lbl2_raw[:, :, 0]

        # --- 标签转换逻辑 ---
        
        # 1. Label 1 (定位): 二值化
        # 只要原始标签 > 0，都视为建筑物 (1)，背景为 0
        target_loc = np.zeros_like(lbl1_raw, dtype=np.uint8)
        target_loc[lbl1_raw > 0] = 1 

        # 2. Label 2 (损伤): 保持原样 (0-4)
        target_dmg = lbl2_raw.astype(np.uint8)

        # --- 滑动窗口裁剪 ---
        h, w = lbl1_raw.shape
        file_stem = os.path.splitext(filename)[0]
        patch_idx = 0
        
        # 步长 = crop_size (无重叠)
        for y in range(0, h, crop_size):
            for x in range(0, w, crop_size):
                # 丢弃边缘不足 crop_size 的部分
                if y + crop_size > h or x + crop_size > w:
                    continue

                # Numpy 切片裁剪
                patch_t1 = arr_t1[y:y+crop_size, x:x+crop_size]
                patch_t2 = arr_t2[y:y+crop_size, x:x+crop_size]
                patch_loc = target_loc[y:y+crop_size, x:x+crop_size]
                patch_dmg = target_dmg[y:y+crop_size, x:x+crop_size]

                # --- 保存 (使用 PIL) ---
                save_name = f"{file_stem}_{patch_idx}.png"

                # 保存图片 (RGB)
                Image.fromarray(patch_t1).save(dst_paths['t1'] / save_name)
                Image.fromarray(patch_t2).save(dst_paths['t2'] / save_name)

                # 保存标签 (关键步骤)
                # mode='L' 代表 8-bit 灰度 (0-255)，这是保存 Mask 的标准方式
                # 即使值只有 0 和 1，也会被正确保存，不会被压缩成全黑
                Image.fromarray(patch_loc, mode='L').save(dst_paths['label1'] / save_name)
                Image.fromarray(patch_dmg, mode='L').save(dst_paths['label2'] / save_name)
                
                patch_idx += 1
                
    except Exception as e:
        print(f"Error processing {filename}: {e}")

# ================= 🚀 主控制类 =================

class CustomXBDProcessor:
    def __init__(self, input_root, output_root, crop_size=512, num_workers=8):
        self.input_root = input_root
        self.output_root = output_root
        self.crop_size = crop_size
        self.num_workers = num_workers
        
        self.src_dirs = {
            'img1': input_root / 'img1',
            'img2': input_root / 'img2',
            'label1': input_root / 'label1',
            'label2': input_root / 'label2'
        }

    def create_output_structure(self, split_name):
        split_name = split_name.capitalize()
        paths = {}
        for sub in ['t1', 't2', 'label1', 'label2']:
            p = self.output_root / split_name / sub
            p.mkdir(parents=True, exist_ok=True)
            paths[sub] = p
        return paths

    def process_split(self, files, split_name):
        if not files: return

        print(f"🚀 处理集: {split_name} (数量: {len(files)}) | 进程: {self.num_workers}")
        dst_paths = self.create_output_structure(split_name)

        # 固定参数
        process_func = functools.partial(
            process_single_file, 
            src_dirs=self.src_dirs, 
            dst_paths=dst_paths, 
            crop_size=self.crop_size
        )

        # 多进程执行
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            list(tqdm(executor.map(process_func, files), total=len(files)))

    def run(self):
        # 获取文件列表
        all_files = [f.name for f in self.src_dirs['label1'].glob("*") 
                     if f.suffix.lower() in ['.png', '.jpg', '.tif', '.jpeg']]
        
        if not all_files:
            print(f"❌ 未找到文件: {self.src_dirs['label1']}")
            return

        # 划分
        random.seed(RANDOM_SEED)
        random.shuffle(all_files)
        
        total = len(all_files)
        n_train = int(total * SPLIT_RATIO[0])
        n_val = int(total * SPLIT_RATIO[1])
        
        splits = {
            'train': all_files[:n_train],
            'val': all_files[n_train : n_train + n_val],
            'test': all_files[n_train + n_val :]
        }
        
        print(f"📦 总样本: {total} (Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])})")

        for name, files in splits.items():
            self.process_split(files, name)
            
        print(f"\n✅ 处理完成! 输出目录: {self.output_root}")

if __name__ == "__main__":
    if not INPUT_ROOT.exists():
        print(f"❌ 输入路径不存在: {INPUT_ROOT}")
    else:
        processor = CustomXBDProcessor(INPUT_ROOT, OUTPUT_ROOT, crop_size=CROP_SIZE, num_workers=NUM_WORKERS)
        processor.run()

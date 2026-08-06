import os
import random
import cv2
import numpy as np
import rasterio  # 👈 使用 rasterio 读取
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# ================= 配置区域 =================

SOURCE_ROOTS = [
    "/home/user/datasets/D004_2021",
    "/home/user/datasets/D007_2020",
    "/home/user/datasets/D008_2019",
    "/home/user/datasets/D014_2020",
    "/home/user/datasets/D022_2021",
    "/home/user/datasets/D026_2020",
    "/home/user/datasets/D033_2021",
    "/home/user/datasets/D035_2020",
    "/home/user/datasets/D091_2021"
]

TARGET_ROOT = "/home/user/Gen/Flair"
TARGET_IMG_DIR = os.path.join(TARGET_ROOT, "image")
TARGET_LBL_DIR = os.path.join(TARGET_ROOT, "label")

TARGET_COUNT = 20000
NUM_WORKERS = 8  # 8线程/进程

# ================= 核心处理函数 (Rasterio 版) =================

def process_single_pair(item):
    """
    使用 rasterio 读取 -> 提取前3波段 -> 转 HWC -> 转 BGR -> 保存 PNG
    """
    src_img_path = item['src_img']
    src_mask_path = item['src_mask']
    new_name_base = item['new_name_base']
    original_name = item['original_name']

    # 构造文件名
    filename_no_ext = os.path.splitext(original_name)[0]
    new_filename = f"flair_{new_name_base}_{filename_no_ext}.png"
    
    dst_img_path = os.path.join(TARGET_IMG_DIR, new_filename)
    dst_mask_path = os.path.join(TARGET_LBL_DIR, new_filename)

    try:
        # --- 1. 处理图片 (Image) ---
        with rasterio.open(src_img_path) as src:
            # 检查波段数量
            if src.count < 3:
                return f"Image has less than 3 bands: {src_img_path}"
            
            # 读取前 3 个波段 (Rasterio 是 1-based indexing)
            # read 返回格式是 (Channels, Height, Width) -> (3, H, W)
            img_data = src.read([1, 2, 3])
            
            # 转置为 OpenCV 需要的 (Height, Width, Channels) -> (H, W, 3)
            img_hwc = np.transpose(img_data, (1, 2, 0))
            
            # 数据类型处理 (uint16 -> uint8)
            if img_hwc.dtype == np.uint16:
                # 简单压缩：除以 256
                img_hwc = (img_hwc / 256).astype(np.uint8)
            elif img_hwc.dtype != np.uint8:
                # 浮点数或其他类型，做归一化
                img_hwc = cv2.normalize(img_hwc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            # RGB -> BGR (Rasterio 读出来是 RGB，OpenCV 存图要 BGR)
            img_save = cv2.cvtColor(img_hwc, cv2.COLOR_RGB2BGR)
            
            cv2.imwrite(dst_img_path, img_save)

        # --- 2. 处理标签 (Mask) ---
        with rasterio.open(src_mask_path) as src_msk:
            # 读取第 1 个波段
            mask_data = src_msk.read(1) # 返回 (H, W)
            
            # 确保是 uint8
            if mask_data.dtype != np.uint8:
                mask_data = mask_data.astype(np.uint8)
                
            cv2.imwrite(dst_mask_path, mask_data)
        
        return None

    except Exception as e:
        return f"Exception processing {src_img_path}: {str(e)}"

# ================= 主逻辑 (保持不变) =================

def find_pairs(source_roots):
    valid_pairs = []
    print("🔍 开始扫描文件...")
    
    for root_path in source_roots:
        if not os.path.exists(root_path):
            continue
            
        aerial_base = os.path.join(root_path, "aerial")
        labels_base = os.path.join(root_path, "labels")
        root_name = os.path.basename(root_path)

        for dirpath, dirnames, filenames in os.walk(aerial_base):
            for f in filenames:
                if f.startswith("IMG_") and f.endswith(".tif"):
                    img_path = os.path.join(dirpath, f)
                    mask_name = f.replace("IMG_", "MSK_")
                    rel_path = os.path.relpath(dirpath, aerial_base)
                    
                    mask_path_candidate_1 = os.path.join(labels_base, rel_path, mask_name)
                    mask_path_candidate_2 = os.path.join(dirpath, mask_name)
                    
                    final_mask_path = None
                    if os.path.exists(mask_path_candidate_1):
                        final_mask_path = mask_path_candidate_1
                    elif os.path.exists(mask_path_candidate_2):
                        final_mask_path = mask_path_candidate_2
                    
                    if final_mask_path:
                        sub_name = rel_path.replace(os.sep, "_")
                        unique_id = f"{root_name}_{sub_name}"
                        
                        valid_pairs.append({
                            "src_img": img_path,
                            "src_mask": final_mask_path,
                            "new_name_base": unique_id,
                            "original_name": f
                        })
    return valid_pairs

def main():
    os.makedirs(TARGET_IMG_DIR, exist_ok=True)
    os.makedirs(TARGET_LBL_DIR, exist_ok=True)
    
    all_pairs = find_pairs(SOURCE_ROOTS)
    total_found = len(all_pairs)
    print(f"✅ 扫描完成，共找到 {total_found} 对有效数据。")
    
    if total_found == 0: return

    if total_found > TARGET_COUNT:
        print(f"🎲 随机采样 {TARGET_COUNT} 张...")
        selected_pairs = random.sample(all_pairs, TARGET_COUNT)
    else:
        selected_pairs = all_pairs
    
    print(f"🚀 开始处理 (多进程: {NUM_WORKERS} workers) ...")

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_single_pair, selected_pairs), total=len(selected_pairs)))

    errors = [r for r in results if r is not None]
    if errors:
        print(f"\n⚠️ 出现 {len(errors)} 个错误。前5个错误示例:")
        for e in errors[:5]:
            print(e)
    else:
        print("\n🎉 所有图片处理成功！")

    print(f"📂 图片目录: {TARGET_IMG_DIR}")
    print(f"📂 标签目录: {TARGET_LBL_DIR}")

if __name__ == "__main__":
    main()

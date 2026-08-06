import os
import shutil
import random
import cv2
import numpy as np
from tqdm import tqdm

def filter_by_pixel_content(all_files, dataset_root):
    """
    筛选逻辑
    """
    valid_candidates = []
    label1_dir = os.path.join(dataset_root, 'label1')
    label2_dir = os.path.join(dataset_root, 'label2')
    
    print(f"🔍 正在扫描 {len(all_files)} 张图片...")

    for filename in tqdm(all_files, desc="Pixel Filtering"):
        path1 = os.path.join(label1_dir, filename)
        path2 = os.path.join(label2_dir, filename)
        
        if not os.path.exists(path1) or not os.path.exists(path2):
            continue
            
        img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)
        
        if img1 is None or img2 is None:
            continue
        
        valid_candidates.append(filename)
            
    print(f"✅ 筛选完成: {len(valid_candidates)} 张。")
    return valid_candidates

def get_balanced_sample(all_files, total_sample_num, mandatory_keywords=None):
    """
    采样逻辑
    """
    if mandatory_keywords is None: mandatory_keywords = []
    mandatory_files = []
    remaining_files = []

    for f in all_files:
        is_mandatory = False
        for kw in mandatory_keywords:
            if kw in f:
                is_mandatory = True
                break
        if is_mandatory: mandatory_files.append(f)
        else: remaining_files.append(f)

    needed_count = total_sample_num - len(mandatory_files)
    if needed_count <= 0:
        return mandatory_files[:total_sample_num]

    flair_pool = []
    oem_pool = []
    for f in remaining_files:
        name_stem, _ = os.path.splitext(f)
        parts = name_stem.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit(): oem_pool.append(f)
        else: flair_pool.append(f)
            
    half_needed = needed_count // 2
    n_oem = min(len(oem_pool), half_needed)
    n_flair = min(len(flair_pool), needed_count - n_oem)
    
    selected_oem = random.sample(oem_pool, n_oem)
    selected_flair = random.sample(flair_pool, n_flair)
    
    final_list = mandatory_files + selected_oem + selected_flair
    random.shuffle(final_list)
    return final_list

def draw_mask_visual(canvas, mask, edge_color, thickness=2):
    """
    用于 Total Visual 的绘制
    """
    if mask is None: return
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (255, 255, 255), cv2.FILLED)
    cv2.drawContours(canvas, contours, -1, edge_color, thickness)

def overlay_red_outline(image, mask, thickness=2):
    """
    在原图上画红色轮廓
    """
    if mask is None: return image
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis_img = image.copy()
    cv2.drawContours(vis_img, contours, -1, (0, 0, 255), thickness)
    return vis_img

def get_colored_mask(binary_mask, label_rgb):
    """
    生成彩色 Mask
    """
    if binary_mask is None or label_rgb is None: return None
    colored_mask = np.zeros_like(label_rgb)
    mask_indices = binary_mask > 0
    colored_mask[mask_indices] = label_rgb[mask_indices]
    return colored_mask

def process_merge(dataset_root, temp_root, target_dir, sample_num=1000, mandatory_keywords=None):
    
    img1_dir = os.path.join(dataset_root, 'img1')
    
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    # === 1. 扫描与筛选 ===
    print(f"正在扫描数据集目录: {img1_dir} ...")
    valid_ext = ('.png', '.jpg', '.tif')
    all_files = [f for f in os.listdir(img1_dir) if f.lower().endswith(valid_ext)]
    if not all_files: return

    candidates = filter_by_pixel_content(all_files, dataset_root)
    if not candidates: return

    actual_sample_num = min(len(candidates), sample_num)
    selected_files = get_balanced_sample(candidates, actual_sample_num, mandatory_keywords)

    success_count = 0
    skip_count = 0
    
    # 定义边缘颜色 (BGR)
    EDGE_VLM = [0, 0, 255]       # 红色
    EDGE_TRANS = [0, 255, 0]     # 绿色
    EDGE_STYLE = [255, 0, 0]     # 蓝色
    EDGE_SEMANTIC = [0, 255, 255] # 黄色 (用于可视化语义变化)
    
    pbar = tqdm(selected_files, desc="Processing", unit="file")
    
    for filename in pbar:
        name_stem, ext = os.path.splitext(filename)
        
        # --- 路径准备 ---
        vlm_mask_path = os.path.join(temp_root, f"{name_stem}_vlm_mask.png")
        json_path = os.path.join(temp_root, f"{name_stem}.json")
        
        img1_src_path = os.path.join(dataset_root, 'img1', filename)
        img2_src_path = os.path.join(dataset_root, 'img2', filename)
        lbl1_src_path = os.path.join(dataset_root, 'label_rgb1', filename)
        lbl2_src_path = os.path.join(dataset_root, 'label_rgb2', filename)
        
        if not os.path.exists(vlm_mask_path) or not os.path.exists(img1_src_path):
            skip_count += 1
            continue
            
        try:
            # 1. 读取基础数据
            vlm_mask_img = cv2.imread(vlm_mask_path, cv2.IMREAD_GRAYSCALE)
            if vlm_mask_img is None: continue
            h, w = vlm_mask_img.shape
            
            img1_raw = cv2.imread(img1_src_path)
            img2_raw = cv2.imread(img2_src_path) if os.path.exists(img2_src_path) else None
            lbl1_raw = cv2.imread(lbl1_src_path)
            lbl2_raw = cv2.imread(lbl2_src_path)
            
            if img1_raw is None: continue
            
            # 统一尺寸
            if img1_raw.shape[:2] != (h, w): img1_raw = cv2.resize(img1_raw, (w, h))
            if img2_raw is not None and img2_raw.shape[:2] != (h, w): img2_raw = cv2.resize(img2_raw, (w, h))
            if lbl1_raw is not None and lbl1_raw.shape[:2] != (h, w): lbl1_raw = cv2.resize(lbl1_raw, (w, h), interpolation=cv2.INTER_NEAREST)
            if lbl2_raw is not None and lbl2_raw.shape[:2] != (h, w): lbl2_raw = cv2.resize(lbl2_raw, (w, h), interpolation=cv2.INTER_NEAREST)

            # ==========================================
            # Mask 计算 (Real Semantic + Pseudo)
            # ==========================================
            
            # 1. 计算真实语义变化 (Label1 vs Label2)
            semantic_diff_mask = np.zeros((h, w), dtype=np.uint8)
            if lbl1_raw is not None and lbl2_raw is not None:
                diff = cv2.absdiff(lbl1_raw, lbl2_raw)
                diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
                _, semantic_diff_mask = cv2.threshold(diff_gray, 0, 255, cv2.THRESH_BINARY)
                cv2.imwrite(os.path.join(target_dir, f"{name_stem}_change_mask.png"), semantic_diff_mask)
            
            # 2. 读取伪变化 (Style & Trans)
            style_mask_clean = None
            style_path = os.path.join(dataset_root, 'mask_style', filename)
            if os.path.exists(style_path):
                s_img = cv2.imread(style_path, cv2.IMREAD_GRAYSCALE)
                if s_img is not None:
                    if s_img.shape != (h, w): s_img = cv2.resize(s_img, (w, h), interpolation=cv2.INTER_NEAREST)
                    style_mask_clean = s_img

            trans_mask_clean = None
            trans_path = os.path.join(dataset_root, 'mask_transition', filename)
            if os.path.exists(trans_path):
                t_img = cv2.imread(trans_path, cv2.IMREAD_GRAYSCALE)
                if t_img is not None:
                    if t_img.shape != (h, w): t_img = cv2.resize(t_img, (w, h), interpolation=cv2.INTER_NEAREST)
                    trans_mask_clean = t_img

            # 3. 合并 Mask (Semantic + Style + Trans)
            combined_mask_for_inpainting = semantic_diff_mask.copy()
            if style_mask_clean is not None:
                combined_mask_for_inpainting = cv2.bitwise_or(combined_mask_for_inpainting, style_mask_clean)
            if trans_mask_clean is not None:
                combined_mask_for_inpainting = cv2.bitwise_or(combined_mask_for_inpainting, trans_mask_clean)

            # ==========================================
            # 任务执行
            # ==========================================
            
            # 1. Img1 Masked (使用 Combined Mask 挖空)
            img1_masked = img1_raw.copy()
            img1_masked[combined_mask_for_inpainting > 0] = 0
            cv2.imwrite(os.path.join(target_dir, f"{name_stem}_img1_masked.png"), img1_masked)

            # 2. Label2 Clean (保持使用 VLM Mask / Box)
            if lbl1_raw is not None and lbl2_raw is not None:
                lbl2_clean = lbl1_raw.copy()
                mask_indices = vlm_mask_img > 0 
                lbl2_clean[mask_indices] = lbl2_raw[mask_indices]
                cv2.imwrite(os.path.join(target_dir, f"{name_stem}_label_rgb2_clean.png"), lbl2_clean)

            # 3. 🔥 [新增] Label1 VLM Masked (只保留 VLM 框内的 Label1，其余全黑)
            if lbl1_raw is not None:
                # 使用 bitwise_and，mask=vlm_mask_img
                # 只有 mask 为白色的区域保留原图，其余变黑
                label1_vlm_masked = cv2.bitwise_and(lbl1_raw, lbl1_raw, mask=vlm_mask_img)
                cv2.imwrite(os.path.join(target_dir, f"{name_stem}_label_rgb1_vlm_masked.png"), label1_vlm_masked)

            # 4. 彩色 Mask 保存
            if lbl2_raw is not None:
                if trans_mask_clean is not None:
                    trans_colored = get_colored_mask(trans_mask_clean, lbl2_raw)
                    cv2.imwrite(os.path.join(target_dir, f"{name_stem}_mask_transition_clean.png"), trans_colored)
                if style_mask_clean is not None:
                    style_colored = get_colored_mask(style_mask_clean, lbl2_raw)
                    cv2.imwrite(os.path.join(target_dir, f"{name_stem}_mask_style_clean.png"), style_colored)
                
                # Replace Mask Colored
                replace_mask_colored = get_colored_mask(combined_mask_for_inpainting, lbl2_raw)
                cv2.imwrite(os.path.join(target_dir, f"{name_stem}_replace_mask_colored.png"), replace_mask_colored)

            # 5. Total Visual Canvas
            total_visual_canvas = np.zeros((h, w, 3), dtype=np.uint8)
            draw_mask_visual(total_visual_canvas, semantic_diff_mask, EDGE_SEMANTIC)
            if style_mask_clean is not None:
                draw_mask_visual(total_visual_canvas, style_mask_clean, EDGE_STYLE)
            if trans_mask_clean is not None:
                draw_mask_visual(total_visual_canvas, trans_mask_clean, EDGE_TRANS)
            draw_mask_visual(total_visual_canvas, vlm_mask_img, EDGE_VLM)
            
            cv2.imwrite(os.path.join(target_dir, f"{name_stem}_mask_total_visual.png"), total_visual_canvas)

            # 6. Overlays
            img1_overlay = overlay_red_outline(img1_raw, vlm_mask_img) 
            cv2.imwrite(os.path.join(target_dir, f"{name_stem}_img1_overlay.png"), img1_overlay)
            
            if lbl1_raw is not None:
                lbl1_overlay = overlay_red_outline(lbl1_raw, vlm_mask_img)
                cv2.imwrite(os.path.join(target_dir, f"{name_stem}_label_rgb1_overlay.png"), lbl1_overlay)

            # ==========================================
            # 基础文件复制
            # ==========================================
            shutil.copy2(vlm_mask_path, os.path.join(target_dir, f"{name_stem}_vlm_mask.png"))
            cv2.imwrite(os.path.join(target_dir, f"{name_stem}_img1{ext}"), img1_raw)
            
            if img2_raw is not None:
                cv2.imwrite(os.path.join(target_dir, f"{name_stem}_img2{ext}"), img2_raw)
            
            if lbl1_raw is not None:
                cv2.imwrite(os.path.join(target_dir, f"{name_stem}_label_rgb1{ext}"), lbl1_raw)
            if lbl2_raw is not None:
                cv2.imwrite(os.path.join(target_dir, f"{name_stem}_label_rgb2{ext}"), lbl2_raw)
            if os.path.exists(json_path):
                shutil.copy2(json_path, os.path.join(target_dir, f"{name_stem}.json"))
                
            success_count += 1

        except Exception as e:
            tqdm.write(f"Error processing {filename}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n处理完成！")
    print(f"✅ 成功: {success_count}")
    print(f"⏭️ 跳过: {skip_count}")
    print(f"📂 输出: {target_dir}")

# --- 🚀 运行入口 ---
if __name__ == "__main__":
    
    DATASET_ROOT = "/home/user/Gen/dataset_GenV4"
    TEMP_ROOT = "/home/user/Gen/Gen_Temp_V4"
    OUTPUT_DIR = "/home/user/Gen/Select/From_data_GenV4_With_vlm_boxing_8"
    
    MANDATORY_LIST = ["flair_Z18_UUpair001656"]
    
    process_merge(
        dataset_root=DATASET_ROOT,
        temp_root=TEMP_ROOT,
        target_dir=OUTPUT_DIR,
        sample_num=1, 
        mandatory_keywords=MANDATORY_LIST
    )

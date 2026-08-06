import os
import re
import random
import glob
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

def create_pair_report_pdf(generated_root, original_source_root, output_pdf_path, sample_count=50):
    """
    生成成对(T1/T2)对比的 PDF 报告
    每一页展示一个 (BaseName, Version) 的完整变化检测对
    """
    
    # --- 1. 扫描并配对文件 ---
    img3_dir = os.path.join(generated_root, "img3")
    if not os.path.exists(img3_dir):
        print(f"❌ 错误: 找不到生成的 img3 文件夹 -> {img3_dir}")
        return

    # 存储结构: pairs[(base_name, version)] = {'t1': filename, 't2': filename}
    pairs = {}
    
    # 正则: 匹配文件名, e.g., "12345_v10_t1.png"
    # Group 1: base_name (12345)
    # Group 2: version (10)
    # Group 3: type (t1 or t2)
    pattern = re.compile(r"^(.*)_v(\d+)_(t[12])\.(png|jpg|jpeg)$")

    print("🔍 正在扫描并配对 T1/T2 ...")
    files = os.listdir(img3_dir)
    
    for f in files:
        match = pattern.match(f)
        if match:
            base_name = match.group(1)
            version = match.group(2)
            img_type = match.group(3) # t1 or t2
            
            key = (base_name, version)
            if key not in pairs:
                pairs[key] = {}
            
            pairs[key][img_type] = f

    # 筛选出完整的对 (既有 t1 又有 t2)
    valid_keys = [k for k, v in pairs.items() if 't1' in v and 't2' in v]
    total_pairs = len(valid_keys)
    
    if total_pairs == 0:
        print("⚠️ 未找到完整的 T1/T2 对。请检查文件名格式。")
        return

    # --- 2. 随机抽样 ---
    real_sample_count = min(total_pairs, sample_count)
    selected_keys = random.sample(valid_keys, real_sample_count)
    # 按 (base_name, version) 排序
    selected_keys.sort(key=lambda x: (x[0], int(x[1])))

    print(f"📊 共找到 {total_pairs} 对，抽取 {real_sample_count} 对生成报告...")

    # --- 3. 页面布局 ---
    # 布局: 2行3列
    # Row 1: Original T1 | Final Generated T1 | Final Label T1
    # Row 2: Original T2 | Final Generated T2 | Final Label T2
    cols = 3
    rows = 2
    img_w, img_h = 512, 512
    padding = 40
    header_h = 120
    label_h = 40
    
    page_width = cols * img_w + (cols + 1) * padding
    page_height = header_h + rows * (img_h + label_h) + (rows + 1) * padding

    pdf_pages = []

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
        font_sub   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
        font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_label = ImageFont.load_default()

    # --- 4. 辅助函数: 读取图片 ---
    def load_img(path, mode='RGB'):
        if os.path.exists(path):
            try:
                img = Image.open(path).convert("RGB")
                resample = Image.NEAREST if mode == 'L' else Image.LANCZOS
                return img.resize((img_w, img_h), resample)
            except: pass
        # 占位符
        placeholder = Image.new('RGB', (img_w, img_h), (240, 240, 240))
        d = ImageDraw.Draw(placeholder)
        d.text((img_w//2-40, img_h//2), "Missing", fill=(100,100,100))
        return placeholder

    # --- 5. 生成页面 ---
    for base_name, version in tqdm(selected_keys, desc="Generating PDF"):
        page = Image.new('RGB', (page_width, page_height), (255, 255, 255))
        draw = ImageDraw.Draw(page)
        
        # 绘制大标题
        title_text = f"Base: {base_name}  |  Version: {version}"
        draw.text((padding, padding), title_text, fill=(0, 0, 0), font=font_title)
        
        # 获取文件名
        t1_filename = pairs[(base_name, version)]['t1']
        t2_filename = pairs[(base_name, version)]['t2']

        # === Row 1: T1 处理 ===
        y_t1 = header_h
        draw.text((padding, y_t1 - 40), "Time 1 (Pre-event)", fill=(0, 0, 150), font=font_sub)
        
        # 1.1 Original T1 (Source)
        src_t1_path = os.path.join(original_source_root, "t1", f"{base_name}.png") # 假设原图是 png
        if not os.path.exists(src_t1_path): src_t1_path = os.path.join(original_source_root, "t1", f"{base_name}.jpg")
        img_src_t1 = load_img(src_t1_path)
        page.paste(img_src_t1, (padding, y_t1))
        draw.text((padding, y_t1 + img_h + 5), "Original Source T1", fill=(50,50,50), font=font_label)

        # 1.2 Final Generated T1 (img3)
        gen_t1_path = os.path.join(generated_root, "img3", t1_filename)
        img_gen_t1 = load_img(gen_t1_path)
        page.paste(img_gen_t1, (padding*2 + img_w, y_t1))
        draw.text((padding*2 + img_w, y_t1 + img_h + 5), "Final Generated T1", fill=(0,100,0), font=font_label)

        # 1.3 Final Label T1 (label_rgb3)
        lbl_t1_path = os.path.join(generated_root, "label_rgb3", t1_filename)
        # 如果 RGB 不存在，尝试找 label3
        if not os.path.exists(lbl_t1_path):
            lbl_t1_path = os.path.join(generated_root, "label3", t1_filename)
            img_lbl_t1 = load_img(lbl_t1_path, mode='L') # 灰度模式读取
        else:
            img_lbl_t1 = load_img(lbl_t1_path, mode='RGB')
        page.paste(img_lbl_t1, (padding*3 + img_w*2, y_t1))
        draw.text((padding*3 + img_w*2, y_t1 + img_h + 5), "Final Label T1", fill=(50,50,50), font=font_label)


        # === Row 2: T2 处理 ===
        y_t2 = header_h + img_h + label_h + padding
        draw.text((padding, y_t2 - 40), "Time 2 (Post-event)", fill=(150, 0, 0), font=font_sub)

        # 2.1 Original T2 (Source)
        src_t2_path = os.path.join(original_source_root, "t2", f"{base_name}.png")
        if not os.path.exists(src_t2_path): src_t2_path = os.path.join(original_source_root, "t2", f"{base_name}.jpg")
        img_src_t2 = load_img(src_t2_path)
        page.paste(img_src_t2, (padding, y_t2))
        draw.text((padding, y_t2 + img_h + 5), "Original Source T2", fill=(50,50,50), font=font_label)

        # 2.2 Final Generated T2 (img3)
        gen_t2_path = os.path.join(generated_root, "img3", t2_filename)
        img_gen_t2 = load_img(gen_t2_path)
        page.paste(img_gen_t2, (padding*2 + img_w, y_t2))
        draw.text((padding*2 + img_w, y_t2 + img_h + 5), "Final Generated T2", fill=(0,100,0), font=font_label)

        # 2.3 Final Label T2 (label_rgb3)
        lbl_t2_path = os.path.join(generated_root, "label_rgb3", t2_filename)
        if not os.path.exists(lbl_t2_path):
            lbl_t2_path = os.path.join(generated_root, "label3", t2_filename)
            img_lbl_t2 = load_img(lbl_t2_path, mode='L')
        else:
            img_lbl_t2 = load_img(lbl_t2_path, mode='RGB')
        page.paste(img_lbl_t2, (padding*3 + img_w*2, y_t2))
        draw.text((padding*3 + img_w*2, y_t2 + img_h + 5), "Final Label T2", fill=(50,50,50), font=font_label)

        pdf_pages.append(page)

    # --- 6. 保存 ---
    if pdf_pages:
        print(f"💾 Saving Pair Report to {output_pdf_path} ...")
        pdf_pages[0].save(
            output_pdf_path,
            "PDF",
            resolution=100.0,
            save_all=True,
            append_images=pdf_pages[1:]
        )
        print("✅ PDF 生成完成！")
    else:
        print("❌ 未生成任何页面")

if __name__ == "__main__":
    # ================= ⚙️ 配置区域 =================
    
    # 1. 生成的数据集路径
    GENERATED_ROOT = "/home/user/Gen/data_SECOND_Augmented_100Version_1%"
    
    # 2. 原始 SECOND 数据集路径 (必须包含 t1 和 t2 文件夹)
    ORIGINAL_SOURCE_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND_1%/train"
    
    # 3. 输出 PDF 路径
    OUTPUT_PDF = os.path.join(GENERATED_ROOT, "Final_Pair_Report.pdf")
    
    # 4. 采样对数
    SAMPLE_NUM = 100
    
    # ===========================================
    
    create_pair_report_pdf(GENERATED_ROOT, ORIGINAL_SOURCE_ROOT, OUTPUT_PDF, SAMPLE_NUM)

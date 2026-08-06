import os
import random
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

def generate_comparison_ppt(root_dir, output_file="comparison.pptx", sample_num=10, random_sample=False):
    """
    Args:
        root_dir (str): 数据集根目录，例如 'dataset_GenV2'
        output_file (str): 输出PPT的文件名
        sample_num (int): 需要采样的图片数量
        random_sample (bool): True为随机采样，False为按文件名顺序采样
    """
    
    # 1. 定义路径
    img1_dir = os.path.join(root_dir, 'img1')
    img2_dir = os.path.join(root_dir, 'img2')
    
    # 检查目录是否存在
    if not os.path.exists(img1_dir) or not os.path.exists(img2_dir):
        print(f"错误: 找不到 img1 或 img2 文件夹，请检查路径: {root_dir}")
        return

    # 2. 获取图片列表并匹配
    # 假设 valid 的图片格式
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    
    # 获取 img1 中的所有图片
    files_img1 = [f for f in os.listdir(img1_dir) if f.lower().endswith(valid_extensions)]
    
    # 筛选出在 img2 中也存在的图片（确保成对）
    valid_pairs = []
    for f in files_img1:
        if os.path.exists(os.path.join(img2_dir, f)):
            valid_pairs.append(f)
    
    total_pairs = len(valid_pairs)
    print(f"共找到 {total_pairs} 对匹配的图片。")

    # 3. 进行采样
    if sample_num > total_pairs:
        sample_num = total_pairs
        
    if random_sample:
        selected_files = random.sample(valid_pairs, sample_num)
        print(f"已随机抽取 {sample_num} 张图片。")
    else:
        valid_pairs.sort() # 排序确保顺序一致
        selected_files = valid_pairs[:sample_num]
        print(f"已按顺序抽取前 {sample_num} 张图片。")

    # 4. 创建 PPT
    prs = Presentation()
    # 设置幻灯片布局为宽屏 (16:9) - 可选
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)

    # 使用空白布局 (索引 6 通常是空白页)
    blank_layout = prs.slide_layouts[6]

    for idx, filename in enumerate(selected_files):
        slide = prs.slides.add_slide(blank_layout)
        
        # --- 添加标题 (文件名) ---
        left = Inches(0.5)
        top = Inches(0.2)
        width = Inches(12)
        height = Inches(0.5)
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = f"Index: {idx+1} | File: {filename}"
        p.font.size = Pt(18)
        p.font.bold = True
        
        # --- 计算图片位置 ---
        # 目标：两张图并排，中间留空隙
        # 假设图片宽度设为 6 英寸 (根据宽屏调整)
        img_width = Inches(6.0)
        img_top = Inches(1.0) # 标题下方
        
        # 图片 1 (img1 - 变化前)
        img1_path = os.path.join(img1_dir, filename)
        pic1 = slide.shapes.add_picture(img1_path, Inches(0.5), img_top, width=img_width)
        
        # 图片 2 (img2 - 变化后)
        img2_path = os.path.join(img2_dir, filename)
        # 位置在第一张图右边，间隔 0.3 英寸
        pic2 = slide.shapes.add_picture(img2_path, Inches(0.5) + img_width + Inches(0.3), img_top, width=img_width)
        
        # 添加标签文字 (可选)
        # 在图片下方标记 "img1" 和 "img2"
        label_top = img_top + pic1.height + Inches(0.1)
        
        # Label 1
        tb1 = slide.shapes.add_textbox(Inches(0.5), label_top, img_width, Inches(0.5))
        tb1.text_frame.text = "img1 (Before)"
        tb1.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        
        # Label 2
        tb2 = slide.shapes.add_textbox(Inches(0.5) + img_width + Inches(0.3), label_top, img_width, Inches(0.5))
        tb2.text_frame.text = "img2 (After)"
        tb2.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    # 5. 保存
    prs.save(output_file)
    print(f"成功！PPT已保存为: {output_file}")

# --- 🚀 运行配置 ---
if __name__ == "__main__":
    # 修改这里的路径为你实际的文件夹路径
    # 如果代码就在 dataset_GenV2 旁边，可以直接写文件夹名
    DATASET_ROOT = "dataset_Gen" 
    
    generate_comparison_ppt(
        root_dir=DATASET_ROOT, 
        output_file="VLM_V1.pptx", 
        sample_num=50,       # 设置每次采样的数量
        random_sample=True   # True=随机抽取, False=取前N张
    )

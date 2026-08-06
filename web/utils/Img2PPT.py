# Img2PPT.py
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from PIL import Image

# 固定参数
FOLDER_PATH = '/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/generation_t2l_integrated'
OUTPUT_FOLDER = '/home/qiyaoyi/qyy/qyy/Result_2diffsusion_Improved'

def read_vlm_info(prefix):
    """
    读取VLM Info文件内容
    
    Args:
        prefix: 图片前缀，如 "000102_kujawsko-pomorskie_5_0"
    
    Returns:
        dict: 包含VLM分析信息的字典
    """
    # 🔥 修复：精确匹配文件名
    vlm_info_filename = f"{prefix}_VLM_Info.txt"
    vlm_info_path = os.path.join(FOLDER_PATH, vlm_info_filename)
    
    # 如果精确匹配失败，尝试模糊匹配
    if not os.path.exists(vlm_info_path):
        print(f"⚠️  精确匹配失败，尝试模糊匹配...")
        vlm_info_files = [f for f in os.listdir(FOLDER_PATH) 
                          if f.startswith(prefix) and 'VLM_Info' in f and f.endswith('.txt')]
        
        if not vlm_info_files:
            print(f"❌ 错误: 未找到VLM Info文件")
            print(f"   期望文件名: {vlm_info_filename}")
            print(f"   搜索目录: {FOLDER_PATH}")
            # 列出目录中所有VLM_Info文件供参考
            all_vlm_files = [f for f in os.listdir(FOLDER_PATH) if 'VLM_Info' in f]
            if all_vlm_files:
                print(f"   目录中存在的VLM_Info文件:")
                for f in all_vlm_files[:5]:  # 只显示前5个
                    print(f"     - {f}")
            return None
        
        vlm_info_path = os.path.join(FOLDER_PATH, vlm_info_files[0])
        print(f"✅ 找到文件: {vlm_info_files[0]}")
    
    try:
        with open(vlm_info_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 解析关键信息
        info = {
            'user_input': '',
            'llm_target_classes': '',
            'llm_location_prompt': '',
            'llm_count': '',
            'llm_size': '',
            'llm_spatial': '',
            'vlm_source_classes': '',
            'vlm_target_classes': '',
            'actual_target_classes': '',
            'transformations': [],
            'locations': [],
            'color_mapping': [],
            'vlm_prompt': '',
            'vlm_response': '',
            'full_content': content
        }
        
        # 🔥 提取用户输入
        if '原始输入:' in content:
            start = content.find('原始输入:') + len('原始输入:')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['user_input'] = content[start:end].strip()
        
        # 🔥 提取LLM解析结果
        if '目标类别 (Target):' in content:
            start = content.find('目标类别 (Target):') + len('目标类别 (Target):')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['llm_target_classes'] = content[start:end].strip()
        
        if '空间定位提示 (Location Prompt):' in content:
            start = content.find('空间定位提示 (Location Prompt):') + len('空间定位提示 (Location Prompt):')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['llm_location_prompt'] = content[start:end].strip()
        
        if '数量需求 (Count):' in content:
            start = content.find('数量需求 (Count):') + len('数量需求 (Count):')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['llm_count'] = content[start:end].strip()
        
        if '尺寸需求 (Size):' in content:
            start = content.find('尺寸需求 (Size):') + len('尺寸需求 (Size):')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['llm_size'] = content[start:end].strip()
        
        if '空间关系 (Spatial):' in content:
            start = content.find('空间关系 (Spatial):') + len('空间关系 (Spatial):')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['llm_spatial'] = content[start:end].strip()
        
        # 🔥 提取VLM推断结果
        # 方法1: 查找"VLM推断源类别"
        if 'VLM推断源类别:' in content:
            start = content.find('VLM推断源类别:') + len('VLM推断源类别:')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['vlm_source_classes'] = content[start:end].strip()
        # 方法2: 查找"源类别 (Source):"
        elif '源类别 (Source):' in content:
            start = content.find('源类别 (Source):') + len('源类别 (Source):')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['vlm_source_classes'] = content[start:end].strip()
        
        # 查找VLM推断的目标类别（带"VLM推断"标记的）
        if 'VLM推断目标类别:' in content:
            start = content.find('VLM推断目标类别:') + len('VLM推断目标类别:')
            # 查找到"(仅供参考)"或换行符
            end = content.find('(仅供参考)', start)
            if end == -1:
                end = content.find('\n', start)
            if end == -1:
                end = len(content)
            info['vlm_target_classes'] = content[start:end].strip()
        elif '目标类别 (Target):' in content:
            # 找到所有"目标类别 (Target):"的位置
            pattern = '目标类别 (Target):'
            pos = 0
            while True:
                pos = content.find(pattern, pos)
                if pos == -1:
                    break
                # 检查后面是否有"(VLM推断)"
                check_end = content.find('\n', pos)
                if check_end == -1:
                    check_end = len(content)
                line_content = content[pos:check_end]
                
                if '(VLM推断)' in line_content or 'VLM推断' in line_content:
                    start = pos + len(pattern)
                    end = content.find('(VLM推断)', start)
                    if end == -1:
                        end = content.find('(仅供参考)', start)
                    if end == -1:
                        end = content.find('\n', start)
                    if end == -1:
                        end = len(content)
                    info['vlm_target_classes'] = content[start:end].strip()
                    break
                pos += 1
        
        # 提取实际使用的目标类别
        if '实际使用目标类别:' in content:
            start = content.find('实际使用目标类别:') + len('实际使用目标类别:')
            end = content.find('\n', start)
            if end == -1:
                end = len(content)
            actual_text = content[start:end].strip()
            # 移除"(用户指定)"标记
            actual_text = actual_text.replace('(用户指定)', '').strip()
            info['actual_target_classes'] = actual_text
        
        # 🔥 提取VLM提示词
        if '【送给VLM的提示词】' in content:
            start = content.find('【送给VLM的提示词】') + len('【送给VLM的提示词】')
            # 查找下一个分隔符
            end_markers = ['【VLM 原始响应】', '【图中存在的类别及颜色映射】', '【变换描述】', '=' * 80]
            end = len(content)
            for marker in end_markers:
                marker_pos = content.find(marker, start)
                if marker_pos != -1 and marker_pos < end:
                    end = marker_pos
            
            prompt_section = content[start:end].strip()
            # 移除分隔线
            prompt_lines = []
            for line in prompt_section.split('\n'):
                line = line.strip()
                if line and not line.startswith('='):
                    prompt_lines.append(line)
            info['vlm_prompt'] = '\n'.join(prompt_lines)
        
        # 🔥 提取VLM原始响应
        if '【VLM 原始响应】' in content:
            start = content.find('【VLM 原始响应】') + len('【VLM 原始响应】')
            end_markers = ['【图中存在的类别及颜色映射】', '【变换描述】', '【定位区域】', '=' * 80]
            end = len(content)
            for marker in end_markers:
                marker_pos = content.find(marker, start)
                if marker_pos != -1 and marker_pos < end:
                    end = marker_pos
            
            response_section = content[start:end].strip()
            # 移除分隔线
            response_lines = []
            for line in response_section.split('\n'):
                line = line.strip()
                if line and not line.startswith('='):
                    response_lines.append(line)
            info['vlm_response'] = '\n'.join(response_lines)
        
        # 提取变换描述
        if '【变换描述】' in content:
            start = content.find('【变换描述】')
            end = content.find('【定位区域】', start)
            if end == -1:
                end = len(content)
            trans_section = content[start:end]
            for line in trans_section.split('\n'):
                line = line.strip()
                if line and len(line) > 0 and line[0].isdigit() and '.' in line:
                    info['transformations'].append(line)
        
        # 提取定位区域
        if '【定位区域】' in content:
            start = content.find('【定位区域】')
            end = len(content)
            loc_section = content[start:end]
            for line in loc_section.split('\n'):
                line = line.strip()
                if line.startswith('区域'):
                    info['locations'].append(line)
        
        # 提取颜色映射（前5个类别）
        if '【图中存在的类别及颜色映射】' in content:
            start = content.find('【图中存在的类别及颜色映射】')
            end = content.find('【变换描述】', start)
            if end == -1:
                end = len(content)
            color_section = content[start:end]
            count = 0
            for line in color_section.split('\n'):
                line = line.strip()
                if line.startswith('Class ID') and count < 5:
                    info['color_mapping'].append(line)
                    count += 1
        
        print(f"✅ 成功解析VLM Info文件")
        print(f"   - 用户输入: {info['user_input'][:50]}..." if info['user_input'] else "   - 用户输入: (未找到)")
        print(f"   - LLM目标类别: {info['llm_target_classes']}")
        print(f"   - VLM源类别: {info['vlm_source_classes']}")
        print(f"   - 变换描述数量: {len(info['transformations'])}")
        print(f"   - 定位区域数量: {len(info['locations'])}")
        
        return info
        
    except Exception as e:
        print(f"❌ 读取VLM Info文件失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_ppt_from_images(prefix):
    """
    根据图片前缀创建PPT文件
    
    Args:
        prefix: 图片前缀，如 "000000_mexico_city_14"
    """
    
    # 读取VLM信息
    vlm_info = read_vlm_info(prefix)
    
    # 定义图片后缀及其显示名称（按照期望的顺序排列）
    image_order = [
        ('comparison.png', '对比图'),
        ('legend.png', '图例'),
        ('original_display.png', '原始图-展示'),
        ('original_semantic.png', '原始语义图'),
        ('modified_semantic.png', '修改后语义图'),
        ('generated_full_display.png', '生成图-展示'),
        ('mask_semantic.png', '掩码-语义'),
        ('mask_full.tif', '掩码-完整'),
        ('original.tif', '原始图-完整'),
        ('generated_full.tif', '生成图-完整'),
        ('generated_full_annotated_color_change_512x512.png', '生成图-标注(512x512)'),
    ]
    
    # 创建输出文件夹
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    # 收集存在的图片（按顺序）
    existing_images = []
    for suffix, display_name in image_order:
        image_path = os.path.join(FOLDER_PATH, f"{prefix}_{suffix}")
        if os.path.exists(image_path):
            existing_images.append((image_path, display_name, suffix))
        else:
            print(f"警告: 未找到图片 {image_path}")
    
    if not existing_images:
        print(f"错误: 未找到任何匹配前缀 '{prefix}' 的图片")
        return
    
    print(f"找到 {len(existing_images)} 张图片")
    
    # 创建PPT
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)
    
    # 添加封面页（如果有VLM信息）
    if vlm_info:
        add_title_slide(prs, prefix, vlm_info)
    
    # 定义布局策略
    single_slide_keywords = ['comparison', 'legend']  # 这些图片单独一页
    
    # 定义配对关系：修改后语义图 和 生成图展示 配对
    pair_mapping = {
        'modified_semantic.png': 'generated_full_display.png',
        'original_display.png': 'original_semantic.png',
        'mask_semantic.png': 'mask_full.tif',
        'original.tif': 'generated_full.tif',
    }
    
    processed_indices = set()
    
    for i, (image_path, display_name, suffix) in enumerate(existing_images):
        if i in processed_indices:
            continue
        
        # 判断是否需要单独一页
        is_single = any(keyword in suffix for keyword in single_slide_keywords)
        
        if is_single:
            # 单张图片一页
            add_single_image_slide(prs, image_path, display_name)
            processed_indices.add(i)
        else:
            # 检查是否有配对的图片
            paired = False
            if suffix in pair_mapping:
                target_suffix = pair_mapping[suffix]
                # 查找配对的图片
                for j in range(i + 1, len(existing_images)):
                    if j in processed_indices:
                        continue
                    _, _, next_suffix = existing_images[j]
                    if next_suffix == target_suffix:
                        # 找到配对，两张一起显示
                        image_path2, display_name2, _ = existing_images[j]
                        add_double_image_slide(prs, image_path, display_name, 
                                             image_path2, display_name2)
                        processed_indices.add(i)
                        processed_indices.add(j)
                        paired = True
                        break
            
            if not paired:
                # 没有配对，尝试和下一张图片一起显示
                if i + 1 < len(existing_images) and (i + 1) not in processed_indices:
                    image_path2, display_name2, suffix2 = existing_images[i + 1]
                    is_single2 = any(keyword in suffix2 for keyword in single_slide_keywords)
                    
                    if not is_single2:
                        add_double_image_slide(prs, image_path, display_name, 
                                             image_path2, display_name2)
                        processed_indices.add(i)
                        processed_indices.add(i + 1)
                    else:
                        add_single_image_slide(prs, image_path, display_name)
                        processed_indices.add(i)
                else:
                    add_single_image_slide(prs, image_path, display_name)
                    processed_indices.add(i)
    
    # 添加详细信息页（如果有VLM信息）
    if vlm_info:
        add_detail_info_slide(prs, vlm_info)
        add_vlm_prompt_slide(prs, vlm_info)  # 🔥 新增：VLM提示词页面
    
    # 保存PPT
    output_path = os.path.join(OUTPUT_FOLDER, f"{prefix}.pptx")
    prs.save(output_path)
    print(f"PPT已保存到: {output_path}")

def add_title_slide(prs, prefix, vlm_info):
    """添加封面页，显示任务概览"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # 空白布局
    
    # 主标题
    title_box = slide.shapes.add_textbox(Inches(1), Inches(0.5), Inches(8), Inches(0.7))
    title_frame = title_box.text_frame
    title_frame.text = "遥感变化检测生成任务"
    p = title_frame.paragraphs[0]
    p.font.size = Pt(32)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    
    # 任务ID
    id_box = slide.shapes.add_textbox(Inches(1), Inches(1.3), Inches(8), Inches(0.4))
    id_frame = id_box.text_frame
    id_frame.text = f"任务ID: {prefix}"
    p = id_frame.paragraphs[0]
    p.font.size = Pt(16)
    p.alignment = PP_ALIGN.CENTER
    
    # 任务信息框
    info_box = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(8), Inches(5))
    info_frame = info_box.text_frame
    info_frame.word_wrap = True
    
    # 🔥 用户原始输入
    p = info_frame.paragraphs[0]
    p.text = "📝 用户原始输入"
    p.font.size = Pt(18)
    p.font.bold = True
    p.space_after = Pt(8)
    
    p = info_frame.add_paragraph()
    p.text = vlm_info['user_input'] if vlm_info['user_input'] else "N/A"
    p.font.size = Pt(14)
    p.space_after = Pt(16)
    p.level = 1
    
    # 🔥 LLM解析结果
    p = info_frame.add_paragraph()
    p.text = "🤖 LLM 解析结果"
    p.font.size = Pt(18)
    p.font.bold = True
    p.space_after = Pt(8)
    
    p = info_frame.add_paragraph()
    p.text = f"目标类别: {vlm_info['llm_target_classes']}"
    p.font.size = Pt(14)
    p.level = 1
    
    p = info_frame.add_paragraph()
    p.text = f"定位提示: {vlm_info['llm_location_prompt']}"
    p.font.size = Pt(14)
    p.level = 1
    
    if vlm_info['llm_count'] and vlm_info['llm_count'] != 'N/A':
        p = info_frame.add_paragraph()
        p.text = f"数量需求: {vlm_info['llm_count']}"
        p.font.size = Pt(14)
        p.level = 1
    
    if vlm_info['llm_size'] and vlm_info['llm_size'] != 'N/A':
        p = info_frame.add_paragraph()
        p.text = f"尺寸需求: {vlm_info['llm_size']}"
        p.font.size = Pt(14)
        p.level = 1
    
    p.space_after = Pt(16)
    
    # 🔥 VLM推断结果
    p = info_frame.add_paragraph()
    p.text = "🎯 VLM 推断结果"
    p.font.size = Pt(18)
    p.font.bold = True
    p.space_after = Pt(8)
    
    p = info_frame.add_paragraph()
    p.text = f"源类别: {vlm_info['vlm_source_classes']}"
    p.font.size = Pt(14)
    p.level = 1
    
    p = info_frame.add_paragraph()
    p.text = f"目标类别(VLM): {vlm_info['vlm_target_classes']}"
    p.font.size = Pt(14)
    p.level = 1
    
    p = info_frame.add_paragraph()
    p.text = f"实际使用: {vlm_info['actual_target_classes']}"
    p.font.size = Pt(14)
    p.space_after = Pt(16)
    p.level = 1
    
    # 变换描述（缩减显示）
    if vlm_info['transformations']:
        p = info_frame.add_paragraph()
        p.text = "📋 变换描述（部分）"
        p.font.size = Pt(16)
        p.font.bold = True
        p.space_after = Pt(6)
        
        for trans in vlm_info['transformations'][:2]:  # 只显示前2个
            p = info_frame.add_paragraph()
            p.text = trans
            p.font.size = Pt(12)
            p.level = 1

def add_detail_info_slide(prs, vlm_info):
    """添加详细信息页"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    
    # 标题
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.5))
    title_frame = title_box.text_frame
    title_frame.text = "VLM 分析详细信息"
    p = title_frame.paragraphs[0]
    p.font.size = Pt(28)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    
    # 左侧：颜色映射
    left_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(4.5), Inches(6))
    left_frame = left_box.text_frame
    left_frame.word_wrap = True
    
    p = left_frame.paragraphs[0]
    p.text = "🎨 类别颜色映射"
    p.font.size = Pt(18)
    p.font.bold = True
    p.space_after = Pt(12)
    
    for color_line in vlm_info['color_mapping']:
        p = left_frame.add_paragraph()
        p.text = color_line
        p.font.size = Pt(10)
        p.font.name = 'Courier New'
        p.space_after = Pt(6)
    
    # 右侧：定位区域
    right_box = slide.shapes.add_textbox(Inches(5.2), Inches(1.2), Inches(4.3), Inches(6))
    right_frame = right_box.text_frame
    right_frame.word_wrap = True
    
    p = right_frame.paragraphs[0]
    p.text = "📍 定位区域信息"
    p.font.size = Pt(18)
    p.font.bold = True
    p.space_after = Pt(12)
    
    for loc_line in vlm_info['locations']:
        p = right_frame.add_paragraph()
        p.text = loc_line
        p.font.size = Pt(12)
        p.space_after = Pt(8)
    
    # 底部：变换描述
    if len(vlm_info['transformations']) > 2:
        bottom_box = slide.shapes.add_textbox(Inches(0.5), Inches(5.5), Inches(9), Inches(1.8))
        bottom_frame = bottom_box.text_frame
        bottom_frame.word_wrap = True
        
        p = bottom_frame.paragraphs[0]
        p.text = "📝 完整变换描述"
        p.font.size = Pt(16)
        p.font.bold = True
        p.space_after = Pt(10)
        
        for trans in vlm_info['transformations']:
            p = bottom_frame.add_paragraph()
            p.text = trans
            p.font.size = Pt(11)
            p.space_after = Pt(4)

def add_vlm_prompt_slide(prs, vlm_info):
    """🔥 新增：添加VLM提示词和响应页面"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    
    # 标题
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.5))
    title_frame = title_box.text_frame
    title_frame.text = "VLM 提示词与响应"
    p = title_frame.paragraphs[0]
    p.font.size = Pt(28)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    
    # 左侧：VLM提示词
    left_box = slide.shapes.add_textbox(Inches(0.5), Inches(1), Inches(4.5), Inches(6.2))
    left_frame = left_box.text_frame
    left_frame.word_wrap = True
    
    p = left_frame.paragraphs[0]
    p.text = "📤 送给VLM的提示词"
    p.font.size = Pt(16)
    p.font.bold = True
    p.space_after = Pt(10)
    
    if vlm_info['vlm_prompt']:
        # 截取提示词（避免过长）
        prompt_text = vlm_info['vlm_prompt']
        if len(prompt_text) > 800:
            prompt_text = prompt_text[:800] + "\n...(已截断)"
        
        p = left_frame.add_paragraph()
        p.text = prompt_text
        p.font.size = Pt(9)
        p.font.name = 'Courier New'
    else:
        p = left_frame.add_paragraph()
        p.text = "(未保存提示词)"
        p.font.size = Pt(12)
        p.font.italic = True
    
    # 右侧：VLM原始响应
    right_box = slide.shapes.add_textbox(Inches(5.2), Inches(1), Inches(4.3), Inches(6.2))
    right_frame = right_box.text_frame
    right_frame.word_wrap = True
    
    p = right_frame.paragraphs[0]
    p.text = "📥 VLM 原始响应"
    p.font.size = Pt(16)
    p.font.bold = True
    p.space_after = Pt(10)
    
    if vlm_info['vlm_response']:
        p = right_frame.add_paragraph()
        p.text = vlm_info['vlm_response']
        p.font.size = Pt(12)
        p.font.name = 'Courier New'
    else:
        p = right_frame.add_paragraph()
        p.text = "(未保存响应)"
        p.font.size = Pt(12)
        p.font.italic = True

def add_single_image_slide(prs, image_path, title):
    """添加单张图片的幻灯片"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # 空白布局
    
    # 添加标题
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.5))
    title_frame = title_box.text_frame
    title_frame.text = title
    p = title_frame.paragraphs[0]
    p.font.size = Pt(24)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    
    # 添加图片
    try:
        img = Image.open(image_path)
        img_width, img_height = img.size
        
        # 计算合适的尺寸
        max_width = Inches(9)
        max_height = Inches(6)
        
        aspect_ratio = img_width / img_height
        if aspect_ratio > max_width / max_height:
            width = max_width
            height = width / aspect_ratio
        else:
            height = max_height
            width = height * aspect_ratio
        
        left = (Inches(10) - width) / 2
        top = Inches(1.2)
        
        slide.shapes.add_picture(image_path, left, top, width=width, height=height)
    except Exception as e:
        print(f"添加图片失败 {image_path}: {e}")

def add_double_image_slide(prs, image_path1, title1, image_path2, title2):
    """添加两张图片的幻灯片（左右布局）"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    
    # 左侧图片
    add_image_to_position(slide, image_path1, title1, 
                         Inches(0.3), Inches(0.3), Inches(4.7), Inches(6.9))
    
    # 右侧图片
    add_image_to_position(slide, image_path2, title2,
                         Inches(5.2), Inches(0.3), Inches(4.7), Inches(6.9))

def add_image_to_position(slide, image_path, title, left, top, max_width, max_height):
    """在指定位置添加图片和标题"""
    # 添加标题
    title_box = slide.shapes.add_textbox(left, top, max_width, Inches(0.4))
    title_frame = title_box.text_frame
    title_frame.text = title
    p = title_frame.paragraphs[0]
    p.font.size = Pt(16)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    
    # 添加图片
    try:
        img = Image.open(image_path)
        img_width, img_height = img.size
        
        # 计算合适的尺寸
        available_height = max_height - Inches(0.5)
        
        aspect_ratio = img_width / img_height
        if aspect_ratio > max_width / available_height:
            width = max_width
            height = width / aspect_ratio
        else:
            height = available_height
            width = height * aspect_ratio
        
        img_left = left + (max_width - width) / 2
        img_top = top + Inches(0.5)
        
        slide.shapes.add_picture(image_path, img_left, img_top, width=width, height=height)
    except Exception as e:
        print(f"添加图片失败 {image_path}: {e}")

def main():
    print("=" * 60)
    print("图片转PPT工具")
    print("=" * 60)
    print(f"图片文件夹: {FOLDER_PATH}")
    print(f"输出文件夹: {OUTPUT_FOLDER}")
    print("=" * 60)
    
    prefix = input("请输入图片前缀 (例如: 000000_mexico_city_14): ").strip()
    
    if not prefix:
        print("错误: 图片前缀不能为空！")
        return
    
    print(f"\n开始处理前缀为 '{prefix}' 的图片...")
    create_ppt_from_images(prefix)

if __name__ == "__main__":
    main()

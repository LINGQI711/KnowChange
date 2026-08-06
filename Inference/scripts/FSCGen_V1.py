import os
import sys
import json
import torch
import numpy as np
import cv2
import glob
import random
from PIL import Image, ImageDraw
import torchvision.transforms as transforms
from io import BytesIO
from fpdf import FPDF
from matplotlib.colors import hex2color
import multiprocessing
from multiprocessing import Process, Queue
import time

# Diffusers & Transformers
from diffusers import (
    AutoencoderKL, 
    UNet2DConditionModel, 
    ControlNetModel,
    DDIMScheduler,
    StableDiffusionControlNetInpaintPipeline
)
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor

# 添加项目根路径 (根据你的环境调整)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 假设这些模块在你项目中存在
from models import MaskgetPipeline, get_class_info_for_dataset, run_t2l_inference_no_save, load_pipeline_with_lora
from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get,flair
from vlm import VLMAgent

# ==========================================
# 1. 配置区域
# ==========================================
CONFIG = {
    # 输入目录 (标准格式: t1, label1)
    "input_root": "/home/user/datasets/FSC-180K-sample10000",
    
    # 输出目录
    "output_root": "/home/user/Gen/data_Gen_FSC",
    
    # 模型路径
    "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
    "controlnet_path": "/home/user/datasets/local/HySCDG_ControlNet",
    
    # T2L 模型路径（参考 AutoGen_V6）
    "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
    "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
    
    # VLM 配置
    "vlm_provider": "qwen",
    "vlm_model": "qwen3-vl-flash",
    
    # 多 GPU 配置（参考 AutoGen_V8）
    # 格式: {gpu_id: num_workers}
    # 例如: {0: 2, 1: 2, 2: 2} 表示 GPU 0,1,2 各运行 2 个 worker
    "worker_gpu_map": {7:2},
    
    # PDF 可视化配置
    "pdf_sample_num": 50,
    "pdf_output": "/home/user/Gen/data_Gen_FSC/visualization.pdf",
    
    # 覆盖配置
    "override_existing": True,  # 是否覆盖已存在的文件
    "max_images": 1000  # 最大处理图片数量，0 表示无限制
}

# ==========================================
# 2. 辅助函数：目录创建、模型加载与颜色映射
# ==========================================

def make_dirs():
    """创建标准输出目录结构"""
    sub_dirs = ['t1', 't2', 'change', 'label1', 'label2', 'list', 'label1_colored', 'label2_colored', 'mask']
    for sub in sub_dirs:
        os.makedirs(os.path.join(CONFIG['output_root'], sub), exist_ok=True)
    print(f"创建输出目录: {CONFIG['output_root']}")

def create_legend_image(class_info, output_path, img_size=(400, 600)):
    """生成类别图例图片"""
    width, height = img_size
    legend_img = Image.new('RGB', (width, height), (255,255,255))
    draw = ImageDraw.Draw(legend_img)
    
    # 标题
    draw.text((10, 10), "Class Legend", fill=(0, 0, 0), font=None)
    
    # 绘制图例
    y_offset = 40
    for idx in sorted(class_info.keys()):
        info = class_info[idx]
        color = info['color']
        name = info['name']
        
        # 色块
        draw.rectangle([10, y_offset, 30, y_offset + 20], fill=tuple(color), outline=(0, 0, 0))
        
        # 文字
        draw.text((40, y_offset + 2), f"{idx}: {name}", fill=(0, 0, 0))
        
        y_offset += 30
        
        if y_offset > height - 30:
            break
    
    legend_img.save(output_path)
    print(f"图例已保存: {output_path}")

def clean_output_dirs(input_t1_dir, input_label1_dir, output_root):
    """清理输出目录中不匹配的旧文件"""
    # 获取输入文件的基础名称（不含扩展名）
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    input_basenames = set()
    for f in os.listdir(input_t1_dir):
        if f.lower().endswith(valid_extensions):
            base_name = os.path.splitext(f)[0]
            input_basenames.add(base_name)
    
    # 清理各个输出目录
    output_subdirs = ['t1', 't2', 'label1', 'label2', 'label1_colored', 'label2_colored', 'mask']
    cleaned_count = 0
    
    for subdir in output_subdirs:
        output_dir = os.path.join(output_root, subdir)
        if not os.path.exists(output_dir):
            continue
            
        for f in os.listdir(output_dir):
            base_name = os.path.splitext(f)[0]
            # 移除 _colored 后缀
            if base_name.endswith('_colored'):
                base_name = base_name[:-8]
            
            if base_name not in input_basenames:
                file_path = os.path.join(output_dir, f)
                os.remove(file_path)
                cleaned_count += 1
                print(f"   删除: {subdir}/{f}")
    
    if cleaned_count > 0:
        print(f"✅ 清理完成，共删除 {cleaned_count} 个不匹配的旧文件")
    else:
        print("✅ 输出目录干净，无需清理")

# FLAIR 颜色映射定义 (与ControlNet训练时保持一致)
lut_colors = {
    1   : '#db0e9a',
    2   : '#938e7b',
    3   : '#f80c00',
    4   : '#a97101',
    5   : '#1553ae',
    6   : '#194a26',
    7   : '#46e483',
    8   : '#f3a60d',
    9   : '#660082',
    10  : '#55ff00',
    11  : '#fff30d',
    12  : '#e4df7c',
    13  : '#3de6eb',
    14  : '#ffffff',
    15  : '#8ab3a0',
    16  : '#6b714f',
    17  : '#c5dc42',
    18  : '#9999ff',
    19  : '#000000'
}

lut_classes = {
    1   : 'building',
    2   : 'pervious surface',
    3   : 'impervious surface',
    4   : 'bare soil',
    5   : 'water',
    6   : 'coniferous',
    7   : 'deciduous',
    8   : 'brushwood',
    9   : 'vineyard',
    10  : 'herbaceous vegetation',
    11  : 'agricultural land',
    12  : 'plowed land',
    13  : 'swimming_pool',
    14  : 'snow',
    15  : 'clear cut',
    16  : 'mixed',
    17  : 'ligneous',
    18  : 'greenhouse',
    19  : 'other'
}

def convert_to_color(arr_2d: np.ndarray, palette: dict = lut_colors) -> np.ndarray:
    """将标签图转换为RGB颜色图"""
    rgb_palette = {k: tuple(int(i * 255) for i in hex2color(v)) for k, v in palette.items()}
    
    # 确保输入是二维的
    if arr_2d.ndim == 3:
        arr_2d = np.squeeze(arr_2d)
    if arr_2d.ndim == 3:
        arr_2d = arr_2d[0]
    
    arr_3d = np.zeros((arr_2d.shape[0], arr_2d.shape[1], 3), dtype=np.uint8)
    for c, i in rgb_palette.items():
        m = arr_2d == c
        arr_3d[m] = i
    return arr_3d

def get_class_info(filename):
    """根据文件名获取类别信息"""
    class_info = {}
    for idx in range(20):
        if idx == 0:
            class_info[idx] = {'name': 'background', 'color': [0, 0, 0]}
        else:
            class_info[idx] = {
                'name': lut_classes.get(idx, 'unknown'),
                'color': list(hex2color(lut_colors.get(idx, '#000000')))
            }
            class_info[idx]['color'] = [int(c * 255) for c in class_info[idx]['color']]
    return class_info

def load_models(model_path, controlnet_path, t2l_base_model, t2l_checkpoint, device="cuda"):
    """加载 SD Inpainting、ControlNet 和 T2L 模型"""
    print(f"🔄 Loading models from:\n   Base: {model_path}\n   ControlNet: {controlnet_path}\n   T2L Base: {t2l_base_model}\n   T2L Checkpoint: {t2l_checkpoint}\n   Device: {device}")
    
    # 1. 加载 SD Inpainting 和 ControlNet
    vae = AutoencoderKL.from_pretrained(os.path.join(model_path, "vae"), torch_dtype=torch.float32).to(device)
    text_encoder = CLIPTextModel.from_pretrained(os.path.join(model_path, "text_encoder"), torch_dtype=torch.float32).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(os.path.join(model_path, "tokenizer"))
    unet = UNet2DConditionModel.from_pretrained(os.path.join(model_path, "unet"), torch_dtype=torch.float32).to(device)
    controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.float32).to(device)
    scheduler = DDIMScheduler.from_pretrained(os.path.join(model_path, "scheduler"))
    feature_extractor = CLIPImageProcessor.from_pretrained(os.path.join(model_path, "feature_extractor"))
    pipe = StableDiffusionControlNetInpaintPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        controlnet=controlnet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=feature_extractor,
        requires_safety_checker=False
    ).to(device)
    print("🔄 Loading T2L model...")
    t2l_pipeline, _ = load_pipeline_with_lora(t2l_base_model, t2l_checkpoint, device=device)
    
    return pipe, t2l_pipeline

def label_to_color_image(label_map, class_info):
    """
    将单通道语义标签 (H, W) 转换为 RGB 颜色图 (H, W, 3)
    使用与ControlNet训练时一致的颜色映射
    """
    return convert_to_color(label_map, lut_colors)

def colorize_mask_to_pil(image_path, class_info):
    """读取灰度掩码并将其转换为 PIL Image 对象 (RGB)"""
    if not os.path.exists(image_path):
        return None
    img = Image.open(image_path).convert('L')
    mask = np.array(img)
    color_img = convert_to_color(mask, lut_colors)
    return Image.fromarray(color_img)

# ==========================================
# 3. PDF 生成类
# ==========================================

class PDFReport(FPDF):
    def header(self):
        pass

def generate_pdf_report(root_dir, output_file, sample_num=50):
    """生成PDF可视化报告"""
    # 准备文件
    t1_dir = os.path.join(root_dir, 't1')
    t2_dir = os.path.join(root_dir, 't2')
    label1_dir = os.path.join(root_dir, 'label1')
    label2_dir = os.path.join(root_dir, 'label2')
    
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    
    if os.path.exists(t1_dir):
        all_files = [f for f in os.listdir(t1_dir) if f.lower().endswith(valid_extensions)]
    else:
        print("错误: t1 文件夹不存在。")
        return

    total_files = len(all_files)
    if sample_num > total_files:
        sample_num = total_files
    
    all_files.sort()
    selected_files = all_files[:sample_num]

    # 初始化 PDF
    pdf = FPDF(orientation='L', unit='mm', format=(190, 340))
    pdf.set_auto_page_break(False)
    
    # 布局参数
    margin_x = 10
    margin_y = 25
    gap = 5
    img_size = 75
    
    def get_pos(row, col):
        x = margin_x + col * (img_size + gap)
        y = margin_y + row * (img_size + gap)
        return x, y

    print(f"开始生成 PDF，共 {len(selected_files)} 页...")
    
    class_info = get_class_info(selected_files[0] if selected_files else "sample.png")

    for idx, filename in enumerate(selected_files):
        pdf.add_page()
        
        # 标题
        pdf.set_font("Helvetica", 'B', 16)
        pdf.set_xy(margin_x, 10)
        pdf.cell(0, 10, f"Index: {idx+1} | File: {filename}", align='L')
        
        # 放置图片
        layout_map = [
            ('t1', 0, 0, False),
            ('label1', 0, 1, True),
            ('t2', 1, 0, False),
            ('label2', 1, 1, True)
        ]
        
        pdf.set_font("Helvetica", '', 10)
        
        for folder, row, col, need_color in layout_map:
            if folder == 't1':
                file_path = os.path.join(t1_dir, filename)
            elif folder == 't2':
                file_path = os.path.join(t2_dir, filename)
            elif folder == 'label1':
                file_path = os.path.join(label1_dir, filename)
            elif folder == 'label2':
                file_path = os.path.join(label2_dir, filename)
            
            x, y = get_pos(row, col)
            
            # 绘制标签文字
            pdf.set_xy(x, y - 6)
            pdf.cell(img_size, 5, folder, align='C')
            
            if os.path.exists(file_path):
                try:
                    if need_color:
                        pil_img = colorize_mask_to_pil(file_path, class_info)
                        if pil_img:
                            pdf.image(pil_img, x=x, y=y, w=img_size, h=img_size)
                    else:
                        pdf.image(file_path, x=x, y=y, w=img_size, h=img_size)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
            else:
                pdf.rect(x, y, img_size, img_size)
                pdf.set_xy(x, y + img_size/2 - 2)
                pdf.cell(img_size, 5, "Missing", align='C')

        # 绘制图例
        lx, ly = get_pos(0, 2)
        pdf.set_xy(lx, ly)
        pdf.set_font("Helvetica", 'B', 10)
        pdf.cell(img_size, 8, "Legend", ln=1)
        
        pdf.set_font("Helvetica", '', 8)
        keys = list(class_info.keys())
        half = (len(keys) + 1) // 2
        
        item_h = 6
        col_w = img_size / 2
        
        start_y = pdf.get_y()
        
        for i, k in enumerate(keys):
            info = class_info[k]
            color = info['color']
            name = info['name']
            
            if i < half:
                cur_x = lx
                cur_y = start_y + i * item_h
            else:
                cur_x = lx + col_w
                cur_y = start_y + (i - half) * item_h
            
            pdf.set_fill_color(color[0], color[1], color[2])
            pdf.rect(cur_x, cur_y + 1, 4, 4, 'FD')
            
            pdf.set_xy(cur_x + 6, cur_y)
            pdf.cell(col_w - 6, 6, f"{k}: {name}")

    pdf.output(output_file)
    print(f"PDF已保存为: {output_file}")

# ==========================================
# 4. 单个样本处理函数
# ==========================================

def process_single_sample(img_path, msk_path, pipe, t2l_pipeline, vlm_agent, device, output_root):
    """处理单个样本"""
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    
    # 统一使用.png格式
    output_ext = '.png'
    
    # 检查是否已生成
    t2_output_path = os.path.join(output_root, 't2', base_name + output_ext)
    label2_output_path = os.path.join(output_root, 'label2', base_name + output_ext)
    label2_colored_output_path = os.path.join(output_root, 'label2_colored', base_name + '_colored' + output_ext)
    label1_colored_output_path = os.path.join(output_root, 'label1_colored', base_name + '_colored' + output_ext)
    mask_output_path = os.path.join(output_root, 'mask', base_name + '_mask' + output_ext)
    
    # 检查是否需要跳过（仅当覆盖模式关闭时）
    override_existing = CONFIG.get('override_existing', False)
    if not override_existing and os.path.exists(t2_output_path) and os.path.exists(label2_output_path) and os.path.exists(label2_colored_output_path) and os.path.exists(label1_colored_output_path) and os.path.exists(mask_output_path):
        print(f"⏭️ 跳过已处理: {base_name}")
        return True
    
    print(f"🚀 开始处理: {base_name}")

    try:
        # 读取原始数据
        pil_image = Image.open(img_path).convert("RGB")
        original_img_np = np.array(pil_image)
        original_mask_pil = Image.open(msk_path)
        original_mask_np = np.array(original_mask_pil)
        
        # 获取数据集信息
        current_dataset = 'flair'
        current_class_info = get_class_info_for_dataset(current_dataset)
        
        # =========================================
        # Phase 1: VLM 分析与规划（按照 AutoGen_V6 顺序）
        # =========================================
        
        # Step 1: VLM 分析 (Target Classes & Layout)
        print("🧠 [VLM Step 1] 正在分析图像，提取目标类别和边界框...")
        target_classes, boxes, mask_array = vlm_agent.weighted_nature_selection(
            image_input=original_img_np,
            mask_input=original_mask_np,
            class_info=current_class_info,
            dataset_name=current_dataset
        )
        print(f"   - 检测到目标类别: {target_classes}")
        print(f"   - 检测到边界框数量: {len(boxes) if boxes else 0}")
        
        # Step 2: VLM 规划 (Transition Plan)
        print("🧠 [VLM Step 2] 正在生成转换计划...")
        transition_plan = vlm_agent.suggest_comprehensive_transition_plan(
            image_input=original_img_np,
            mask_input=original_mask_np,
            class_info=current_class_info,
            instruction=None,
            constraints="",
            dataset_name=current_dataset
        )
        print(f"📋 Transition Plan: {transition_plan}")
        
        # Step 3: VLM 规划 (Mask Plan)
        print("🧠 [VLM Step 3] 正在生成遮罩计划...")
        mask_plan = vlm_agent.suggest_balanced_mask_plan(
            image_input=original_img_np,
            mask_input=original_mask_np,
            class_info=current_class_info,
            dataset_name=current_dataset,
            restricted_classes=["building"]
        )
        print(f"📋 Mask Plan: {mask_plan}")
        
        # 准备 VLM 生成的 Mask (Layout Mask)
        if mask_array is not None:
            vlm_generated_mask = mask_array
            print(f"   - VLM 生成 mask 形状: {vlm_generated_mask.shape}")
        else:
            vlm_generated_mask = np.zeros_like(original_mask_np)
            print("   - VLM 未生成 mask，使用空 mask")
        
        # 准备 Class Info
        current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
        
        # 确保目标类别不为空
        if not target_classes:
            target_classes = ["building"]
        
        print(f"🎯 最终目标类别: {target_classes}")
        
        # T2L 布局生成（参考 AutoGen_V6）
        print("🔄 Running T2L inference...")
        t2l_result = run_t2l_inference_no_save(
            semantic_image_path=msk_path,
            mask=vlm_generated_mask,
            dataset_name=current_dataset,
            target_class_names=target_classes,
            pipe=t2l_pipeline,
            class_info=current_class_info_single
        )
        
        t2l_mask = t2l_result['mask']
        t2l_semantic = t2l_result['decoded_semantic_map']
        
        print(f"✅ T2L 推理完成，语义图形状: {t2l_semantic.shape}")
        
        # 创建一个临时对象来传递 class_info
        class DummyPipeline:
            def __init__(self, info):
                self.class_info = info
        
        dummy_pipe = DummyPipeline(current_class_info)
        
        # VLM Guided 语义修改与遮罩合并
        modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer_V5(
            self=dummy_pipe,
            input_semantic=t2l_semantic,
            input_mask=t2l_mask,
            class_info=current_class_info_single,
            transition_plan=transition_plan,
            mask_plan=mask_plan,
            min_area=100
        )

        # 图像生成（使用原来的 StableDiffusionControlNetInpaintPipeline）
        control_image_np = label_to_color_image(modified_semantic, current_class_info)
        control_image_pil = Image.fromarray(control_image_np).convert("RGB")
        
        if isinstance(final_mask_3d, np.ndarray):
            if final_mask_3d.ndim == 3:
                mask_np = final_mask_3d[0]
            else:
                mask_np = final_mask_3d
            mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8)).convert("L")
        else:
            mask_pil = Image.fromarray((np.array(final_mask_3d) * 255).astype(np.uint8)).convert("L")

        w, h = modified_semantic.shape[-1], modified_semantic.shape[-2]
        source_image = pil_image.resize((w, h), Image.LANCZOS)
        
        # 生成提示词（使用 flair.py 中的模板）
        prompt_start = flair.PROMPTS_START[np.random.randint(0, 3)]
        
        # 从 modified_semantic 中提取类别信息
        unique_classes = np.unique(modified_semantic)
        class_names = []
        for class_id in unique_classes:
            if class_id in current_class_info:
                class_info = current_class_info[class_id]
                if isinstance(class_info, dict):
                    class_name = class_info.get('name', '')
                else:
                    class_name = str(class_info)
                if class_name and class_name != 'background':
                    class_names.append(class_name)
        
        prompt_classes = " and ".join(class_names) if class_names else ""
        
        # 组合完整提示词
        full_prompt = prompt_start + prompt_classes + ", high resolution, highly detailed"
        
        print(f"📝 Prompt: {full_prompt}")
        
        output = pipe(
            prompt=full_prompt,
            image=source_image,
            mask_image=mask_pil,
            control_image=control_image_pil,
            num_inference_steps=30,
            guidance_scale=7.5,
            controlnet_conditioning_scale=1.0,
            output_type="np"
        )
        
        generated_image = output.images[0]

        # 保存结果
        Image.fromarray((generated_image * 255).astype(np.uint8)).save(t2_output_path)
        
        # 确保 modified_semantic 是二维的
        if modified_semantic.ndim == 3:
            modified_semantic = np.squeeze(modified_semantic)
        if modified_semantic.ndim == 3:
            modified_semantic = modified_semantic[0]
        
        # 保存语义图（灰度）
        Image.fromarray(modified_semantic.astype(np.uint8)).save(label2_output_path)
        
        # 保存语义图的RGB版本（上色）
        label2_colored_output_path = os.path.join(output_root, 'label2_colored', base_name + '_colored' + output_ext)
        label2_colored_np = label_to_color_image(modified_semantic, current_class_info)
        Image.fromarray(label2_colored_np).save(label2_colored_output_path)
        print(f"   - Label2 (colored): {os.path.basename(label2_colored_output_path)}")
        
        # 保存 label1 的彩色版本（上色）
        label1_colored_output_path = os.path.join(output_root, 'label1_colored', base_name + '_colored' + output_ext)
        label1_colored_np = label_to_color_image(original_mask_np, current_class_info)
        Image.fromarray(label1_colored_np).save(label1_colored_output_path)
        print(f"   - Label1 (colored): {os.path.basename(label1_colored_output_path)}")
        
        # 保存使用的遮罩（final_mask_3d）
        mask_output_path = os.path.join(output_root, 'mask', base_name + '_mask' + output_ext)
        if final_mask_3d is not None:
            if isinstance(final_mask_3d, list):
                mask_np = np.array(final_mask_3d)
            else:
                mask_np = final_mask_3d
            
            # 确保是二维的
            if mask_np.ndim == 3:
                mask_np = np.squeeze(mask_np)
            if mask_np.ndim == 3:
                mask_np = mask_np[0]
            
            # 保存遮罩（0-255）
            Image.fromarray((mask_np * 255).astype(np.uint8)).save(mask_output_path)
            print(f"   - Mask: {os.path.basename(mask_output_path)}")
        
        # 复制原始文件到输出目录（统一使用.png格式）
        t1_output_path = os.path.join(output_root, 't1', base_name + output_ext)
        label1_output_path = os.path.join(output_root, 'label1', base_name + output_ext)
        
        if not os.path.exists(t1_output_path):
            Image.open(img_path).convert("RGB").save(t1_output_path)
        if not os.path.exists(label1_output_path):
            Image.open(msk_path).convert("RGB").save(label1_output_path)
        
        print(f"✅ 完成: {base_name}")
        return True
        
    except Exception as e:
        print(f"❌ 处理失败 {base_name}: {e}")
        import traceback
        traceback.print_exc()
        return False

# ==========================================
# 5. 多进程 Worker 函数
# ==========================================

def unified_worker_process(gpu_id, config, task_queue, output_root):
    """统一工作进程函数：加载模型并处理任务队列"""
    print(f"⚙️ [Worker-{gpu_id}] 启动...")
    
    device = torch.device(f"cuda:{gpu_id}")
    
    try:
        print(f"🔄 [Worker-{gpu_id}] 加载模型...")
        
        # 加载模型
        pipe, t2l_pipeline = load_models(
            config['model_path'],
            config['controlnet_path'],
            config['t2l_base_model'],
            config['t2l_checkpoint'],
            device
        )
        
        # 初始化 VLM
        vlm_agent = VLMAgent(
            provider=config['vlm_provider'],
            model=config['vlm_model']
        )
        
        print(f"✅ [Worker-{gpu_id}] 模型加载完成")
        
        while True:
            try:
                task = task_queue.get(timeout=5)
            except Exception:
                print(f"👋 [Worker-{gpu_id}] 队列为空，退出")
                break
            
            img_path, msk_path = task
            
            try:
                process_single_sample(
                    img_path, msk_path,
                    pipe,
                    t2l_pipeline,
                    vlm_agent,
                    device,
                    output_root
                )
            except Exception as e:
                print(f"❌ [Worker-{gpu_id}] 处理失败: {e}")
                import traceback
                traceback.print_exc()
    
    except Exception as e:
        print(f"❌ [Worker-{gpu_id}] 崩溃: {e}")
        import traceback
        traceback.print_exc()
        import traceback
        traceback.print_exc()

# ==========================================
# 6. 主流程逻辑
# ==========================================

def main():
    # 创建输出目录
    make_dirs()
    
    # 扫描输入文件
    t1_dir = os.path.join(CONFIG['input_root'], 't1')
    label1_dir = os.path.join(CONFIG['input_root'], 'label1')
    
    print(f"📂 扫描输入目录: {t1_dir}")
    
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    t1_files = sorted([f for f in os.listdir(t1_dir) if f.lower().endswith(valid_extensions)])
    
    print(f"找到 {len(t1_files)} 个文件")
    
    # 配置多 GPU 映射
    WORKER_GPU_MAP = CONFIG.get('worker_gpu_map', {0: 1})
    print(f"🎮 GPU 映射: {WORKER_GPU_MAP}")
    
    # 设置多进程
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    # 创建任务队列
    task_queue = Queue()
    tasks_count = 0
    
    # 填充任务队列
    max_images = CONFIG.get('max_images', 0)
    override_existing = CONFIG.get('override_existing', False)
    
    for filename in t1_files:
        # 检查是否达到最大图片数量
        if max_images > 0 and tasks_count >= max_images:
            print(f"✅ 已达到最大处理数量: {max_images}")
            break
        
        img_path = os.path.join(t1_dir, filename)
        msk_path = os.path.join(label1_dir, filename)
        
        if not os.path.exists(msk_path):
            print(f"⚠️ 标签文件不存在: {msk_path}")
            continue
        
        # 检查是否已生成
        base_name = os.path.splitext(filename)[0]
        output_ext = '.png'
        t2_output_path = os.path.join(CONFIG['output_root'], 't2', base_name + output_ext)
        
        # 当覆盖模式开启时，强制处理所有文件
        if override_existing:
            print(f"🔄 覆盖已存在文件: {base_name}")
            # 删除相关的已存在文件
            files_to_delete = [
                os.path.join(CONFIG['output_root'], 't2', base_name + output_ext),
                os.path.join(CONFIG['output_root'], 'label2', base_name + output_ext),
                os.path.join(CONFIG['output_root'], 'label2_colored', base_name + '_colored' + output_ext),
                os.path.join(CONFIG['output_root'], 'label1_colored', base_name + '_colored' + output_ext),
                os.path.join(CONFIG['output_root'], 'mask', base_name + '_mask' + output_ext),
                os.path.join(CONFIG['output_root'], 't1', base_name + output_ext),
                os.path.join(CONFIG['output_root'], 'label1', base_name + output_ext)
            ]
            for file_path in files_to_delete:
                if os.path.exists(file_path):
                    os.remove(file_path)
            
            task_queue.put((img_path, msk_path))
            tasks_count += 1
        elif not os.path.exists(t2_output_path):
            # 当覆盖模式关闭时，只处理不存在的文件
            task_queue.put((img_path, msk_path))
            tasks_count += 1
    
    print(f"📊 待处理任务数: {tasks_count}")
    print(f"🔧 配置信息:")
    print(f"   - 覆盖模式: {'开启' if CONFIG.get('override_existing', False) else '关闭'}")
    print(f"   - 最大图片数: {'无限制' if CONFIG.get('max_images', 0) == 0 else CONFIG.get('max_images', 0)}")
    
    if tasks_count > 0:
        # 启动 Worker 进程
        procs = []
        for gpu_id, num_workers in WORKER_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(
                    target=unified_worker_process,
                    args=(gpu_id, CONFIG, task_queue, CONFIG['output_root'])
                )
                p.start()
                procs.append(p)
                # 错开启动时间，避免显存冲突
                time.sleep(5)
        
        # 等待所有进程完成
        for p in procs:
            p.join()
        
        print("✅ 所有任务全部完成")
    else:
        print("🎉 所有任务已存在，无需处理")
    
    # 生成图例
    print(f"\n📊 生成类别图例...")
    legend_output_path = os.path.join(CONFIG['output_root'], 'legend.png')
    class_info = get_class_info("sample.png")
    create_legend_image(class_info, legend_output_path)
    print(f"图例已保存: {legend_output_path}")
    
    # 生成PDF可视化
    print(f"\n📊 生成PDF可视化报告 (样本数: {CONFIG['pdf_sample_num']})...")
    generate_pdf_report(
        root_dir=CONFIG['output_root'],
        output_file=CONFIG['pdf_output'],
        sample_num=CONFIG['pdf_sample_num']
    )

if __name__ == "__main__":
    main()

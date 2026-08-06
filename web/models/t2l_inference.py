# t2l_inference.py
import torch
from diffusers import FluxFillPipeline
from diffusers.utils import load_image
import os
from safetensors.torch import load_file
from diffusers import FluxTransformer2DModel
from PIL import Image
from typing import Dict, Tuple, Any, Optional, List,Union
import numpy as np
import random
from scipy import ndimage
import time
from utils import SemanticMapProcessor
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from scipy import fftpack
from scipy.ndimage import gaussian_filter
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import cdist
from scipy.ndimage import sobel, generic_gradient_magnitude
from scipy.spatial.distance import cdist
import cv2

def get_class_name(class_info, class_id):
    """
    统一获取类别名称的辅助函数
    处理两种格式：
    1. 简单字符串: {0: "background", 1: "building"}
    2. 字典格式: {0: {'name': 'background', 'color': [0,0,0]}}
    """
    class_data = class_info.get(class_id)
    
    if class_data is None:
        return f"Unknown_{class_id}"
    
    # 如果是字典格式（SkySA），提取 'name' 字段
    if isinstance(class_data, dict):
        return class_data.get('name', f"Unknown_{class_id}")
    
    # 如果是字符串格式（其他数据集），直接返回
    if isinstance(class_data, str):
        return class_data
    
    return f"Unknown_{class_id}"
def load_pipeline_with_lora(base_model_path: str, lora_checkpoint_path: str, device: str = 'cuda'):
    """
    加载基础 FLUX pipeline 并动态应用 LoRA 权重，同时打印 LoRA 参数量。
    """
    print(f"🔄 正在加载基础 FLUX pipeline...")
    pipe = FluxFillPipeline.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )

    # ==========================================
    # 🔥 新增：计算 LoRA 参数量
    # ==========================================
    try:
        # 1. 确定实际的文件路径 (处理传入的是目录还是文件的情况)
        lora_file_path = lora_checkpoint_path
        if os.path.isdir(lora_checkpoint_path):
            # 如果是目录，尝试寻找标准的 safetensors 文件
            potential_file = os.path.join(lora_checkpoint_path, "pytorch_lora_weights.safetensors")
            if os.path.exists(potential_file):
                lora_file_path = potential_file
            else:
                # 尝试找 bin 文件
                potential_bin = os.path.join(lora_checkpoint_path, "pytorch_lora_weights.bin")
                if os.path.exists(potential_bin):
                    lora_file_path = potential_bin

        # 2. 读取权重并计算
        if os.path.isfile(lora_file_path):
            if lora_file_path.endswith(".safetensors"):
                state_dict = load_file(lora_file_path)
            else:
                state_dict = torch.load(lora_file_path, map_location="cpu")
            
            # 计算参数总数 (numel 获取元素个数)
            lora_params_count = sum(p.numel() for p in state_dict.values())
            
            # 打印结果
            print(f"📊 [LoRA 统计] 参数数量: {lora_params_count:,}")
            print(f"📊 [LoRA 统计] 参数量 (M): {lora_params_count / 1e6:.2f} M")
            print(f"📊 [LoRA 统计] 参数量 (B): {lora_params_count / 1e9:.4f} B")
        else:
            print(f"⚠️ 无法定位 LoRA 文件以计算参数量: {lora_file_path}")

    except Exception as e:
        print(f"⚠️ 计算 LoRA 参数量时出错 (不影响模型加载): {e}")
    # ==========================================

    print(f"🔄 正在从 '{lora_checkpoint_path}' 动态加载 LoRA 权重...")
    pipe.load_lora_weights(lora_checkpoint_path)
    
    print(f"🔄 正在将模型移动到 {device} 设备...")
    pipe.to(device)

    print(f"✅ 成功加载并应用 LoRA 权重 (Device: {device})！")
    return pipe, "dynamic_lora_loading"


def verify_model_loaded(pipe, load_method):
    """验证模型加载状态"""
    print(f"\n🔍 验证模型加载状态 (方法: {load_method}):")
    print("="*50)
    
    transformer = pipe.transformer
    
    total_params = sum(p.numel() for p in transformer.parameters())
    trainable_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    
    print(f"📊 模型信息:")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  设备: {next(transformer.parameters()).device}")
    print(f"  数据类型: {next(transformer.parameters()).dtype}")
    
    if hasattr(transformer, 'config'):
        config = transformer.config
        print(f"  模型类型: {config.__class__.__name__}")
        if hasattr(config, 'num_layers'):
            print(f"  层数: {config.num_layers}")
        if hasattr(config, 'hidden_size'):
            print(f"  隐藏层大小: {config.hidden_size}")
    
    print(f"✅ 模型验证完成")


def generate_image_with_finetuned_model(
    pipe, 
    image_path, 
    mask_path, 
    prompt, 
    prompt_2, 
    save_path, 
    original_size,
    seed=None,
    guidance_scale=40.0,
    num_inference_steps=50,
    strength=0.8
):
    """使用微调模型生成图像 - 保持原始尺寸，支持多样性控制"""
    print("\n🖼️  开始图像生成...")
    print("="*60)
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"原图不存在: {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"掩码不存在: {mask_path}")
    
    print("📂 加载输入图像和掩码...")
    image = load_image(image_path)
    mask = load_image(mask_path)
    
    print(f"  原图尺寸: {image.size}")
    print(f"  掩码尺寸: {mask.size}")
    print(f"  目标输出尺寸: {original_size}")
    print(f"  提示词: {prompt}")
    print(f"  详细提示词: {prompt_2}")
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
        print(f"  使用随机种子: {seed}")
    else:
        print(f"  使用固定种子: {seed}")
    
    generation_params = {
        "prompt": prompt,
        "prompt_2": prompt_2,
        "image": image,
        "mask_image": mask,
        "height": original_size[1],
        "width": original_size[0],
        "guidance_scale": guidance_scale,
        "num_inference_steps": num_inference_steps,
        "max_sequence_length": 512,
        "generator": torch.Generator(device="cuda").manual_seed(seed),
        "strength": strength
    }
    
    print("🎨 生成参数:")
    print(f"  尺寸: {generation_params['height']}x{generation_params['width']}")
    print(f"  引导尺度: {generation_params['guidance_scale']}")
    print(f"  推理步数: {generation_params['num_inference_steps']}")
    print(f"  修改强度: {generation_params['strength']}")
    print(f"  随机种子: {seed}")
    
    print("🔄 开始生成...")
    with torch.no_grad():
        result = pipe(**generation_params)
    
    output_image = result.images[0]
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    output_image.save(save_path)
    
    print(f"✅ 图像生成完成！")
    print(f"  保存路径: {save_path}")
    print(f"  输出尺寸: {output_image.size}")
    
    return output_image


def generate_class_mask(semantic_map: np.ndarray, mask_ratio_range=(0.1, 0.5)):
    """按类别生成遮罩：随机选择多个类别进行遮罩（推理时需要遮罩更多）"""
    h, w = semantic_map.shape
    
    # 获取所有类别（排除背景0）
    unique_classes = np.unique(semantic_map)
    unique_classes = unique_classes[unique_classes != 0]
    
    if len(unique_classes) == 0:
        return np.zeros((h, w), dtype=bool), []
    
    # 推理时遮罩更多类别 - 基于目标遮罩比例计算需要的类别数
    target_ratio = np.random.uniform(*mask_ratio_range)
    
    # 计算每个类别的占比
    class_ratios = {}
    total_pixels = h * w
    for class_id in unique_classes:
        class_pixels = np.sum(semantic_map == class_id)
        class_ratios[class_id] = class_pixels / total_pixels
    
    # 按类别大小排序，优先选择大类别
    sorted_classes = sorted(unique_classes, key=lambda x: class_ratios[x], reverse=True)
    
    # 贪心选择类别直到达到目标遮罩比例
    selected_classes = []
    current_ratio = 0.0
    
    for class_id in sorted_classes:
        if current_ratio >= target_ratio:
            break
        selected_classes.append(class_id)
        current_ratio += class_ratios[class_id]
    
    # 确保至少选择2个类别（如果有的话）
    if len(selected_classes) < 2 and len(unique_classes) >= 2:
        remaining_classes = [c for c in unique_classes if c not in selected_classes]
        if remaining_classes:
            selected_classes.append(np.random.choice(remaining_classes))
    
    # 生成遮罩
    mask = np.zeros((h, w), dtype=bool)
    for class_id in selected_classes:
        mask |= (semantic_map == class_id)
    
    return mask, selected_classes


def generate_square_mask(semantic_map: np.ndarray, mask_ratio_range=(0.2, 0.6)):
    """
    生成多个较大的随机正方形遮罩
    修改要求：自动选择 8-12 个较大的正方形区域
    """
    h, w = semantic_map.shape
    mask = np.zeros((h, w), dtype=bool)
    
    # 1. 设置数量范围：8 到 12 个 (randint 右侧是开区间，所以写13)
    num_squares = np.random.randint(0, 13)
    
    # 2. 定义"较大"的尺寸范围
    # 逻辑：边长为图像最小边的 1/8 到 1/4
    # 对于 512x512 的图，边长约在 64 到 128 像素之间，这属于"较大"的范围
    min_dim = min(h, w)
    min_side = int(min_dim / 8)  # 约 12.5%
    max_side = int(min_dim / 4)  # 约 25%
    
    # 增加一个绝对最小值的保护，防止图像太小时正方形过小
    min_side = max(32, min_side)
    max_side = max(min_side + 10, max_side)
    
    # print(f"🔲 生成正方形遮罩: 数量={num_squares}, 边长范围=[{min_side}, {max_side}]")
    
    for _ in range(num_squares):
        # 随机边长
        side_length = np.random.randint(min_side, max_side)
        
        # 随机位置
        max_y = max(0, h - side_length)
        max_x = max(0, w - side_length)
        
        y1 = np.random.randint(0, max_y + 1) if max_y > 0 else 0
        x1 = np.random.randint(0, max_x + 1) if max_x > 0 else 0
        y2 = min(y1 + side_length, h)
        x2 = min(x1 + side_length, w)
        
        mask[y1:y2, x1:x2] = True
        
    return mask, []



def generate_rectangle_mask(semantic_map: np.ndarray, mask_ratio_range=(0.1, 0.5)):
    """生成多个随机矩形遮罩"""
    h, w = semantic_map.shape
    mask = np.zeros((h, w), dtype=bool)
    
    target_ratio = np.random.uniform(*mask_ratio_range)
    target_pixels = int(h * w * target_ratio)
    
    # 生成多个矩形
    num_rectangles = np.random.randint(0, 3)  # 2-3个矩形
    pixels_per_rect = target_pixels // num_rectangles
    
    for _ in range(num_rectangles):
        # 随机宽高比
        aspect_ratio = np.random.uniform(0.5, 2.0)
        
        # 计算矩形尺寸
        rect_h = int(np.sqrt(pixels_per_rect / aspect_ratio))
        rect_w = int(rect_h * aspect_ratio)
        rect_h = max(1, min(rect_h, h))
        rect_w = max(1, min(rect_w, w))
        
        # 随机选择位置
        max_y = max(0, h - rect_h)
        max_x = max(0, w - rect_w)
        
        y1 = np.random.randint(0, max_y + 1) if max_y > 0 else 0
        x1 = np.random.randint(0, max_x + 1) if max_x > 0 else 0
        y2 = min(y1 + rect_h, h)
        x2 = min(x1 + rect_w, w)
        
        mask[y1:y2, x1:x2] = True
    
    return mask, []


def generate_connected_component_mask(semantic_map: np.ndarray, mask_ratio_range=(0.1, 0.5)):
    """
    基于连通域生成遮罩：选择少量连通域进行遮罩（推理时适度挑战）
    """
    h, w = semantic_map.shape
    
    # 获取所有类别（排除背景0）
    unique_classes = np.unique(semantic_map)
    unique_classes = unique_classes[unique_classes != 0]
    
    if len(unique_classes) == 0:
        return np.zeros((h, w), dtype=bool), []
    
    # 分析每个类别的连通域
    all_components = []  # (class_id, component_id, component_mask, component_size)
    
    for class_id in unique_classes:
        class_mask = (semantic_map == class_id)
        labeled_array, num_components = ndimage.label(class_mask)
        
        for comp_id in range(1, num_components + 1):
            comp_mask = (labeled_array == comp_id)
            comp_size = np.sum(comp_mask)
            all_components.append((class_id, comp_id, comp_mask, comp_size))
    
    if not all_components:
        return np.zeros((h, w), dtype=bool), []
    
    # 按连通域大小排序，优先选择中等大小的连通域
    all_components.sort(key=lambda x: x[3])  # 按大小排序
    
    # 选择少量连通域
    target_ratio = np.random.uniform(*mask_ratio_range)
    target_pixels = int(h * w * target_ratio)
    
    selected_components = []
    current_pixels = 0
    selected_classes = set()
    
    # 从不同大小的连通域中选择
    num_components = len(all_components)
    indices_to_try = list(range(num_components))
    np.random.shuffle(indices_to_try)
    
    # 限制连通域数量：最多3个
    max_components = min(3, num_components)
    
    for idx in indices_to_try:
        if current_pixels >= target_pixels or len(selected_components) >= max_components:
            break
            
        class_id, comp_id, comp_mask, comp_size = all_components[idx]
        class_count = sum(1 for c, _, _, _ in selected_components if c == class_id)
        if class_count >= 1:  # 每个类别最多选1个连通域
            continue
            
        selected_components.append((class_id, comp_id, comp_mask, comp_size))
        current_pixels += comp_size
        selected_classes.add(class_id)
    
    # 确保至少选择1个连通域
    if len(selected_components) == 0 and len(all_components) >= 1:
        idx = np.random.choice(len(all_components))
        class_id, comp_id, comp_mask, comp_size = all_components[idx]
        selected_components.append((class_id, comp_id, comp_mask, comp_size))
        selected_classes.add(class_id)
    
    # 生成最终遮罩
    mask = np.zeros((h, w), dtype=bool)
    for _, _, comp_mask, _ in selected_components:
        mask |= comp_mask
    
    return mask, list(selected_classes)

def generate_multi_class_bounding_box_mask(semantic_map: np.ndarray, mask_ratio_range=(0.2, 0.9)):
    """
    多类别外接矩形遮罩：选择多个类别，为每个类别的连通域生成外接矩形遮罩
    让模型在一张图片中学习添加多个完整类别
    """
    h, w = semantic_map.shape
    total_pixels = h * w
    
    # 获取所有类别（排除背景0）
    unique_classes = np.unique(semantic_map)
    unique_classes = unique_classes[unique_classes != 0]
    
    if len(unique_classes) == 0:
        return np.zeros((h, w), dtype=bool), []
    
    # 分析每个类别的连通域外接矩形信息（复用上面的逻辑）
    class_bbox_info = {}
    
    for class_id in unique_classes:
        class_mask = (semantic_map == class_id)
        labeled_array, num_components = ndimage.label(class_mask)
        
        component_bboxes = []
        total_bbox_area = 0
        
        for comp_id in range(1, num_components + 1):
            comp_mask = (labeled_array == comp_id)
            y_coords, x_coords = np.where(comp_mask)
            
            if len(y_coords) > 0:
                y_min, y_max = y_coords.min(), y_coords.max()
                x_min, x_max = x_coords.min(), x_coords.max()
                
                bbox_area = (y_max - y_min + 1) * (x_max - x_min + 1)
                actual_pixels = np.sum(comp_mask)
                
                component_bboxes.append({
                    'bbox': (y_min, y_max, x_min, x_max),
                    'area': bbox_area,
                    'actual_pixels': actual_pixels,
                    'fill_ratio': actual_pixels / bbox_area
                })
                total_bbox_area += bbox_area
        
        if component_bboxes:
            actual_pixels = np.sum(class_mask)
            total_bbox_ratio = total_bbox_area / total_pixels
            
            class_bbox_info[class_id] = {
                'component_bboxes': component_bboxes,
                'total_bbox_area': total_bbox_area,
                'total_bbox_ratio': total_bbox_ratio,
                'actual_pixels': actual_pixels,
                'num_components': num_components,
                'avg_fill_ratio': actual_pixels / total_bbox_area
            }
    
    # 选择多个类别进行遮罩
    target_ratio = np.random.uniform(*mask_ratio_range)
    
    # 按照外接矩形大小排序，优先选择中等大小的类别
    sorted_classes = sorted(class_bbox_info.keys(), 
                           key=lambda x: class_bbox_info[x]['total_bbox_ratio'])
    
    selected_classes = []
    total_mask_ratio = 0.0
    mask = np.zeros((h, w), dtype=bool)
    
    # 贪心选择类别，直到达到目标比例
    for class_id in sorted_classes:
        info = class_bbox_info[class_id]
        if total_mask_ratio + info['total_bbox_ratio'] <= target_ratio:
            selected_classes.append(class_id)
            total_mask_ratio += info['total_bbox_ratio']
            
            # 添加该类别的所有外接矩形到遮罩中
            for bbox_info in info['component_bboxes']:
                y_min, y_max, x_min, x_max = bbox_info['bbox']
                mask[y_min:y_max+1, x_min:x_max+1] = True
        
        if total_mask_ratio >= target_ratio * 0.8:  # 达到目标的80%就可以停止
            break
    
    # 如果没有选择到任何类别，至少选择一个最小的
    if len(selected_classes) == 0:
        smallest_class = min(class_bbox_info.keys(), 
                           key=lambda x: class_bbox_info[x]['total_bbox_ratio'])
        selected_classes = [smallest_class]
        info = class_bbox_info[smallest_class]
        for bbox_info in info['component_bboxes']:
            y_min, y_max, x_min, x_max = bbox_info['bbox']
            mask[y_min:y_max+1, x_min:x_max+1] = True
    
    print(f"📦 多类别外接矩形遮罩:")
    print(f"   - 选中类别: {selected_classes}")
    print(f"   - 目标遮罩比例: {target_ratio:.3f}")
    print(f"   - 实际遮罩比例: {np.sum(mask) / total_pixels:.3f}")
    for class_id in selected_classes:
        info = class_bbox_info[class_id]
        print(f"   - 类别 {class_id}: {info['num_components']} 个连通域, "
              f"占比 {info['total_bbox_ratio']:.3f}")
    
    return mask, selected_classes

def generate_random_mask(semantic_map: np.ndarray, mask_ratio_range=(0.1, 0.3)):
    """生成基于语义的随机mask"""
    
    strategies = ['class', 'square', 'rectangle', 'connected_component', 'multi_class_bounding_box_mask']
    
    # 设置策略权重 
    # 注意：这里将 'square' 设为 1.0 以启用你的新逻辑，你可以根据需要平衡其他策略
    weights = {
        'rectangle': 0.4,           
        'class': 0.0,              
        'square': 0.6,              # 🔥 设为 1.0 以使用修改后的正方形策略
        'connected_component': 0.0,   
        'multi_class_bounding_box_mask': 0.0
    }
    
    # 构建权重列表
    weight_list = [weights[strategy] for strategy in strategies]
    
    # 归一化权重（防止和为0报错）
    total_weight = sum(weight_list)
    if total_weight == 0:
        # 如果全为0，默认使用 square
        weight_list = [0, 1.0, 0, 0, 0]
    else:
        weight_list = [w / total_weight for w in weight_list]
    
    # 根据权重随机选择策略
    strategy = np.random.choice(strategies, p=weight_list)
    
    # 根据策略生成遮罩
    if strategy == 'class':
        mask, _ = generate_class_mask(semantic_map, mask_ratio_range)
    elif strategy == 'square':
        # 调用修改后的正方形生成函数
        mask, _ = generate_square_mask(semantic_map, mask_ratio_range)
    elif strategy == 'rectangle':
        mask, _ = generate_rectangle_mask(semantic_map, mask_ratio_range)
    elif strategy == 'connected_component':
        mask, _ = generate_connected_component_mask(semantic_map, mask_ratio_range)
    elif strategy == 'multi_class_bounding_box_mask':
        mask, _ = generate_multi_class_bounding_box_mask(semantic_map, mask_ratio_range)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    return mask


def create_inference_processor(jsonl_path=None, target_size=None, resize_mode='none'):
    """创建推理用的语义图处理器"""
    if target_size is None:
        resize_mode = 'none'
    
    processor = SemanticMapProcessor(
        jsonl_path=jsonl_path,
        target_size=target_size or 512,
        resize_mode=resize_mode
    )
    return processor


def get_priority_colors():
    """获取优先使用的明显颜色列表"""
    priority_colors = [
        (255, 0, 0),      # red
        (0, 0, 255),      # blue
        (0, 255, 0),      # green
        (255, 255, 0),    # yellow
        (255, 0, 255),    # magenta
        (0, 255, 255),    # cyan
        (255, 128, 0),    # orange
        (128, 0, 255),    # purple
        (255, 192, 203),  # pink
        (255, 215, 0),    # gold
        (255, 20, 147),   # deep pink
        (50, 205, 50),    # lime green
        (255, 140, 0),    # dark orange
        (138, 43, 226),   # blue violet
        (220, 20, 60),    # crimson
        (0, 191, 255),    # deep sky blue
        (255, 69, 0),     # red orange
        (255, 105, 180),  # hot pink
        (165, 42, 42),    # brown
        (128, 128, 128),  # gray
    ]
    return priority_colors


def rgb_to_class_id(rgb_image: np.ndarray, dataset_name: str) -> np.ndarray:
    """将RGB语义图转换为类别ID图"""
    if dataset_name == 'openearthmap':
        color_to_class = {
            (0, 0, 0): 0,
            (128, 0, 0): 1,
            (0, 255, 36): 2,
            (148, 148, 148): 3,
            (255, 255, 255): 4,
            (34, 97, 38): 5,
            (0, 69, 255): 6,
            (75, 181, 73): 7,
            (255, 0, 0): 8,
            (156, 156, 156): 9,
        }
    else:
        color_to_class = {
            (255, 255, 255): 0,
            (255, 0, 0): 1,
            (0, 255, 0): 2,
            (0, 0, 255): 3,
        }
    
    class_map = np.zeros((rgb_image.shape[0], rgb_image.shape[1]), dtype=np.uint8)
    
    for color, class_id in color_to_class.items():
        mask = np.all(rgb_image == color, axis=2)
        class_map[mask] = class_id
    
    return class_map
def convert_class_info_to_string_format(class_info: Dict) -> Dict:
    """
    将详细格式的类别信息转换为字符串格式
    
    Args:
        class_info: 详细格式的类别信息 {id: {'name': str, 'color': list, 'hex': str}}
    
    Returns:
        字符串格式的类别信息 {id: class_name}
    
    Examples:
        >>> detailed = {
        ...     0: {'name': 'sky', 'color': [135, 206, 235], 'hex': '#87CEEB'},
        ...     1: {'name': 'building', 'color': [128, 128, 128], 'hex': '#808080'}
        ... }
        >>> convert_class_info_to_string_format(detailed)
        {0: 'sky', 1: 'building'}
    """
    if not class_info:
        return {}
    
    result = {}
    for class_id, info in class_info.items():
        if isinstance(info, dict):
            result[class_id] = info.get('name', f'class_{class_id}')
        else:
            # 如果已经是字符串格式，直接使用
            result[class_id] = str(info)
    
    return result


def process_semantic_image_for_inference(
    image_input: Union[str, Image.Image, np.ndarray], # 修改：支持多种输入
    mask_path: Union[str, np.ndarray, None] = None,
    dataset_name: str = 'openearthmap',
    jsonl_path: str = None,
    resize_mode: str = 'none',
    mask_ratio_range: tuple = (0.1, 0.3),
    generate_mask: bool = False,
    target_class_names: List[str] = None,
    square_size: int = 50,
    square_position: str = 'center',
    save_output: bool = True,
    save_dir: str = '/home/xujiakun/wellbeing/qyy_data/qyy/FineTuning-SD-with-CN/VLM_Position/Temp',
    top_k: int = 1,
    add_color_blocks: bool = False,
    class_info: Dict[int, str] = None,  # 🆕 新增参数：外部传入的类别信息
    class_color_map: Dict[int, Tuple[int, int, int]] = None,  # 🆕 新增参数：用户提供的类别ID到颜色的映射
) -> Dict[str, Any]:
    """
    处理推理用的语义图像
    
    参数说明:
        add_color_blocks: bool, 默认True
            - True: 在白色区域添加目标类别的色块(用于引导模型生成)
            - False: 不在图像中添加色块,但仍会为目标类别分配颜色并包含在提示词中
        
        class_info: Dict[int, str], 默认None
            - None: 内部自动处理类别信息(根据dataset_name和jsonl_path)
            - Dict: 外部传入的类别映射 {class_id: class_name}
                   例如: {1: "Building", 2: "Road", 3: "Vegetation"}
        
        class_color_map: Dict[int, Tuple[int, int, int]], 默认None
            - None: 使用随机颜色映射
            - Dict: 用户提供的类别ID到RGB颜色的映射
                   例如: {1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255)}
                   当提供此参数时，将使用用户指定的颜色进行映射
    
    正确流程:
    1. 黑色区域(mask=False): 保持原有内容
    2. 白色区域(mask=True):
       - 如果 add_color_blocks=True: 添加新类别色块,供模型生成时参考
       - 如果 add_color_blocks=False: 不添加色块,但目标类别仍会被识别、分配颜色、包含在提示词中
    3. 将处理后的图片输入Flux模型生成布局
    """
    import os
    import random
    import math
    import time
    from datetime import datetime
    from scipy import ndimage
    
    # 🎲 每次运行都使用不同的随机种子
    random_seed = int(time.time() * 1000) % 100000
    random.seed(random_seed)
    np.random.seed(random_seed)
    print(f"🎲 使用随机种子: {random_seed}")
    
    if target_class_names is None:
        target_class_names = ["Bareland"]
    
    if isinstance(image_input, str):
        print(f"🚀 开始处理路径图像: {os.path.basename(image_input)}")
        semantic_image = Image.open(image_input).convert('L') # 语义图通常是单通道
    elif isinstance(image_input, Image.Image):
        print("🚀 开始处理传入的 PIL 图像对象")
        semantic_image = image_input.convert('L')
    elif isinstance(image_input, np.ndarray):
        print("🚀 开始处理传入的 Numpy 数组")
        semantic_image = Image.fromarray(image_input).convert('L')
    else:
        raise ValueError("Unsupported image_input type. Must be path, PIL Image, or Numpy array.")

    # 🆕 检查是否使用外部传入的class_info
    use_external_class_info = class_info is not None
    if use_external_class_info:
        print(f"📋 使用外部传入的类别信息 (共 {len(class_info)} 个类别)")
        print(f"   类别映射: {class_info}")
    else:
        print(f"🔄 将内部自动处理类别信息 (数据集: {dataset_name})")
    
    original_size = semantic_image.size
    print(f"📐 图像尺寸: {original_size}")
    
    semantic_processor = create_inference_processor(jsonl_path, target_size=None, resize_mode='none')
    
    semantic_map = np.array(semantic_image)
    original_semantic_map = semantic_map.copy()
    print(f"原始语义图的维度：{semantic_map.ndim}")
    if semantic_map.ndim == 3:
        if semantic_map.shape[2] == 3:
            semantic_map = rgb_to_class_id(semantic_map, dataset_name)
            print("semantic_map.shape[2] == 3, 已转换为类别ID图")
        elif semantic_map.shape[2] == 1:
            semantic_map = semantic_map.squeeze(2)
            print("semantic_map.shape[2] == 1, 已去除单通道维度")
        else:
            raise ValueError(f"不支持的语义图通道数: {semantic_map.shape[2]}")
    
    if semantic_map.ndim != 2:
        raise ValueError(f"语义图必须是2D,当前形状: {semantic_map.shape}")
    
    print(f"📊 原始语义图统计: 形状={semantic_map.shape}, 唯一值={len(np.unique(semantic_map))}")
    print(f"   唯一类别ID: {sorted(np.unique(semantic_map))}")
    
    # 生成或加载遮罩
    if generate_mask or mask_path is None:
        print("🎭 生成随机遮罩...")
        mask = generate_random_mask(
            semantic_map=semantic_map,
            mask_ratio_range=mask_ratio_range
        )
        print(f"   生成的遮罩比例: {mask.sum() / mask.size:.3f}")
    else:
        # 处理传入的遮罩
        if isinstance(mask_path, np.ndarray):
            print("🎯 使用传入的 Mask 数组...")
            mask = mask_path.copy()
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            if mask.shape[:2] != (original_size[1], original_size[0]):
                print(f"   🔄 调整 Mask 尺寸: {mask.shape[:2]} -> {(original_size[1], original_size[0])}")
                mask_pil = Image.fromarray(mask.astype(np.uint8))
                mask_pil = mask_pil.resize(original_size, Image.NEAREST)
                mask = np.array(mask_pil)
            mask = mask > 0
            print(f"   ✅ Mask 数组加载完成,遮罩比例: {mask.sum() / mask.size:.3f}")
            
        elif isinstance(mask_path, str):
            print(f"📂 加载指定遮罩: {os.path.basename(mask_path)}")
            mask_image = Image.open(mask_path)
            if mask_image.size != original_size:
                print(f"   🔄 调整 Mask 尺寸: {mask_image.size} -> {original_size}")
                mask_image = mask_image.resize(original_size, Image.NEAREST)
            mask = np.array(mask_image)
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            mask = mask > 0
            print(f"   ✅ Mask 文件加载完成,遮罩比例: {mask.sum() / mask.size:.3f}")
        else:
            raise TypeError(f"mask_path 类型错误: {type(mask_path)}")
    
    # 🔥 明确遮罩区域的含义
    print(f"\n🎭 遮罩区域划分:")
    print(f"   🖤 黑色区域 (mask=False): {(~mask).sum()} 像素 ({(~mask).sum()/mask.size:.3f}) - 保持原有内容")
    if add_color_blocks:
        print(f"   ⚪ 白色区域 (mask=True): {mask.sum()} 像素 ({mask.sum()/mask.size:.3f}) - 模型生成区域,将添加新色块")
    else:
        print(f"   ⚪ 白色区域 (mask=True): {mask.sum()} 像素 ({mask.sum()/mask.size:.3f}) - 模型生成区域,不添加新色块")
    
    img_id = dataset_name
    
    # 🆕 处理数据集相关逻辑 - 如果外部传入class_info则跳过
    class_info_current = None
    dataset_class_info = None
    
    if use_external_class_info:
        # 使用外部传入的class_info
        print(f"\n✅ 使用外部类别信息,跳过内部处理")
        class_info_current = class_info
        dataset_class_info = class_info
        processed_map = semantic_map.copy()  # 直接使用原始语义图
        
    else:
        # 内部自动处理
        print(f"\n🔄 内部自动处理类别信息...")
        if dataset_name == 'skysa':
            if jsonl_path is None:
                raise ValueError("SkySA 数据集需要提供 jsonl_path")
            
            from scripts import (
                build_class_info_for_image,
                build_extended_class_info,
                convert_semantic_map_to_combined
            )
            
            base_name = os.path.splitext(os.path.basename(img_id))[0]
            ann_list = semantic_processor.jsonl_map.get(base_name, [])
            class_info_current = build_class_info_for_image(base_name)
            class_info_current = build_extended_class_info(class_info_current, return_string_format=True)
            processed_map = convert_semantic_map_to_combined(
                semantic_map,
                dataset_name='skysa',
                skysa_ann_list=ann_list,
                skysa_class_info=class_info_current
            )
            dataset_class_info = class_info_current
            dataset_class_info = convert_class_info_to_string_format(dataset_class_info)
        else:
            from scripts import (
                build_class_info_for_image,
                build_extended_class_info,
                convert_semantic_map_to_combined
            )
            base_name = os.path.splitext(os.path.basename(img_id))[0]
            class_info_current = build_class_info_for_image(base_name)
            class_info_current = build_extended_class_info(class_info_current, return_string_format=True)
            print(class_info_current)
            processed_map = convert_semantic_map_to_combined(
                semantic_map,
                dataset_name=dataset_name,
                skysa_ann_list=None,
                skysa_class_info=class_info_current
            )
            dataset_class_info = class_info_current
            dataset_class_info = convert_class_info_to_string_format(dataset_class_info)

    print(f"📊 处理后语义图统计: 形状={processed_map.shape}, 唯一值={len(np.unique(processed_map))}")
    print(f"   唯一类别ID: {sorted(np.unique(processed_map))}")
    print(f"   类别信息: {dataset_class_info}")
    
    # 只获取当前图像中实际存在的类别
    unique_classes_in_image = np.unique(processed_map)
    unique_classes_in_image = [int(c) for c in unique_classes_in_image ]
    
    # 构建当前图像的类别映射(只包含实际存在的类别)
    current_image_class_names = {}
    for class_id in unique_classes_in_image:
        if use_external_class_info:
            # 使用外部class_info
            class_name = dataset_class_info.get(class_id, f"Unknown_{class_id}")
        elif dataset_name == 'skysa':
            class_name = get_class_name(class_info_current, class_id)
        else:
            class_name = dataset_class_info.get(class_id, f"Unknown_{class_id}")
        current_image_class_names[class_id] = class_name
    
    print(f"📝 当前图像实际包含的类别: {current_image_class_names}")
    print(f"   类别数量: {len(current_image_class_names)}")
    
    # 分析不同区域的类别分布
    print(f"\n📊 区域类别分析:")
    black_area_classes = np.unique(processed_map[~mask])  # 黑色区域(保持不变)
    white_area_classes = np.unique(processed_map[mask])   # 白色区域(待生成)
    
    print(f"   🖤 黑色区域类别: {sorted([int(c) for c in black_area_classes ])}")
    print(f"   ⚪ 白色区域类别: {sorted([int(c) for c in white_area_classes ])}")
    
    # 🆕 统一处理目标类别(无论是否添加色块)
    modified_map = processed_map.copy()
    new_classes_to_add = []  # 记录需要添加色块的类别
    target_class_info = {}   # 记录所有目标类别信息
    
    print(f"\n🎯 处理目标类别...")
    
    # 1. 构建全集反向查找表 (Name -> ID)
    # 优先使用 dataset_class_info (包含数据集所有已知类别)，确保 ID 一致性
    full_name_to_id = {v: k for k, v in dataset_class_info.items()}
    
    # 2. 获取白色区域内现有的类别 ID (用于判断是否需要补色块)
    white_area_existing_classes = np.unique(processed_map[mask])
    white_area_existing_ids = set([int(c) for c in white_area_existing_classes ])

    print(f"📚 数据集已知类别数: {len(full_name_to_id)}")
    print(f"⚪ 白色区域现有ID: {sorted(white_area_existing_ids)}")

    for target_class_name in target_class_names:
        target_class_id = None
        is_known_dataset_class = False
        
        # 🔥 [修正逻辑] 优先在数据集中查找 ID
        if target_class_name in full_name_to_id:
            target_class_id = full_name_to_id[target_class_name]
            is_known_dataset_class = True
            print(f"\n🔍 目标 '{target_class_name}' 是已知类别 -> ID: {target_class_id}")
        else:
            is_known_dataset_class = False
            print(f"\n🔍 目标 '{target_class_name}' 是未知新类别")

        if is_known_dataset_class:
            # === 情况 A: 数据集已知类别 (使用固定 ID) ===
            
            # 记录信息
            target_class_info[target_class_id] = target_class_name
            # 确保它在当前图像的映射表中 (防止上色时漏掉)
            if target_class_id not in current_image_class_names:
                current_image_class_names[target_class_id] = target_class_name

            # 判断是否需要画色块：如果在白色区域还没出现，就需要画
            target_exists_in_white_area = target_class_id in white_area_existing_ids
            
            if add_color_blocks and not target_exists_in_white_area:
                new_classes_to_add.append((target_class_id, target_class_name))
                print(f"   🟩 [已知类] 白色区域未包含，将添加色块 (ID: {target_class_id})")
            elif add_color_blocks and target_exists_in_white_area:
                print(f"   ✅ [已知类] 白色区域已存在，无需添加色块 (ID: {target_class_id})")
            else:
                print(f"   ℹ️ [已知类] 仅记录信息，不添加色块")
                
        else:
            # === 情况 B: 完全未知的新类别 (分配新 ID) ===
            
            # 计算新 ID：避开数据集已知 ID 和图中已有 ID
            all_occupied_ids = set(dataset_class_info.keys()) | set(current_image_class_names.keys())
            new_class_id = max(all_occupied_ids) + 1 if all_occupied_ids else 1
            while new_class_id in all_occupied_ids:
                new_class_id += 1
            
            target_class_id = new_class_id
            
            # 记录信息
            target_class_info[target_class_id] = target_class_name
            current_image_class_names[target_class_id] = target_class_name
            # 同时更新 dataset_class_info 以防后续冲突 (可选)
            dataset_class_info[target_class_id] = target_class_name 
            
            if add_color_blocks:
                new_classes_to_add.append((target_class_id, target_class_name))
                print(f"   🆕 [新类别] 分配新 ID 并添加色块: {target_class_id}")
            else:
                print(f"   🆕 [新类别] 分配新 ID 但不添加色块: {target_class_id}")

    print(f"\n🎯 目标类别信息(用于颜色分配和提示词): {target_class_info}")
    if add_color_blocks:
        print(f"🟩 需要在白色区域添加色块的类别: {new_classes_to_add}")
    else:
        print(f"ℹ️  色块添加已禁用,不会修改图像像素")

    # 🔥 只有在启用色块添加时才执行实际的像素修改
    if add_color_blocks and new_classes_to_add:
        print(f"\n🟩 在白色区域(mask=True)的每个连通域添加 {len(new_classes_to_add)} 个新类别色块...")
        
        height, width = modified_map.shape
        actual_size = min(square_size, height // 4, width // 4)
        print(f"   色块尺寸: {actual_size}x{actual_size}")
        
        # 🔥 在白色区域(mask=True)寻找位置
        white_area = mask  # 白色区域就是mask为True的区域
        print(f"   白色区域比例: {white_area.sum() / white_area.size:.3f}")
        
        if white_area.sum() == 0:
            print("   ⚠️ 警告:白色区域为空,无法添加色块")
        else:
            # 🔍 检测白色区域的连通域
            print(f"\n🔍 检测白色区域的连通域...")
            labeled_array, num_features = ndimage.label(white_area)
            print(f"   检测到 {num_features} 个连通域")
            
            # 分析每个连通域的大小
            component_info = []
            for component_id in range(1, num_features + 1):
                component_mask = (labeled_array == component_id)
                component_size = component_mask.sum()
                
                # 获取连通域的边界框
                coords = np.where(component_mask)
                min_y, max_y = coords[0].min(), coords[0].max()
                min_x, max_x = coords[1].min(), coords[1].max()
                
                component_info.append({
                    'id': component_id,
                    'mask': component_mask,
                    'size': component_size,
                    'bbox': (min_y, min_x, max_y, max_x),
                    'center': ((min_y + max_y) // 2, (min_x + max_x) // 2)
                })
                
                print(f"   连通域 #{component_id}: {component_size} 像素, "
                      f"边界({min_y},{min_x})-({max_y},{max_x})")
            
            # 过滤掉太小的连通域(小于色块面积的1/4)
            min_component_size = (actual_size * actual_size) // 4
            valid_components = [c for c in component_info if c['size'] >= min_component_size]
            
            print(f"\n   有效连通域(>={min_component_size}像素): {len(valid_components)}/{num_features}")
            
            if len(valid_components) == 0:
                print("   ⚠️ 没有足够大的连通域,使用整个白色区域")
                valid_components = component_info  # 使用所有连通域
            
            # 🎯 记录已占用的区域,避免色块重叠
            occupied_regions = []  # 存储已使用的区域 [(y1, x1, y2, x2), ...]
            
            def check_overlap(new_region, occupied_regions, min_distance=10):
                """检查新区域是否与已占用区域重叠(带最小间距)"""
                y1, x1, y2, x2 = new_region
                for occupied in occupied_regions:
                    oy1, ox1, oy2, ox2 = occupied
                    # 检查是否有重叠(考虑最小间距)
                    if not (y2 + min_distance < oy1 or y1 - min_distance > oy2 or 
                           x2 + min_distance < ox1 or x1 - min_distance > ox2):
                        return True
                return False
            
            def generate_random_positions_in_component(component_mask, bbox, actual_size, num_positions=20):
                """在指定连通域内生成多个随机候选位置"""
                min_y, min_x, max_y, max_x = bbox
                
                # 确保有足够的空间放置色块
                valid_y_range = max(0, max_y - min_y - actual_size + 1)
                valid_x_range = max(0, max_x - min_x - actual_size + 1)
                
                if valid_y_range <= 0 or valid_x_range <= 0:
                    return []
                
                positions = []
                attempts = 0
                max_attempts = num_positions * 5  # 最多尝试5倍次数
                
                while len(positions) < num_positions and attempts < max_attempts:
                    attempts += 1
                    
                    # 在连通域边界内随机生成位置
                    start_y = np.random.randint(min_y, min_y + valid_y_range)
                    start_x = np.random.randint(min_x, min_x + valid_x_range)
                    
                    # 确保不越界
                    start_y = max(0, min(start_y, height - actual_size))
                    start_x = max(0, min(start_x, width - actual_size))
                    end_y = start_y + actual_size
                    end_x = start_x + actual_size
                    
                    # 检查这个区域是否在连通域内(至少30%重叠)
                    region_in_component = component_mask[start_y:end_y, start_x:end_x]
                    overlap_ratio = region_in_component.sum() / region_in_component.size if region_in_component.size > 0 else 0
                    
                    if overlap_ratio > 0.3:  # 至少30%在连通域内
                        positions.append((start_y, start_x))
                
                # 打乱顺序,增加随机性
                random.shuffle(positions)
                return positions
            
            # 🎲 为每个新类别在每个连通域中添加色块
            print(f"\n🎲 开始为 {len(new_classes_to_add)} 个新类别在 {len(valid_components)} 个连通域中添加色块...")
            
            total_blocks_added = 0
            
            for class_idx, (class_id, class_name) in enumerate(new_classes_to_add):
                print(f"\n{'='*60}")
                print(f"处理类别 {class_idx+1}/{len(new_classes_to_add)}: '{class_name}' (ID={class_id})")
                print(f"{'='*60}")
                
                blocks_for_this_class = 0
                
                for comp_idx, component in enumerate(valid_components):
                    print(f"\n   连通域 {comp_idx+1}/{len(valid_components)} (ID={component['id']}, {component['size']}像素)...")
                    
                    # 为当前连通域生成候选位置
                    candidate_positions = generate_random_positions_in_component(
                        component['mask'], 
                        component['bbox'], 
                        actual_size, 
                        num_positions=20
                    )
                    
                    if not candidate_positions:
                        print(f"      ❌ 连通域太小,无法放置色块")
                        continue
                    
                    print(f"      ✅ 生成了 {len(candidate_positions)} 个候选位置")
                    
                    best_position = None
                    best_coverage = 0
                    best_distance_score = 0
                    
                    # 🔍 从候选位置中选择最佳位置
                    for start_y, start_x in candidate_positions:
                        end_y = start_y + actual_size
                        end_x = start_x + actual_size
                        
                        # 检查是否与已占用区域重叠
                        new_region = (start_y, start_x, end_y, end_x)
                        if check_overlap(new_region, occupied_regions, min_distance=15):
                            continue  # 跳过重叠的位置
                        
                        # 计算在连通域内的覆盖率
                        region_in_component = component['mask'][start_y:end_y, start_x:end_x]
                        coverage = region_in_component.sum() / region_in_component.size if region_in_component.size > 0 else 0
                        
                        # 计算与已有色块的距离(越远越好)
                        if occupied_regions:
                            min_distance_to_occupied = float('inf')
                            center_y, center_x = (start_y + end_y) // 2, (start_x + end_x) // 2
                            for oy1, ox1, oy2, ox2 in occupied_regions:
                                occupied_center_y = (oy1 + oy2) // 2
                                occupied_center_x = (ox1 + ox2) // 2
                                distance = math.sqrt((center_y - occupied_center_y)**2 + 
                                                   (center_x - occupied_center_x)**2)
                                min_distance_to_occupied = min(min_distance_to_occupied, distance)
                            
                            # 归一化距离分数(距离越远分数越高)
                            distance_score = min(1.0, min_distance_to_occupied / (actual_size * 3))
                        else:
                            distance_score = 1.0  # 第一个色块没有距离约束
                        
                        # 综合评分:覆盖率(60%) + 距离分数(40%)
                        total_score = coverage * 0.6 + distance_score * 0.4
                        
                        # 选择最佳位置
                        if coverage > 0.3 and total_score > best_coverage + best_distance_score:
                            best_coverage = coverage
                            best_distance_score = distance_score
                            best_position = new_region
                    
                    # 🎯 添加色块到最佳位置
                    if best_position is not None:
                        start_y, start_x, end_y, end_x = best_position
                        
                        print(f"      📍 位置: ({start_y}, {start_x}) 到 ({end_y-1}, {end_x-1})")
                        print(f"      📊 覆盖率: {best_coverage:.3f}, 距离分数: {best_distance_score:.3f}")
                        
                        # 🔥 只在连通域内添加色块
                        region_in_component = component['mask'][start_y:end_y, start_x:end_x]
                        modified_map[start_y:end_y, start_x:end_x][region_in_component] = class_id
                        
                        # 记录已占用区域
                        occupied_regions.append(best_position)
                        
                        # 验证是否添加成功
                        added_pixels = (modified_map[start_y:end_y, start_x:end_x] == class_id).sum()
                        print(f"      ✅ 成功添加 {added_pixels} 个像素")
                        
                        blocks_for_this_class += 1
                        total_blocks_added += 1
                        
                    else:
                        print(f"      ❌ 未找到合适的不重叠位置")
                        
                        # 🔥 备用方案:在连通域内随机散布像素(避开已占用区域)
                        component_pixels = np.where(component['mask'])
                        if len(component_pixels[0]) > 0:
                            # 过滤掉已占用区域内的像素
                            available_pixels = []
                            for idx in range(len(component_pixels[0])):
                                y, x = component_pixels[0][idx], component_pixels[1][idx]
                                # 检查是否在已占用区域内
                                in_occupied = False
                                for oy1, ox1, oy2, ox2 in occupied_regions:
                                    if oy1 <= y < oy2 and ox1 <= x < ox2:
                                        in_occupied = True
                                        break
                                if not in_occupied:
                                    available_pixels.append((y, x))
                            
                            if available_pixels:
                                # 随机选择一些可用像素进行标记
                                num_pixels_to_mark = min(200, len(available_pixels) // 20)
                                selected_pixels = random.sample(available_pixels, num_pixels_to_mark)
                                
                                for y, x in selected_pixels:
                                    modified_map[y, x] = class_id
                                
                                print(f"      🎲 备用方案:随机标记了 {num_pixels_to_mark} 个像素")
                                blocks_for_this_class += 1
                                total_blocks_added += 1
                            else:
                                print(f"      ⚠️ 连通域内没有可用像素")
                
                # 统计当前类别的总像素数
                total_pixels_of_class = (modified_map == class_id).sum()
                print(f"\n   ✅ 类别 '{class_name}' 完成: 在 {blocks_for_this_class} 个连通域中添加色块,总计 {total_pixels_of_class} 像素")
            
            # 📊 显示最终占用区域统计
            print(f"\n{'='*60}")
            print(f"📊 色块布局统计:")
            print(f"   总共添加色块数量: {total_blocks_added}")
            print(f"   占用区域数量: {len(occupied_regions)}")
            
            if len(occupied_regions) > 1:
                # 计算色块之间的最小距离
                min_distance = float('inf')
                for i in range(len(occupied_regions)):
                    for j in range(i+1, len(occupied_regions)):
                        y1, x1, y2, x2 = occupied_regions[i]
                        oy1, ox1, oy2, ox2 = occupied_regions[j]
                        center1_y, center1_x = (y1 + y2) // 2, (x1 + x2) // 2
                        center2_y, center2_x = (oy1 + oy2) // 2, (ox1 + ox2) // 2
                        distance = math.sqrt((center1_y - center2_y)**2 + (center1_x - center2_x)**2)
                        min_distance = min(min_distance, distance)
                
                print(f"   色块间最小中心距离: {min_distance:.2f} 像素")
            print(f"{'='*60}")
    elif not add_color_blocks:
        print(f"\n🚫 色块添加已禁用,跳过图像像素修改")
        print(f"   但目标类别仍会被识别、分配颜色、包含在提示词中")
    
    # 验证修改后的语义图
    print(f"\n📊 {'修改后' if add_color_blocks else '处理后'}语义图统计:")
    unique_after = np.unique(modified_map)
    print(f"   唯一类别ID: {sorted(unique_after)}")
    
    # 验证各区域的类别分布
    print(f"\n📊 {'修改后' if add_color_blocks else '处理后'}区域类别分析:")
    black_area_classes_after = np.unique(modified_map[~mask])
    white_area_classes_after = np.unique(modified_map[mask])
    
    print(f"   🖤 黑色区域类别: {sorted([int(c) for c in black_area_classes_after ])}")
    print(f"   ⚪ 白色区域类别: {sorted([int(c) for c in white_area_classes_after ])}")
    
    if add_color_blocks and new_classes_to_add:
        for class_id, class_name in new_classes_to_add:
            pixel_count = (modified_map == class_id).sum()
            white_pixel_count = (modified_map[mask] == class_id).sum()
            print(f"   新类别 '{class_name}' (ID={class_id}): 总计{pixel_count}像素, 白色区域{white_pixel_count}像素")
    
    # 🎨 进行颜色映射和上色
    # 判断是否使用用户提供的颜色映射
    use_custom_color_map = class_color_map is not None and len(class_color_map) > 0
    
    if use_custom_color_map:
        print(f"\n🎨 使用用户提供的颜色映射...")
        print(f"   用户提供的颜色数量: {len(class_color_map)}")
    else:
        print(f"\n🎨 开始颜色映射(完全随机)...")
    
    # 使用您提供的完整颜色名称映射
    color_name_map = {
        (255, 0, 0): "red",
        (0, 255, 0): "green",
        (0, 0, 255): "blue",
        (255, 255, 0): "yellow",
        (255, 0, 255): "magenta",
        (0, 255, 255): "cyan",
        (255, 128, 0): "orange",
        (128, 0, 255): "purple",
        (255, 192, 203): "pink",
        (165, 42, 42): "brown",
        (128, 128, 128): "gray",
        (255, 215, 0): "gold",
        (0, 128, 128): "teal",
        (128, 0, 0): "maroon",
        (0, 128, 0): "dark green",
        (0, 0, 128): "navy",
        (255, 160, 122): "light coral",
        (64, 224, 208): "turquoise",
        (255, 20, 147): "deep pink",
        (50, 205, 50): "lime green",
        (255, 140, 0): "dark orange",
        (138, 43, 226): "blue violet",
        (220, 20, 60): "crimson",
        (0, 191, 255): "deep sky blue",
        (154, 205, 50): "yellow green",
        (255, 69, 0): "red orange",
        (186, 85, 211): "medium orchid",
        (244, 164, 96): "sandy brown",
        (32, 178, 170): "light sea green",
        (255, 105, 180): "hot pink",
    }
    
    print(f"   可用颜色数量: {len(color_name_map)}")
    
    # 🎲 完全随机分配所有颜色(不使用固定种子)
    def assign_random_colors_with_distance_optimization(class_names, color_name_map, target_class_info):
        """为所有类别随机分配颜色,但优化目标类别与现有类别的距离"""
        
        def color_distance(color1, color2):
            """计算两个RGB颜色之间的欧几里得距离"""
            return math.sqrt(sum((c1 - c2) ** 2 for c1, c2 in zip(color1, color2)))
        
        # 获取所有可用颜色并随机打乱
        available_colors = list(color_name_map.keys())
        random.shuffle(available_colors)
        
        color_mapping = {}
        used_colors = []
        
        # 🔥 区分现有类别和目标类别
        target_class_ids = set(target_class_info.keys())
        existing_class_ids = [cid for cid in class_names.keys() if cid not in target_class_ids]
        
        print(f"   现有类别ID: {existing_class_ids}")
        print(f"   目标类别ID: {list(target_class_ids)}")
        
        # 🎲 为现有类别随机分配颜色
        for class_id in existing_class_ids:
            if available_colors:
                color = available_colors.pop(0)
                color_mapping[class_id] = color
                used_colors.append(color)
                class_name = class_names[class_id]
                color_name = color_name_map[color]
                print(f"   现有类别随机分配: {class_name} -> {color} ({color_name})")
        
        # 🎯 为目标类别选择与现有颜色距离最远的颜色
        for class_id in target_class_ids:
            if not available_colors:
                # 如果颜色用完了,重新使用(但会有警告)
                available_colors = [c for c in color_name_map.keys() if c not in used_colors[-5:]]  # 避免最近使用的5个颜色
                if not available_colors:
                    available_colors = list(color_name_map.keys())
                random.shuffle(available_colors)
                print(f"   ⚠️ 颜色不足,重新选择...")
            
            best_color = None
            best_min_distance = -1
            
            # 从剩余颜色中选择与已使用颜色距离最远的
            for candidate_color in available_colors:
                min_distance = float('inf')
                
                # 计算与所有已使用颜色的最小距离
                for used_color in used_colors:
                    distance = color_distance(candidate_color, used_color)
                    min_distance = min(min_distance, distance)
                
                # 选择最小距离最大的颜色
                if min_distance > best_min_distance:
                    best_min_distance = min_distance
                    best_color = candidate_color
            
            if best_color is not None:
                color_mapping[class_id] = best_color
                used_colors.append(best_color)
                available_colors.remove(best_color)
                
                class_name = class_names[class_id]
                color_name = color_name_map[best_color]
                print(f"   目标类别优化分配: {class_name} -> {best_color} ({color_name}), 最小距离: {best_min_distance:.2f}")
            else:
                # 最后的备用方案
                color = available_colors[0] if available_colors else (255, 255, 255)
                color_mapping[class_id] = color
                used_colors.append(color)
                if color in available_colors:
                    available_colors.remove(color)
                
                class_name = class_names[class_id]
                color_name = color_name_map.get(color, f"RGB{color}")
                print(f"   目标类别备用分配: {class_name} -> {color} ({color_name})")
        
        return color_mapping
    
    # � 根据是否提供自定义颜色映射选择不同的分配方式
    if use_custom_color_map:
        # 使用用户提供的颜色映射
        color_mapping = {}
        missing_classes = []
        
        for class_id in current_image_class_names.keys():
            if class_id in class_color_map:
                # 用户提供了该类别的颜色
                color = class_color_map[class_id]
                # 确保颜色是元组格式
                if isinstance(color, list):
                    color = tuple(color)
                color_mapping[class_id] = color
                class_name = current_image_class_names[class_id]
                color_name = color_name_map.get(color, f"RGB{color}")
                print(f"   用户指定颜色: {class_name} (ID={class_id}) -> {color} ({color_name})")
            else:
                # 用户未提供该类别的颜色，记录下来后续随机分配
                missing_classes.append(class_id)
        
        # 为缺失的类别随机分配颜色
        if missing_classes:
            print(f"\n   以下类别未指定颜色，将随机分配: {missing_classes}")
            available_colors = [c for c in color_name_map.keys() if c not in color_mapping.values()]
            random.shuffle(available_colors)
            
            for class_id in missing_classes:
                if available_colors:
                    color = available_colors.pop(0)
                else:
                    # 颜色用完了，随机生成
                    color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                color_mapping[class_id] = color
                class_name = current_image_class_names[class_id]
                color_name = color_name_map.get(color, f"RGB{color}")
                print(f"   随机分配颜色: {class_name} (ID={class_id}) -> {color} ({color_name})")
    else:
        # 🎲 使用完全随机的颜色分配(传入target_class_info而不是new_classes_to_add)
        color_mapping = assign_random_colors_with_distance_optimization(
            current_image_class_names, 
            color_name_map,
            target_class_info  # 🔥 使用target_class_info,包含所有目标类别
        )
    
    # 创建彩色语义图
    colored_map = np.zeros((*modified_map.shape, 3), dtype=np.uint8)
    
    for class_id, color in color_mapping.items():
        class_mask = (modified_map == class_id)
        if np.any(class_mask):
            colored_map[class_mask] = color
            pixel_count = class_mask.sum()
            class_name = current_image_class_names[class_id]
            color_name = color_name_map.get(color, f"RGB{color}")
            is_target = class_id in target_class_info
            status = "🎯目标类别" if is_target else ""
            print(f"   ✅ 上色完成: {class_name} -> {color} ({color_name}, {pixel_count} 像素) {status}")
    
    # 验证颜色距离
    if target_class_info:
        print(f"\n🔍 颜色距离验证:")
        
        def color_distance(color1, color2):
            return math.sqrt(sum((c1 - c2) ** 2 for c1, c2 in zip(color1, color2)))
        
        all_colors = list(color_mapping.values())
        min_distance = float('inf')
        min_pair_names = None
        
        for i, color1 in enumerate(all_colors):
            for j, color2 in enumerate(all_colors[i+1:], i+1):
                distance = color_distance(color1, color2)
                if distance < min_distance:
                    min_distance = distance
                    name1 = color_name_map.get(color1, f"RGB{color1}")
                    name2 = color_name_map.get(color2, f"RGB{color2}")
                    min_pair_names = (name1, name2)
        
        print(f"   最小颜色距离: {min_distance:.2f} (在 {min_pair_names} 之间)")
        
        # 显示目标类别与现有类别的最小距离
        for class_id, class_name in target_class_info.items():
            target_color = color_mapping[class_id]
            target_color_name = color_name_map.get(target_color, f"RGB{target_color}")
            min_dist_to_existing = float('inf')
            closest_existing_name = None
            
            for existing_id, existing_color in color_mapping.items():
                if existing_id != class_id and existing_id not in target_class_info:
                    dist = color_distance(target_color, existing_color)
                    if dist < min_dist_to_existing:
                        min_dist_to_existing = dist
                        closest_existing_name = color_name_map.get(existing_color, f"RGB{existing_color}")
            
            if closest_existing_name:
                print(f"   目标类别 '{class_name}' ({target_color_name}) 距离最近现有颜色 ({closest_existing_name}): {min_dist_to_existing:.2f}")
    
    # 🎯 分析mask区域(白色区域)的类别分布 —— 从Top-2改为Top-k
    print(f"\n🎯 分析mask区域的类别分布...")
    mask_region_classes = modified_map[mask]

    if len(mask_region_classes) > 0:
        # 统计每个类别的像素数量
        unique_classes_in_mask, counts = np.unique(mask_region_classes, return_counts=True)
        
        # 计算可用的k(不超过实际类别数)
        effective_k = max(0, min(int(top_k), len(unique_classes_in_mask)))
        if effective_k == 0:
            selected_classes = np.array([], dtype=unique_classes_in_mask.dtype)
            selected_counts = np.array([], dtype=counts.dtype)
        else:
            # 按像素数量排序,取Top-k
            sorted_indices = np.argsort(counts)[::-1]
            selected_indices = sorted_indices[:effective_k]
            selected_classes = unique_classes_in_mask[selected_indices]
            selected_counts = counts[selected_indices]
        
        print(f"   Mask区域类别统计(Top-{effective_k},请求k={top_k},实际类别数={len(unique_classes_in_mask)}):")
        for i, (class_id, count) in enumerate(zip(selected_classes, selected_counts)):
            class_name = current_image_class_names.get(int(class_id), f"Unknown_{class_id}")
            percentage = count / len(mask_region_classes) * 100
            print(f"   Top{i+1}: {class_name} (ID={class_id}) - {count}像素 ({percentage:.2f}%)")
    else:
        selected_classes = np.array([], dtype=int)
        print(f"   ⚠️ Mask区域没有有效类别")

    # 🎨 构建简化的颜色提示词(目标类别优先,然后是Top-k类别)
    print(f"\n🎨 构建简化颜色提示词...")
    color_prompt_parts = ["This is a remote sensing semantic map, and the meanings of colors are as follows:"]

    # 收集需要包含在提示词中的类别ID(使用有序列表保持顺序)
    classes_to_include = []  # 改用列表保持顺序

    # 🔥 1. 优先添加所有目标类别
    print(f"\n🎯 优先处理目标类别:")
    for target_class_name in target_class_names:
        # 查找目标类别的ID
        target_class_id = None
        for class_id, class_name in current_image_class_names.items():
            if class_name == target_class_name:
                target_class_id = class_id
                break
        
        if target_class_id is not None:
            if target_class_id not in classes_to_include:
                classes_to_include.append(target_class_id)
                is_new = any(class_id == target_class_id for class_id, _ in new_classes_to_add) if add_color_blocks else False
                status = "新增" if is_new else "已存在"
                print(f"   ✅ 优先包含目标类别 ({status}): {target_class_name} (ID={target_class_id})")
        else:
            print(f"   ⚠️ 警告: 目标类别 '{target_class_name}' 未找到对应ID")

    # 2. 添加Top-k类别(如果不在目标类别中)
    for class_id in selected_classes:
        class_id_int = int(class_id)
        if class_id_int not in classes_to_include:
            classes_to_include.append(class_id_int)
            class_name = current_image_class_names.get(class_id_int, f"Unknown_{class_id}")
            print(f"   ✅ 包含Top-k类别: {class_name} (ID={class_id})")
        else:
            class_name = current_image_class_names.get(class_id_int, f"Unknown_{class_id}")
            print(f"   ⏭️  跳过重复类别: {class_name} (ID={class_id},已在目标类别中)")

    # 3. 生成颜色提示词(按照优先级顺序)
    print(f"\n🎨 生成颜色提示词(共{len(classes_to_include)}个类别):")

    for idx, class_id in enumerate(classes_to_include):
        if class_id in color_mapping:
            color = color_mapping[class_id]
            class_name = current_image_class_names.get(class_id, f"Unknown_{class_id}")
            if "unknown" not in class_name.lower():
                color_name = color_name_map.get(color, f"RGB{color}")
                color_prompt_parts.append(f"{color_name}: {class_name}")
                
                # 标记是否为目标类别
                is_target = any(name == class_name for name in target_class_names)
                is_new = any(cid == class_id for cid, _ in new_classes_to_add) if add_color_blocks else False
                
                status_tags = []
                if is_target:
                    status_tags.append("🎯目标")
                if is_new:
                    status_tags.append("🆕新增像素")
                
                status_str = f" [{', '.join(status_tags)}]" if status_tags else ""
                print(f"   {idx+1}. {color_name}: {class_name}{status_str}")
            else:
                print(f"   ⏭️  跳过未知类别: {class_name} (ID={class_id})")
        else:
            print(f"   ⚠️  类别 {class_id} 没有颜色映射")

    color_prompt = ", ".join(color_prompt_parts)

    # 验证目标类别是否都在提示词中
    print(f"\n✅ 验证目标类别:")
    for target_class_name in target_class_names:
        if target_class_name.lower() in color_prompt.lower():
            print(f"   ✅ '{target_class_name}' 已包含在提示词中")
        else:
            print(f"   ❌ 警告: '{target_class_name}' 未包含在提示词中!")

    print(f"\n🎨 最终颜色提示词:")
    print(f"   {color_prompt}")
    
    # 计算遮罩相关信息
    masked_classes = []
    if mask.sum() > 0:
        unique_classes = np.unique(modified_map[mask])
        masked_classes = [int(c) for c in unique_classes]
    
    masked_class_names = [
        current_image_class_names.get(c, f"Unknown_{c}")
        for c in masked_classes
    ]
    
    mask_ratio = float(mask.sum()) / mask.size if mask.size > 0 else 0.0
    
    # 保存结果
    saved_paths = {}
    if save_output:
        try:
            os.makedirs(save_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"{img_id}_{timestamp}"
            
            # 保存原始彩色图(用于对比) - 也使用随机颜色
            original_image_classes = {}
            for class_id in np.unique(processed_map):
                if class_id != 0:
                    if use_external_class_info:
                        class_name = dataset_class_info.get(class_id, f"Unknown_{class_id}")
                    elif dataset_name == 'skysa':
                        class_name = get_class_name(class_info_current, class_id)
                    else:
                        class_name = dataset_class_info.get(class_id, f"Unknown_{class_id}")
                    original_image_classes[class_id] = class_name
            
            # 为原始图像也使用随机颜色(但保持一致性)
            original_color_mapping = {}
            original_available_colors = list(color_name_map.keys())
            random.shuffle(original_available_colors)
            
            for class_id in original_image_classes.keys():
                if class_id in color_mapping:
                    # 如果在新图中已有颜色,保持一致
                    original_color_mapping[class_id] = color_mapping[class_id]
                else:
                    # 否则随机分配
                    if original_available_colors:
                        original_color_mapping[class_id] = original_available_colors.pop(0)
                    else:
                        original_color_mapping[class_id] = (128, 128, 128)  # 灰色备用
            
            original_colored = np.zeros((*processed_map.shape, 3), dtype=np.uint8)
            for class_id, color in original_color_mapping.items():
                class_mask = (processed_map == class_id)
                if np.any(class_mask):
                    original_colored[class_mask] = color
            
            original_path = os.path.join(save_dir, f"{base_filename}_ORIGINAL.png")
            Image.fromarray(original_colored.astype(np.uint8)).save(original_path)
            saved_paths['original'] = original_path
            print(f"📸 原始图像已保存: {original_path}")
            
            # 🎯 保存送入Flux模型的图像
            flux_input_path = os.path.join(save_dir, f"{base_filename}_FLUX_INPUT.png")
            Image.fromarray(colored_map.astype(np.uint8)).save(flux_input_path)
            saved_paths['flux_input'] = flux_input_path
            print(f"🎯 送入Flux模型的图像已保存: {flux_input_path}")
            
            # 保存语义图ID版本
            semantic_id_path = os.path.join(save_dir, f"{base_filename}_semantic_ids.png")
            Image.fromarray(modified_map.astype(np.uint8)).save(semantic_id_path)
            saved_paths['semantic_ids'] = semantic_id_path
            
            # 保存遮罩(白色=需要生成,黑色=保持原样)
            mask_path = os.path.join(save_dir, f"{base_filename}_mask.png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
            saved_paths['mask'] = mask_path
            print(f"🎭 遮罩已保存: {mask_path}")
            
            print(f"\n✅ 处理完成!")
            print(f"🎯 关键文件:")
            print(f"   送入Flux模型: {flux_input_path}")
            print(f"   遮罩文件: {mask_path}")
            print(f"   原始对比: {original_path}")
            print(f"   处理模式: {'添加色块到图像' if add_color_blocks else '不添加色块(但目标类别已分配颜色)'}")
            print(f"   类别信息来源: {'外部传入' if use_external_class_info else '内部处理'}")
            
        except Exception as e:
            print(f"❌ 保存文件时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            saved_paths = {}
    
    return {
        'semantic_map': modified_map,
        'colored_semantic_map': colored_map,
        'mask': mask,
        'color_prompt': color_prompt,
        'color_mapping': color_mapping,
        'masked_classes': masked_classes,
        'masked_class_names': masked_class_names,
        'mask_ratio': mask_ratio,
        'img_id': img_id,
        'global_class_info': current_image_class_names,
        'target_class_info': target_class_info,
        'original_size': original_size,
        'saved_paths': saved_paths,
        'random_seed': random_seed,
        'original_semantic_map': original_semantic_map,
        'use_external_class_info': use_external_class_info,  # 🆕 标记是否使用外部类别信息
    }







from typing import Union, List, Dict, Any, Tuple
from PIL import Image
import numpy as np
import os
import random
import math
import time
from datetime import datetime
from scipy import ndimage

def process_semantic_image_for_inference_no_semantic(
    image_input: Union[str, Image.Image, np.ndarray, None] = None,
    mask_path: Union[str, np.ndarray, None] = None,
    dataset_name: str = 'openearthmap',
    jsonl_path: str = None,
    resize_mode: str = 'none',
    mask_ratio_range: tuple = (0.1, 0.3),
    generate_mask: bool = False,
    target_class_names: List[str] = None,
    square_size: int = 50,
    square_position: str = 'center',
    save_output: bool = True,
    save_dir: str = '/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/VLM_Position/Temp',
    top_k: int = 1,
    add_color_blocks: bool = True,
    class_info: Dict[int, str] = None,  # 外部传入的类别信息
    enable_pure_generation: bool = True, # 🆕 新增参数：控制是否开启纯生成模式
    generation_size: Tuple[int, int] = (512, 512), # 🆕 新增参数：纯生成模式下的画布尺寸
) -> Dict[str, Any]:
    """
    处理推理用的语义图像
    
    参数 update:
      - enable_pure_generation: 若为 True，忽略 image_input，创建空白图，全图mask，完全由模型生成。
      - generation_size: 纯生成模式下的图像尺寸 (width, height)。
    """
    
    # 🎲 每次运行都使用不同的随机种子
    random_seed = int(time.time() * 1000) % 100000
    random.seed(random_seed)
    np.random.seed(random_seed)
    print(f"🎲 使用随机种子: {random_seed}")
    
    if target_class_names is None:
        target_class_names = ["Bareland"]

    # 初始化变量
    semantic_map = None
    original_size = None
    img_id = ""
    mask = None
    
    # 🆕 ================= 分支逻辑开始 =================
    if enable_pure_generation:
        print(f"\n✨ [模式切换] 开启纯生成模式 (Pure Generation Mode)")
        print(f"📐 创建空白画布尺寸: {generation_size}")
        
        # 1. 创建空白语义图 (全0，假设0为背景)
        width, height = generation_size
        semantic_map = np.zeros((height, width), dtype=np.uint8)
        original_size = (width, height)
        
        # 2. 生成 ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_id = f"pure_gen_{timestamp}"
        
        # 3. 强制遮罩为全图 (全 True)
        print("🎭 强制设置遮罩为全图 (全白，Mask=True)")
        mask = np.ones((height, width), dtype=bool)
        
        # 纯生成模式下，不需要加载 jsonl 处理器，除非后续需要查表
        semantic_processor = None 
        
    else:
        # === 原有图像加载逻辑 ===
        if isinstance(image_input, str):
            print(f"🚀 开始处理路径图像: {os.path.basename(image_input)}")
            semantic_image = Image.open(image_input).convert('L') # 语义图通常是单通道
            img_id = os.path.splitext(os.path.basename(image_input))[0]
        elif isinstance(image_input, Image.Image):
            print("🚀 开始处理传入的 PIL 图像对象")
            semantic_image = image_input.convert('L')
            img_id = f"pil_obj_{random_seed}"
        elif isinstance(image_input, np.ndarray):
            print("🚀 开始处理传入的 Numpy 数组")
            semantic_image = Image.fromarray(image_input).convert('L')
            img_id = f"numpy_obj_{random_seed}"
        else:
            raise ValueError("Unsupported image_input type. Must be path, PIL Image, or Numpy array.")

        original_size = semantic_image.size
        print(f"📐 图像尺寸: {original_size}")
        
        # 尝试初始化处理器 (如果环境中有相关import)
        try:
            from scripts import create_inference_processor, rgb_to_class_id
            semantic_processor = create_inference_processor(jsonl_path, target_size=None, resize_mode='none')
        except (ImportError, NameError):
            print("⚠️ 提示: 未找到 scripts 模块，跳过 semantic_processor 初始化")
            semantic_processor = None
        
        semantic_map = np.array(semantic_image)
        
        # 处理通道维度
        if semantic_map.ndim == 3:
            if semantic_map.shape[2] == 3:
                try:
                    semantic_map = rgb_to_class_id(semantic_map, dataset_name)
                except NameError:
                    semantic_map = semantic_map[:, :, 0] # 降级处理
            elif semantic_map.shape[2] == 1:
                semantic_map = semantic_map.squeeze(2)
        
        if semantic_map.ndim != 2:
            raise ValueError(f"语义图必须是2D,当前形状: {semantic_map.shape}")

    # 备份原始图
    original_semantic_map = semantic_map.copy()

    # ================= 类别信息处理 =================
    # 🆕 检查是否使用外部传入的class_info
    use_external_class_info = class_info is not None
    dataset_class_info = {} # 存储全集信息
    processed_map = semantic_map # 默认情况

    if use_external_class_info:
        print(f"📋 使用外部传入的类别信息 (共 {len(class_info)} 个类别)")
        dataset_class_info = class_info
        
    elif not enable_pure_generation:
        # 仅在非纯生成模式下，尝试自动推断类别
        print(f"🔄 将内部自动处理类别信息 (数据集: {dataset_name})")
        # 这里保留你原有的复杂处理逻辑结构
        if dataset_name == 'skysa' and jsonl_path is not None and semantic_processor:
            try:
                from scripts import build_class_info_for_image, build_extended_class_info, convert_semantic_map_to_combined, convert_class_info_to_string_format
                base_name = os.path.splitext(os.path.basename(img_id))[0]
                ann_list = semantic_processor.jsonl_map.get(base_name, [])
                class_info_current = build_class_info_for_image(base_name)
                class_info_current = build_extended_class_info(class_info_current, return_string_format=True)
                processed_map = convert_semantic_map_to_combined(
                    semantic_map, dataset_name='skysa', skysa_ann_list=ann_list, skysa_class_info=class_info_current
                )
                dataset_class_info = convert_class_info_to_string_format(class_info_current)
            except Exception as e:
                print(f"⚠️ 内部处理出错: {e}, 使用原始Map")
        else:
            # 通用处理逻辑...
            # 为保证代码健壮性，若无复杂逻辑则跳过
            pass
    else:
        # 纯生成模式且无外部info
        print("ℹ️ [纯生成模式] 未提供外部 class_info，将根据 target_class_names 动态分配")

    # ================= 遮罩处理 (非纯生成模式下) =================
    if not enable_pure_generation:
        # 生成或加载遮罩
        if generate_mask or mask_path is None:
            print("🎭 生成随机遮罩...")
            # 假设 generate_random_mask 已定义
            try:
                mask = generate_random_mask(semantic_map=semantic_map, mask_ratio_range=mask_ratio_range)
            except NameError:
                mask = np.random.rand(*semantic_map.shape) < 0.2 # Fallback
            print(f"   生成的遮罩比例: {mask.sum() / mask.size:.3f}")
        else:
            # 处理传入的遮罩
            if isinstance(mask_path, np.ndarray):
                print("🎯 使用传入的 Mask 数组...")
                mask = mask_path.copy()
                if mask.ndim == 3: mask = mask[:, :, 0]
                if mask.shape[:2] != (original_size[1], original_size[0]):
                    mask_pil = Image.fromarray(mask.astype(np.uint8)).resize(original_size, Image.NEAREST)
                    mask = np.array(mask_pil)
                mask = mask > 0
            elif isinstance(mask_path, str):
                print(f"📂 加载指定遮罩: {os.path.basename(mask_path)}")
                mask_image = Image.open(mask_path)
                if mask_image.size != original_size:
                    mask_image = mask_image.resize(original_size, Image.NEAREST)
                mask = np.array(mask_image)
                if mask.ndim == 3: mask = mask[:, :, 0]
                mask = mask > 0

    # 🔥 明确遮罩区域的含义
    print(f"\n🎭 遮罩区域划分:")
    print(f"   🖤 黑色区域 (mask=False): {(~mask).sum()} 像素 - 保持原有内容")
    print(f"   ⚪ 白色区域 (mask=True):  {mask.sum()} 像素 - 模型生成区域")
    
    # ================= 构建当前图像类别映射 =================
    unique_classes_in_image = np.unique(processed_map)
    unique_classes_in_image = [int(c) for c in unique_classes_in_image if c != 0]
    
    current_image_class_names = {}
    for class_id in unique_classes_in_image:
        if use_external_class_info:
            class_name = dataset_class_info.get(class_id, f"Unknown_{class_id}")
        elif dataset_name == 'skysa':
            # 简化处理，假设 dataset_class_info 已填充
            class_name = dataset_class_info.get(class_id, f"Class_{class_id}")
        else:
            class_name = dataset_class_info.get(class_id, f"Unknown_{class_id}")
        current_image_class_names[class_id] = class_name
    
    print(f"📝 当前图像实际包含的类别: {current_image_class_names}")

    # ================= 目标类别处理与色块添加 =================
    modified_map = processed_map.copy()
    new_classes_to_add = [] 
    target_class_info = {} 
    
    print(f"\n🎯 处理目标类别...")
    
    full_name_to_id = {v: k for k, v in dataset_class_info.items()}
    white_area_existing_classes = np.unique(processed_map[mask])
    white_area_existing_ids = set([int(c) for c in white_area_existing_classes if c != 0])

    print(f"⚪ 白色区域现有ID: {sorted(white_area_existing_ids)}")

    for target_class_name in target_class_names:
        target_class_id = None
        is_known_dataset_class = False
        
        # 查找 ID
        if target_class_name in full_name_to_id:
            target_class_id = full_name_to_id[target_class_name]
            is_known_dataset_class = True
            print(f"\n🔍 目标 '{target_class_name}' 是已知类别 -> ID: {target_class_id}")
        else:
            is_known_dataset_class = False
            print(f"\n🔍 目标 '{target_class_name}' 是未知新类别")

        if is_known_dataset_class:
            target_class_info[target_class_id] = target_class_name
            if target_class_id not in current_image_class_names:
                current_image_class_names[target_class_id] = target_class_name

            target_exists_in_white_area = target_class_id in white_area_existing_ids
            
            # 🔥 逻辑修正：如果开启了纯生成模式，即使 ID 存在(实际上不太可能除非背景也是该ID)，只要 add_color_blocks 为真，就应该加色块
            should_add = add_color_blocks and (not target_exists_in_white_area or enable_pure_generation)
            
            if should_add:
                new_classes_to_add.append((target_class_id, target_class_name))
                print(f"   🟩 [已知类] 将添加色块 (ID: {target_class_id})")
            else:
                print(f"   ℹ️ [已知类] 不添加色块")
                
        else:
            # === 完全未知的新类别 ===
            all_occupied_ids = set(dataset_class_info.keys()) | set(current_image_class_names.keys())
            if 0 in all_occupied_ids: all_occupied_ids.remove(0) # 排除背景
            
            new_class_id = max(all_occupied_ids) + 1 if all_occupied_ids else 1
            while new_class_id in all_occupied_ids:
                new_class_id += 1
            
            target_class_id = new_class_id
            target_class_info[target_class_id] = target_class_name
            current_image_class_names[target_class_id] = target_class_name
            dataset_class_info[target_class_id] = target_class_name 
            
            if add_color_blocks:
                new_classes_to_add.append((target_class_id, target_class_name))
                print(f"   🆕 [新类别] 分配新 ID 并添加色块: {target_class_id}")
            else:
                print(f"   🆕 [新类别] 分配新 ID 但不添加色块: {target_class_id}")

    # ================= 执行像素修改 (添加色块) =================
    if add_color_blocks and new_classes_to_add:
        print(f"\n🟩 在白色区域(mask=True)添加 {len(new_classes_to_add)} 个新类别色块...")
        
        height, width = modified_map.shape
        actual_size = min(square_size, height // 4, width // 4)
        print(f"   色块尺寸: {actual_size}x{actual_size}")
        
        white_area = mask 
        
        # 检测连通域
        labeled_array, num_features = ndimage.label(white_area)
        print(f"   检测到 {num_features} 个连通域")
        
        # 收集连通域信息
        component_info = []
        for component_id in range(1, num_features + 1):
            component_mask = (labeled_array == component_id)
            coords = np.where(component_mask)
            min_y, max_y = coords[0].min(), coords[0].max()
            min_x, max_x = coords[1].min(), coords[1].max()
            
            component_info.append({
                'id': component_id,
                'mask': component_mask,
                'size': component_mask.sum(),
                'bbox': (min_y, min_x, max_y, max_x)
            })
            
        # 过滤小连通域
        min_component_size = (actual_size * actual_size) // 4
        valid_components = [c for c in component_info if c['size'] >= min_component_size]
        
        if len(valid_components) == 0 and num_features > 0:
            print("   ⚠️ 没有足够大的连通域, 使用所有连通域")
            valid_components = component_info
        
        occupied_regions = [] 
        
        def check_overlap(new_region, occupied_regions, min_distance=10):
            y1, x1, y2, x2 = new_region
            for oy1, ox1, oy2, ox2 in occupied_regions:
                if not (y2 + min_distance < oy1 or y1 - min_distance > oy2 or 
                        x2 + min_distance < ox1 or x1 - min_distance > ox2):
                    return True
            return False

        # 放置色块
        print(f"\n🎲 开始布局...")
        for class_idx, (class_id, class_name) in enumerate(new_classes_to_add):
            blocks_placed = 0
            # 尝试在每个有效连通域放一个，或者随机选几个连通域放
            # 这里简化逻辑：尽量在尽可能多的连通域中放置，至少放一个
            
            target_components = valid_components
            if len(valid_components) > len(new_classes_to_add) * 2:
                # 如果连通域很多，随机选一部分
                target_components = random.sample(valid_components, min(len(valid_components), 5))
            
            for component in target_components:
                min_y, min_x, max_y, max_x = component['bbox']
                
                # 尝试多次找到不重叠的位置
                for attempt in range(20):
                    if max_y - min_y < actual_size or max_x - min_x < actual_size: break
                    
                    start_y = random.randint(min_y, max_y - actual_size)
                    start_x = random.randint(min_x, max_x - actual_size)
                    end_y, end_x = start_y + actual_size, start_x + actual_size
                    
                    # 检查是否在连通域Mask内 (中心点在即可)
                    center_y, center_x = (start_y + end_y)//2, (start_x + end_x)//2
                    if not component['mask'][center_y, center_x]:
                        continue

                    # 检查重叠
                    new_region = (start_y, start_x, end_y, end_x)
                    if check_overlap(new_region, occupied_regions, min_distance=15):
                        continue
                        
                    # 放置
                    region_mask = component['mask'][start_y:end_y, start_x:end_x]
                    modified_map[start_y:end_y, start_x:end_x][region_mask] = class_id
                    
                    occupied_regions.append(new_region)
                    blocks_placed += 1
                    break 
            
            if blocks_placed == 0:
                print(f"   ⚠️ 警告: 类别 {class_name} 未能放置色块 (空间不足?)")
            else:
                print(f"   ✅ 类别 {class_name} (ID={class_id}) 放置了 {blocks_placed} 个色块")

    # ================= 颜色映射与上色 =================
    print(f"\n🎨 开始颜色映射(完全随机)...")
    
    color_name_map = {
        (255, 0, 0): "red", (0, 255, 0): "green", (0, 0, 255): "blue",
        (255, 255, 0): "yellow", (255, 0, 255): "magenta", (0, 255, 255): "cyan",
        (255, 128, 0): "orange", (128, 0, 255): "purple", (255, 192, 203): "pink",
        (128, 128, 128): "gray", (0, 128, 128): "teal", (128, 0, 0): "maroon",
        (0, 128, 0): "dark green", (0, 0, 128): "navy", (255, 20, 147): "deep pink"
    }
    
    available_colors = list(color_name_map.keys())
    random.shuffle(available_colors)
    
    color_mapping = {}
    
    # 分配颜色
    # 1. 优先给目标类别分配
    target_ids = set(target_class_info.keys())
    for cid in target_ids:
        if available_colors:
            color_mapping[cid] = available_colors.pop(0)
        else:
            color_mapping[cid] = (random.randint(50,250), random.randint(50,250), random.randint(50,250))

    # 2. 给其他类别分配
    for cid in current_image_class_names.keys():
        if cid not in color_mapping and cid != 0:
            if available_colors:
                color_mapping[cid] = available_colors.pop(0)
            else:
                color_mapping[cid] = (random.randint(50,250), random.randint(50,250), random.randint(50,250))
                
    # 创建彩色图
    colored_map = np.zeros((*modified_map.shape, 3), dtype=np.uint8)
    for class_id, color in color_mapping.items():
        colored_map[modified_map == class_id] = color
        
    # ================= 构建提示词 =================
    print(f"\n🎨 构建简化颜色提示词...")
    color_prompt_parts = ["This is a remote sensing semantic map, and the meanings of colors are as follows:"]
    
    # 按照ID排序或者优先显示Target Class
    sorted_ids = sorted(current_image_class_names.keys())
    # 将Target置顶
    sorted_ids = sorted(sorted_ids, key=lambda x: 0 if x in target_class_info else 1)
    
    for class_id in sorted_ids:
        if class_id in color_mapping:
            color = color_mapping[class_id]
            class_name = current_image_class_names[class_id]
            color_name = color_name_map.get(color, f"RGB{color}")
            
            # 过滤掉 Unknown 或背景
            if class_id == 0 or "unknown" in class_name.lower():
                continue
                
            color_prompt_parts.append(f"{color_name}: {class_name}")

    color_prompt = ", ".join(color_prompt_parts)
    print(f"🎨 最终提示词: {color_prompt}")

    # ================= 保存结果 =================
    saved_paths = {}
    if save_output:
        try:
            os.makedirs(save_dir, exist_ok=True)
            # 使用生成的ID
            base_filename = f"{img_id}"
            if not enable_pure_generation: 
                # 如果是图片模式，加上时间戳防止覆盖
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_filename = f"{img_id}_{timestamp}"

            # 1. 保存 Flux Input (彩色语义图)
            flux_input_path = os.path.join(save_dir, f"{base_filename}_FLUX_INPUT.png")
            Image.fromarray(colored_map.astype(np.uint8)).save(flux_input_path)
            saved_paths['flux_input'] = flux_input_path
            
            # 2. 保存 Mask
            mask_path_out = os.path.join(save_dir, f"{base_filename}_mask.png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path_out)
            saved_paths['mask'] = mask_path_out
            
            # 3. 保存 ID Map (方便调试)
            semantic_id_path = os.path.join(save_dir, f"{base_filename}_semantic_ids.png")
            Image.fromarray(modified_map.astype(np.uint8)).save(semantic_id_path)
            saved_paths['semantic_ids'] = semantic_id_path

            print(f"\n✅ 保存完成!")
            print(f"   Flux Input: {flux_input_path}")
            print(f"   Mask: {mask_path_out}")
            
        except Exception as e:
            print(f"❌ 保存文件时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    return {
        'semantic_map': modified_map,
        'colored_semantic_map': colored_map,
        'mask': mask,
        'color_prompt': color_prompt,
        'color_mapping': color_mapping,
        'masked_classes': [], # 简化
        'masked_class_names': [],
        'mask_ratio': 1.0 if enable_pure_generation else (mask.sum()/mask.size),
        'img_id': img_id,
        'global_class_info': current_image_class_names,
        'target_class_info': target_class_info,
        'original_size': original_size,
        'saved_paths': saved_paths,
        'random_seed': random_seed,
        'original_semantic_map': original_semantic_map,
        'enable_pure_generation': enable_pure_generation
    }





def add_square_patches_for_new_classes_in_unmasked_area(
    semantic_map: np.ndarray, 
    mask: np.ndarray,  # 🔥 新增：遮罩数组
    new_classes: List[Tuple[int, str]], 
    square_size: int = 500,
    position_strategy: str = 'random'
) -> np.ndarray:
    """
    在非遮罩区域为新类别添加正方形色块
    
    Args:
        semantic_map: 原始语义图
        mask: 遮罩数组（True表示被遮罩的区域）
        new_classes: 新类别列表，格式为 [(class_id, class_name), ...]
        square_size: 正方形边长（像素）
        position_strategy: 位置策略
    
    Returns:
        添加了正方形色块的语义图
    """
    import random
    
    height, width = semantic_map.shape
    modified_map = semantic_map.copy()
    
    # 确保正方形不会超出图像边界
    actual_size = min(square_size, height // 3, width // 3)  # 更保守的尺寸限制
    if actual_size != square_size:
        print(f"⚠️  正方形尺寸调整: {square_size} -> {actual_size}")
    
    # 🔥 创建非遮罩区域的可用位置
    unmasked_area = ~mask  # 非遮罩区域
    
    print(f"🔍 图像尺寸: {height}x{width}, 色块尺寸: {actual_size}x{actual_size}")
    print(f"🎭 遮罩区域比例: {mask.sum() / mask.size:.3f}")
    print(f"🟢 可用区域比例: {unmasked_area.sum() / unmasked_area.size:.3f}")
    
    occupied_regions = []
    
    for i, (class_id, class_name) in enumerate(new_classes):
        print(f"\n🟩 处理新类别 '{class_name}' (ID={class_id})...")
        
        # 寻找合适的位置（在非遮罩区域）
        best_position = None
        max_attempts = 100
        
        for attempt in range(max_attempts):
            # 随机生成位置
            start_y = random.randint(0, max(0, height - actual_size))
            start_x = random.randint(0, max(0, width - actual_size))
            end_y = min(start_y + actual_size, height)
            end_x = min(start_x + actual_size, width)
            
            # 检查这个区域是否主要在非遮罩区域内
            region_mask = mask[start_y:end_y, start_x:end_x]
            masked_ratio = region_mask.sum() / region_mask.size if region_mask.size > 0 else 1.0
            
            # 如果遮罩比例小于30%，认为是可接受的位置
            if masked_ratio < 0.3:
                # 检查是否与已有区域重叠
                current_region = (start_y, start_x, end_y, end_x)
                overlapping = any(
                    regions_overlap(current_region, occupied) 
                    for occupied in occupied_regions
                )
                
                if not overlapping:
                    best_position = (start_y, start_x, end_y, end_x)
                    print(f"   ✅ 找到合适位置: ({start_y}, {start_x}) 到 ({end_y-1}, {end_x-1})")
                    print(f"   📊 该区域遮罩比例: {masked_ratio:.3f}")
                    break
        
        if best_position is None:
            # 如果找不到理想位置，使用网格策略在边缘区域
            print(f"   ⚠️  未找到理想位置，使用边缘区域...")
            
            # 尝试四个角落和边缘
            edge_positions = [
                (10, 10),  # 左上角
                (10, width - actual_size - 10),  # 右上角
                (height - actual_size - 10, 10),  # 左下角
                (height - actual_size - 10, width - actual_size - 10),  # 右下角
                (height // 2, 10),  # 左边缘中间
                (height // 2, width - actual_size - 10),  # 右边缘中间
                (10, width // 2),  # 上边缘中间
                (height - actual_size - 10, width // 2),  # 下边缘中间
            ]
            
            for pos_y, pos_x in edge_positions:
                pos_y = max(0, min(pos_y, height - actual_size))
                pos_x = max(0, min(pos_x, width - actual_size))
                end_y = min(pos_y + actual_size, height)
                end_x = min(pos_x + actual_size, width)
                
                current_region = (pos_y, pos_x, end_y, end_x)
                overlapping = any(
                    regions_overlap(current_region, occupied) 
                    for occupied in occupied_regions
                )
                
                if not overlapping:
                    best_position = current_region
                    region_mask = mask[pos_y:end_y, pos_x:end_x]
                    masked_ratio = region_mask.sum() / region_mask.size if region_mask.size > 0 else 0
                    print(f"   ✅ 使用边缘位置: ({pos_y}, {pos_x}) 到 ({end_y-1}, {end_x-1})")
                    print(f"   📊 该区域遮罩比例: {masked_ratio:.3f}")
                    break
        
        if best_position is not None:
            start_y, start_x, end_y, end_x = best_position
            
            # 🔥 添加正方形色块（只在非遮罩区域）
            region_unmasked = unmasked_area[start_y:end_y, start_x:end_x]
            modified_map[start_y:end_y, start_x:end_x][region_unmasked] = class_id
            
            # 记录占用区域
            occupied_regions.append(best_position)
            
            # 统计实际添加的像素数
            added_pixels = region_unmasked.sum()
            total_pixels = (end_y - start_y) * (end_x - start_x)
            coverage = added_pixels / total_pixels if total_pixels > 0 else 0
            
            print(f"   🎨 色块添加完成！实际覆盖率: {coverage:.3f} ({added_pixels}/{total_pixels} 像素)")
            
        else:
            print(f"   ❌ 无法为类别 '{class_name}' 找到合适位置")
    
    print(f"\n✅ 所有新类别色块添加完成！")
    return modified_map


def regions_overlap(region1: Tuple[int, int, int, int], region2: Tuple[int, int, int, int]) -> bool:
    """检查两个矩形区域是否重叠"""
    y1_1, x1_1, y2_1, x2_1 = region1
    y1_2, x1_2, y2_2, x2_2 = region2
    
    no_overlap = (x2_1 <= x1_2 or x2_2 <= x1_1 or y2_1 <= y1_2 or y2_2 <= y1_1)
    return not no_overlap


def get_priority_colors():
    """获取优先使用的鲜明颜色"""
    return [
        (255, 0, 0),    # 红色
        (0, 255, 0),    # 绿色
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 黄色
        (255, 0, 255),  # 洋红
        (0, 255, 255),  # 青色
        (255, 128, 0),  # 橙色
        (128, 0, 255),  # 紫色
        (255, 192, 203), # 粉色
        (165, 42, 42),  # 棕色
    ]


# def decode_colored_to_semantic(colored_image: Image.Image, 
#                                color_mapping: Dict[int, Tuple[int, int, int]],
#                                mask: Union[np.ndarray, Image.Image, None] = None,
#                                target_size: tuple = None,
#                                original_semantic: np.ndarray = None) -> np.ndarray:
#     """
#     将彩色语义图反编码为灰度类别ID图
#     步骤1: 非mask区域直接从original_semantic复制，确保完全不变
#     步骤2: mask区域按照颜色表进行最近匹配，确保100%匹配
#     """
#     print("\n🔄 开始反编码彩色图像为灰度语义图...")
#     print(f"   - 输入图像尺寸: {colored_image.size}")
    
#     if target_size is not None:
#         print(f"   - 目标尺寸: {target_size}")
#         if colored_image.size != target_size:
#             print(f"   ⚠️  尺寸不匹配，将resize: {colored_image.size} -> {target_size}")
#             colored_image = colored_image.resize(target_size, Image.NEAREST)
    
#     # 确保输入是RGB模式
#     if colored_image.mode != 'RGB':
#         print(f"   ⚠️  图像模式不是RGB ({colored_image.mode})，正在转换...")
#         colored_image = colored_image.convert('RGB')
    
#     colored_array = np.array(colored_image)
#     height, width = colored_array.shape[:2]
    
#     print(f"   - 彩色图像数组形状: {colored_array.shape}")
#     print(f"   - 彩色图像数值范围: [{colored_array.min()}, {colored_array.max()}]")
    
#     # 必须提供原始语义图
#     if original_semantic is None:
#         raise ValueError("必须提供original_semantic作为基础语义图")
    
#     # 检查尺寸匹配
#     if original_semantic.shape != (height, width):
#         print(f"   ⚠️  原始语义图尺寸不匹配: {original_semantic.shape} -> {(height, width)}")
#         from PIL import Image as PILImage
#         original_pil = PILImage.fromarray(original_semantic.astype(np.uint8))
#         original_pil = original_pil.resize((width, height), PILImage.NEAREST)
#         original_semantic = np.array(original_pil)
    
#     print(f"   - 原始语义图类别: {np.unique(original_semantic)}")
    
#     # 处理mask参数
#     if mask is None:
#         raise ValueError("必须提供mask来指定允许修改的区域")
    
#     # 如果mask是PIL Image，转换为numpy数组
#     if isinstance(mask, Image.Image):
#         mask_array = np.array(mask)
#         # 如果是RGB图像，转换为灰度
#         if len(mask_array.shape) == 3:
#             mask_array = np.mean(mask_array, axis=2)
#         # 转换为布尔数组（假设非零为mask区域）
#         mask_array = mask_array > 0
#     else:
#         mask_array = mask.astype(bool)
    
#     # 调整mask尺寸（如果需要）
#     if mask_array.shape != (height, width):
#         print(f"   ⚠️  Mask尺寸不匹配: {mask_array.shape} -> {(height, width)}")
#         from PIL import Image as PILImage
#         mask_pil = PILImage.fromarray((mask_array * 255).astype(np.uint8))
#         mask_pil = mask_pil.resize((width, height), PILImage.NEAREST)
#         mask_array = np.array(mask_pil) > 0
    
#     process_mask = mask_array
#     mask_pixels = np.sum(process_mask)
#     non_mask_pixels = np.sum(~process_mask)
    
#     print(f"   - 允许修改区域(mask): {mask_pixels} 像素")
#     print(f"   - 保持不变区域(非mask): {non_mask_pixels} 像素")
    
#     # ============ 步骤1: 非mask区域直接复制原始语义图 ============
#     print("\n📋 步骤1: 复制非mask区域...")
#     semantic_map = original_semantic.copy()
    
#     # 验证非mask区域完全一致
#     non_mask_classes = np.unique(semantic_map[~process_mask])
#     print(f"   ✅ 非mask区域类别: {non_mask_classes} (直接从原始语义图复制)")
    
#     # ============ 步骤2: 为原始语义图生成标准颜色图，用于验证非mask区域 ============
#     print("\n🎨 生成原始语义图的标准颜色...")
#     original_colored = create_standard_colored_map(original_semantic, color_mapping)
    
#     # 验证非mask区域的颜色是否与标准颜色一致
#     non_mask_color_diff = np.sum(np.abs(colored_array[~process_mask] - original_colored[~process_mask]))
#     if non_mask_color_diff > 0:
#         print(f"   ⚠️  非mask区域颜色有差异，差异像素值总和: {non_mask_color_diff}")
#         # 可以选择是否要强制覆盖非mask区域
#         # colored_array[~process_mask] = original_colored[~process_mask]
#     else:
#         print(f"   ✅ 非mask区域颜色完全一致")
    
#     # ============ 步骤3: 处理mask区域的颜色匹配 ============
#     print(f"\n🎯 步骤3: 处理mask区域的颜色匹配...")
    
#     if mask_pixels == 0:
#         print("   ⚠️  mask区域为空，无需处理")
#         return semantic_map
    
#     color_to_class = {color: class_id for class_id, color in color_mapping.items()}
#     print(f"   - 颜色映射表: {len(color_to_class)} 种颜色")
#     for color, class_id in color_to_class.items():
#         print(f"     类别 {class_id}: {color}")
    
#     # 分析mask区域的颜色分布
#     mask_colors = colored_array[process_mask]
#     unique_mask_colors = np.unique(mask_colors.reshape(-1, 3), axis=0)
#     print(f"   - mask区域发现 {len(unique_mask_colors)} 种唯一颜色")
    
#     # 统计每种颜色的像素数量
#     mask_color_stats = {}
#     for color in unique_mask_colors:
#         color_tuple = tuple(color)
#         count = np.sum(np.all(mask_colors == color, axis=1))
#         mask_color_stats[color_tuple] = count
    
#     # ============ 步骤4: 对mask区域进行精确匹配和最近匹配 ============
#     print(f"\n🔍 步骤4: 颜色匹配...")
    
#     exact_matched = 0
#     nearest_matched = 0
    
#     # 准备颜色数组用于最近匹配
#     colors_array = np.array(list(color_to_class.keys()))
#     class_ids_array = np.array(list(color_to_class.values()))
    
#     print(f"   可用于匹配的颜色: {len(colors_array)} 种")
    
#     # 处理mask区域的每个像素
#     mask_coords = np.where(process_mask)
#     total_mask_pixels = len(mask_coords[0])
    
#     print(f"   开始处理 {total_mask_pixels} 个mask像素...")
    
#     for i, (y, x) in enumerate(zip(mask_coords[0], mask_coords[1])):
#         pixel_color = tuple(colored_array[y, x])
        
#         # 首先尝试精确匹配
#         if pixel_color in color_to_class:
#             semantic_map[y, x] = color_to_class[pixel_color]
#             exact_matched += 1
#         else:
#             # 进行最近匹配
#             pixel_color_array = np.array(pixel_color)
#             distances = np.sqrt(np.sum((colors_array - pixel_color_array) ** 2, axis=1))
#             closest_idx = np.argmin(distances)
#             closest_color = tuple(colors_array[closest_idx])
#             mapped_class = class_ids_array[closest_idx]
            
#             semantic_map[y, x] = mapped_class
#             nearest_matched += 1
        
#         # 显示进度
#         if (i + 1) % 10000 == 0 or (i + 1) == total_mask_pixels:
#             progress = (i + 1) / total_mask_pixels * 100
#             print(f"     进度: {i+1}/{total_mask_pixels} ({progress:.1f}%)")
    
#     print(f"   ✅ 匹配完成:")
#     print(f"     精确匹配: {exact_matched} 像素 ({exact_matched/total_mask_pixels:.1%})")
#     print(f"     最近匹配: {nearest_matched} 像素 ({nearest_matched/total_mask_pixels:.1%})")
#     print(f"     总计: {exact_matched + nearest_matched} 像素")
    
#     # ============ 步骤5: 最终验证 ============
#     print(f"\n✅ 最终验证...")
#     final_classes = np.unique(semantic_map)
#     mask_classes = np.unique(semantic_map[process_mask])
#     non_mask_classes = np.unique(semantic_map[~process_mask])
    
#     print(f"   - 最终语义图类别: {sorted(final_classes)}")
#     print(f"   - mask区域类别: {sorted(mask_classes)}")
#     print(f"   - 非mask区域类别: {sorted(non_mask_classes)}")
    
#     # 验证所有类别都在颜色映射中
#     valid_classes = set(color_mapping.keys())
#     invalid_classes = set(final_classes) - valid_classes
#     if invalid_classes:
#         print(f"   ⚠️  警告: 发现无效类别 {invalid_classes}")
#     else:
#         print(f"   ✅ 所有类别都有效")
    
#     # 验证非mask区域是否真的没有改变
#     non_mask_unchanged = np.array_equal(semantic_map[~process_mask], original_semantic[~process_mask])
#     print(f"   - 非mask区域是否未改变: {non_mask_unchanged}")
    
#     if not non_mask_unchanged:
#         diff_pixels = np.sum(semantic_map[~process_mask] != original_semantic[~process_mask])
#         print(f"     ⚠️  有 {diff_pixels} 个非mask像素发生了改变！")
#     print(f"\n🔧 步骤6: 最终检查和修复...")
    
#     # 检查是否存在不在color_mapping中的类别
#     all_classes = np.unique(semantic_map)
#     invalid_classes = []
#     invalid_pixel_counts = {}
    
#     for class_id in all_classes:
#         if class_id not in valid_classes:
#             invalid_classes.append(class_id)
#             invalid_pixel_count = np.sum(semantic_map == class_id)
#             invalid_pixel_counts[class_id] = invalid_pixel_count
    
#     if invalid_classes:
#         print(f"   发现无效类别需要修复:")
#         total_invalid_pixels = 0
#         for class_id in invalid_classes:
#             count = invalid_pixel_counts[class_id]
#             total_invalid_pixels += count
#             print(f"     类别 {class_id}: {count} 个像素")
        
#         print(f"   总计需要修复: {total_invalid_pixels} 个像素")
        
#         # 修复无效类别
#         print("   🔄 开始修复无效类别...")
        
#         # 准备最近匹配的数据
#         valid_class_ids = np.array(list(valid_classes))
        
#         fixed_pixels = 0
#         for invalid_class in invalid_classes:
#             invalid_mask = semantic_map == invalid_class
#             invalid_coords = np.where(invalid_mask)
            
#             # 为每个无效像素找到最近的有效类别
#             for y, x in zip(invalid_coords[0], invalid_coords[1]):
#                 # 简单方法：使用数值最接近的有效类别
#                 distances = np.abs(valid_class_ids - invalid_class)
#                 closest_valid_class = valid_class_ids[np.argmin(distances)]
                
#                 semantic_map[y, x] = closest_valid_class
#                 fixed_pixels += 1
        
#         print(f"   ✅ 修复完成: {fixed_pixels} 个像素")
        
#         # 重新验证
#         final_classes_after_fix = np.unique(semantic_map)
#         remaining_invalid = set(final_classes_after_fix) - valid_classes
        
#         if remaining_invalid:
#             print(f"   ⚠️  修复后仍有无效类别: {remaining_invalid}")
#         else:
#             print(f"   ✅ 修复后所有类别都有效: {sorted(final_classes_after_fix)}")
#     else:
#         print(f"   ✅ 所有类别都有效，无需修复")
    
#     # ============ 最终统计 ============
#     print(f"\n📊 最终统计:")
#     final_all_classes = np.unique(semantic_map)
#     final_mask_classes = np.unique(semantic_map[process_mask])
#     final_non_mask_classes = np.unique(semantic_map[~process_mask])
    
#     print(f"   - 最终所有类别: {sorted(final_all_classes)}")
#     print(f"   - 最终mask区域类别: {sorted(final_mask_classes)}")
#     print(f"   - 最终非mask区域类别: {sorted(final_non_mask_classes)}")
    
#     # 统计每个类别的像素数量
#     print(f"   - 各类别像素数量:")
#     for class_id in sorted(final_all_classes):
#         total_count = np.sum(semantic_map == class_id)
#         mask_count = np.sum((semantic_map == class_id) & process_mask)
#         non_mask_count = np.sum((semantic_map == class_id) & ~process_mask)
#         print(f"     类别 {class_id}: 总计 {total_count} (mask: {mask_count}, 非mask: {non_mask_count})")
    
#     # 最终验证所有类别都有效
#     final_invalid = set(final_all_classes) - valid_classes
#     if final_invalid:
#         print(f"   ❌ 最终检查失败: 仍有无效类别 {final_invalid}")
#         raise ValueError(f"修复后仍存在无效类别: {final_invalid}")
#     else:
#         print(f"   ✅ 最终检查通过: 所有类别都有效")
    
#     return semantic_map

def decode_colored_to_semantic(colored_image: Image.Image, 
                               color_mapping: Dict[int, Tuple[int, int, int]],
                               mask: Union[np.ndarray, Image.Image, None] = None,
                               target_size: tuple = None,
                               original_semantic: np.ndarray = None,
                               use_gradient: bool = True,
                               gradient_weight: float = 0.3,
                               color_space: str = 'lab') -> np.ndarray:
    """
    使用梯度引导的方法将彩色语义图反编码为灰度类别ID图
    
    核心思想：
    1. 计算颜色梯度，识别颜色边界
    2. 在边界附近使用更严格的匹配标准
    3. 在平滑区域使用标准颜色匹配
    4. 结合LAB色彩空间提高感知准确性
    
    Args:
        use_gradient: 是否使用梯度信息
        gradient_weight: 梯度权重 (0-1)，越大越重视边界区域
        color_space: 'rgb' | 'lab' (推荐lab)
    """
    print("\n🔄 开始反编码彩色图像为灰度语义图 (梯度引导方法)...")
    print(f"   - 输入图像尺寸: {colored_image.size}")
    print(f"   - 使用梯度: {use_gradient}")
    print(f"   - 梯度权重: {gradient_weight}")
    print(f"   - 色彩空间: {color_space.upper()}")
    
    # ============ 预处理：尺寸和格式 ============
    if target_size is not None:
        print(f"   - 目标尺寸: {target_size}")
        if colored_image.size != target_size:
            print(f"   ⚠️  尺寸不匹配，将resize: {colored_image.size} -> {target_size}")
            colored_image = colored_image.resize(target_size, Image.NEAREST)
    
    # 确保输入是RGB模式
    if colored_image.mode != 'RGB':
        print(f"   ⚠️  图像模式不是RGB ({colored_image.mode})，正在转换...")
        colored_image = colored_image.convert('RGB')
    
    colored_array = np.array(colored_image)
    height, width = colored_array.shape[:2]
    
    print(f"   - 彩色图像数组形状: {colored_array.shape}")
    print(f"   - 彩色图像数值范围: [{colored_array.min()}, {colored_array.max()}]")
    
    # ============ 验证输入 ============
    if original_semantic is None:
        raise ValueError("必须提供original_semantic作为基础语义图")
    
    # 检查尺寸匹配
    if original_semantic.shape != (height, width):
        print(f"   ⚠️  原始语义图尺寸不匹配: {original_semantic.shape} -> {(height, width)}")
        original_pil = Image.fromarray(original_semantic.astype(np.uint8))
        original_pil = original_pil.resize((width, height), Image.NEAREST)
        original_semantic = np.array(original_pil)
    
    print(f"   - 原始语义图类别: {np.unique(original_semantic)}")
    
    # ============ 处理mask参数 ============
    if mask is None:
        raise ValueError("必须提供mask来指定允许修改的区域")
    
    # 如果mask是PIL Image，转换为numpy数组
    if isinstance(mask, Image.Image):
        mask_array = np.array(mask)
        # 如果是RGB图像，转换为灰度
        if len(mask_array.shape) == 3:
            mask_array = np.mean(mask_array, axis=2)
        # 转换为布尔数组（假设非零为mask区域）
        mask_array = mask_array > 0
    else:
        mask_array = mask.astype(bool)
    
    # 调整mask尺寸（如果需要）
    if mask_array.shape != (height, width):
        print(f"   ⚠️  Mask尺寸不匹配: {mask_array.shape} -> {(height, width)}")
        mask_pil = Image.fromarray((mask_array * 255).astype(np.uint8))
        mask_pil = mask_pil.resize((width, height), Image.NEAREST)
        mask_array = np.array(mask_pil) > 0
    
    process_mask = mask_array
    mask_pixels = np.sum(process_mask)
    non_mask_pixels = np.sum(~process_mask)
    
    print(f"   - 允许修改区域(mask): {mask_pixels} 像素")
    print(f"   - 保持不变区域(非mask): {non_mask_pixels} 像素")
    
    # ============ 步骤1: 非mask区域直接复制原始语义图 ============
    print("\n📋 步骤1: 复制非mask区域...")
    semantic_map = original_semantic.copy()
    
    # 验证非mask区域完全一致
    non_mask_classes = np.unique(semantic_map[~process_mask])
    print(f"   ✅ 非mask区域类别: {non_mask_classes} (直接从原始语义图复制)")
    
    # ============ 步骤2: 检查mask区域 ============
    if mask_pixels == 0:
        print("   ⚠️  mask区域为空，无需处理")
        return semantic_map
    
    # ============ 步骤3: 计算梯度信息 ============
    if use_gradient:
        print(f"\n🔬 步骤3: 计算颜色梯度...")
        gradient_magnitude = compute_color_gradient(colored_array)
        
        print(f"   - 梯度幅值范围: [{gradient_magnitude.min():.2f}, {gradient_magnitude.max():.2f}]")
        print(f"   - 梯度平均值: {gradient_magnitude.mean():.2f}")
        
        # 归一化梯度到[0, 1]
        gradient_normalized = gradient_magnitude / (gradient_magnitude.max() + 1e-8)
        
        # 在mask区域内分析梯度分布
        mask_gradients = gradient_normalized[process_mask]
        print(f"\n   📊 mask区域梯度统计:")
        print(f"     - 平均梯度: {mask_gradients.mean():.3f}")
        print(f"     - 梯度中位数: {np.median(mask_gradients):.3f}")
        
        percentiles = [75, 90, 95, 99]
        for p in percentiles:
            value = np.percentile(mask_gradients, p)
            print(f"     - {p}%分位: {value:.3f}")
        
        # 识别边界区域（高梯度区域）
        gradient_threshold = np.percentile(mask_gradients, 75)
        boundary_mask = (gradient_normalized > gradient_threshold) & process_mask
        smooth_mask = (gradient_normalized <= gradient_threshold) & process_mask
        
        boundary_pixels = np.sum(boundary_mask)
        smooth_pixels = np.sum(smooth_mask)
        
        print(f"\n   🎯 区域分类:")
        print(f"     - 边界区域 (高梯度): {boundary_pixels} 像素 ({boundary_pixels/mask_pixels*100:.1f}%)")
        print(f"     - 平滑区域 (低梯度): {smooth_pixels} 像素 ({smooth_pixels/mask_pixels*100:.1f}%)")
    else:
        gradient_normalized = None
        boundary_mask = None
        smooth_mask = process_mask
    
    # ============ 步骤4: 颜色空间转换 ============
    print(f"\n🎨 步骤4: 颜色空间转换...")
    
    # 准备颜色映射
    color_to_class = {color: class_id for class_id, color in color_mapping.items()}
    valid_classes = set(color_mapping.keys())
    
    print(f"   - 颜色映射表: {len(color_to_class)} 种颜色")
    
    # 转换标准颜色到目标色彩空间
    standard_colors_rgb = np.array([color for color in color_mapping.values()], dtype=np.float32)
    standard_class_ids = np.array([class_id for class_id in color_mapping.keys()])
    
    # 色彩空间转换
    if color_space.lower() == 'lab':
        print("   🔬 转换到LAB色彩空间 (感知均匀)...")
        standard_colors = rgb_to_lab(standard_colors_rgb)
        colored_array_converted = rgb_to_lab(colored_array.reshape(-1, 3).astype(np.float32))
        colored_array_converted = colored_array_converted.reshape(height, width, 3)
    else:  # rgb
        print("   🔬 使用RGB色彩空间...")
        standard_colors = standard_colors_rgb
        colored_array_converted = colored_array.astype(np.float32)
    
    # 打印标准颜色
    print(f"\n   📊 标准颜色 ({color_space.upper()}空间):")
    for i, (class_id, rgb_color) in enumerate(zip(standard_class_ids, standard_colors_rgb)):
        converted_color = standard_colors[i]
        print(f"     类别 {class_id}: RGB{tuple(rgb_color.astype(int))} -> "
              f"{color_space.upper()}({converted_color[0]:.1f}, {converted_color[1]:.1f}, {converted_color[2]:.1f})")
    
    # ============ 步骤5: 梯度引导的颜色匹配 ============
    print(f"\n🎯 步骤5: 梯度引导的颜色匹配...")
    
    if use_gradient and boundary_mask is not None:
        # 分别处理边界区域和平滑区域
        print("\n   🔍 处理边界区域 (使用邻域信息)...")
        boundary_labels = match_with_neighborhood_context(
            colored_array_converted, 
            boundary_mask,
            standard_colors,
            standard_class_ids,
            original_semantic,
            gradient_normalized,
            gradient_weight
        )
        
        print(f"   ✅ 边界区域匹配完成: {len(boundary_labels)} 像素")
        
        print("\n   🔍 处理平滑区域 (标准匹配)...")
        smooth_pixels_data = colored_array_converted[smooth_mask]
        smooth_labels = match_nearest_color(
            smooth_pixels_data,
            standard_colors,
            standard_class_ids
        )
        
        print(f"   ✅ 平滑区域匹配完成: {len(smooth_labels)} 像素")
        
        # 合并结果
        class_labels = np.zeros(mask_pixels, dtype=np.int32)
        boundary_indices = np.where(process_mask.ravel())[0][np.where(boundary_mask[process_mask])[0]]
        smooth_indices = np.where(process_mask.ravel())[0][np.where(smooth_mask[process_mask])[0]]
        
        temp_labels = np.zeros(height * width, dtype=np.int32)
        temp_labels[boundary_indices] = boundary_labels
        temp_labels[smooth_indices] = smooth_labels
        class_labels = temp_labels[process_mask.ravel()]
        
    else:
        # 不使用梯度，直接匹配
        print("\n   🔍 标准颜色匹配...")
        mask_pixels_data = colored_array_converted[process_mask]
        class_labels = match_nearest_color(
            mask_pixels_data,
            standard_colors,
            standard_class_ids
        )
    
    # ============ 步骤6: 后处理 - 边界优化 ============
    if use_gradient:
        print(f"\n🔧 步骤6: 边界优化...")
        class_labels = refine_boundaries(
            class_labels,
            process_mask,
            gradient_normalized,
            colored_array_converted,
            standard_colors,
            standard_class_ids,
            height,
            width
        )
    
    # ============ 步骤7: 统计匹配结果 ============
    print(f"\n📊 步骤7: 统计匹配结果...")
    
    unique_labels, label_counts = np.unique(class_labels, return_counts=True)
    print(f"\n   类别分布:")
    for label, count in zip(unique_labels, label_counts):
        percentage = count / len(class_labels) * 100
        print(f"     类别 {label}: {count} 像素 ({percentage:.1f}%)")
    
    # ============ 步骤8: 将结果写回semantic_map ============
    print(f"\n✍️  步骤8: 写回结果...")
    semantic_map[process_mask] = class_labels
    
    # ============ 步骤9: 最终验证 ============
    print(f"\n✅ 最终验证...")
    final_classes = np.unique(semantic_map)
    mask_classes = np.unique(semantic_map[process_mask])
    non_mask_classes = np.unique(semantic_map[~process_mask])
    
    print(f"   - 最终语义图类别: {sorted(final_classes)}")
    print(f"   - mask区域类别: {sorted(mask_classes)}")
    print(f"   - 非mask区域类别: {sorted(non_mask_classes)}")
    
    # 验证所有类别都在颜色映射中
    invalid_classes = set(final_classes) - valid_classes
    if invalid_classes:
        print(f"   ⚠️  警告: 发现无效类别 {invalid_classes}")
        # 修复无效类别
        print(f"   🔧 修复无效类别...")
        for invalid_class in invalid_classes:
            # 找到最接近的有效类别
            valid_class_ids = np.array(list(valid_classes))
            distances = np.abs(valid_class_ids - invalid_class)
            closest_valid_class = valid_class_ids[np.argmin(distances)]
            
            # 替换
            invalid_mask = semantic_map == invalid_class
            semantic_map[invalid_mask] = closest_valid_class
            fixed_count = np.sum(invalid_mask)
            print(f"     类别 {invalid_class} -> {closest_valid_class} ({fixed_count} 像素)")
        
        # 重新验证
        final_classes = np.unique(semantic_map)
        print(f"   - 修复后类别: {sorted(final_classes)}")
    else:
        print(f"   ✅ 所有类别都有效")
    
    # 验证非mask区域是否真的没有改变
    non_mask_unchanged = np.array_equal(semantic_map[~process_mask], original_semantic[~process_mask])
    print(f"   - 非mask区域是否未改变: {non_mask_unchanged}")
    
    if not non_mask_unchanged:
        diff_pixels = np.sum(semantic_map[~process_mask] != original_semantic[~process_mask])
        print(f"     ⚠️  有 {diff_pixels} 个非mask像素发生了改变！")
    
    # ============ 最终统计 ============
    print(f"\n📊 最终统计:")
    print(f"   - 各类别像素数量:")
    for class_id in sorted(final_classes):
        total_count = np.sum(semantic_map == class_id)
        mask_count = np.sum((semantic_map == class_id) & process_mask)
        non_mask_count = np.sum((semantic_map == class_id) & ~process_mask)
        percentage = total_count / (height * width) * 100
        print(f"     类别 {class_id}: 总计 {total_count} ({percentage:.1f}%) "
              f"[mask: {mask_count}, 非mask: {non_mask_count}]")
    
    print(f"\n🎉 反编码完成！")
    
    return semantic_map


# ============ 辅助函数 ============

def compute_color_gradient(image: np.ndarray) -> np.ndarray:
    """
    计算彩色图像的梯度幅值
    对每个颜色通道分别计算梯度，然后合并
    """
    gradients = []
    
    for channel in range(3):
        # 计算x和y方向的梯度
        grad_x = sobel(image[:, :, channel], axis=1)
        grad_y = sobel(image[:, :, channel], axis=0)
        
        # 计算梯度幅值
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        gradients.append(grad_magnitude)
    
    # 合并三个通道的梯度（使用欧氏距离）
    gradient_magnitude = np.sqrt(sum(g**2 for g in gradients))
    
    return gradient_magnitude


def match_nearest_color(pixels: np.ndarray,
                       standard_colors: np.ndarray,
                       standard_class_ids: np.ndarray) -> np.ndarray:
    """
    标准最近邻颜色匹配
    """
    # 计算距离
    distances = cdist(pixels, standard_colors, metric='euclidean')
    
    # 找到最近的颜色
    nearest_indices = np.argmin(distances, axis=1)
    
    # 映射到类别ID
    labels = standard_class_ids[nearest_indices]
    
    return labels


def match_with_neighborhood_context(image: np.ndarray,
                                   mask: np.ndarray,
                                   standard_colors: np.ndarray,
                                   standard_class_ids: np.ndarray,
                                   original_semantic: np.ndarray,
                                   gradient_map: np.ndarray,
                                   gradient_weight: float,
                                   window_size: int = 5) -> np.ndarray:
    """
    使用邻域上下文信息进行颜色匹配
    在边界区域，考虑周围像素的颜色和类别信息
    """
    height, width = image.shape[:2]
    mask_indices = np.where(mask)
    n_pixels = len(mask_indices[0])
    
    labels = np.zeros(n_pixels, dtype=np.int32)
    half_window = window_size // 2
    
    print(f"     - 使用 {window_size}x{window_size} 邻域窗口")
    print(f"     - 处理 {n_pixels} 个边界像素...")
    
    for idx in range(n_pixels):
        y, x = mask_indices[0][idx], mask_indices[1][idx]
        
        # 获取当前像素颜色
        current_color = image[y, x]
        
        # 获取邻域
        y_min = max(0, y - half_window)
        y_max = min(height, y + half_window + 1)
        x_min = max(0, x - half_window)
        x_max = min(width, x + half_window + 1)
        
        neighborhood = image[y_min:y_max, x_min:x_max]
        neighborhood_semantic = original_semantic[y_min:y_max, x_min:x_max]
        neighborhood_gradient = gradient_map[y_min:y_max, x_min:x_max]
        
        # 计算到每个标准颜色的距离
        color_distances = np.linalg.norm(standard_colors - current_color, axis=1)
        
        # 考虑邻域信息
        # 1. 邻域中已有的类别（从original_semantic）
        neighbor_classes, neighbor_counts = np.unique(neighborhood_semantic, return_counts=True)
        
        # 2. 计算邻域颜色的平均值
        neighborhood_mean = neighborhood.reshape(-1, 3).mean(axis=0)
        context_distances = np.linalg.norm(standard_colors - neighborhood_mean, axis=1)
        
        # 3. 综合距离（当前颜色距离 + 上下文距离）
        combined_distances = color_distances + gradient_weight * context_distances
        
        # 4. 如果邻域中有高频类别，给予奖励
        for neighbor_class, count in zip(neighbor_classes, neighbor_counts):
            if neighbor_class in standard_class_ids:
                class_idx = np.where(standard_class_ids == neighbor_class)[0][0]
                # 邻域中该类别越多，距离越小
                bonus = (count / neighborhood_semantic.size) * 10
                combined_distances[class_idx] -= bonus
        
        # 选择距离最小的类别
        best_idx = np.argmin(combined_distances)
        labels[idx] = standard_class_ids[best_idx]
    
    return labels


def refine_boundaries(labels: np.ndarray,
                     mask: np.ndarray,
                     gradient_map: np.ndarray,
                     image: np.ndarray,
                     standard_colors: np.ndarray,
                     standard_class_ids: np.ndarray,
                     height: int,
                     width: int) -> np.ndarray:
    """
    边界优化：使用形态学操作和一致性检查
    """
    print("     - 执行边界优化...")
    
    # 重建2D标签图
    label_map = np.zeros((height, width), dtype=np.int32)
    label_map[mask] = labels
    
    # 对每个类别进行形态学操作
    refined_map = label_map.copy()
    
    for class_id in np.unique(labels):
        # 创建该类别的二值mask
        class_mask = (label_map == class_id).astype(np.uint8)
        
        # 形态学闭运算（填充小孔）
        kernel = np.ones((3, 3), np.uint8)
        class_mask_closed = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, kernel)
        
        # 更新refined_map
        refined_map[class_mask_closed > 0] = class_id
    
    # 提取优化后的标签
    refined_labels = refined_map[mask]
    
    # 统计变化
    n_changed = np.sum(refined_labels != labels)
    if n_changed > 0:
        print(f"     - 优化了 {n_changed} 个像素 ({n_changed/len(labels)*100:.1f}%)")
    else:
        print(f"     - 无需优化")
    
    return refined_labels


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """
    RGB转LAB色彩空间
    LAB空间是感知均匀的，更符合人眼对颜色差异的感知
    """
    from skimage import color
    
    # 归一化到[0, 1]
    rgb_normalized = rgb / 255.0
    
    # 转换到LAB
    original_shape = rgb_normalized.shape
    if len(original_shape) == 2:
        rgb_normalized = rgb_normalized.reshape(1, -1, 3)
    elif len(original_shape) == 1:
        rgb_normalized = rgb_normalized.reshape(1, 1, 3)
    
    lab = color.rgb2lab(rgb_normalized)
    
    # 恢复原始形状
    if len(original_shape) == 2:
        lab = lab.reshape(-1, 3)
    elif len(original_shape) == 1:
        lab = lab.reshape(3)
    
    return lab


def create_standard_colored_map(semantic_map: np.ndarray, 
                               color_mapping: Dict[int, Tuple[int, int, int]]) -> np.ndarray:
    """
    根据语义图和颜色映射创建标准的彩色图
    """
    height, width = semantic_map.shape
    colored_map = np.zeros((height, width, 3), dtype=np.uint8)
    
    for class_id, color in color_mapping.items():
        mask = semantic_map == class_id
        colored_map[mask] = color
    
    return colored_map


def force_perfect_color_matching(colored_array: np.ndarray,
                                mask: np.ndarray,
                                color_to_class: Dict[Tuple[int, int, int], int]) -> np.ndarray:
    """
    强制将mask区域的所有颜色完美匹配到颜色表中
    使用更高效的向量化操作
    """
    print("🎯 强制完美颜色匹配...")
    
    if np.sum(mask) == 0:
        print("   mask区域为空，跳过处理")
        return colored_array.copy()
    
    result_array = colored_array.copy()
    colors_array = np.array(list(color_to_class.keys()))
    
    # 获取mask区域的像素
    mask_coords = np.where(mask)
    mask_pixels = colored_array[mask_coords]
    
    print(f"   处理 {len(mask_pixels)} 个mask像素...")
    
    # 向量化计算所有像素到所有颜色的距离
    # mask_pixels: (N, 3), colors_array: (M, 3)
    # distances: (N, M)
    distances = np.sqrt(np.sum((mask_pixels[:, np.newaxis, :] - colors_array[np.newaxis, :, :]) ** 2, axis=2))
    
    # 找到每个像素的最近颜色
    closest_indices = np.argmin(distances, axis=1)
    closest_colors = colors_array[closest_indices]
    
    # 应用到结果数组
    result_array[mask_coords] = closest_colors
    
    # 统计匹配情况
    exact_matches = np.sum(np.all(mask_pixels == closest_colors, axis=1))
    total_pixels = len(mask_pixels)
    
    print(f"   ✅ 完成: {exact_matches}/{total_pixels} 像素精确匹配 ({exact_matches/total_pixels:.1%})")
    print(f"   📊 {total_pixels - exact_matches} 像素进行了最近匹配")
    
    return result_array



# ============ 新增：核心推理函数 ============
def run_t2l_inference(
    semantic_image_path: str,
    mask: Optional[str] = None,
    dataset_name: str = 'openearthmap',
    target_class_names: List[str] = None,  # 修改：支持多个目标类别
    base_model_path: str = "/home/qiyaoyi/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
    checkpoint_dir: str = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/T2L_Model/checkpoint/checkpoint-15000",
    mask_ratio_range: Tuple[float, float] = (0.15, 0.35),
    generate_mask: bool = False,
    jsonl_path: Optional[str] = None,
    save_intermediate: bool = False,
    temp_dir: str = "/tmp/t2l_inference",
    # 新增生成控制参数
    seed: Optional[int] = None,
    guidance_scale: float = 30.0,
    num_inference_steps: int = 75,
    strength: float = 1.0,
    top_k:int = 1,
    add_color_blocks:bool = True
) -> Dict[str, Any]:
    """
    T2L模型推理的核心函数，支持多个目标类别
    
    Args:
        target_class_names: 目标类别名称列表，例如 ["buildings", "roads", "grassland"]
        其他参数同之前
    """
    if target_class_names is None:
        target_class_names = ["grassland"]
    
    print("🚀 开始T2L模型推理")
    print("="*60)
    print(f"🎯 目标添加类别: {target_class_names}")
    
    # 创建临时目录
    os.makedirs(temp_dir, exist_ok=True)
    
    # 1. 预处理语义图像
    print("\n📊 开始处理语义图像...")
    processed_data = process_semantic_image_for_inference(
        image_path=semantic_image_path,
        mask_path= mask,
        dataset_name=dataset_name,
        resize_mode='none',
        mask_ratio_range=mask_ratio_range,
        generate_mask=generate_mask,
        target_class_names=target_class_names,  # 修改：传入多个目标类别
        jsonl_path=jsonl_path,
        top_k=top_k,
        add_color_blocks = add_color_blocks
    )
    
    semantic_map = processed_data['semantic_map']
    colored_map = processed_data['colored_semantic_map']
    mask = processed_data['mask']
    color_prompt = processed_data['color_prompt']
    original_size = processed_data['original_size']
    color_mapping = processed_data['color_mapping']
    global_class_info = processed_data['global_class_info']
    target_class_info = processed_data['target_class_info']  # 修改：获取所有目标类别信息
    
    print(f"✅ 语义图处理完成")
    print(f"📐 原始尺寸: {original_size} (width x height)")
    
    if len(target_class_names) == 1:
        prompt = f"Add {target_class_names[0]} in the masked area and use right color."
    elif len(target_class_names) == 2:
        prompt = f"Add {target_class_names[0]} and {target_class_names[1]} in the masked area and use right color."
    else:
        classes_str = ", ".join(target_class_names[:-1]) + f", and {target_class_names[-1]} in the masked area and use right color."
        prompt = f"Add {classes_str}."
    
    prompt_2 = color_prompt
    
    print(f"\n🤖 生成提示词:")
    print(f"   主提示词: {prompt}")
    print(f"   详细提示词: {prompt_2}")
    
    # 3. 保存临时文件
    colored_image = Image.fromarray(colored_map.astype(np.uint8))
    mask_image = Image.fromarray((mask * 255).astype(np.uint8))
    
    temp_colored_path = os.path.join(temp_dir, 'temp_colored_semantic.png')
    temp_mask_path = os.path.join(temp_dir, 'temp_generated_mask.png')
    temp_output_path = os.path.join(temp_dir, 'temp_output.png')
    
    colored_image.save(temp_colored_path)
    mask_image.save(temp_mask_path)
    
    # 4. 加载模型
    print("\n🔧 加载微调模型...")
    pipe, load_method = load_pipeline_with_lora(base_model_path, checkpoint_dir)
    
    # 5. 生成图像
    print("\n🎨 开始生成图像...")
    output_image = generate_image_with_finetuned_model(
        pipe, temp_colored_path, temp_mask_path, prompt, prompt_2, temp_output_path, original_size,
        seed=seed,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        strength=strength
    )
    
    # 6. 反编码生成的图像
    print("\n🔄 开始反编码流程...")
    decoded_semantic_map = decode_colored_to_semantic(
        output_image, 
        color_mapping,
        mask=mask_image,
        target_size=original_size,
        original_semantic=semantic_map
    )

    # 验证尺寸匹配
    if decoded_semantic_map.shape != mask.shape:
        print(f"⚠️  警告: 反编码图尺寸与遮罩尺寸不匹配，进行调整...")
        decoded_semantic_map_img = Image.fromarray(decoded_semantic_map)
        decoded_semantic_map_img = decoded_semantic_map_img.resize(
            (mask.shape[1], mask.shape[0]),
            Image.NEAREST
        )
        decoded_semantic_map = np.array(decoded_semantic_map_img)
    
    new_change_mask = generate_change_mask_from_semantic_diff(
        original_semantic=semantic_map,
        generated_semantic=decoded_semantic_map,
        min_change_size=5,  # 过滤小于10像素的变化区域
        apply_morphology=True
    )  
    # 7. 清理临时文件（如果不保存中间结果）
    if not save_intermediate:
        try:
            os.remove(temp_colored_path)
            os.remove(temp_mask_path)
            os.remove(temp_output_path)
        except:
            pass
    
    print("\n🎉 推理完成！")
    
    return {
        'mask': mask,
        'decoded_semantic_map': decoded_semantic_map,
        'generated_image': output_image,
        'color_mapping': color_mapping,
        'global_class_info': global_class_info,
        'target_class_info': target_class_info,  # 修改：返回所有目标类别信息
        'original_size': original_size,
        'original_semantic_map': semantic_map,
        'colored_semantic_map': colored_map,
    }

def run_t2l_inference_no_save(
    semantic_image_path: Union[str, Image.Image, np.ndarray],
    mask: Optional[str] = None,
    dataset_name: str = 'openearthmap',
    target_class_names: List[str] = None,
    base_model_path: str = "/home/qiyaoyi/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
    checkpoint_dir: str = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/T2L_Model/checkpoint/checkpoint-15000",
    mask_ratio_range: Tuple[float, float] = (0.15, 0.35),
    generate_mask: bool = False,
    jsonl_path: Optional[str] = None,
    seed: Optional[int] = None,
    guidance_scale: float = 30.0,
    num_inference_steps: int = 50,
    strength: float = 1.0,
    top_k: int = 1,
    add_color_blocks: bool = True,
    pipe: Optional[Any] = None,  # 🔥 新增：接收已加载的 pipeline
    class_info = None,
    class_color_info = None,
    black_mask = None
) -> Dict[str, Any]:
    """
    T2L模型推理函数（无保存版本），支持多个目标类别
    
    Args:
        semantic_image_path: 语义图像路径
        mask: 可选的遮罩路径
        dataset_name: 数据集名称
        target_class_names: 目标类别名称列表
        base_model_path: 基础模型路径
        checkpoint_dir: 检查点目录
        mask_ratio_range: 遮罩比例范围
        generate_mask: 是否生成遮罩
        jsonl_path: JSONL文件路径
        seed: 随机种子
        guidance_scale: 引导比例
        num_inference_steps: 推理步数
        strength: 强度
        top_k: Top-K参数
        add_color_blocks: 是否添加颜色块
        pipe: 🔥 已加载的 pipeline，如果为 None 则会加载新的
        
    Returns:
        Dict包含推理结果
    """
    if target_class_names is None:
        target_class_names = ["grassland"]
    
    print("🚀 开始T2L模型推理（无保存模式）")
    print("="*60)
    print(f"🎯 目标添加类别: {target_class_names}")
    
    # 1. 预处理语义图像
    print("\n📊 开始处理语义图像...")
    processed_data = process_semantic_image_for_inference(
        image_input=semantic_image_path,
        mask_path=mask,
        dataset_name=dataset_name,
        resize_mode='none',
        mask_ratio_range=mask_ratio_range,
        generate_mask=generate_mask,
        target_class_names=target_class_names,
        jsonl_path=jsonl_path,
        top_k=top_k,
        add_color_blocks=add_color_blocks,
        class_info=class_info,
        class_color_map=class_color_info
    )
    
    semantic_map = processed_data['semantic_map']
    colored_map = processed_data['colored_semantic_map']
    mask_array = processed_data['mask']
    color_prompt = processed_data['color_prompt']
    original_size = processed_data['original_size']
    color_mapping = processed_data['color_mapping']
    global_class_info = processed_data['global_class_info']
    target_class_info = processed_data['target_class_info']
    
    print(f"✅ 语义图处理完成")
    print(f"📐 原始尺寸: {original_size} (width x height)")
    
    # 2. 构建提示词
    if len(target_class_names) == 1:
        prompt = f"Add {target_class_names[0]} in the masked area and use right color."
    elif len(target_class_names) == 2:
        prompt = f"Add {target_class_names[0]} and {target_class_names[1]} in the masked area and use right color."
    else:
        classes_str = ", ".join(target_class_names[:-1]) + f", and {target_class_names[-1]}"
        prompt = f"Add {classes_str} in the masked area and use right color."
    
    prompt_2 = color_prompt
    
    print(f"\n🤖 生成提示词:")
    print(f"   主提示词: {prompt}")
    print(f"   详细提示词: {prompt_2}")
    
    
    # 3. 准备图像对象
    colored_image = Image.fromarray(colored_map.astype(np.uint8))
    # mask_array必须与black_mask取交集
    if black_mask is not None:
        print("🔧 应用black_mask与生成的mask取交集...")
        combined_mask = np.logical_and(mask_array.astype(bool), black_mask.astype(bool))
        mask_array = combined_mask.astype(np.uint8)
    mask_image = Image.fromarray((mask_array * 255).astype(np.uint8))
    # 保存colored_image和mask_image（可选）
    colored_image.save("/home/xujiakun/wellbeing/qyy_data/qyy/FineTuning-SD-with-CN/VLM_Position/Temp/t2l_inference_colored_image.png")
    mask_image.save("/home/xujiakun/wellbeing/qyy_data/qyy/FineTuning-SD-with-CN/VLM_Position/Temp/t2l_inference_mask_image.png")
    print("💾 彩色语义图已保存到: /home/xujiakun/wellbeing/qyy_data/qyy/FineTuning-SD-with-CN/VLM_Position/Temp/t2l_inference_colored_image.png")
    print("💾 遮罩图像已保存到: /home/xujiakun/wellbeing/qyy_data/qyy/FineTuning-SD-with-CN/VLM_Position/Temp/t2l_inference_mask_image.png")
    
    # 4. 🔥 加载或复用模型
    if pipe is None:
        print("\n🔧 加载微调模型...")
        pipe, load_method = load_pipeline_with_lora(base_model_path, checkpoint_dir)
    else:
        print("\n♻️  复用已加载的模型...")
    
    # 5. 生成图像
    print("\n🎨 开始生成图像...")
    output_image = generate_image_with_finetuned_model_no_save(
        pipe=pipe,
        colored_image=colored_image,
        mask_image=mask_image,
        prompt=prompt,
        prompt_2=prompt_2,
        original_size=original_size,
        seed=seed,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        strength=strength
    )
    # 保存生成的图像（可选）
    output_image.save("/home/xujiakun/wellbeing/qyy_data/qyy/FineTuning-SD-with-CN/VLM_Position/Temp/t2l_inference_generated_image.png")
    print("💾 生成的图像已保存到: /home/xujiakun/wellbeing/qyy_data/qyy/FineTuning-SD-with-CN/VLM_Position/Temp/t2l_inference_generated_image.png")
    # 6. 反编码生成的图像
    print("\n🔄 开始反编码流程...")
    decoded_semantic_map = decode_colored_to_semantic(
        output_image, 
        color_mapping,
        mask=mask_image,
        target_size=original_size,
        original_semantic=semantic_map
    )

    # 验证尺寸匹配
    if decoded_semantic_map.shape != mask_array.shape:
        print(f"⚠️  警告: 反编码图尺寸与遮罩尺寸不匹配，进行调整...")
        decoded_semantic_map_img = Image.fromarray(decoded_semantic_map)
        decoded_semantic_map_img = decoded_semantic_map_img.resize(
            (mask_array.shape[1], mask_array.shape[0]),
            Image.NEAREST
        )
        decoded_semantic_map = np.array(decoded_semantic_map_img)
    
    # 7. 生成变化遮罩
    new_change_mask = generate_change_mask_from_semantic_diff(
        original_semantic=semantic_map,
        generated_semantic=decoded_semantic_map,
        min_change_size=5,
        apply_morphology=True
    )
    # 8. 保存变化遮罩（可选）
    new_change_mask_image = Image.fromarray((new_change_mask * 255).astype(np.uint8))
    save_path = os.path.join("/home/xujiakun/wellbeing/qyy_data/qyy/FineTuning-SD-with-CN/VLM_Position/Temp", "t2l_inference_change_mask.png")
    new_change_mask_image.save(save_path)
    print(f"💾 变化遮罩已保存到: {save_path}")
    
    print("\n🎉 推理完成！")
    
    return {
        'mask': mask_array,
        'decoded_semantic_map': decoded_semantic_map,
        'generated_image': output_image,
        'color_mapping': color_mapping,
        'global_class_info': global_class_info,
        'target_class_info': target_class_info,
        'original_size': original_size,
        'original_semantic_map': processed_data['original_semantic_map'],
        'colored_semantic_map': colored_map,
        'change_mask': new_change_mask
    }



def generate_image_with_finetuned_model_no_save(
    pipe,
    colored_image: Image.Image,
    mask_image: Image.Image,
    prompt: str,
    prompt_2: str,
    original_size: Tuple[int, int],
    seed: Optional[int] = None,
    guidance_scale: float = 30.0,
    num_inference_steps: int = 75,
    strength: float = 1.0
) -> Image.Image:
    """
    使用微调模型生成图像（无保存版本）
    
    Args:
        pipe: 加载的pipeline
        colored_image: 彩色语义图（PIL Image对象）
        mask_image: 遮罩图像（PIL Image对象）
        prompt: 主提示词
        prompt_2: 详细提示词
        original_size: 原始尺寸 (width, height)
        seed: 随机种子
        guidance_scale: 引导比例
        num_inference_steps: 推理步数
        strength: 强度
        
    Returns:
        生成的PIL Image对象
    """
    # 设置随机种子
    if seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        print(f"🎲 使用随机种子: {seed}")
    else:
        generator = None
        print("🎲 使用随机种子")
    
    # 生成图像
    print(f"⚙️  生成参数:")
    print(f"   - guidance_scale: {guidance_scale}")
    print(f"   - num_inference_steps: {num_inference_steps}")
    print(f"   - strength: {strength}")
    
    output = pipe(
        prompt=prompt,
        prompt_2=prompt_2,
        image=colored_image,
        mask_image=mask_image,
        height=original_size[1],
        width=original_size[0],
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=generator,
        strength=strength
    ).images[0]
    
    print("✅ 图像生成完成")
    
    return output
# ============ 辅助可视化函数 ============
def create_color_legend(color_mapping: Dict[int, Tuple[int, int, int]], 
                       global_class_info: Dict[int, str],
                       save_path: str,
                       title: str = "Semantic Map Color Legend"):
    """创建颜色图例"""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    
    print(f"\n🎨 生成颜色图例...")
    
    sorted_classes = sorted(color_mapping.keys())
    
    fig, ax = plt.subplots(figsize=(10, max(6, len(sorted_classes) * 0.4)))
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.axis('off')
    
    legend_elements = []
    legend_labels = []
    
    for class_id in sorted_classes:
        color = color_mapping[class_id]
        class_name = global_class_info.get(class_id, f"Unknown_{class_id}")
        
        normalized_color = tuple(c / 255.0 for c in color)
        patch = mpatches.Patch(color=normalized_color, label=class_name)
        legend_elements.append(patch)
        
        label = f"ID {class_id:2d}: {class_name:20s} - RGB{color}"
        legend_labels.append(label)
    
    legend = ax.legend(
        legend_elements,
        legend_labels,
        loc='center',
        fontsize=11,
        frameon=True,
        fancybox=True,
        shadow=True,
        ncol=1,
        columnspacing=1,
        handlelength=2,
        handleheight=1.5
    )
    
    frame = legend.get_frame()
    frame.set_facecolor('white')
    frame.set_edgecolor('gray')
    frame.set_linewidth(1.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ 图例已保存: {save_path}")


def save_semantic_map(semantic_map: np.ndarray, save_path: str, global_class_info: Dict[int, str]):
    """保存灰度语义图并生成统计信息"""
    print(f"\n💾 保存灰度语义图...")
    
    semantic_image = Image.fromarray(semantic_map.astype(np.uint8))
    semantic_image.save(save_path)
    print(f"  ✓ 已保存到: {save_path}")
    
    unique_classes = np.unique(semantic_map)
    print(f"\n📊 语义图统计:")
    print(f"  - 总像素数: {semantic_map.size:,}")
    print(f"  - 类别数量: {len(unique_classes)}")
    print(f"\n  类别分布:")
    
    for class_id in sorted(unique_classes):
        class_name = global_class_info.get(class_id, f"Unknown_{class_id}")
        pixel_count = np.sum(semantic_map == class_id)
        percentage = pixel_count / semantic_map.size * 100
        print(f"    - 类别 {class_id:2d} ({class_name:20s}): {pixel_count:8,} 像素 ({percentage:5.2f}%)")


def visualize_comparison(original_colored: Image.Image, 
                        generated_colored: Image.Image,
                        decoded_semantic: np.ndarray,
                        color_mapping: Dict[int, Tuple[int, int, int]],
                        save_path: str,
                        original_size: tuple = None):
    """可视化对比"""
    print("\n🎨 生成对比可视化...")
    
    if original_size is not None:
        if generated_colored.size != original_size:
            generated_colored = generated_colored.resize(original_size, Image.LANCZOS)
        
        if original_colored.size != original_size:
            original_colored = original_colored.resize(original_size, Image.NEAREST)
    
    height, width = decoded_semantic.shape
    recolored = np.zeros((height, width, 3), dtype=np.uint8)
    
    for class_id, color in color_mapping.items():
        mask = decoded_semantic == class_id
        recolored[mask] = color
    
    fig_width = original_colored.width * 3
    fig_height = original_colored.height
    
    comparison = Image.new('RGB', (fig_width, fig_height))
    comparison.paste(original_colored, (0, 0))
    comparison.paste(generated_colored, (original_colored.width, 0))
    comparison.paste(Image.fromarray(recolored), (original_colored.width * 2, 0))
    
    comparison.save(save_path)
    print(f"  ✓ 对比图已保存: {save_path}")

def generate_change_mask_from_semantic_diff(
    original_semantic: np.ndarray,
    generated_semantic: np.ndarray,
    min_change_size: int = 10,
    apply_morphology: bool = True
) -> np.ndarray:
    """
    比较原始语义图和生成的语义图，生成变化mask
    
    Args:
        original_semantic: 原始语义图 (H, W)
        generated_semantic: 生成的语义图 (H, W) 
        min_change_size: 最小变化区域大小（像素数），小于此大小的变化区域会被过滤
        apply_morphology: 是否应用形态学操作清理噪声
    
    Returns:
        change_mask: 变化区域mask (bool array)，True表示发生变化的像素
    """
    print("\n🔍 比较语义图生成变化mask...")
    
    # 确保两个语义图尺寸一致
    if original_semantic.shape != generated_semantic.shape:
        print(f"⚠️  调整尺寸: {generated_semantic.shape} -> {original_semantic.shape}")
        from PIL import Image
        generated_pil = Image.fromarray(generated_semantic.astype(np.uint8))
        generated_pil = generated_pil.resize(
            (original_semantic.shape[1], original_semantic.shape[0]), 
            Image.NEAREST
        )
        generated_semantic = np.array(generated_pil)
    
    # 生成基础变化mask：像素值不同的地方
    change_mask = (original_semantic != generated_semantic)
    
    total_pixels = original_semantic.size
    change_pixels = np.sum(change_mask)
    change_ratio = change_pixels / total_pixels
    
    print(f"   检测到变化像素: {change_pixels:,} ({change_ratio:.2%})")
    
    # # 可选：清理小的噪声区域
    # if apply_morphology and min_change_size > 0:
    #     from scipy import ndimage
        
    #     # 移除小的连通域
    #     labeled_array, num_components = ndimage.label(change_mask)
    #     removed_components = 0
        
    #     for component_id in range(1, num_components + 1):
    #         component_mask = (labeled_array == component_id)
    #         component_size = np.sum(component_mask)
            
    #         if component_size < min_change_size:
    #             change_mask[component_mask] = False
    #             removed_components += 1
        
    #     if removed_components > 0:
    #         cleaned_pixels = np.sum(change_mask)
    #         print(f"   清理后变化像素: {cleaned_pixels:,} (移除了{removed_components}个小区域)")
    
    print("✅ 变化mask生成完成")
    return change_mask
# ============ 保留原有的main函数供命令行使用 ============
def main(
    image_path: Optional[str] = None,
    mask_path: Optional[str] = None,
    dataset_name: str = 'openearthmap',
    target_class_names: List[str] = None,  # 修改：支持多个目标类别
    save_path: Optional[str] = None,
    seed: Optional[int] = None,
    guidance_scale: float = 30.0,
    num_inference_steps: int = 50,
    strength: float = 1.0,
):
    """
    命令行入口函数，支持外部参数输入
    
    使用示例:
        # 单个类别
        main(target_class_names=["buildings"])
        
        # 多个类别
        main(target_class_names=["buildings", "roads", "grassland"])
    """
    # 默认配置
    if image_path is None:
        image_path = "/home/qiyaoyi/qyy/qyy/dataset/qyy_dataset/OpenEarthMap/train-00000-of-00011/masks/000003_mask_aachen_13.tif"
    
    if save_path is None:
        save_path = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/T2L_Model/flux-fill-finetuned-result.png"
    
    if target_class_names is None:
        target_class_names = ["buildings"]
    
    base_model_path = "/home/qiyaoyi/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev"
    checkpoint_dir = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/T2L_Model/checkpoint/checkpoint-18000"
    
    try:
        # 调用核心推理函数
        result = run_t2l_inference(
            image_path=image_path,
            mask=mask_path,
            dataset_name=dataset_name,
            target_class_names=target_class_names,  # 修改：传入多个目标类别
            base_model_path=base_model_path,
            checkpoint_dir=checkpoint_dir,
            save_intermediate=True,
            seed=seed,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            strength=strength,
        )
        
        # 保存完整结果
        mask = result['mask']
        decoded_semantic_map = result['decoded_semantic_map']
        output_image = result['generated_image']
        color_mapping = result['color_mapping']
        global_class_info = result['global_class_info']
        target_class_info = result['target_class_info']  # 修改：获取所有目标类别信息
        original_size = result['original_size']
        semantic_map = result['original_semantic_map']
        colored_map = result['colored_semantic_map']
        output_image.save(save_path)
        
        # 保存其他结果
        legend_save_path = save_path.replace('.png', '_color_legend.png')
        create_color_legend(color_mapping, global_class_info, legend_save_path)
        
        decoded_save_path = save_path.replace('.png', '_decoded_semantic.png')
        save_semantic_map(decoded_semantic_map, decoded_save_path, global_class_info)
        
        comparison_save_path = save_path.replace('.png', '_comparison.png')
        colored_image = Image.fromarray(colored_map.astype(np.uint8))
        visualize_comparison(
            colored_image, 
            output_image, 
            decoded_semantic_map,
            color_mapping,
            comparison_save_path,
            original_size=original_size
        )
        
        # 分析mask区域的变化 - 支持多个目标类别
        print("\n📊 分析mask区域的类别变化:")
        original_masked_classes = np.unique(semantic_map[mask])
        decoded_masked_classes = np.unique(decoded_semantic_map[mask])
        
        print(f"  原始mask区域类别: {[global_class_info.get(c, f'Unknown_{c}') for c in original_masked_classes if c != 0]}")
        print(f"  生成后mask区域类别: {[global_class_info.get(c, f'Unknown_{c}') for c in decoded_masked_classes if c != 0]}")
        
        # 检查每个目标类别
        print(f"\n🎯 目标类别检测结果:")
        for target_name, info in target_class_info.items():
            target_id = info['id']
            if target_id in decoded_masked_classes:
                target_pixels = np.sum(decoded_semantic_map[mask] == target_id)
                target_ratio = target_pixels / np.sum(mask)
                print(f"  ✅ '{target_name}' (ID: {target_id}) 成功添加!")
                print(f"     在mask区域占比: {target_ratio:.2%} ({target_pixels} 像素)")
            else:
                print(f"  ⚠️  '{target_name}' (ID: {target_id}) 未在mask区域检测到")
        
        print("\n🎉 推理完成！")
        print(f"\n📁 生成的文件:")
        print(f"  1. 生成的彩色图像: {save_path}")
        print(f"  2. 反编码的灰度语义图: {decoded_save_path}")
        print(f"  3. 对比可视化: {comparison_save_path}")
        print(f"  4. 颜色图例: {legend_save_path}")
        
    except Exception as e:
        print(f"❌ 推理过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 支持命令行参数
    import sys
    
    # 示例用法:
    # python script.py image.tif mask.png openearthmap "buildings,roads,grassland" output.png
    
    if len(sys.argv) > 1:
        target_classes = sys.argv[4].split(',') if len(sys.argv) > 4 else ["grassland"]
        
        main(
            image_path=sys.argv[1] if len(sys.argv) > 1 else None,
            mask_path=sys.argv[2] if len(sys.argv) > 2 else None,
            dataset_name=sys.argv[3] if len(sys.argv) > 3 else 'openearthmap',
            target_class_names=target_classes,
            save_path=sys.argv[5] if len(sys.argv) > 5 else None
        )
    else:
        # 默认示例：添加多个类别
        main(target_class_names=["buildings", "roads"])

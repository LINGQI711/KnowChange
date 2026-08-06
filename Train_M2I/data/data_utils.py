import rasterio
import numpy as np
import torch
from typing import Tuple, Optional
import os

def read_tif_image(tif_path: str, normalize: bool = True, target_bands: int = 3) -> torch.Tensor:
    """
    读取TIF图像并转换为tensor
    
    Args:
        tif_path: TIF文件路径
        normalize: 是否归一化
        target_bands: 目标波段数
    
    Returns:
        torch.Tensor: 图像tensor，shape为(C, H, W)
    """
    try:
        with rasterio.open(tif_path) as raster:
            # 读取所有波段
            image_array = raster.read()  # shape: (bands, height, width)
            print(image_array.shape)
            # 处理不同波段数的情况
            if image_array.shape[0] == 1:
                # 单波段，复制为目标通道数
                image_array = np.repeat(image_array, target_bands, axis=0)
            elif image_array.shape[0] > target_bands:
                # 多波段，取前target_bands个波段
                image_array = image_array[:target_bands]
            elif image_array.shape[0] < target_bands:
                # 波段数不足，用零填充
                padding = np.zeros((target_bands - image_array.shape[0], 
                                  image_array.shape[1], image_array.shape[2]))
                image_array = np.concatenate([image_array, padding], axis=0)
            
            # 转换数据类型
            if image_array.dtype != np.float32:
                image_array = image_array.astype(np.float32)
            
            # 归一化处理
            if normalize:
                # 归一化到[0, 1]
                image_min = image_array.min()
                image_max = image_array.max()
                if image_max > image_min:
                    image_array = (image_array - image_min) / (image_max - image_min)
                
                # 进一步归一化到[-1, 1]
                image_array = image_array * 2.0 - 1.0
            else:
                # 对于控制图像，只归一化到[0, 1]
                image_min = image_array.min()
                image_max = image_array.max()
                if image_max > image_min:
                    image_array = (image_array - image_min) / (image_max - image_min)
            
            # 转换为tensor
            tensor = torch.from_numpy(image_array)
            
            return tensor
            
    except Exception as e:
        print(f"Error reading {tif_path}: {e}")
        # 返回默认的图像
        if normalize:
            return torch.zeros((target_bands, 512, 512)) - 1.0  # [-1, 1]范围
        else:
            return torch.zeros((target_bands, 512, 512))  # [0, 1]范围

def validate_data_paths(data_config: dict) -> Tuple[bool, list]:
    """
    验证数据路径是否存在
    
    Args:
        data_config: 数据配置字典
    
    Returns:
        Tuple[bool, list]: (是否全部存在, 错误信息列表)
    """
    errors = []
    warnings = []
    
    # 检查数据根目录
    data_root = data_config.get('data_root')
    if not data_root or not data_root.strip():
        errors.append("Data root directory not specified")
        return False, errors
    
    if not os.path.exists(data_root):
        errors.append(f"Data root directory not found: {data_root}")
        return False, errors
    
    # 检查图像目录
    images_dir = os.path.join(data_root, data_config.get('images_dir', 'images'))
    if not os.path.exists(images_dir):
        errors.append(f"Images directory not found: {images_dir}")
    
    # 检查语义图目录
    semantic_dir = os.path.join(data_root, data_config.get('semantic_maps_dir', 'semantic_maps'))
    if not os.path.exists(semantic_dir):
        errors.append(f"Semantic maps directory not found: {semantic_dir}")
    
    # 检查CSV文件 - 修改这里的逻辑
    prompts_csv = data_config.get('prompts_csv')
    
    # 只有在明确提供了prompts_csv路径时才进行验证
    if prompts_csv is not None:
        prompts_csv = str(prompts_csv).strip()
        
        if prompts_csv:  # 非空字符串
            if not os.path.exists(prompts_csv):
                warnings.append(f"Custom prompts CSV file not found: {prompts_csv}")
                warnings.append("Will use auto-generated prompts based on class analysis")
            else:
                # 验证CSV文件内容
                try:
                    import pandas as pd
                    df = pd.read_csv(prompts_csv)
                    if df.empty:
                        warnings.append(f"Custom prompts CSV file is empty: {prompts_csv}")
                        warnings.append("Will use auto-generated prompts based on class analysis")
                    elif 'img_id' not in df.columns or 'prompt' not in df.columns:
                        warnings.append(f"Custom prompts CSV missing required columns (img_id, prompt): {prompts_csv}")
                        warnings.append("Will use auto-generated prompts based on class analysis")
                    else:
                        print(f"✅ Custom prompts CSV validated: {len(df)} entries found")
                except Exception as e:
                    warnings.append(f"Error reading custom prompts CSV: {e}")
                    warnings.append("Will use auto-generated prompts based on class analysis")
        else:
            # 空字符串，表示不使用自定义prompts
            print("📝 Empty prompts_csv provided, will use auto-generated prompts")
    else:
        # 未提供prompts_csv配置，使用自动生成
        print("📝 No custom prompts file specified, will use auto-generated prompts based on class analysis")
    
    # 输出警告信息
    if warnings:
        print("\n⚠️  Data validation warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    
    # 只有错误才返回False，警告不影响继续执行
    return len(errors) == 0, errors

def create_output_directories(output_config: dict):
    """创建输出目录"""
    for key, path in output_config.items():
        if key.endswith('_dir'):
            os.makedirs(path, exist_ok=True)
            print(f"Created directory: {path}")

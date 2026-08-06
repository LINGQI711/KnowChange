import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from .data_utils import read_tif_image
import numpy as np
import random
from scipy.ndimage import label
from .dataset import RemoteSensingControlDataset
from utils import flair 
class Flair_dataset_(RemoteSensingControlDataset):
    """
    继承RemoteSensingControlDataset，添加基于语义类别的智能掩码生成功能
    """
    
    # FLAIR数据集的类别定义
    CLASSES_NAMES = np.array([
        "background",           # 0: 背景
        "building",            # 1: 建筑物
        "pervious surface",    # 2: 透水表面
        "road",               # 3: 道路
        "bare soil",          # 4: 裸土
        "water",              # 5: 水体
        "coniferous trees",   # 6: 针叶树
        "deciduous trees",    # 7: 落叶树
        "brushwood",          # 8: 灌木丛
        "vineyard",           # 9: 葡萄园
        "grass",              # 10: 草地
        "agricultural vegetation", # 11: 农业植被
        "plowed land",        # 12: 耕地
        "swimming pool",      # 13: 游泳池
        "snow",               # 14: 雪
        "cut",                # 15: 切割
        "mixed",              # 16: 混合
        "lignous",            # 17: 木质
        "greenhouse",         # 18: 温室
        "other"               # 19: 其他
    ])
    
    # 为每个类别定义颜色 (RGB)
    COLORS = np.array([
        [0, 0, 0],         # 0: 黑色 - 背景
        [255, 0, 0],       # 1: 红色 - 建筑物
        [128, 128, 128],   # 2: 灰色 - 透水表面
        [64, 64, 64],      # 3: 深灰 - 道路
        [139, 69, 19],     # 4: 棕色 - 裸土
        [0, 0, 255],       # 5: 蓝色 - 水体
        [0, 100, 0],       # 6: 深绿 - 针叶树
        [0, 255, 0],       # 7: 绿色 - 落叶树
        [154, 205, 50],    # 8: 黄绿 - 灌木丛
        [128, 0, 128],     # 9: 紫色 - 葡萄园
        [124, 252, 0],     # 10: 草绿 - 草地
        [255, 255, 0],     # 11: 黄色 - 农业植被
        [210, 180, 140],   # 12: 黄褐 - 耕地
        [0, 255, 255],     # 13: 青色 - 游泳池
        [255, 255, 255],   # 14: 白色 - 雪
        [255, 192, 203],   # 15: 粉色 - 切割
        [255, 165, 0],     # 16: 橙色 - 混合
        [160, 82, 45],     # 17: 鞍褐 - 木质
        [50, 205, 50],     # 18: 酸橙绿 - 温室
        [169, 169, 169]    # 19: 深灰 - 其他
    ])
    
    # 定义各类别的掩码生成策略
    CLASS_MASK_STRATEGIES = {
        # 高优先级类别（更容易被选中）
        'high_priority': [1, 3, 5, 13],  # 建筑物、道路、水体、游泳池
        # 中等优先级类别
        'medium_priority': [6, 7, 8, 9, 10, 11, 12, 18],  # 各种植被、温室
        # 低优先级类别
        'low_priority': [2, 4, 15, 16, 17, 19],  # 透水表面、裸土等
        # 背景类别（通常不选择）
        'background': [0, 14]  # 背景、雪
    }
    
    def __init__(self, data_config, training_config=None, 
                 mask_config=None):
        """
        初始化语义掩码数据集
        
        Args:
            data_config: 数据配置
            training_config: 训练配置
            mask_config: 掩码生成配置
        """
        # 调用父类初始化
        super().__init__(data_config, training_config)
        
        # 掩码生成配置
        self.mask_config = mask_config or {}
        self.min_pixels = self.mask_config.get('min_pixels', 200)
        self.max_pixels = self.mask_config.get('max_pixels', 15000)
        self.mask_strategy = self.mask_config.get('strategy', 'balanced')
        self.max_attempts = self.mask_config.get('max_attempts', 5)
        self.enable_semantic_mask = self.mask_config.get('enable_semantic_mask', True)
        
        print(f"🎭 SemanticMaskRemoteSensingDataset 初始化完成")
        print(f"   - 语义掩码: {'启用' if self.enable_semantic_mask else '禁用'}")
        print(f"   - 像素范围: {self.min_pixels} - {self.max_pixels}")
        print(f"   - 选择策略: {self.mask_strategy}")
    
    def convert_rgb_to_class_id(self, rgb_tensor):
        """
        将RGB格式的语义图转换为类别ID格式
        
        Args:
            rgb_tensor: [3, H, W] 的RGB语义图
            
        Returns:
            class_tensor: [1, H, W] 的类别ID图
        """
        if rgb_tensor.shape[0] != 3:
            raise ValueError(f"Expected RGB tensor with 3 channels, got {rgb_tensor.shape[0]}")
        
        # 转换为numpy并调整维度顺序 [3, H, W] -> [H, W, 3]
        rgb_np = rgb_tensor.permute(1, 2, 0).cpu().numpy()
        
        # 将值范围从[-1, 1]转换到[0, 255]
        if rgb_np.min() >= -1.1 and rgb_np.max() <= 1.1:
            rgb_np = ((rgb_np + 1) * 127.5).astype(np.uint8)
        elif rgb_np.max() <= 1.0:
            rgb_np = (rgb_np * 255).astype(np.uint8)
        else:
            rgb_np = rgb_np.astype(np.uint8)
        
        # 创建类别ID图
        class_map = np.zeros(rgb_np.shape[:2], dtype=np.uint8)
        
        # 为每个像素找到最接近的类别
        for class_id, color in enumerate(self.COLORS):
            # 计算颜色距离
            color_diff = np.sum((rgb_np - color.reshape(1, 1, 3)) ** 2, axis=2)
            
            # 如果这是第一个类别，或者距离更小，则更新类别
            if class_id == 0:
                min_diff = color_diff
                class_map = np.full_like(class_map, class_id)
            else:
                mask = color_diff < min_diff
                class_map[mask] = class_id
                min_diff = np.minimum(min_diff, color_diff)
        
        return torch.from_numpy(class_map).unsqueeze(0).float()  # [1, H, W]
    
    def get_class_statistics(self, class_tensor):
        """
        获取语义图中各类别的统计信息
        
        Args:
            class_tensor: [1, H, W] 的类别ID图
            
        Returns:
            dict: 包含类别统计信息的字典
        """
        class_np = class_tensor.squeeze().cpu().numpy()
        unique_classes, counts = np.unique(class_np, return_counts=True)
        
        stats = {
            'unique_classes': unique_classes.tolist(),
            'class_counts': dict(zip(unique_classes.tolist(), counts.tolist())),
            'total_pixels': class_np.size,
            'class_names': [self.CLASSES_NAMES[int(cls)] for cls in unique_classes if int(cls) < len(self.CLASSES_NAMES)]
        }
        
        return stats
    
    def select_target_class_intelligently(self, class_tensor, strategy='balanced'):
        """
        智能选择目标类别
        
        Args:
            class_tensor: [1, H, W] 的类别ID图
            strategy: 选择策略 ('balanced', 'high_priority', 'random')
            
        Returns:
            int: 选择的目标类别ID
        """
        class_np = class_tensor.squeeze().cpu().numpy()
        unique_classes = np.unique(class_np)
        
        # 过滤掉背景类
        valid_classes = [cls for cls in unique_classes if cls not in self.CLASS_MASK_STRATEGIES['background']]
        
        if len(valid_classes) == 0:
            print("⚠️ 只找到背景类别，使用背景类别")
            return unique_classes[0] if len(unique_classes) > 0 else 0
        
        if strategy == 'random':
            return random.choice(valid_classes)
        
        elif strategy == 'high_priority':
            # 优先选择高优先级类别
            high_priority = [cls for cls in valid_classes if cls in self.CLASS_MASK_STRATEGIES['high_priority']]
            if high_priority:
                return random.choice(high_priority)
            
            medium_priority = [cls for cls in valid_classes if cls in self.CLASS_MASK_STRATEGIES['medium_priority']]
            if medium_priority:
                return random.choice(medium_priority)
            
            return random.choice(valid_classes)
        
        elif strategy == 'balanced':
            # 基于类别面积和优先级的平衡选择
            class_weights = {}
            
            for cls in valid_classes:
                # 基础权重：根据优先级
                if cls in self.CLASS_MASK_STRATEGIES['high_priority']:
                    base_weight = 3.0
                elif cls in self.CLASS_MASK_STRATEGIES['medium_priority']:
                    base_weight = 2.0
                else:
                    base_weight = 1.0
                
                # 面积权重：适中面积的类别更容易被选中
                cls_area = np.sum(class_np == cls)
                total_area = class_np.size
                area_ratio = cls_area / total_area
                
                # 面积在5%-30%之间的类别权重更高
                if 0.05 <= area_ratio <= 0.30:
                    area_weight = 2.0
                elif 0.01 <= area_ratio <= 0.05:
                    area_weight = 1.5
                else:
                    area_weight = 1.0
                
                class_weights[cls] = base_weight * area_weight
            
            # 根据权重随机选择
            classes = list(class_weights.keys())
            weights = list(class_weights.values())
            
            # 归一化权重
            total_weight = sum(weights)
            probabilities = [w / total_weight for w in weights]
            
            selected_class = np.random.choice(classes, p=probabilities)
            return selected_class
        
        else:
            return random.choice(valid_classes)
    
    def generate_semantic_mask(self, semantic_tensor):
        """
        基于语义类别生成智能掩码（新方法名，避免与父类冲突）
        
        Args:
            semantic_tensor: [3, H, W] 的RGB语义图 或 [1, H, W] 的类别ID图
            
        Returns:
            mask_tensor: [1, H, W] 的二值化掩码
        """
        try:
            # 处理输入格式
            if semantic_tensor.shape[0] == 3:
                # RGB格式，需要转换为类别ID
                class_tensor = self.convert_rgb_to_class_id(semantic_tensor)
            elif semantic_tensor.shape[0] == 1:
                # 已经是类别ID格式
                class_tensor = semantic_tensor
            else:
                raise ValueError(f"Unexpected semantic tensor shape: {semantic_tensor.shape}")
            
            # 获取类别统计信息
            stats = self.get_class_statistics(class_tensor)
            print(f"📊 语义图统计: 共{len(stats['unique_classes'])}个类别")
            class_np = class_tensor.squeeze().cpu().numpy()
            
            # 尝试多次生成合适的掩码
            for attempt in range(self.max_attempts):
                try:
                    # 智能选择目标类别
                    selected_class = self.select_target_class_intelligently(class_tensor, self.mask_strategy)
                    class_name = self.CLASSES_NAMES[int(selected_class)] if int(selected_class) < len(self.CLASSES_NAMES) else "unknown"
                    
                    print(f"🎯 尝试 {attempt + 1}: 选择类别 {selected_class} ({class_name})")
                    
                    # 创建该类别的二值掩码
                    class_mask = (class_np == selected_class).astype(np.uint8)
                    
                    if np.sum(class_mask) == 0:
                        print(f"   ❌ 类别 {selected_class} 没有像素")
                        continue
                    
                    # 查找连通区域
                    labeled_mask, num_features = label(class_mask)
                    
                    if num_features == 0:
                        print(f"   ❌ 类别 {selected_class} 没有连通区域")
                        continue
                    
                    # 收集符合大小要求的连通区域
                    valid_regions = []
                    region_info = []
                    
                    for region_id in range(1, num_features + 1):
                        region_mask = (labeled_mask == region_id)
                        region_area = np.sum(region_mask)
                        
                        region_info.append({
                            'id': region_id,
                            'area': region_area,
                            'mask': region_mask
                        })
                        
                        if self.min_pixels <= region_area <= self.max_pixels:
                            valid_regions.append(region_info[-1])
                    
                    print(f"   📏 找到 {num_features} 个连通区域，{len(valid_regions)} 个符合大小要求")
                    
                    if len(valid_regions) == 0:
                        # 如果没有符合要求的区域，选择最接近目标大小的区域
                        target_size = (self.min_pixels + self.max_pixels) // 2
                        best_region = min(region_info, key=lambda x: abs(x['area'] - target_size))
                        selected_region_mask = best_region['mask']
                        print(f"   🔄 使用最接近目标大小的区域: {best_region['area']} 像素")
                    else:
                        # 随机选择一个符合要求的区域，偏向选择较大的区域
                        if len(valid_regions) == 1:
                            selected_region = valid_regions[0]
                        else:
                            # 根据面积加权选择
                            areas = [r['area'] for r in valid_regions]
                            weights = np.array(areas, dtype=float)
                            weights = weights / weights.sum()  # 归一化
                            
                            selected_idx = np.random.choice(len(valid_regions), p=weights)
                            selected_region = valid_regions[selected_idx]
                        
                        selected_region_mask = selected_region['mask']
                        print(f"   ✅ 选择区域: {selected_region['area']} 像素")
                    
                    # 构造掩码tensor
                    mask_tensor = torch.from_numpy(selected_region_mask.astype(np.float32)).unsqueeze(0)
                    
                    # 验证掩码
                    mask_pixels = torch.sum(mask_tensor).item()
                    if mask_pixels > 0:
                        print(f"🎉 成功生成掩码: 类别 {selected_class} ({class_name}), {mask_pixels} 像素")
                        return mask_tensor
                    else:
                        print(f"   ❌ 生成的掩码为空")
                        continue
                
                except Exception as e:
                    print(f"   ❌ 尝试 {attempt + 1} 失败: {e}")
                    continue
            
            # 如果所有尝试都失败，生成一个默认的小掩码
            print("⚠️ 所有尝试都失败，生成默认掩码")
            return self._generate_default_mask(class_np.shape)
        
        except Exception as e:
            print(f"❌ 生成掩码时发生严重错误: {e}")
            # 返回一个全零掩码作为最后的备选
            h, w = semantic_tensor.shape[-2:]
            return torch.zeros(1, h, w, dtype=torch.float32)
    
    def _generate_default_mask(self, shape):
        """生成默认掩码"""
        h, w = shape
        default_mask = np.zeros((h, w), dtype=np.float32)
        
        # 在中心区域创建一个小的正方形掩码
        center_h, center_w = h // 2, w // 2
        mask_size = min(50, h // 4, w // 4)  # 确保掩码不会太大
        
        start_h = max(0, center_h - mask_size // 2)
        end_h = min(h, center_h + mask_size // 2)
        start_w = max(0, center_w - mask_size // 2)
        end_w = min(w, center_w + mask_size // 2)
        
        default_mask[start_h:end_h, start_w:end_w] = 1.0
        
        return torch.from_numpy(default_mask).unsqueeze(0)
    
    def __getitem__(self, idx):
        """
        重写父类的__getitem__方法，使用语义掩码生成
        """
        # 首先调用父类方法获取基本数据
        try:
            sample = super().__getitem__(idx)
        except Exception as e:
            print(f"⚠️ 父类方法调用失败: {e}")
            # 如果父类方法失败，返回默认样本
            dummy_tensor = torch.zeros(3, self.image_size, self.image_size)
            return {
                'images': dummy_tensor,
                'control_images': dummy_tensor,
                'masks': torch.zeros(1, self.image_size, self.image_size),
                'prompts': "default prompt",
                'img_id': f"error_{idx}"
            }
        
        # 如果启用了语义掩码，重新生成掩码
        if self.enable_semantic_mask:
            try:
                semantic_mask = self.generate_semantic_mask(sample['control_images'])
                sample['masks'] = semantic_mask
                print(f"✅ 样本 {sample['img_id']}: 使用语义掩码，{torch.sum(semantic_mask).item()} 像素")
            except Exception as e:
                print(f"⚠️ 样本 {sample['img_id']}: 语义掩码生成失败 {e}，保持原掩码")
                # 保持原有的掩码
        
        return sample


def create_semantic_dataloader(data_config, training_config, mask_config=None, shuffle=True):
    """
    创建语义掩码数据加载器
    
    Args:
        data_config: 数据配置
        training_config: 训练配置  
        mask_config: 掩码生成配置
        shuffle: 是否打乱数据
        
    Returns:
        tuple: (dataloader, dataset)
    """
    try:
        # 创建语义掩码数据集
        dataset = SemanticMaskRemoteSensingDataset(
            data_config, 
            training_config, 
            mask_config
        )
        
        # 创建数据加载器
        dataloader = DataLoader(
            dataset,
            batch_size=training_config.get('batch_size', 2),
            shuffle=shuffle,
            num_workers=training_config.get('num_workers', 0),
            pin_memory=training_config.get('pin_memory', True),
            drop_last=True
        )
        
        print(f"🎭 创建语义掩码数据加载器成功: {len(dataset)} 样本, batch_size={training_config.get('batch_size', 2)}")
        
        return dataloader, dataset
        
    except Exception as e:
        print(f"❌ 创建语义掩码数据加载器失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


# 使用示例
if __name__ == "__main__":
    # 配置示例
    data_config = {
        'data_root': '/path/to/data',
        'images_dir': 'images',
        'semantic_maps_dir': 'masks',
        'prompts_csv': 'prompts.csv',
        'image_size': 512
    }
    
    training_config = {
        'batch_size': 4,
        'num_workers': 2
    }
    
    # 掩码生成配置
    mask_config = {
        'enable_semantic_mask': True,  # 启用语义掩码
        'min_pixels': 200,            # 最小像素数
        'max_pixels': 15000,          # 最大像素数
        'strategy': 'balanced',       # 选择策略: 'balanced', 'high_priority', 'random'
        'max_attempts': 5             # 最大尝试次数
    }
    
    # 创建数据加载器
    dataloader, dataset = create_semantic_dataloader(
        data_config, 
        training_config, 
        mask_config, 
        shuffle=True
    )
    
    if dataloader is not None:
        print("✅ 语义掩码数据集创建成功！")
        
        # 测试一个批次
        for batch in dataloader:
            print(f"Batch shapes:")
            print(f"  images: {batch['images'].shape}")
            print(f"  control_images: {batch['control_images'].shape}")
            print(f"  masks: {batch['masks'].shape}")
            print(f"  prompts: {len(batch['prompts'])}")
            break
    else:
        print("❌ 语义掩码数据集创建失败！")

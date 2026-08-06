import torch
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data import Dataset
import torch.nn.functional as F
import os
import sys
import numpy as np
from PIL import Image
import random
import cv2
import json
import rasterio
class SemanticMapProcessor:
    """统一处理不同数据集的语义图映射 - 简化版（直接使用各数据集原始类别信息）"""
    
    def __init__(self, jsonl_path=None, target_size=512, resize_mode='resize'):
        self.jsonl_path = jsonl_path
        self.jsonl_cache = None  # 懒加载缓存
        self.resizer = ImageResizer(target_size=target_size, mode=resize_mode)
        self.jsonl_map = self._load_jsonl_map()
    
    def _load_jsonl_map(self):
        """懒加载：首次调用时读取并缓存 JSONL 内容"""
        if self.jsonl_cache is not None:
            return self.jsonl_cache

        print("⏳ 加载 JSONL 标注文件...（仅一次）")
        jsonl_map = {}

        if not self.jsonl_path or not os.path.exists(self.jsonl_path):
            print(f"❌ JSONL 文件不存在: {self.jsonl_path}")
            self.jsonl_cache = jsonl_map
            return jsonl_map

        try:
            with open(self.jsonl_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as e:
                        print(f"⚠️ 第 {line_num} 行 JSON 解析失败: {e}")
                        continue

                    flickr_url = data.get("flickr_url", "")
                    if flickr_url.startswith("img_dir/"):
                        base_name = os.path.splitext(flickr_url[len("img_dir/"):])[0]
                    else:
                        base_name = os.path.splitext(os.path.basename(flickr_url))[0]

                    jsonl_map[base_name] = data.get("ann_list", [])

            print(f"✅ 成功加载 {len(jsonl_map)} 条 JSONL 标注记录")
        except Exception as e:
            print(f"❌ 读取 JSONL 文件异常: {e}")
            import traceback
            traceback.print_exc()
            jsonl_map = {}

        self.jsonl_cache = jsonl_map
        return jsonl_map
    
    def process_semantic_map(self, semantic_map, dataset_name, img_id=None):
        """
        处理语义图并调整尺寸，返回处理后的语义图和对应的类别信息
        
        Args:
            semantic_map: [H, W] 原始语义图
            dataset_name: 数据集名称
            img_id: 图像ID（用于SkySA查找标注）
        
        Returns:
            resized_map: [target_H, target_W] 调整尺寸后的语义图
            class_info: dict，当前图像的类别信息 {class_id: class_name} 或 {class_id: {'name': ..., 'color': ...}}
        """
        if dataset_name == "skysa":
            # SkySA 数据集：从 ann_list 构建类别信息
            jsonl_map = self._load_jsonl_map()
            
            if not jsonl_map:
                raise ValueError("SkySA 数据集 JSONL 加载失败")
            
            base_name = os.path.splitext(os.path.basename(img_id))[0] if img_id else img_id
            ann_list = jsonl_map.get(base_name, [])
            
            # 为当前图像构建类别信息
            class_info = build_class_info_for_image(base_name)
            class_info[255] = {
            'name': 'background',
            'color': [0, 0, 0]  # 黑色背景
        }
            # class_info = build_extended_class_info(class_info, return_string_format=True)
            
        else:
            # 其他数据集：直接使用预定义的类别映射
            class_info = DATASET_CLASS_INFO_MAP.get(dataset_name)
            if class_info is None:
                raise ValueError(f"未知的数据集: {dataset_name}")
        
        # 调整尺寸（不做类别ID转换，保持原始ID）
        resized_map = self.resizer.resize_semantic_map(semantic_map)
        
        return resized_map, class_info

    def colorize_semantic_map(self, semantic_map, class_info, seed=None):
        """
        将语义图上色
        
        Args:
            semantic_map: [H, W] 语义图
            class_info: dict，{class_id: class_name} 或 {class_id: {'name': ..., 'color': ...}}
            seed: 随机种子
        
        Returns:
            colored_map: [H, W, 3] RGB彩色图
            color_mapping: dict，{class_id: (R, G, B)}
        """
        # 获取图中实际出现的类别ID（包括id=0），并排序确保顺序一致
        unique_ids = sorted(np.unique(semantic_map).tolist())
        class_ids = [int(id) for id in unique_ids]
        
        if len(class_ids) == 0:
            h, w = semantic_map.shape
            return np.zeros((h, w, 3), dtype=np.uint8), {}
        
        # 生成颜色映射（按照排序后的class_ids顺序）
        colors = ColorPalette.get_random_palette(len(class_ids), seed=seed)
        color_mapping = {class_id: color for class_id, color in zip(class_ids, colors)}
        
        # 创建彩色图
        h, w = semantic_map.shape
        colored_map = np.zeros((h, w, 3), dtype=np.uint8)
        
        for class_id, color in color_mapping.items():
            mask = semantic_map == class_id
            colored_map[mask] = color
        
        return colored_map, color_mapping
    
class ImageResizer:
    """图像尺寸调整器"""
    
    def __init__(self, target_size=512, mode='resize'):
        if isinstance(target_size, int):
            self.target_size = (target_size, target_size)
        else:
            self.target_size = target_size
        self.mode = mode
    
    def resize_semantic_map(self, semantic_map):
        h, w = semantic_map.shape
        target_h, target_w = self.target_size
        
        if self.mode == 'resize':
            resized = cv2.resize(
                semantic_map.astype(np.float32), 
                (target_w, target_h), 
                interpolation=cv2.INTER_NEAREST
            )
            return resized.astype(semantic_map.dtype)
        
        elif self.mode == 'resize_keep_ratio':
            scale = min(target_h / h, target_w / w)
            new_h, new_w = int(h * scale), int(w * scale)
            
            resized = cv2.resize(
                semantic_map.astype(np.float32),
                (new_w, new_h),
                interpolation=cv2.INTER_NEAREST
            )
            
            result = np.zeros((target_h, target_w), dtype=semantic_map.dtype)
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            
            return result
        
        elif self.mode == 'center_crop':
            if h < target_h or w < target_w:
                result = np.zeros((max(h, target_h), max(w, target_w)), dtype=semantic_map.dtype)
                y_offset = (max(h, target_h) - h) // 2
                x_offset = (max(w, target_w) - w) // 2
                result[y_offset:y_offset+h, x_offset:x_offset+w] = semantic_map
                semantic_map = result
                h, w = semantic_map.shape
            
            y_start = (h - target_h) // 2
            x_start = (w - target_w) // 2
            return semantic_map[y_start:y_start+target_h, x_start:x_start+target_w]
        
        elif self.mode == 'random_crop':
            if h < target_h or w < target_w:
                result = np.zeros((max(h, target_h), max(w, target_w)), dtype=semantic_map.dtype)
                y_offset = (max(h, target_h) - h) // 2
                x_offset = (max(w, target_w) - w) // 2
                result[y_offset:y_offset+h, x_offset:x_offset+w] = semantic_map
                semantic_map = result
                h, w = semantic_map.shape
            
            y_start = random.randint(0, h - target_h)
            x_start = random.randint(0, w - target_w)
            return semantic_map[y_start:y_start+target_h, x_start:x_start+target_w]
        
        elif self.mode == 'pad':
            result = np.zeros((target_h, target_w), dtype=semantic_map.dtype)
            y_offset = (target_h - h) // 2
            x_offset = (target_w - w) // 2
            
            if h > target_h:
                y_start = (h - target_h) // 2
                semantic_map = semantic_map[y_start:y_start+target_h, :]
                h = target_h
                y_offset = 0
            
            if w > target_w:
                x_start = (w - target_w) // 2
                semantic_map = semantic_map[:, x_start:x_start+target_w]
                w = target_w
                x_offset = 0
            
            result[y_offset:y_offset+h, x_offset:x_offset+w] = semantic_map
            return result
        
        else:
            raise ValueError(f"未知的resize模式: {self.mode}")
        
class ColorPalette:
    """颜色调色板生成器"""
    
    DISTINCTIVE_COLORS = [
        (255, 0, 0),      # red
        (0, 255, 0),      # green
        (0, 0, 255),      # blue
        (255, 255, 0),    # yellow
        (255, 0, 255),    # magenta
        (0, 255, 255),    # cyan
        (255, 128, 0),    # orange
        (128, 0, 255),    # purple
        (255, 192, 203),  # pink
        (165, 42, 42),    # brown
        (128, 128, 128),  # gray
        (255, 215, 0),    # gold
        (0, 128, 128),    # teal
        (128, 0, 0),      # maroon
        (0, 128, 0),      # dark green
        (0, 0, 128),      # navy
        (255, 160, 122),  # light coral
        (64, 224, 208),   # turquoise
        (255, 20, 147),   # deep pink
        (50, 205, 50),    # lime green
        (255, 140, 0),    # dark orange
        (138, 43, 226),   # blue violet
        (220, 20, 60),    # crimson
        (0, 191, 255),    # deep sky blue
        (154, 205, 50),   # yellow green
        (255, 69, 0),     # red orange
        (186, 85, 211),   # medium orchid
        (244, 164, 96),   # sandy brown
        (32, 178, 170),   # light sea green
        (255, 105, 180),  # hot pink
    ]
    
    @staticmethod
    def calculate_color_distance(c1, c2):
        return np.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))
    
    @classmethod
    def get_random_palette(cls, num_classes, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        available_colors = cls.DISTINCTIVE_COLORS.copy()
        
        if num_classes > len(available_colors):
            while len(available_colors) < num_classes:
                new_color = tuple(np.random.randint(0, 256, 3))
                min_distance = min(cls.calculate_color_distance(new_color, c) 
                                 for c in available_colors)
                if min_distance > 100:
                    available_colors.append(new_color)
        
        random.shuffle(available_colors)
        return available_colors[:num_classes]
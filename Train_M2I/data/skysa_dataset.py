import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
try:
    from .data_utils import read_tif_image
except ImportError:
    from data_utils import read_tif_image
import numpy as np
import random
from scipy.ndimage import label
from collections import Counter
from torchvision.utils import save_image
import rasterio
from transformers import CLIPModel, CLIPProcessor
import torch.nn.functional as F
import time
import matplotlib.pyplot as plt
import json
from typing import List, Dict, Any,Optional, Union
try:
    from utils import flair
except ImportError as e:
    print(f"[WARNING] Failed to import 'flair' from utils: {e}")
    flair = None 
try:
    from utils import openearthmap
except ImportError as e:
    print(f"[WARNING] Failed to import 'openearthmap' from utils: {e}")
    openearthmap = None
import matplotlib.colors as mcolors
import matplotlib as mpl
from scipy.interpolate import interp1d
class skysa_dataset(Dataset):
    def __init__(self, data_config, training_config=None):
        self.data_root = "/home/user/datasets/dataset_release"
        self.clip_path = "/home/user/KnowChange/models/clip-vit-base-patch32"
        self.skysa_category_json = "/home/user/datasets/dataset_release/skysa_dataset.jsonl"
        self.available_images = self._scan_all_folders()
        self.jsonl_cache = None  # 懒加载缓存
        self.jsonl_path = "/home/user/datasets/dataset_release/skysa_dataset.jsonl"
        self.clip_processor = CLIPProcessor.from_pretrained(self.clip_path)
        self.clip_model = CLIPModel.from_pretrained(self.clip_path)
    def _scan_all_folders(self):
        """
        扫描新结构的数据集：
        dataset_release/
        ├── img_dir/     # 原始图像
        └── ann_dir/     # 对应的标签掩码（与图像同名）
        
        要求：img_dir 和 ann_dir 中的文件名完全一致（不区分大小写），且数量相等。
        """
        all_pairs = []
        
        img_dir = os.path.join(self.data_root, "img_dir")
        ann_dir = os.path.join(self.data_root, "ann_dir")
        
        if not os.path.exists(self.data_root):
            print(f"错误: 数据根目录不存在: {self.data_root}")
            return []
        
        if not (os.path.exists(img_dir) and os.path.exists(ann_dir)):
            print(f"错误: 缺少 img_dir 或 ann_dir 文件夹！")
            print(f"  img_dir 路径: {img_dir}")
            print(f"  ann_dir 路径: {ann_dir}")
            return []

        print(f"扫描数据集:")
        print(f"  图像路径: {img_dir}")
        print(f"  标注路径: {ann_dir}")

        try:
            # 支持常见图像格式
            image_files = [f for f in os.listdir(img_dir) 
                        if f.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))]
            mask_files = [f for f in os.listdir(ann_dir) 
                        if f.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))]
        except Exception as e:
            print(f"读取 img_dir 或 ann_dir 目录时出错: {e}")
            return []

        print(f"  找到 {len(image_files)} 个图像文件")
        print(f"  找到 {len(mask_files)} 个掩码文件")

        # 构建文件名映射字典（去除扩展名作为 key）
        image_dict = {os.path.splitext(f)[0]: f for f in image_files}
        mask_dict = {os.path.splitext(f)[0]: f for f in mask_files}

        # 取交集，确保每张图都有对应掩码
        common_names = set(image_dict.keys()) & set(mask_dict.keys())
        print(f"  找到 {len(common_names)} 个匹配的图像-掩码对")

        if len(common_names) == 0:
            print("⚠️  没有找到任何匹配的图像-掩码对，请检查文件命名是否一致！")
            return []

        matched_pairs = set()
        for base_name in sorted(common_names):  # 排序保证顺序可复现
            img_file = image_dict[base_name]
            mask_file = mask_dict[base_name]
            pair_key = (img_file, mask_file)
            
            if pair_key in matched_pairs:
                continue
            matched_pairs.add(pair_key)

            all_pairs.append({
                'base_id': base_name,           # 如: "millionaid_P0000033"
                'folder_name': 'MillionAID',    # 可根据实际数据集命名
                'image_file': img_file,
                'mask_file': mask_file,
                'images_path': img_dir,
                'masks_path': ann_dir,
                'is_dummy': False,
                'base_name': base_name
            })

        # 打印前几个样本作为验证
        for i, pair in enumerate(all_pairs[:3]):
            print(f"  配对 {i+1}: {pair['image_file']} + {pair['mask_file']} -> ID: {pair['base_id']}")

        return all_pairs
    
    def _load_jsonl_map(self):
        """懒加载：首次调用时读取并缓存 JSONL 内容"""
        if self.jsonl_cache is not None:
            return self.jsonl_cache

        print("⏳ 加载 JSONL 标注文件...（仅一次）")
        jsonl_map = {}

        if not os.path.exists(self.jsonl_path):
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
                        data = json.loads(line)  # 安全解析
                    except json.JSONDecodeError as e:
                        print(f"⚠️ 第 {line_num} 行 JSON 解析失败: {e}")
                        continue

                    flickr_url = data.get("flickr_url", "")
                    # 提取 base_name: "img_dir/millionaid_P0009151.jpg" → "millionaid_P0009151"
                    if flickr_url.startswith("img_dir/"):
                        base_name = os.path.splitext(flickr_url[len("img_dir/"):])[0]
                    else:
                        # 兼容其他前缀，直接取文件名（不含扩展名）
                        base_name = os.path.splitext(os.path.basename(flickr_url))[0]

                    jsonl_map[base_name] = data.get("ann_list", [])

            print(f"✅ 成功加载 {len(jsonl_map)} 条 JSONL 标注记录")
        except Exception as e:
            print(f"❌ 读取 JSONL 文件异常: {e}")
            jsonl_map = {}

        self.jsonl_cache = jsonl_map
        return jsonl_map
    def get_ann_list_by_base_id(self, base_id: str) -> List[Dict[str, Any]]:
        """
        根据图片的 base_id（如 "millionaid_P0009151"）查询其对应的 ann_list。
        若未找到，返回空列表 []。
        
        :param base_id: 图像的基名称（不含扩展名）
        :return: list of dicts, e.g., [{"category_id": 0, "category_name": "trees"}, ...]
        """
        jsonl_map = self._load_jsonl_map()  # 懒加载
        return jsonl_map.get(base_id, [])
    
    def __getitem__(self, idx):
        pair = self.available_images[idx]
        base_id = pair['base_id']
        ann_list = self.get_ann_list_by_base_id(base_id)
        image_path = os.path.join(pair['images_path'], pair['image_file'])
        semantic_path = os.path.join(pair['masks_path'], pair['mask_file'])
        image_id = pair['base_id']
        raster = rasterio.open(image_path)
        ctrl = (rasterio.open(semantic_path).read()).astype(np.uint8)
        instance_image_origin = raster.read()[:]
        instance_image = raster.read()[:3]
        instance_image_normalized = instance_image[:3] / 255.0
        instance_image_tensor = torch.Tensor(instance_image_normalized)
        clip_embeddings = self.generate_clip_embeddings_from_labels_dynamic(ctrl, ann_list)
        clip_embeddings = self.apply_clip_dropout_dynamic(
            clip_embeddings=clip_embeddings,
            semantic_label_map=torch.from_numpy(ctrl).long(), # 确保转为 tensor
            ann_list=ann_list,
            prob_full_drop=0.1,    # 10% 彻底不给 Embedding
            prob_region_drop=0.2, # 15% 丢弃空间区域
            prob_class_drop=0.2   # 15% 随机丢弃 1-2 个类别
        )
        
        instance_labels = self.generate_semantic_rgb_map(
            ctrl=ctrl,
            ann_list=ann_list,
            color_scheme="tab10"
        )
        mask = self.generate_mask_dynamic(
            semantic_label_map=ctrl,
            ann_list=ann_list,
            prob_full_mask=0.4,          # 40% 概率全白 mask（全局重绘）
            min_region_count=1,
            max_region_count=2,
            min_pixel_threshold=30,      # 小于30像素的连通域忽略
            max_pixel_threshold=400,     # 大于400像素的区域也排除（避免遮太多）
            seed=hash(base_id) % 10000   # 保证同图同掩码（可选）
        )
        target_size = 512
        clip_embeddings = F.interpolate(
            clip_embeddings.unsqueeze(0).permute(0, 3, 1, 2),  # [H,W,512] -> [1,512,H,W]
            size=(target_size, target_size),
            mode='bilinear',
            align_corners=False
        ).permute(0, 2, 3, 1)  # [1,512,512,512] -> [1,512(H),512(W),512]
        clip_embeddings = clip_embeddings.squeeze(0)
        instance_image_tensor = F.interpolate(
            instance_image_tensor.unsqueeze(0),  # [C, H, W] -> [1, C, H, W]
            size=(512, 512),
            mode='bilinear',
            align_corners=False
        ).squeeze(0) 
        instance_labels = F.interpolate(
            instance_labels.unsqueeze(0),  
            size=(target_size, target_size),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  
        mask_tensor = F.interpolate(
            mask.unsqueeze(0),
            size=(target_size, target_size),
            mode='nearest' 
        ).squeeze(0)  # [1, 1, H, W] -> [1, H, W]
        full_prompt = "aerial photo, satellite image"
        selected_classes_info = None
        sample = {
            'images': instance_image_tensor,           # 原始图像 [C, H, W]，范围[-1, 1]
            'control_images': instance_labels,         # 彩色语义图 [C, H, W]，范围[0, 1]
            'masks': mask_tensor,                      # 二值掩码 [1, H, W]，值为0或1
            'prompts': full_prompt,                    # 完整的提示词
            'img_id': pair['base_id'],                # 图像ID
            'folder_name': pair['folder_name'],       # 文件夹名称
            'selected_class_info': ann_list,  # 选择和替换的类别信息
            'original_semantic': ctrl,       # 原始语义图
            'modified_semantic': ctrl,               # 修改后的语义图
            'raster_transform': raster.transform,     # 栅格变换信息
            'raster_crs': raster.crs,                 # 坐标参考系统
            'clip_embeddings': clip_embeddings,  # 预计算的CLIP嵌入（如果有）
        }
        return sample

    def generate_clip_embeddings_from_labels_dynamic(
        self,
        semantic_label_map: Union[np.ndarray, torch.Tensor],
        ann_list: List[Dict[str, Any]]
    ) -> torch.Tensor:
        """
        根据语义标签图和动态类别列表,生成每个像素对应的CLIP文本嵌入。
        
        Args:
            semantic_label_map: np.ndarray 或 torch.Tensor，形状为 [1, H, W] 或 [H, W]
                                像素值为类别ID（整数），如 [0,1,2,3,4,5,255]
            ann_list: 当前图像的标注列表，如 [{'category_id': 0, 'category_name': 'water'}, ...]

        Returns:
            torch.Tensor: [H, W, 512] 的CLIP嵌入张量，在与输入相同的设备上。
                        未知类别（如255）被映射为全0向量。
        """

        # === Step 1: 统一输入为 torch.Tensor 并调整维度 ===
        if isinstance(semantic_label_map, np.ndarray):
            semantic_label_map = torch.from_numpy(semantic_label_map).long()
        elif not isinstance(semantic_label_map, torch.Tensor):
            raise TypeError(f"semantic_label_map 必须是 numpy.ndarray 或 torch.Tensor，得到 {type(semantic_label_map)}")

        # 确保维度为 [H, W]
        if semantic_label_map.ndim == 3:
            if semantic_label_map.shape[0] == 1:
                semantic_label_map = semantic_label_map.squeeze(0)  # [1, H, W] → [H, W]
            else:
                raise ValueError(f"不支持的语义图形状: {semantic_label_map.shape}，期望 [H, W] 或 [1, H, W]")
        elif semantic_label_map.ndim != 2:
            raise ValueError(f"不支持的语义图形状: {semantic_label_map.shape}，期望 [H, W] 或 [1, H, W]")

        H, W = semantic_label_map.shape
        input_device = semantic_label_map.device

        # === Step 2: 构建类别映射字典（安全支持任意 category_id，包括 255）===
        cat_id_to_idx = {}
        category_names = []
        for idx, item in enumerate(ann_list):
            cat_id = item['category_id']
            cat_id_to_idx[cat_id] = idx
            category_names.append(item['category_name'])

        # 如果没有类别，返回全0
        if len(category_names) == 0:
            return torch.zeros(H, W, 512, dtype=torch.float32, device=input_device)

        # 获取 CLIP 文本嵌入
        inputs = self.clip_processor(
            text=category_names,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(input_device) for k, v in inputs.items()}
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)  # [N, 512]

        # 创建一个“背景向量”，这里用全0，你也可以用 CLIP 编码 "background" 得到
        background_vector = torch.zeros(512, dtype=text_features.dtype, device=input_device)

        # === Step 3: 对每个像素分配嵌入 ===
        flat_labels = semantic_label_map.view(-1)  # [H*W]
        flat_embeddings = []

        for label in flat_labels:
            label_val = label.item()
            if label_val in cat_id_to_idx:
                emb = text_features[cat_id_to_idx[label_val]]
            else:
                emb = background_vector
            flat_embeddings.append(emb)

        # 堆叠成 [H*W, 512]
        flat_embeddings = torch.stack(flat_embeddings)  # [H*߽m�G����ƭy�...]
            prob_full_mask: 触发全白 mask 的概率
            min_region_count / max_region_count: 局部掩码时选择的连通域数量范围
            min_pixel_threshold / max_pixel_threshold: 连通域大小筛选阈值
            seed: 可选随机种子，用于复现

        Returns:
            mask: [1, H, W] 的 torch.Tensor，dtype=torch.float32，值为 0 或 1
        """

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        if isinstance(semantic_label_map, np.ndarray):   
            semantic_label_map = torch.from_numpy(semantic_label_map).long()
        elif not isinstance(semantic_label_map, torch.Tensor):
            raise TypeError(f"semantic_label_map 必须是 numpy.ndarray 或 torch.Tensor，得到 {type(semantic_label_map)}")
        if semantic_label_map.ndim == 3:
            if semantic_label_map.shape[0] == 1:
                semantic_label_map = semantic_label_map.squeeze(0)  # [1, H, W] → [H, W]
            else:
                raise ValueError(f"不支持的语义图形状: {semantic_label_map.shape}，期望 [H, W] 或 [1, H, W]")
        elif semantic_label_map.ndim != 2:
            raise ValueError(f"不支持的语义图形状: {semantic_label_map.shape}，期望 [H, W] 或 [1, H, W]")

        H, W = semantic_label_map.shape
        device = semantic_label_map.device  # ✅ 自动继承设备

        # === Step 2: 全白掩码模式（概率触发）===
        if random.random() < prob_full_mask:
            return torch.ones(1, H, W, dtype=torch.float32, device=device)

        # === Step 3: 局部连通域掩码模式 ===
        # 获取有效类别 ID
        valid_categories = {item['category_id'] for item in ann_list}
        if len(valid_categories) == 0:
            return torch.zeros(1, H, W, dtype=torch.float32, device=device)

        # 🚫 避免直接 .cpu() 导致设备切换（如果在 GPU 上会慢）
        # 使用 detach() + cpu() 是安全的，因为我们要用 scipy.ndimage（只支持 CPU）
        label_np = semantic_label_map.detach().cpu().numpy()  # 转为 numpy 进行连通域分析

        # 创建有效类别掩码：哪些像素属于合法类别？
        mask_valid = np.isin(label_np, list(valid_categories))

        if not mask_valid.any():
            return torch.zeros(1, H, W, dtype=torch.float32, device=device)

        # 连通域分析
        labeled_array, num_features = label(mask_valid)  # 返回标签图和连通域数量

        # 计算每个连通域的像素数（忽略背景 0）
        region_sizes = np.bincount(labeled_array.flatten())[1:]  # [1, 2, ..., num_features]
        region_ids = np.arange(1, num_features + 1)

        # 筛选尺寸合理的连通域
        valid_regions = [
            rid for rid, size in zip(region_ids, region_sizes)
            if min_pixel_threshold <= size <= max_pixel_threshold
        ]

        if len(valid_regions) == 0:
            return torch.zeros(1, H, W, dtype=torch.float32, device=device)

        # 随机选择要遮罩的连通域数量
        n_regions_to_mask = random.randint(min_region_count, min(max_region_count, len(valid_regions)))
        selected_regions = random.sample(valid_regions, n_regions_to_mask)

        # 构建局部掩码：1 表示需要修复的区域
        local_mask = np.isin(labeled_array, selected_regions).astype(np.uint8)
        mask_tensor = torch.from_numpy(local_mask).float().unsqueeze(0).to(device)  # [1, H, W]
        return mask_tensor
    
    def __len__(self):
        return len(self.available_images)
    
    def generate_semantic_rgb_map(
        self,
        ctrl: Union[np.ndarray, torch.Tensor],
        ann_list: List[Dict[str, Any]],
        color_scheme: str = "tab20",  # 可选: 'tab10', 'tab20', 'Set3', 'hsv' 等
        ignore_unknown: bool = True,
        background_color: tuple = (0, 0, 0),  # 未知类或背景颜色
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        根据语义标签图 ctrl 和类别列表 ann_list，生成一个 (H, W, 3) 的 RGB 语义彩色图。

        Args:
            ctrl: np.ndarray or torch.Tensor, shape=(H, W) or (1, H, W), 像素值为类别ID（整数）
            ann_list: list of dicts, each has {'category_id': int, 'category_name': str}
            color_scheme: matplotlib 颜色方案名，默认 'tab20'
            ignore_unknown: 是否将不在 ann_list 中的类别映射为背景色
            background_color: 用于未知类别的 RGB 颜色，默认黑色 (0,0,0)
            seed: 可选随机种子，确保颜色分配可复现

        Returns:
            rgb_map: np.ndarray [H, W, 3], dtype=np.uint8, 每个像素是 (R, G, B) 彩色值
        """

        if seed is not None:
            np.random.seed(seed)
            import random
            random.seed(seed)
        if isinstance(ctrl, torch.Tensor):
            ctrl = ctrl.detach().cpu().numpy()
        if not isinstance(ctrl, np.ndarray):
            raise TypeError(f"ctrl 必须是 np.ndarray 或 torch.Tensor，得到 {type(ctrl)}")

        if ctrl.ndim == 3:
            if ctrl.shape[0] == 1:
                ctrl = ctrl.squeeze(0)
            else:
                raise ValueError(f"不支持的 ctrl 形状: {ctrl.shape}，期望 [H, W] 或 [1, H, W]")
        elif ctrl.ndim != 2:
            raise ValueError(f"不支持的 ctrl 形状: {ctrl.shape}，期望 [H, W] 或 [1, H, W]")

        H, W = ctrl.shape

        # Step 2: 构建类别映射
        sorted_ann = sorted(ann_list, key=lambda x: x['category_id'])
        valid_cat_ids = {item['category_id'] for item in sorted_ann}
        cat_id_to_display_idx = {
            item['category_id']: idx for idx, item in enumerate(sorted_ann)
        }
        n_classes = len(sorted_ann)

        # Step 3: 获取颜色方案
        try:
            cmap = plt.get_cmap(color_scheme)
            if hasattr(cmap, 'colors'):
                base_colors = cmap.colors[:n_classes] if len(cmap.colors) >= n_classes else cmap.colors
            else:
                # 连续 colormap，采样 n_classes 个颜色
                base_colors = [cmap(i / max(1, n_classes - 1)) for i in range(n_classes)]
        except:
            # fallback to tab20
            cmap = plt.get_cmap('tab20')
            base_colors = [cmap(i / max(1, n_classes - 1)) for i in range(n_classes)]

        # 如果颜色不够，插值扩展
        if len(base_colors) < n_classes:
            x = np.linspace(0, 1, len(base_colors))
            r_vals = [c[0] for c in base_colors]
            g_vals = [c[1] for c in base_colors]
            b_vals = [c[2] for c in base_colors]

            x_new = np.linspace(0, 1, n_classes)
            r_new = interp1d(x, r_vals)(x_new)
            g_new = interp1d(x, g_vals)(x_new)
            b_new = interp1d(x, b_vals)(x_new)
            extended_colors = list(zip(r_new, g_new, b_new))
        else:
            extended_colors = base_colors[:n_classes]

        # 转为 0-255 整数 RGB
        color_rgb_list = [
            tuple(int(c * 255) for c in color[:3])  # 忽略 alpha
            for color in extended_colors
        ]

        # Step 4: 初始化 RGB 输出图
        rgb_map = np.zeros((H, W, 3), dtype=np.uint8)

        # Step 5: 为每个类别着色
        for cat_id, display_idx in cat_id_to_display_idx.items():
            mask = ctrl == cat_id
            rgb_map[mask] = color_rgb_list[display_idx]

        # Step 6: 处理未知类别
        if ignore_unknown:
            unknown_mask = ~np.isin(ctrl, list(valid_cat_ids))
            rgb_map[unknown_mask] = background_color  # 如 (0,0,0)
        else:
            # 保留原始值（不推荐，可能越界）
            unknown_ids = np.unique(ctrl[~np.isin(ctrl, list(valid_cat_ids))])
            if len(unknown_ids) > 0:
                print(f"⚠️ 保留 {len(unknown_ids)} 个未知类别，颜色未定义，可能显示异常")

        return torch.from_numpy(rgb_map).permute(2, 0, 1).contiguous()  # (3, H, W), uint8
    def apply_clip_dropout_dynamic(
        self, 
        clip_embeddings: torch.Tensor, 
        semantic_label_map: torch.Tensor, 
        ann_list: List[Dict[str, Any]],
        prob_full_drop: float = 0.1, 
        prob_region_drop: float = 0.2, 
        prob_class_drop: float = 0.2
    ) -> torch.Tensor:
        """
        针对动态类别的 CLIP 嵌入随机 Dropout
        
        Args:
            clip_embeddings: [H, W, 512] 的张量
            semantic_label_map: [H, W] 的标签图 (像素值为 category_id)
            ann_list: 当前图像的类别列表
        """
        H, W, C = clip_embeddings.shape
        device = clip_embeddings.device
        # 复制一份，避免污染原始张量
        dropped_embeddings = clip_embeddings.clone()

        rand_val = random.random()

        # --- 模式 1: 完整 Dropout (10% 概率) ---
        # 模拟模型仅依靠控制图(RGB Map)和全局 Prompt 生成，完全无语义嵌入参考
        if rand_val < prob_full_drop:
            return torch.zeros_like(dropped_embeddings)

        # --- 模式 2: 随机区域遮盖 (20% 概率) ---
        # 模拟图像中部分区域的地理信息未知
        elif rand_val < (prob_full_drop + prob_region_drop):
            mask = torch.ones((H, W), device=device)
            # 随机生成 1-3 个遮盖矩形块
            for _ in range(random.randint(1, 3)):
                h_size = random.randint(H // 4, H // 2)
                w_size = random.randint(W // 4, W // 2)
                y = random.randint(0, max(0, H - h_size))
                x = random.randint(0, max(0, W - w_size))
                mask[y:y + h_size, x:x + w_size] = 0
            dropped_embeddings = dropped_embeddings * mask.unsqueeze(-1)

        # --- 模式 3: 动态类别遮盖 (20% 概率) ---
        # 模拟模型对图中某些特定类别“不认识”（其 Embedding 被置为 0）
        elif rand_val < (prob_full_drop + prob_region_drop + prob_class_drop):
            if len(ann_list) > 1:
                # 从当前图存在的类别中随机选 1-2 个进行丢弃
                num_to_drop = random.randint(1, min(2, len(ann_list)))
                # 获取当前图实际含有的类别 ID
                present_cat_ids = [item['category_id'] for item in ann_list]
                cats_to_drop = random.sample(present_cat_ids, num_to_drop)
                
                # 确保标签图维度正确 [H, W]
                label_map_2d = semantic_label_map.squeeze()
                
                for cat_id in cats_to_drop:
                    # 将该类别像素位置的所有 512 维向量置为 0
                    class_mask = (label_map_2d == cat_id)
                    dropped_embeddings[class_mask] = 0

        return dropped_embeddings

def generate_palette(ctrl, ann_list):
    sorted_ann = sorted(ann_list, key=lambda x: x['category_id'])
    n_classes = len(sorted_ann)
    from matplotlib.cm import get_cmap
    colors = get_cmap("tab10").colors[:n_classes]
    color_rgb_list = [tuple(int(c * 255) for c in color) for color in colors]
    palette = []
    for i in range(256):
        if i < len(color_rgb_list):
            r, g, b = color_rgb_list[i]
            palette.extend([r, g, b])
        else:
            palette.extend([0, 0, 0])
    return palette

if __name__ == "__main__":
    data_config = {
        'data_root': "/home/user/datasets/OpenEarthMap",
        'prompts_csv': " ",
        'image_size': 512,
        'pairing_mode': "order",
        'style': "natural",
        'color_rechange': False,
        'clip_embeddings_cache_dir': '/home/user/datasets',
    }
    output_dir = "/home/user/datasets/clip_embeddings_cache"
    dataset = skysa_dataset(data_config)
    result = dataset.__getitem__(1)
    control_image = result['control_images']
    ann_list = result['selected_class_info']
    # === Step 1: 保存 control_image 为图像文件 ===
    from PIL import Image
    import os

    # 确保 control_image 是 [C, H, W] 且值在 [0, 255] 或 [0, 1]
    if control_image.dtype == torch.float32:
        # 假设范围是 [0, 1]，转为 [0, 255]
        control_image_uint8 = (control_image * 255).clamp(0, 255).byte()
    else:
        control_image_uint8 = control_image.byte()

    # 转为 PIL Image: [C, H, W] -> [H, W, C]
    control_image_pil = Image.fromarray(
        control_image_uint8.permute(1, 2, 0).cpu().numpy(),  # 转为 HWC
        mode='RGB'
    )

    save_path = "./control_image_visualization.png"
    control_image_pil.save(save_path)
    print(f"✅ 控制图像已保存至: {save_path}")

    # === Step 2: 生成图例（Legend） ===
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    # 获取配色（与 generate_semantic_rgb_map 中一致）
    sorted_ann = sorted(ann_list, key=lambda x: x['category_id'])
    n_classes = len(sorted_ann)

    # 使用相同的颜色方案
    cmap = plt.get_cmap("tab10")
    if hasattr(cmap, 'colors'):
        base_colors = cmap.colors[:n_classes]
    else:
        base_colors = [cmap(i / max(1, n_classes - 1)) for i in range(n_classes)]

    # 转为 0-255 RGB 用于图例显示（matplotlib 接受 0-1 float）
    color_rgb_float = [color[:3] for color in base_colors]  # 忽略 alpha

    # 创建图例元素
    legend_patches = [
        mpatches.Patch(color=color_rgb_float[i], label=item['category_name'])
        for i, item in enumerate(sorted_ann)
    ]

    # 绘制图例
    plt.figure(figsize=(6, max(2, n_classes * 0.3)))
    plt.legend(handles=legend_patches, loc='center', fontsize=10)
    plt.axis('off')  # 隐藏坐标轴
    plt.tight_layout()

    legend_path = "./control_image_legend.png"
    plt.savefig(legend_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 图例已保存至: {legend_path}")

    # === 可选：将图例和图像拼接在一起 ===
    from PIL import Image

    # 打开图像和图例
    img1 = Image.open(save_path)
    img2 = Image.open(legend_path)

    # 创建新画布：宽度 = max(w1, w2)，高度 = h1 + h2
    total_width = max(img1.width, img2.width)
    total_height = img1.height + img2.height

    combined_img = Image.new('RGB', (total_width, total_height), (255, 255, 255))
    combined_img.paste(img1, (0, 0))
    combined_img.paste(img2, ((total_width - img2.width) // 2, img1.height))

    combined_path = "./control_image_with_legend.png"
    combined_img.save(combined_path)
    print(f"✅ 合并图像（图像+图例）已保存至: {combined_path}")
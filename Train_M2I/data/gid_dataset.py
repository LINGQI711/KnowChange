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
from typing import List, Dict, Any,Optional, Union
import torch.nn.functional as F
import time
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

class gid_dataset(Dataset):
    def __init__(self, data_config, training_config=None):
        self.data_root = "/home/user/datasets/gid_patches"
        self.clip_path = "/home/user/KnowChange/models/clip-vit-base-patch32"
        self.prompts_csv = data_config.get('prompts_csv', None)
        self.image_size = data_config.get('image_size', 1000)
        self.style = data_config.get('style', 'descriptive')
        self.color_rechange = data_config.get('color_rechange',False)
        self.use_precomputed_embeddings = data_config.get('use_precomputed_embeddings', True)
        self.class_info = {
            0:  {'name': 'background',           'color': [0, 0, 0],       'hex': '#000000'},
            1:  {'name': 'industrial land',      'color': [255, 69, 0],    'hex': '#FF4500'},
            2:  {'name': 'urban residential',    'color': [255, 165, 0],   'hex': '#FFA500'},
            3:  {'name': 'rural residential',    'color': [255, 215, 0],   'hex': '#FFD700'},
            4:  {'name': 'traffic land',         'color': [139, 69, 19],   'hex': '#8B4513'},
            5:  {'name': 'paddy field',          'color': [0, 100, 0],     'hex': '#006400'},
            6:  {'name': 'irrigated land',       'color': [34, 139, 34],   'hex': '#228B22'},
            7:  {'name': 'dry cropland',         'color': [50, 205, 50],   'hex': '#32CD32'},
            8:  {'name': 'garden plot',          'color': [154, 205, 50],  'hex': '#9ACD32'},
            9:  {'name': 'arbor woodland',       'color': [0, 128, 0],     'hex': '#008000'},
            10: {'name': 'shrub land',           'color': [46, 139, 87],   'hex': '#2E8B57'},
            11: {'name': 'natural grassland',    'color': [173, 255, 47],  'hex': '#ADFF2F'},
            12: {'name': 'artificial grassland', 'color': [127, 255, 0],   'hex': '#7FFF00'},
            13: {'name': 'river',                'color': [0, 191, 255],   'hex': '#00BFFF'},
            14: {'name': 'lake',                 'color': [30, 144, 255],  'hex': '#1E90FF'},
            15: {'name': 'pond',                 'color': [135, 206, 235], 'hex': '#87CEEB'}
        }
        self.clip_embeddings_cache_dir = data_config.get('clip_embeddings_cache_dir', 
                                               "/home/user/datasets")             
        self.class_descriptions = {
            0:  'background',
            1:  'industrial land',
            2:  'urban residential',
            3:  'rural residential',
            4:  'traffic land',
            5:  'paddy field',
            6:  'irrigated land',
            7:  'dry cropland',
            8:  'garden plot',
            9:  'arbor woodland',
            10: 'shrub land',
            11: 'natural grassland',
            12: 'artificial grassland',
            13: 'river',
            14: 'lake',
            15: 'pond'
        }
        self.prompt_replacement_ratio = data_config.get('prompt_replacement_ratio', 0.0)
        self.CLASSES_NAME = np.array([
            'Background',
            'IndustrialLand',
            'UrbanResidential',
            'RuralResidential',
            'TrafficLand',
            'PaddyField',
            'IrrigatedLand',
            'DryCropland',
            'GardenPlot',
            'ArborWoodland',
            'ShrubLand',
            'NaturalGrassland',
            'ArtificialGrassland',
            'River',
            'Lake',
            'Pond'
        ])
        self.class_prompts = {
            0:  'background, void, empty area, non-land',
            1:  'industrial land, factory, warehouse, industrial zone',
            2:  'urban residential, city housing, apartment buildings, urban neighborhood',
            3:  'rural residential, village houses, countryside homes, rural settlement',
            4:  'traffic land, road, highway, street, railway, parking lot',
            5:  'paddy field, rice field, flooded farmland, wet agriculture',
            6:  'irrigated land, watered crops, farmland with irrigation, managed agriculture',
            7:  'dry cropland, rainfed field, dry farming, non-irrigated crops',
            8:  'garden plot, orchard, vineyard, cultivated garden, horticulture',
            9:  'arbor woodland, tree forest, tall trees, dense forest canopy',
            10: 'shrub land, bushland, low woody vegetation, scrubland',
            11: 'natural grassland, wild meadow, native grass, uncultivated pasture',
            12: 'artificial grassland, lawn, turf, managed grass, sports field',
            13: 'river, flowing water, stream, channel, watercourse',
            14: 'lake, still water body, natural lake, inland water',
            15: 'pond, small water body, artificial pond, garden pond'
        }
        self.clip_index_file_path =  "/home/user/datasets/class_clip_embeddings_gid.npy"
        self.pairing_mode = data_config.get('pairing_mode', 'filename')  # 'filename' 或 'order'
        self.custom_prompts_dict = {}
        if self.prompts_csv and os.path.exists(self.prompts_csv):
            self._load_custom_prompts()
        self.available_images = self._scan_all_folders()
        print(f"Found {len(self.available_images)} valid image pairs across all folders")

    def _scan_all_folders(self):
        all_pairs = []
        
        if not os.path.exists(self.data_root):
            print(f"错误: 数据根目录不存在: {self.data_root}")
            return []

        # 定义 images 和 masks 的路径（固定名称）
        images_path = os.path.join(self.data_root, "rgb")
        masks_path = os.path.join(self.data_root, "label")

        if not (os.path.exists(images_path) and os.path.exists(masks_path)):
            print(f"错误: 缺少 Image 或 Label 文件夹！")
            print(f"  Image 路径: {images_path}")
            print(f"  Label 路径: {masks_path}")
            return []

        print(f"扫描数据集:")
        print(f"  Images路径: {images_path}")
        print(f"  Masks路径: {masks_path}")
        try:
            image_files = [f for f in os.listdir(images_path) 
                        if f.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))]
            mask_files = [f for f in os.listdir(masks_path) 
                        if f.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))]
        except Exception as e:
            print(f"读取 Image 或 Label 目录时出错: {e}")
            return []

        print(f"  找到 {len(image_files)} 个图像文件")
        print(f"  找到 {len(mask_files)} 个掩码文件")
        image_dict = {os.path.splitext(f)[0]: f for f in image_files}
        mask_dict = {os.path.splitext(f)[0]: f for f in mask_files}

        common_names = set(image_dict.keys()) & set(mask_dict.keys())
        print(f"  找到 {len(common_names)} 个匹配的文件对")

        matched_pairs = set()
        for base_name in sorted(common_names):  # 排序确保顺序一致
            img_file = image_dict[base_name]
            mask_file = mask_dict[base_name]
            pair_key = (img_file, mask_file)
            if pair_key in matched_pairs:
                continue
            matched_pairs.add(pair_key)
            base_id = base_name  # 例如: "top_potsdam_2_10_0_2"

            all_pairs.append({
                'base_id': base_id,
                'folder_name': 'Postdam',  # 固定名称，或留空
                'image_file': img_file,
                'mask_file': mask_file,
                'images_path': images_path,
                'masks_path': masks_path,
                'is_dummy': False,
                'base_name': base_name
            })
        for i, pair in enumerate(all_pairs[:3]):
            print(f"  配对 {i+1}: {pair['image_file']} + {pair['mask_file']} -> ID: {pair['base_id']}")

        return all_pairs
    def _encode_class_descriptions_with_clip(self):
        """
        使用 CLIP 对类别描述进行编码，并保存为 .npy 文件。
        将 'background' (索引 0) 显式设置为全 0 向量。
        不进行归一化，保持原始 CLIP 输出。
        输出形状: (num_classes, 512)
        """
        # 加载 CLIP 模型和处理器
        model = CLIPModel.from_pretrained(self.clip_path)
        processor = CLIPProcessor.from_pretrained(self.clip_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()

        # 定义需要被忽略（置为 0）的类别索引
        zero_out_indices = [0] 

        # 1. 准备编码结果容器，初始化全 0 矩阵 [16, 512]
        num_classes = len(self.class_descriptions)
        final_embeddings_np = np.zeros((num_classes, 512), dtype=np.float32)

        # 2. 获取需要编码的有效类别索引（排除背景 0）
        valid_indices = [i for i in range(num_classes) if i not in zero_out_indices]
        valid_texts = [self.class_descriptions[i] for i in valid_indices]

        if valid_texts:
            print(f"Encoding GID valid classes: {valid_texts}")
            # 3. 编码文本
            inputs = processor(text=valid_texts, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                # 直接获取原始特征，不进行归一化
                valid_embeddings = model.get_text_features(**inputs) # shape: [15, 512]
            
            # 4. 将编码后的特征填回对应位置，索引 0 位置保持为 0
            valid_embeddings_np = valid_embeddings.cpu().numpy()
            for idx, original_idx in enumerate(valid_indices):
                final_embeddings_np[original_idx] = valid_embeddings_np[idx]

        # 打印置零确认
        print(f"Class 'background' (index 0) has been set to ZERO vector.")

        # 确保输出目录存在
        os.makedirs(self.clip_embeddings_cache_dir, exist_ok=True)

        # 5. 保存为 .npy 文件
        np.save(self.clip_index_file_path, final_embeddings_np)

        print(f"Saved CLIP text embeddings to {self.clip_index_file_path}, shape: {final_embeddings_np.shape}")
        return final_embeddings_np

    def __getitem__(self, idx):
        start_time = time.time()
        image_channels = 3
        size = 1000  # 目标尺寸
        doOneHot = False
        
        pair = self.available_images[idx]
        image_path = os.path.join(pair['images_path'], pair['image_file'])
        semantic_path = os.path.join(pair['masks_path'], pair['mask_file'])
        
        image_id = pair['base_id']
        raster = rasterio.open(image_path)
        ctrl = (rasterio.open(semantic_path).read()).astype(np.uint8)
        if len(ctrl) > 0:
            label_map = ctrl[0]  # 取第一个通道
            label_map = np.where(label_map == 6, 5, label_map)  # 6 -> 5
            ctrl[0] = label_map  # 写回
        instance_image_origin = raster.read()[:]
        # print(f"超级原始图像形状：{instance_image_origin.shape}")
        instance_image = raster.read()[:image_channels]
        msk_array = ctrl[0] if len(ctrl.shape) == 3 else ctrl
        unique_classes = np.unique(msk_array)
        ctrl1 = ctrl.copy()
        ctrl_original = ctrl.copy()
        num_semantic_masks = np.random.randint(1, 4) 
        masks = []
        selected_classes_info = []
        final_mask_2d, selected_classes = self.create_multiple_semantic_masks(
            ctrl, 
            prob_full_mask=0.4,
            num_masks=num_semantic_masks
        )
        selected_classes_info = [{'original_class': int(c)} for c in selected_classes]

        # 3. 转换为 3D Tensor [1, H, W]
        # 注意：这里直接用 [None] 增加一维，确保它是 3D
        mask_tensor = torch.from_numpy(final_mask_2d).float()[None, :, :]
        if selected_classes:
            selected_classes = self.CLASSES_NAME[selected_classes]
            filtered_names = [name for name in selected_classes if name.lower() != 'unknown']
            if filtered_names:
                result_string = " and ".join(filtered_names)
            else:
                result_string = "some unclassified features"
        else:
            result_string = "various land features"
        prompt_starts = ["An aerial view of ", "A satellite image showing "]
        full_prompt = prompt_starts[np.random.randint(0, len(prompt_starts))] + result_string + "," + "high resolution, highly detailed"
        full_prompt = self._maybe_replace_prompt(full_prompt)
        instance_label = np.moveaxis(openearthmap.convert_gid_to_color(ctrl1[0]), 2, 0)
        instance_labels = torch.Tensor(instance_label/255.0)
        instance_image_normalized = instance_image[:image_channels] / 255.0
        instance_image_tensor = torch.Tensor(instance_image_normalized)
        clip_embeddings = self.generate_clip_embeddings_from_labels(ctrl1)
        clip_embeddings = self.apply_clip_dropout(
            clip_embeddings, 
            torch.from_numpy(ctrl1[0]), # 传入语义图用于按类别 Dropout
            prob_full_drop=0.15,        # 提高全丢概率，增强独立生成能力
            prob_region_drop=0.2, 
            prob_class_drop=0.2
        )
        current_h, current_w = instance_image_tensor.shape[1], instance_image_tensor.shape[2]
        target_size = self.image_size 
        import torch.nn.functional as F

        clip_embeddings = F.interpolate(
            clip_embeddings.unsqueeze(0).permute(0, 3, 1, 2),  # [H,W,512] -> [1,512,H,W]
            size=(target_size, target_size),
            mode='bilinear',
            align_corners=False
        ).permute(0, 2, 3, 1)  # [1,512,512,512] -> [1,512(H),512(W),512]
        clip_embeddings = clip_embeddings.squeeze(0)
        # 调整原始图像尺寸
        # [1, target_size, target_size, 512]
        instance_image_tensor = F.interpolate(
            instance_image_tensor.unsqueeze(0),  # [C, H, W] -> [1, C, H, W]
            size=(512, 512),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  # [1, C, H, W] -> [C, H, W]

        # 调整语义图尺寸
        instance_labels = F.interpolate(
            instance_labels.unsqueeze(0),  # [C, H, W] -> [1, C, H, W]
            size=(target_size, target_size),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  # [1, C, H, W] -> [C, H, W]

  
        mask_tensor = F.interpolate(
            mask_tensor.unsqueeze(0),  # [1, H, W] -> [1, 1, H, W]
            size=(target_size, target_size),
            mode='nearest'  # 掩码使用nearest避免插值产生中间值
        ).squeeze(0)  # [1, 1, H, W] -> [1, H, W]

        # print(f"统一调整后的形状:")
        # print(f"  - 图像张量: {instance_image_tensor.shape}")
        # print(f"  - 语义张量: {instance_labels.shape}")
        # print(f"  - 掩码张量: {mask_tensor.shape}")
        # print(f"  - CLIP嵌入形状: {clip_embeddings.shape}" )
        # 确保尺寸是8的倍数（512已经是8的倍数）
        assert target_size % 8 == 0, f"目标尺寸 {target_size} 不是8的倍数！"
        
        final_h, final_w = instance_image_tensor.shape[1], instance_image_tensor.shape[2]
        expected_latent_h = final_h // 8
        expected_latent_w = final_w // 8
        # print(f"预期VAE latent尺寸: {expected_latent_h} x {expected_latent_w}")
        
        # 将图像值范围调整到[-1, 1]
        # instance_image_tensor = instance_image_tensor * 2.0 - 1.0
        
        # print(f"最终数据形状:")
        # print(f"  - 图像张量: {instance_image_tensor.shape}")
        # print(f"  - 语义张量: {instance_labels.shape}")
        # print(f"  - 掩码张量: {mask_tensor.shape}")
        # print(f"  - 图像值范围: [{instance_image_tensor.min():.3f}, {instance_image_tensor.max():.3f}]")
        # print(f"  - 语义值范围: [{instance_labels.min():.3f}, {instance_labels.max():.3f}]")
        # print(f"  - 掩码值范围: [{mask_tensor.min():.3f}, {mask_tensor.max():.3f}]")
        # 返回样本字典
        sample = {
            'images': instance_image_tensor,           # 原始图像 [C, H, W]，范围[-1, 1]
            'control_images': instance_labels,         # 彩色语义图 [C, H, W]，范围[0, 1]
            'masks': mask_tensor,                      # 二值掩码 [1, H, W]，值为0或1
            'prompts': full_prompt,                    # 完整的提示词
            'img_id': pair['base_id'],                # 图像ID
            'folder_name': pair['folder_name'],       # 文件夹名称
            'selected_class_info': selected_classes_info,  # 选择和替换的类别信息
            'original_semantic': ctrl_original,       # 原始语义图
            'modified_semantic': ctrl1,               # 修改后的语义图
            'raster_transform': raster.transform,     # 栅格变换信息
            'raster_crs': raster.crs,                 # 坐标参考系统
            'clip_embeddings': clip_embeddings,  # 预计算的CLIP嵌入（如果有）
        }
        end_time = time.time()
        processing_time = end_time - start_time
        return sample
    
    def create_multiple_semantic_masks(self, ctrl, prob_full_mask=0.3, num_masks=3, 
                                      min_area=500, max_area=15000, allow_same_class=True):
        """
        一步到位版：直接返回合并后的 2D 掩码 (H, W)
        """
        import numpy as np
        import random
        from scipy import ndimage

        # 1. 统一获取语义图尺寸 (确保是 2D)
        semantic_map = ctrl[0] if len(ctrl.shape) == 3 else ctrl
        H, W = semantic_map.shape
        
        # 初始化最终要返回的合并掩码 (2D)
        combined_mask_2d = np.zeros((H, W), dtype=np.uint8)

        # === 形式 A: 触发全白掩码 ===
        if random.random() < prob_full_mask:
            combined_mask_2d = np.ones((H, W), dtype=np.uint8)
            unique_classes = np.unique(semantic_map)
            valid_present = unique_classes[unique_classes >= 1].tolist()
            return combined_mask_2d, valid_present

        # === 形式 B: 随机多语义区域合并 ===
        unique_classes = np.unique(semantic_map)
        valid_classes = unique_classes[unique_classes >= 1]
        
        if len(valid_classes) == 0:
            return combined_mask_2d, []

        selected_classes = []
        actual_num_masks = random.randint(1, num_masks)

        for _ in range(actual_num_masks):
            if allow_same_class:
                class_id = np.random.choice(valid_classes)
            else:
                available = [cls for cls in valid_classes if cls not in selected_classes]
                if not available: break
                class_id = np.random.choice(available)
            
            # 提取该类别的连通域
            class_mask = (semantic_map == class_id).astype(np.uint8)
            labeled_mask, num_features = ndimage.label(class_mask)
            if num_features == 0: continue
            
            # 筛选符合面积要求的区域
            valid_regions = []
            for region_id in range(1, num_features + 1):
                region_mask = (labeled_mask == region_id)
                area = np.sum(region_mask)
                if min_area <= area <= max_area:
                    valid_regions.append((region_id, area))
            
            # 如果没有符合面积的，选最大的；否则选有效中面积最大的
            if len(valid_regions) == 0:
                all_areas = [np.sum(labeled_mask == i) for i in range(1, num_features + 1)]
                if all_areas:
                    target_region_id = np.argmax(all_areas) + 1
                else: continue
            else:
                valid_regions.sort(key=lambda x: x[1], reverse=True)
                target_region_id = valid_regions[0][0]
            
            # 核心一步：直接合并到 combined_mask_2d 中
            region_binary = (labeled_mask == target_region_id)
            combined_mask_2d = np.logical_or(combined_mask_2d, region_binary)
            selected_classes.append(class_id)
            
        return combined_mask_2d.astype(np.uint8), selected_classes

    def __len__(self):
        return len(self.available_images)
    
    def _maybe_replace_prompt(self, prompt):
        """
        根据 self.prompt_replacement_ratio 的概率，将输入的 prompt 替换为空字符串。

        Args:
            prompt (str): 原始的 prompt 字符串。

        Returns:
            str: 可能被替换后的 prompt 字符串。
        """
        if self.prompt_replacement_ratio > 0.0 and random.random() < self.prompt_replacement_ratio:
            # print(f"Replacing prompt: '{prompt}' with empty string (p={self.prompt_replacement_ratio})") # 可选：用于调试
            return "" # 或者可以返回一个固定的占位符，如 "<SEMANTIC_ONLY>"
        return prompt
    def generate_clip_embeddings_from_labels(self, semantic_label_map):
            """
            根据语义标签图和预计算的类别CLIP嵌入,生成每个像素位置的CLIP嵌入。

            Args:
                semantic_label_map (np.ndarray or torch.Tensor): 
                    语义标签图，形状为 [H, W] 或 [1, H, W]。
                    像素值应在 [0, 5] 范围内，对应类别索引。

            Returns:
                torch.Tensor: CLIP嵌入张量，形状为 [H, W, 512]，在与输入相同的设备上。
            """
            
            # 1. 确定计算设备
            if isinstance(semantic_label_map, torch.Tensor):
                input_device = semantic_label_map.device
            else:
                # 如果输入是 numpy, 多线程使用CPU
                input_device = torch.device("cpu")
            
            # 2. 加载预计算的类别CLIP嵌入
            if not os.path.exists(self.clip_index_file_path):
                raise FileNotFoundError(f"CLIP类别嵌入文件未找到: {self.clip_index_file_path}")

            class_clip_embeddings_np = np.load(self.clip_index_file_path)  # Shape: [6, 512]
            # print(f"Vaihingen dataset的语义嵌入为: {class_clip_embeddings_np.shape}")

            # 转换为torch.Tensor并移动到指定设备
            # 确保在创建tensor时就放到正确的设备上，避免后续移动开销
            class_clip_embeddings = torch.from_numpy(class_clip_embeddings_np).to(device=input_device, dtype=torch.float32) 

            # Shape: [10, 512]

            # 3. 预处理输入的语义标签图
            original_shape = semantic_label_map.shape if hasattr(semantic_label_map, 'shape') else np.array(semantic_label_map).shape
            
            if isinstance(semantic_label_map, torch.Tensor):
                # 确保在正确的设备上
                semantic_labels_tensor = semantic_label_map.to(device=input_device, dtype=torch.long)
            else:
                # 将numpy转换为tensor并放到设备上
                semantic_labels_tensor = torch.from_numpy(semantic_label_map).to(device=input_device, dtype=torch.long)
            # 确保是 [H, W] 形状
            if semantic_labels_tensor.ndim == 3:
                if semantic_labels_tensor.shape[0] == 1:
                    semantic_labels_tensor = semantic_labels_tensor.squeeze(0) # [1, H, W] -> [H, W
                else:
                    # 如果是多通道，可能需要特殊处理，这里假设是单通道标签
                    raise ValueError(f"不支持的语义图形状: {semantic_labels_tensor.shape}, 期望 [H, W] 或 [1, H, W]")
            elif semantic_labels_tensor.ndim != 2:
                raise ValueError(f"不支持的语义图形状: {semantic_labels_tensor.shape}, 期望 [H, W] 或 [1, H, W]")

            H, W = semantic_labels_tensor.shape
            

            flat_labels = semantic_labels_tensor.view(-1) # Shape: [H*W]
            # 使用展平后的标签索引类别嵌入，得到 [H*W, 512]
            # torch indexing automatically handles device placement if both tensors are on the same device
            flat_embeddings = class_clip_embeddings[flat_labels] # Shape: [H*W, 512]
            clip_embeddings_3d = flat_embeddings.view(H, W, 512) # Shape: [H, W, 512]
            
            return clip_embeddings_3d
    def apply_clip_dropout(self, clip_embeddings, semantic_map, 
                        prob_full_drop=0.1, 
                        prob_region_drop=0.2, 
                        prob_class_drop=0.2):
        """
        对 CLIP 嵌入进行随机 Dropout
        
        Args:
            clip_embeddings: [H, W, 512] 的张量
            semantic_map: [H, W] 的原始语义图
        """
        H, W, C = clip_embeddings.shape
        device = clip_embeddings.device
        # 复制一份，避免修改缓存
        dropped_embeddings = clip_embeddings.clone()

        rand_val = random.random()

        # 模式 1: 完整 Dropout (10% 概率) - 模型退化为纯文本/控制图引导
        if rand_val < prob_full_drop:
            return torch.zeros_like(dropped_embeddings)

        # 模式 2: 随机区域遮盖 (20% 概率) - 模拟局部地理信息缺失
        elif rand_val < (prob_full_drop + prob_region_drop):
            mask = torch.ones((H, W), device=device)
            # 随机生成 1-3 个遮盖矩形
            for _ in range(random.randint(1, 3)):
                h_size, w_size = random.randint(H//4, H//2), random.randint(W//4, W//2)
                y = random.randint(0, H - h_size)
                x = random.randint(0, W - w_size)
                mask[y:y+h_size, x:x+w_size] = 0
            dropped_embeddings = dropped_embeddings * mask.unsqueeze(-1)

        # 模式 3: 特定类别遮盖 (20% 概率) - 模拟对某些物体不认识
        elif rand_val < (prob_full_drop + prob_region_drop + prob_class_drop):
            present_classes = np.unique(semantic_map.cpu().numpy())
            # 随机选择 1-2 个当前存在的类别进行置零
            if len(present_classes) > 1:
                classes_to_drop = random.sample(list(present_classes), random.randint(1, 2))
                for cls_id in classes_to_drop:
                    class_mask = (semantic_map == int(cls_id))
                    dropped_embeddings[class_mask] = 0

        return dropped_embeddings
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
    dataset = gid_dataset(data_config)
    embeddings = dataset._encode_class_descriptions_with_clip()
    save_path = os.path.join(data_config['clip_embeddings_cache_dir'], "class_clip_embeddings_gid.npy")
    if os.path.exists(save_path):
        loaded_embeddings = np.load(save_path)
        print(f"Verification - Loaded embeddings shape: {loaded_embeddings.shape}")
        print(f"First 5 values of first embedding: {loaded_embeddings[0][:5]}")
    else:
        print("Error: Embeddings file was not created!")
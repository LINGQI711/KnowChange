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
import matplotlib.patches as mpatches
from matplotlib.colors import hex2color
vaihingen_colors = {
    0: '#ffffff',  # ImSurf     - 白色
    1: '#0000ff',  # Building   - 蓝色
    2: '#00ffff',  # LowVeg     - 青色
    3: '#00ff00',  # Tree       - 绿色
    4: '#ffcc00',  # Car        - 橙黄色
    5: '#ff0000'   # Clutter    - 红色
}

lut_colors = {
    1: '#800000',  # Bareland - 深红色
    2: '#00FF24',  # Rangeland - 亮绿色  
    3: '#949494',  # Developedspace - 灰色
    4: '#FFFFFF',  # Road - 白色
    5: '#226126',  # Tree - 深绿色
    6: '#0045FF',  # Water - 蓝色
    7: '#4BB549',  # Agricultureland - 中绿色
    8: '#DE1F07',  # Building - 红色
    9: '#000000'   # Unknown - 黑色
}

def convert_to_color(arr_2d: np.ndarray, palette: dict = lut_colors) -> np.ndarray:
    """
    将2D标签数组转换为3D RGB彩色数组
    
    Args:
        arr_2d: 2D标签数组
        palette: 颜色映射字典 (默认使用OpenEarthMap颜色)
        
    Returns:
        3D RGB数组 (H, W, 3)
    """
    rgb_palette = {k: tuple(int(i * 255) for i in hex2color(v)) for k, v in palette.items()}
    arr_3d = np.zeros((arr_2d.shape[0], arr_2d.shape[1], 3), dtype=np.uint8)
    for c, i in rgb_palette.items():
        m = arr_2d == c
        arr_3d[m] = i
    return arr_3d

def convert_vaihingen_to_color(arr_2d: np.ndarray) -> np.ndarray:
    """
    将vaihingen标签直接转换为彩色图像
    
    Args:
        arr_2d: vaihingen格式的2D标签数组 (0-8)
        
    Returns:
        3D RGB数组 (H, W, 3)
    """
    return convert_to_color(arr_2d, vaihingen_colors)
class postdam_dataset(Dataset):
    def __init__(self, data_config, training_config=None):
        self.data_root = "/home/user/datasets/Postdam/Potsdam"
        self.clip_path = "/home/user/KnowChange/models/clip-vit-base-patch32"
        self.prompts_csv = data_config.get('prompts_csv', None)
        self.image_size = data_config.get('image_size', 512)
        self.style = data_config.get('style', 'descriptive')
        self.color_rechange = data_config.get('color_rechange',False)
        self.use_precomputed_embeddings = data_config.get('use_precomputed_embeddings', True)
        self.class_info = {
            0: {'name': 'impermeable surface',     'color': [255, 255, 255], 'hex': '#FFFFFF'},  # 白色
            1: {'name': 'building',   'color': [0, 0, 255],     'hex': '#0000FF'},  # 蓝色
            2: {'name': 'low vegetation',     'color': [0, 255, 255],   'hex': '#00FFFF'},  # 青色
            3: {'name': 'tree',       'color': [0, 255, 0],     'hex': '#00FF00'},  # 绿色
            4: {'name': 'car',        'color': [255, 204, 0],   'hex': '#FFCC00'},  # 橙黄
            5: {'name': 'clutter',    'color': [255, 0, 0],     'hex': '#FF0000'}   # 红色
        }
        self.clip_embeddings_cache_dir = data_config.get('clip_embeddings_cache_dir', 
                                               "/home/user/datasets")             
        self.class_descriptions = {
            0: 'impermeable surface',
            1: 'building',
            2: 'low vegetation',
            3: 'tree',
            4: 'car',
            5: 'clutter'
        }
        self.prompt_replacement_ratio = data_config.get('prompt_replacement_ratio', 0.0)
        self.CLASSES_NAME = np.array(['ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter'])
        self.class_prompts = {
            0: 'impermeable surface, road, pavement, driveway',
            1: 'building, house, structure, construction',
            2: 'low vegetation, grass, shrub, lawn',
            3: 'tree, forest, woodland, canopy',
            4: 'car, vehicle, automobile, parking',
            5: 'clutter, noise, miscellaneous, unclassified'
        }
        self.clip_index_file_path =  "/home/user/datasets/class_clip_embeddings_postdam.npy"
        self.pairing_mode = data_config.get('pairing_mode', 'filename')
        self.custom_prompts_dict = {}
        if self.prompts_csv and os.path.exists(self.prompts_csv):
            self._load_custom_prompts()
        self.available_images = self._scan_all_folders()
        print(f"Found {len(self.available_images)} valid image pairs across all folders")
    def _scan_all_folders(self):
        """
        扫描 Postdam 数据集，适配以下结构：
        Postdam/
        ├── Image/
        └── Label/
        """
        all_pairs = []
        
        if not os.path.exists(self.data_root):
            print(f"错误: 数据根目录不存在: {self.data_root}")
            return []

        # 定义 images 和 masks 的路径（固定名称）
        images_path = os.path.join(self.data_root, "Image")
        masks_path = os.path.join(self.data_root, "Label")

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
        使用 CLIP 对类别描述进行编码。
        将 'clutter' (索引 5) 显式设置为全 0 向量。
        不进行归一化，保持原始 CLIP 输出。
        """
        # 加载 CLIP 模型和处理器
        model = CLIPModel.from_pretrained(self.clip_path)
        processor = CLIPProcessor.from_pretrained(self.clip_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()

        # 定义需要被置为 0 向量的类别索引 (Potsdam 中的 Clutter 为索引 5)
        zero_out_indices = [5] 

        # 1. 准备编码结果容器，初始化全 0 矩阵 [6, 512]
        num_classes = len(self.class_descriptions)
        final_embeddings_np = np.zeros((num_classes, 512), dtype=np.float32)

        # 2. 获取需要编码的有效类别索引（排除置零类别）
        valid_indices = [i for i in range(num_classes) if i not in zero_out_indices]
        valid_texts = [self.class_descriptions[i] for i in valid_indices]

        if valid_texts:
            print(f"Encoding valid classes: {valid_texts}")
            # 3. 编码文本
            inputs = processor(text=valid_texts, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                # 直接获取原始特征，不进行归一化
                valid_embeddings = model.get_text_features(**inputs) # shape: [len(valid_texts), 512]
            
            # 4. 将编码后的特征填回对应位置，zero_out_indices 位置保持为 0
            valid_embeddings_np = valid_embeddings.cpu().numpy()
            for idx, original_idx in enumerate(valid_indices):
                final_embeddings_np[original_idx] = valid_embeddings_np[idx]

        # 打印置零确认
        for z_idx in zero_out_indices:
            print(f"Class '{self.class_descriptions[z_idx]}' (index {z_idx}) set to ZERO vector.")

        # 保存结果
        os.makedirs(self.clip_embeddings_cache_dir, exist_ok=True)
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
        
        # print(f"处理样本: {image_id}")
        # print(f"图像形状: {instance_image.shape}")
        # print(f"语义图形状: {ctrl.shape}")

        msk_array = ctrl[0] if len(ctrl.shape) == 3 else ctrl
        unique_classes = np.unique(msk_array)
        # print(f"语义图中的类别: {unique_classes}")
        
        # 复制语义图用于后续处理
        ctrl1 = ctrl.copy()
        ctrl_original = ctrl.copy()
        
        # === 生成语义掩码（与process_single_image_geographic的逻辑一致）===
        # print("=== 使用语义类别生成掩码 ===")
        num_semantic_masks = np.random.randint(1, 4) 
        # print(f"将生成 {num_semantic_masks} 个语义掩码")
        masks = []
        selected_classes_info = []
        final_mask_2d, selected_classes = self.create_multiple_semantic_masks(
            ctrl, 
            prob_full_mask=0.4,
            num_masks=num_semantic_masks
        )

        # 2. 构造 info 信息（用于 sample 字典）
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
        prompt_starts = ["An aerial view of ", "A satellite image showing "]  # 替代 flair.PROMPTS_START
        # full_prompt = prompt_starts[np.random.randint(0, len(prompt_starts))] + str(prompt_classes) + " " + base_prompt + ", high resolution, highly detailed"
        full_prompt = prompt_starts[np.random.randint(0, len(prompt_starts))] + result_string + "," + "high resolution, highly detailed"
        full_prompt = self._maybe_replace_prompt(full_prompt)
        dataset_type ='vaihingen'
        num_classes = 6
        ctrl_labels = torch.clamp(torch.Tensor(ctrl1[0]-1).to(torch.long), 0, num_classes-1)
        instance_label = np.moveaxis(convert_vaihingen_to_color(ctrl1[0]), 2, 0)
        instance_labels = torch.Tensor(instance_label/255.0)
        instance_image_normalized = instance_image[:image_channels] / 255.0
        instance_image_tensor = torch.Tensor(instance_image_normalized)
        clip_embeddings = self.generate_clip_embeddings_from_labels(ctrl1)
        clip_embeddings = self.apply_clip_dropout(
            clip_embeddings, 
            torch.from_numpy(ctrl1[0]), # 传入语义图用于按类别 Dropout
            prob_full_drop=0.1,        # 提高全丢概率，增强独立生成能力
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
        instance_labels = �m�G����ƭy�,                      # 二值掩码 [1, H, W]，值为0或1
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

        # 将展平后的嵌入重塑回 [H, W, 512]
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
import matplotlib.pyplot as plt

import os
import matplotlib.pyplot as plt

def test_and_visualize_dropout(dataset, sample_idx=0):
    # --- 1. 获取一个原始样本 ---
    pair = dataset.available_images[sample_idx]
    semantic_path = os.path.join(pair['masks_path'], pair['mask_file'])
    ctrl = (rasterio.open(semantic_path).read()).astype(np.uint8) # [1, H, W]
    
    # --- 2. 生成原始 CLIP Embedding ---
    clip_emb_raw = dataset.generate_clip_embeddings_from_labels(ctrl) # [H, W, 512]
    
    # --- 3. 应用 Dropout ---
    clip_emb_dropped = dataset.apply_clip_dropout(
        clip_emb_raw, 
        torch.from_numpy(ctrl[0]),
        prob_full_drop=0.2, 
        prob_region_drop=0.3, 
        prob_class_drop=0.4
    )
    
    # --- 4. 可视化逻辑 ---
    
    # A. 将类别 ID 映射为真实的 RGB 颜色（用于显示语义图）
    def get_semantic_rgb(label_map):
        h, w = label_map.shape
        rgb_img = np.zeros((h, w, 3), dtype=np.uint8)
        for class_id, info in dataset.class_info.items():
            rgb_img[label_map == class_id] = info['color']
        return rgb_img

    # B. 提取前 3 维作为 RGB 模拟展示 Embedding
# 修改后的可视化逻辑
    def get_emb_vis(emb):
        # 1. 提取前 3 维 [H, W, 3]
        vis = emb[:, :, :3].cpu().numpy()
        
        # 2. 检查全 0 情况 (Full Drop)
        if np.all(vis == 0):
            return np.zeros_like(vis)
            
        # 3. 这里的关键：不要用全局 min 归一化。
        # 我们可以假设 CLIP 输出的大部分数值在 [-1, 1] 之间。
        # 或者是简单地只缩放正值部分，保证 0 始终映射为 0。
        
        # 方案：强制将 0 锁定。使用固定范围缩放（例如 CLIP 特征常用范围）
        # 如果你一定要归一化，请确保偏移量不会把 0 挪走。
        v_max = np.abs(vis).max()
        if v_max > 1e-5:
            # 缩放到 [0, 1]，且 0 依然是 0（通过绝对值最大值缩放）
            # 或者直接 clip 掉负数部分只看激活强度
            vis = np.clip(vis, 0, None) # 将负数设为0，突出显示正向特征
            vis = vis / np.max(vis)
            
        return vis

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    
    # --- 左图：带图例的语义图 ---
    semantic_rgb = get_semantic_rgb(ctrl[0])
    axes[0].imshow(semantic_rgb)
    axes[0].set_title(f"Semantic Map\nID: {pair['base_id']}")
    
    # 创建图例句柄 (Patches)
    legend_handles = []
    for class_id, info in dataset.class_info.items():
        # 只有图中出现的类别才显示在图例里（可选，也可以显示全量）
        if class_id in np.unique(ctrl[0]):
            color_normalized = [c/255.0 for c in info['color']]
            patch = mpatches.Patch(color=color_normalized, label=info['name'])
            legend_handles.append(patch)
    
    # 将图例放在第一张图的下方或右侧
    axes[0].legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, -0.05),
                   ncol=3, fontsize=9, frameon=False)
    
    # --- 中图：原始 Embedding 可视化 ---
    axes[1].imshow(get_emb_vis(clip_emb_raw))
    axes[1].set_title("Raw CLIP Embedding\n(First 3 dims)")
    
    # --- 右图：Dropout 后的 Embedding ---
    axes[2].imshow(get_emb_vis(clip_emb_dropped))
    axes[2].set_title("Dropped CLIP Embedding\n(Black = Dropped)")
    
    for ax in axes:
        ax.axis('off')
    
    plt.tight_layout()

    # --- 5. 保存 ---
    save_dir = "/home/user/KnowChange/data/test"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"dropout_vis_{pair['base_id']}.png")
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 可视化结果（含图例）已保存至: {save_path}")

    # 统计数据
    zeros_mask = torch.all(clip_emb_dropped == 0, dim=-1)
    zeros_count = torch.sum(zeros_mask).item()
    total_pixels = clip_emb_dropped.shape[0] * clip_emb_dropped.shape[1]
    print(f"📊 统计分析: 总像素 {total_pixels}, 被抹除像素 {zeros_count} ({zeros_count/total_pixels:.1%})")

if __name__ == "__main__":
    # 配置
    data_config = {
        'data_root': "/home/user/datasets/Postdam/Potsdam", # 确保路径正确
        'image_size': 512,
        'clip_embeddings_cache_dir': '/home/user/datasets',
    }
    
    # 初始化
    dataset = postdam_dataset(data_config)
    
    # 执行测试
    print("开始测试 CLIP Dropout 功能...")
    test_and_visualize_dropout(dataset, sample_idx=10) # 选取第 10 张图片测试
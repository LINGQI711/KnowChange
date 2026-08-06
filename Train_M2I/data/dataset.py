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

class RemoteSensingControlDataset(Dataset):
    """遥感图像ControlNet数据集 - 支持IMG/MSK配对"""
    
    def __init__(self, data_config, training_config=None):
        self.data_root = data_config['data_root']
        self.images_dir = data_config['images_dir']
        self.semantic_maps_dir = data_config['semantic_maps_dir']
        self.prompts_csv = data_config['prompts_csv']
        self.image_size = data_config.get('image_size', 1000)
        
        # 新增配对模式选择
        self.pairing_mode = data_config.get('pairing_mode', 'filename')  # 'filename' 或 'order'
        
        # 读取prompts - 添加错误处理
        try:
            self.prompts_df = pd.read_csv(self.prompts_csv)
            print(f"CSV文件形状: {self.prompts_df.shape}")
            print(f"CSV列名: {self.prompts_df.columns.tolist()}")
            
            # 检查必要的列
            if 'img_id' not in self.prompts_df.columns:
                print("警告: CSV文件中缺少'img_id'列，尝试使用其他列名...")
                # 尝试其他可能的列名
                possible_id_cols = ['id', 'image_id', 'filename', 'file_name']
                id_col = None
                for col in possible_id_cols:
                    if col in self.prompts_df.columns:
                        id_col = col
                        break
                if id_col:
                    self.prompts_df['img_id'] = self.prompts_df[id_col]
                    print(f"使用列 '{id_col}' 作为 img_id")
                else:
                    print("无法找到合适的ID列，使用索引作为ID")
                    self.prompts_df['img_id'] = self.prompts_df.index.astype(str)
            
            if 'prompt' not in self.prompts_df.columns:
                print("警告: CSV文件中缺少'prompt'列，尝试使用其他列名...")
                # 尝试其他可能的列名
                possible_prompt_cols = ['text', 'description', 'caption', 'label']
                prompt_col = None
                for col in possible_prompt_cols:
                    if col in self.prompts_df.columns:
                        prompt_col = col
                        break
                if prompt_col:
                    self.prompts_df['prompt'] = self.prompts_df[prompt_col]
                    print(f"使用列 '{prompt_col}' 作为 prompt")
                else:
                    print("无法找到合适的prompt列，使用默认prompt")
                    self.prompts_df['prompt'] = "A remote sensing image"
            
            # 创建字典，处理可能的NaN值
            valid_rows = self.prompts_df.dropna(subset=['img_id', 'prompt'])
            print(f"有效的prompt行数: {len(valid_rows)} / {len(self.prompts_df)}")
            
            self.prompts_dict = dict(zip(valid_rows['img_id'].astype(str), valid_rows['prompt'].astype(str)))
            print(f"成功创建prompts字典，包含 {len(self.prompts_dict)} 条记录")
            
        except Exception as e:
            print(f"读取CSV文件时出错: {e}")
            print("使用默认设置继续...")
            self.prompts_dict = {}
        
        # 根据配对模式查找可用的图像对
        if self.pairing_mode == 'order':
            print("使用文件顺序配对模式")
            self.available_images = self._find_available_images_by_order()
        else:
            print("使用文件名配对模式")
            self.available_images = self._find_available_images()
        
        if len(self.available_images) == 0:
            print("警告: 未找到匹配的图像对，创建虚拟数据集用于测试")
            self.available_images = self._create_dummy_dataset()
        
        print(f"Found {len(self.available_images)} valid image pairs")
        
        # 设置图像变换
        self.transform = self._setup_transforms()
    
    def _find_available_images_by_order(self):
        """按照文件在文件夹中的顺序位置进行配对"""
        available_images = []
        images_path = os.path.join(self.data_root, self.images_dir)
        semantic_path = os.path.join(self.data_root, self.semantic_maps_dir)
        
        print(f"Looking for images in: {images_path}")
        print(f"Looking for masks in: {semantic_path}")
        
        # 获取所有图像文件
        if not os.path.exists(images_path):
            print(f"警告: 图像目录不存在: {images_path}")
            return []
        
        if not os.path.exists(semantic_path):
            print(f"警告: 语义图目录不存在: {semantic_path}")
            return []
        
        # 列出所有图像文件并排序
        try:
            image_files = [f for f in os.listdir(images_path) 
                          if f.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg', '.png'))]
            semantic_files = [f for f in os.listdir(semantic_path) 
                             if f.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg', '.png'))]
            
            # 按文件名排序，确保顺序一致
            image_files.sort()
            semantic_files.sort()
            
        except Exception as e:
            print(f"读取目录时出错: {e}")
            return []
        
        print(f"Found {len(image_files)} image files")
        print(f"Found {len(semantic_files)} semantic files")
        
        # 按顺序配对文件
        min_count = min(len(image_files), len(semantic_files))
        print(f"Will pair {min_count} files based on order")
        
        matched_pairs = []
        for i in range(min_count):
            image_file = image_files[i]
            semantic_file = semantic_files[i]
            
            # 生成一个基于索引的ID
            base_id = f"pair_{i:06d}"
            
            # 尝试从prompts中找到对应的prompt
            # 可以基于文件名或索引查找
            prompt_found = False
            actual_prompt_id = None
            
            # 尝试不同的ID格式来匹配prompt
            possible_ids = [
                base_id,  # 基于索引的ID
                str(i),   # 纯索引
                f"{i:06d}",  # 格式化索引
                image_file,  # 完整文件名
                os.path.splitext(image_file)[0],  # 不带扩展名的文件名
                semantic_file,  # 语义文件名
                os.path.splitext(semantic_file)[0],  # 不带扩展名的语义文件名
            ]
            
            # 如果图像文件有特定前缀，也尝试提取ID
            if image_file.startswith('IMG_'):
                img_id = image_file.replace('IMG_', '').split('.')[0]
                possible_ids.extend([img_id, f"IMG_{img_id}", f"IMG_{img_id}.tif", f"IMG_{img_id}.TIF"])
            
            for possible_id in possible_ids:
                if possible_id in self.prompts_dict:
                    prompt_found = True
                    actual_prompt_id = possible_id
                    break
            
            # 如果没有找到对应的prompt，使用默认prompt
            if not prompt_found:
                actual_prompt_id = base_id
                # 创建一个描述性的prompt
                self.prompts_dict[base_id] = f"A remote sensing image pair {i+1}"
                prompt_found = True
            
            if prompt_found:
                matched_pairs.append({
                    'base_id': base_id,
                    'image_file': image_file,
                    'semantic_file': semantic_file,
                    'prompt_id': actual_prompt_id,
                    'is_dummy': False,
                    'pair_index': i  # 添加配对索引信息
                })
        
        print(f"Found {len(matched_pairs)} complete pairs (image + semantic + prompt) by order")
        
        # 显示一些匹配的例子
        for i, pair in enumerate(matched_pairs[:5]):
            if not pair.get('is_dummy', False):
                print(f"  Pair {i+1}: {pair['image_file']} + {pair['semantic_file']} -> prompt_id: {pair['prompt_id']}")
        
        return matched_pairs
    
    def _create_dummy_dataset(self):
        """创建虚拟数据集用于测试"""
        dummy_pairs = []
        for i in range(10):  # 创建10个虚拟样本
            dummy_pairs.append({
                'base_id': f"dummy_{i:06d}",
                'image_file': None,
                'semantic_file': None,
                'prompt_id': f"dummy_{i:06d}",
                'is_dummy': True
            })
        return dummy_pairs
    
    def _find_available_images(self):
        """查找可用的图像对（IMG和MSK配对）- 原始的基于文件名的方法"""
        available_images = []
        images_path = os.path.join(self.data_root, self.images_dir)
        semantic_path = os.path.join(self.data_root, self.semantic_maps_dir)
        
        print(f"Looking for images in: {images_path}")
        print(f"Looking for masks in: {semantic_path}")
        
        # 获取所有图像文件
        if not os.path.exists(images_path):
            print(f"警告: 图像目录不存在: {images_path}")
            return []
        
        if not os.path.exists(semantic_path):
            print(f"警告: 语义图目录不存在: {semantic_path}")
            return []
        
        # 列出所有图像文件
        try:
            image_files = [f for f in os.listdir(images_path) if f.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg', '.png'))]
            semantic_files = [f for f in os.listdir(semantic_path) if f.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg', '.png'))]
        except Exception as e:
            print(f"读取目录时出错: {e}")
            return []
        
        print(f"Found {len(image_files)} image files")
        print(f"Found {len(semantic_files)} semantic files")
        
        # 创建文件名到完整路径的映射
        image_dict = {}
        semantic_dict = {}
        
        # 处理图像文件（IMG开头）
        for img_file in image_files:
            if img_file.startswith('IMG'):
                # 提取ID部分，例如 IMG_000001.tif -> 000001
                base_name = img_file.replace('IMG_', '').split('.')[0]
                image_dict[base_name] = img_file
        
        # 处理语义文件（MSK开头）
        for semantic_file in semantic_files:
            if semantic_file.startswith('MSK'):
                # 提取ID部分，例如 MSK_000001.tif -> 000001
                base_name = semantic_file.replace('MSK_', '').split('.')[0]
                semantic_dict[base_name] = semantic_file
        
        print(f"Processed {len(image_dict)} image files with IMG prefix")
        print(f"Processed {len(semantic_dict)} semantic files with MSK prefix")
        
        # 找到配对的文件
        matched_pairs = []
        for base_id in image_dict.keys():
            if base_id in semantic_dict:
                # 检查是否在prompts中
                # 尝试不同的ID格式
                possible_ids = [
                    base_id,  # 纯ID
                    f"IMG_{base_id}",  # 带IMG前缀
                    f"IMG_{base_id}.tif",  # 带扩展名
                    f"IMG_{base_id}.TIF"   # 大写扩展名
                ]
                
                prompt_found = False
                actual_prompt_id = None
                
                for possible_id in possible_ids:
                    if possible_id in self.prompts_dict:
                        prompt_found = True
                        actual_prompt_id = possible_id
                        break
                
                # 如果没有找到对应的prompt，使用默认prompt
                if not prompt_found:
                    actual_prompt_id = base_id
                    self.prompts_dict[base_id] = "A remote sensing image"
                    prompt_found = True
                
                if prompt_found:
                    matched_pairs.append({
                        'base_id': base_id,
                        'image_file': image_dict[base_id],
                        'semantic_file': semantic_dict[base_id],
                        'prompt_id': actual_prompt_id,
                        'is_dummy': False
                    })
        
        print(f"Found {len(matched_pairs)} complete pairs (image + semantic + prompt)")
        
        # 显示一些匹配的例子
        for i, pair in enumerate(matched_pairs[:3]):
            if not pair.get('is_dummy', False):
                print(f"  Example {i+1}: {pair['image_file']} + {pair['semantic_file']} -> prompt_id: {pair['prompt_id']}")
        
        return matched_pairs

    def generate_random_mask_from_semantic(self, semantic_tensor, background_classes=[0], 
                                     min_pixels=10, max_classes=3, min_classes=1,
                                        allow_small_regions=True, merge_probability=0.7):
        """
        从语义图中随机选择一个或多个类别，并从中随机选择连通区域生成掩码
        
        Args:
            semantic_tensor (torch.Tensor): [C, H, W] 的语义图（每个像素是类别ID）
            background_classes (list): 被视为背景的类别列表
            min_pixels (int): 最小像素数，降低阈值以适应精细标注
            max_classes (int): 最大选择类别数
            min_classes (int): 最小选择类别数
            allow_small_regions (bool): 是否允许小区域
            merge_probability (float): 合并多个类别的概率
            
        Returns:
            mask_tensor (torch.Tensor): [1, H, W] 的二值化掩码（0 or 1）
        """
        # 确保输入是 tensor 并去掉多余的通道维度
        if isinstance(semantic_tensor, torch.Tensor):
            # 如果有多个通道，只取第一个（假设是类别 ID 图）
            if semantic_tensor.shape[0] > 1:
                semantic_np = semantic_tensor[0].cpu().numpy()
            else:
                semantic_np = semantic_tensor.squeeze().cpu().numpy()
        else:
            # 如果不是 tensor，直接使用 numpy 数组
            semantic_np = semantic_tensor.squeeze()

        # 获取所有类别
        unique_classes = np.unique(semantic_np)
        
        # 过滤掉背景类
        valid_classes = [cls for cls in unique_classes if cls not in background_classes]
        
        if len(valid_classes) == 0:
            # 如果没有有效类别，返回空掩码
            print("⚠️ 没有可用的有效类别，返回空掩码")
            return torch.zeros(1, semantic_np.shape[0], semantic_np.shape[1])
        
        # 统计每个类别的像素数量，用于智能选择
        class_pixel_counts = {}
        for cls in valid_classes:
            pixel_count = np.sum(semantic_np == cls)
            class_pixel_counts[cls] = pixel_count
        
        # 根据像素数量对类别进行分组
        large_classes = [cls for cls, count in class_pixel_counts.items() if count >= min_pixels * 10]
        medium_classes = [cls for cls, count in class_pixel_counts.items() if min_pixels <= count < min_pixels * 10]
        small_classes = [cls for cls, count in class_pixel_counts.items() if count < min_pixels]
        
        print(f"📊 类别统计: 大类别({len(large_classes)}), 中等类别({len(medium_classes)}), 小类别({len(small_classes)})")
        
        # 智能选择类别数量
        if random.random() < merge_probability and len(valid_classes) > 1:
            # 选择多个类别
            num_classes = random.randint(min_classes, min(max_classes, len(valid_classes)))
        else:
            # 选择单个类别
            num_classes = 1
        
        selected_classes = []
        final_mask = np.zeros_like(semantic_np, dtype=np.float32)
        
        # 优先选择策略：大类别 > 中等类别 > 小类别（如果允许）
        available_classes = large_classes + medium_classes
        if allow_small_regions:
            available_classes += small_classes
        
        if not available_classes:
            available_classes = valid_classes  # 如果没有符合条件的，使用所有有效类别
        
        # 随机选择类别
        selected_classes = random.sample(available_classes, min(num_classes, len(available_classes)))
        
        print(f"🎯 选择了 {len(selected_classes)} 个类别: {selected_classes}")
        
        # 为每个选中的类别生成掩码
        for selected_class in selected_classes:
            try:
                class_mask = self._generate_mask_for_single_class(
                    semantic_np, selected_class, min_pixels, allow_small_regions
                )
                final_mask = np.maximum(final_mask, class_mask)  # 合并掩码
            except Exception as e:
                print(f"⚠️ 为类别 {selected_class} 生成掩码失败: {e}")
                continue
        
        # 如果最终掩码为空，生成一个随机小区域掩码
        if np.sum(final_mask) == 0:
            print("⚠️ 所有类别都生成掩码失败，创建随机小区域掩码")
            final_mask = self._generate_random_small_mask(semantic_np.shape)
        
        # 构造掩码 tensor
        mask_tensor = torch.from_numpy(final_mask).unsqueeze(0)  # [1, H, W]
        
        mask_pixel_count = torch.sum(mask_tensor > 0).item()
        print(f"✅ 最终掩码包含 {mask_pixel_count} 个像素")
        
        return mask_tensor

    def _generate_mask_for_single_class(self, semantic_np, selected_class, min_pixels, allow_small_regions):
        """为单个类别生成掩码"""
        # 提取该类别的二值掩码
        class_mask = (semantic_np == selected_class).astype(np.uint8)
        
        # 找出该类别中的所有连通区域
        labeled_mask, num_features = label(class_mask)
        
        if num_features == 0:
            raise ValueError(f"类别 {selected_class} 没有连通区域")
        
        # 收集连通区域
        valid_regions = []
        small_regions = []
        
        for region_id in range(1, num_features + 1):
            region_mask = (labeled_mask == region_id)
            region_size = region_mask.sum()
            
            if region_size >= min_pixels:
                valid_regions.append((region_mask, region_size))
            elif allow_small_regions:
                small_regions.append((region_mask, region_size))
        
        # 选择区域的策略
        if valid_regions:
            # 优先选择大区域，但也给小区域一些机会
            if random.random() < 0.8 or not small_regions:
                # 80% 概率选择大区域
                selected_regions = valid_regions
            else:
                # 20% 概率选择小区域
                selected_regions = small_regions
        elif small_regions:
            selected_regions = small_regions
        else:
            raise ValueError(f"类别 {selected_class} 没有可用的区域")
        
        # 决定选择多少个区域
        if len(selected_regions) == 1:
            chosen_regions = selected_regions
        else:
            # 随机选择1-3个区域
            num_regions = random.randint(1, min(3, len(selected_regions)))
            # 按大小排序，优先选择较大的区域
            selected_regions.sort(key=lambda x: x[1], reverse=True)
            chosen_regions = selected_regions[:num_regions]
        
        # 合并选中的区域
        final_class_mask = np.zeros_like(semantic_np, dtype=np.float32)
        for region_mask, _ in chosen_regions:
            final_class_mask = np.maximum(final_class_mask, region_mask.astype(np.float32))
        
        return final_class_mask

    def _generate_random_small_mask(self, shape):
        """生成一个随机的小区域掩码作为后备方案"""
        mask = np.zeros(shape, dtype=np.float32)
        
        # 随机选择一个小矩形区域
        h, w = shape
        size = random.randint(10, 50)  # 小区域大小
        
        y = random.randint(0, max(1, h - size))
        x = random.randint(0, max(1, w - size))
        
        actual_h = min(size, h - y)
        actual_w = min(size, w - x)
        
        mask[y:y+actual_h, x:x+actual_w] = 1.0
        
        return mask

    def _setup_transforms(self):
        """设置图像变换"""
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 归一化到[-1, 1]
        ])
    
    def __len__(self):
        return len(self.available_images)
    
    def __getitem__(self, idx):
        """获取单个样本 - 确保返回正确的格式"""
        pair = self.available_images[idx]
        
        try:
            # 如果是虚拟数据
            if pair.get('is_dummy', False):
                # 创建虚拟张量
                dummy_tensor = torch.randn(3, self.image_size, self.image_size)
                dummy_tensor = torch.tanh(dummy_tensor)  # 限制到[-1, 1]
                
                return {
                    'images': dummy_tensor,
                    'control_images': dummy_tensor * 0.5,  # 稍微不同的控制图像
                    'prompts': f"Dummy remote sensing image {pair['base_id']}",
                    'img_id': pair['base_id']
                }
            
            # 构建完整路径
            image_path = os.path.join(self.data_root, self.images_dir, pair['image_file'])
            semantic_path = os.path.join(self.data_root, self.semantic_maps_dir, pair['semantic_file'])
            
            # 读取图像
            if image_path.lower().endswith(('.tif', '.tiff')):
                try:
                    image = read_tif_image(image_path, normalize=False)
                    if len(image.shape) == 3 and image.shape[0] == 3:  # CHW
                        image = image.permute(1, 2, 0)  # 转换为HWC
                    image_pil = Image.fromarray((image.numpy() * 255).astype('uint8'))
                except:
                    # 如果读取TIF失败，创建虚拟图像
                    image_pil = Image.new('RGB', (self.image_size, self.image_size), (128, 128, 128))
            else:
                try:
                    image_pil = Image.open(image_path).convert('RGB')
                except:
                    image_pil = Image.new('RGB', (self.image_size, self.image_size), (128, 128, 128))
            
            # 读取语义图
            if semantic_path.lower().endswith(('.tif', '.tiff')):
                try:
                    semantic = read_tif_image(semantic_path, normalize=False)
                    if len(semantic.shape) == 3 and semantic.shape[0] == 3:  # CHW
                        semantic = semantic.permute(1, 2, 0)  # 转换为HWC
                    semantic_pil = Image.fromarray((semantic.numpy() * 255).astype('uint8'))
                except:
                    # 如果读取TIF失败，创建虚拟图像
                    semantic_pil = Image.new('RGB', (self.image_size, self.image_size), (64, 64, 64))
            else:
                try:
                    semantic_pil = Image.open(semantic_path).convert('RGB')
                except:
                    semantic_pil = Image.new('RGB', (self.image_size, self.image_size), (64, 64, 64))
            
            # 应用变换
            image_tensor = self.transform(image_pil)
            semantic_tensor = self.transform(semantic_pil)
            
            # 获取prompt
            prompt = self.prompts_dict.get(pair['prompt_id'], "A remote sensing image")
            try:
                mask_tensor = self.generate_random_mask_from_semantic(semantic_tensor)
            except Exception as e:
                print(f"⚠️ 生成掩码失败: {e}")
                mask_tensor = torch.zeros_like(semantic_tensor[:1])  # 默认空掩码

            # 确保返回字典格式
            sample = {
                'images': image_tensor,
                'control_images': semantic_tensor,
                'masks': mask_tensor,
                'prompts': prompt,
                'img_id': pair['base_id']
            }
            
            return sample
            
        except Exception as e:
            print(f"警告: 加载样本时出错 {pair}: {e}")
            # 返回一个默认的样本以避免训练中断
            dummy_tensor = torch.zeros(3, self.image_size, self.image_size)
            return {
                'images': dummy_tensor,
                'control_images': dummy_tensor,
                'prompts': "default prompt",
                'img_id': pair['base_id']
            }


# 为了兼容性，也保留原来的类名作为别名
RemoteSensingDataset = RemoteSensingControlDataset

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
from .flair_dataset_1 import Flair_dataset
from .openearthmap_dataset import OpenEarthMapControlDataset
from .Vaihingen_dataset import Vaihingen_dataset
import torch.nn.functional as F
import torch
from torch.utils.data import DataLoader
from torch.utils.data import ConcatDataset
from .postdam_dataset import postdam_dataset
from .gid_dataset import gid_dataset
from .skysa_dataset import skysa_dataset
from .xBD_dataset import xBD_dataset
def create_dataloader(data_config, training_config):
    """创建数据加载器"""
    datasets = []
    dataset_names = []
    if data_config.get('use_openearthmap', False):
        try:
            dataset_oe = OpenEarthMapControlDataset(data_config, training_config)
            datasets.append(dataset_oe)
            dataset_names.append("OpenEarthMap")
            print(f"✅ 已加载 OpenEarthMap 数据集，样本数: {len(dataset_oe)}")
        except Exception as e:
            print(f"❌ 加载 OpenEarthMap 数据集失败: {e}")

    if data_config.get('use_flair', False):
        try:
            dataset_flair = Flair_dataset(data_config, training_config)
            datasets.append(dataset_flair)
            dataset_names.append("FLAIR")
            print(f"✅ 已加载 FLAIR 数据集，样本数: {len(dataset_flair)}")
        except Exception as e:
            print(f"❌ 加载 FLAIR 数据集失败: {e}")

    if data_config.get('use_vaihingen', False):
        try:
            dataset_vaihingen = Vaihingen_dataset(data_config, training_config)
            datasets.append(dataset_vaihingen)
            dataset_names.append("Vaihingen")
            print(f"✅ 已加载 Vaihingen 数据集，样本数: {len(dataset_vaihingen)}")
        except Exception as e:
            print(f"❌ 加载 Vaihingen 数据集失败: {e}")

    if data_config.get('use_postdam', False):
        try:
            dataset_postdam = postdam_dataset(data_config, training_config)
            datasets.append(dataset_postdam)
            dataset_names.append("Postdam")
            print(f"✅ 已加载 Postdam 数据集，样本数: {len(dataset_postdam)}")
        except Exception as e:
            print(f"❌ 加载 Postdam 数据集失败: {e}")

    if data_config.get('use_gid', False):
        try:
            dataset_gid = gid_dataset(data_config, training_config)
            datasets.append(dataset_gid)
            dataset_names.append("GID")
            print(f"✅ 已加载 GID 数据集，样本数: {len(dataset_gid)}")
        except Exception as e:
            print(f"❌ 加载 GID 数据集失败: {e}")

    if data_config.get('use_skysa', False):
        try:
            dataset_skysa = skysa_dataset(data_config, training_config)
            datasets.append(dataset_skysa)
            dataset_names.append("SkySat")
            print(f"✅ 已加载 SkySat 数据集，样本数: {len(dataset_skysa)}")
        except Exception as e:
            print(f"❌ 加载 SkySat 数据集失败: {e}")
    if data_config.get('use_xbd', False):
        try:
            # 假设你的 xBD_dataset 类接收相同的参数
            dataset_xbd = xBD_dataset(data_config)
            datasets.append(dataset_xbd)
            dataset_names.append("xBD")
            print(f"✅ 已加载 xBD 数据集，样本数: {len(dataset_xbd)}")
        except Exception as e:
            print(f"❌ 加载 xBD 数据集失败: {e}")
    concat_ds = ConcatDataset(datasets)
    def openearthmap_collate_fn(batch):
        target_h, target_w = 512, 512
        def resize_tensor(tensor, target_h, target_w, mode='bilinear'):
            """将tensor resize到目标尺寸"""
            if tensor.dim() == 3:  # [C, H, W]
                # 确保是三通道
                if tensor.shape[0] == 1:  # 单通道转三通道
                    tensor = tensor.repeat(3, 1, 1)
                elif tensor.shape[0] != 3:
                    print(f"⚠️ 警告: 发现 {tensor.shape[0]} 通道图像，转换为3通道")
                    if tensor.shape[0] > 3:
                        tensor = tensor[:3]  # 取前3通道
                    else:
                        # 补齐到3通道
                        tensor = torch.cat([tensor] * (3 // tensor.shape[0] + 1), dim=0)[:3]
                tensor = tensor.unsqueeze(0)  # [1, C, H, W]
                if mode == 'nearest':
                    tensor = F.interpolate(tensor, size=(target_h, target_w), mode='nearest')
                else:
                    tensor = F.interpolate(tensor, size=(target_h, target_w), mode='bilinear', align_corners=False)
                tensor = tensor.squeeze(0)  # [C, H, W]
                
            elif tensor.dim() == 2:  # [H, W] for masks
                tensor = tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                tensor = F.interpolate(tensor, size=(target_h, target_w), mode='nearest')
                tensor = tensor.squeeze(0).squeeze(0)  # [H, W]
            return tensor
        processed_batch = []
        for i, item in enumerate(batch):
            try:
                processed_item = {}
                original_images = item['images']
                # processed_item['images'] = resize_tensor(original_images, target_h, target_w, mode='bilinear')
                processed_item['images'] = original_images  # 保持原始图像
                original_control = item['control_images']
                # processed_item['control_images'] = resize_tensor(original_control, target_h, target_w, mode='bilinear')
                processed_item['control_images'] = original_control  # 保持原始控制图像
                original_masks = item['masks']
                # processed_item['masks'] = resize_tensor(original_masks, target_h, target_w, mode='nearest')
                processed_item['masks'] = original_masks  # 保持原始掩码
                processed_item['prompts'] = item['prompts']
                processed_item['img_id'] = item['img_id']
                processed_item['class_analysis'] = item.get('class_analysis', {})
                processed_item['clip_embeddings'] = item.get('clip_embeddings', None)
                processed_batch.append(processed_item)
            except Exception as e:
                print(f"❌ 处理batch中第{i}个item时出错: {e}")
                print(f"  原始images shape: {item['images'].shape}")
                print(f"  原始control_images shape: {item['control_images'].shape}")
                print(f"  原始masks shape: {item['masks'].shape}")
                raise e
        try:
            images = torch.stack([item['images'] for item in processed_batch])
            control_images = torch.stack([item['control_images'] for item in processed_batch])
            masks = torch.stack([item['masks'] for item in processed_batch])
            clip_embeddings_list = [item['clip_embeddings'] for item in processed_batch]
            if None in clip_embeddings_list:
                print("❌ 发现 clip_embeddings 为 None 的样本！")
                clip_embeddings_list = [x if x is not None else torch.zeros(512) for x in clip_embeddings_list]
            clip_embeddings = torch.stack(clip_embeddings_list)
            prompts = [item['prompts'] for item in processed_batch]
            img_ids = [item['img_id'] for item in processed_batch]
            return {
                'images': images,
                'control_images': control_images,
                'masks': masks,
                'prompts': prompts,
                'img_ids': img_ids,
                'clip_embeddings': clip_embeddings
            }
            
        except Exception as e:
            print(f"❌ Stack tensors时出错: {e}")
            # 打印调试信息
            for i, item in enumerate(processed_batch):
                print(f"Item {i}:")
                print(f"  images: {item['images'].shape}")
                print(f"  control_images: {item['control_images'].shape}")
                print(f"  masks: {item['masks'].shape}")
            raise e
        
    dataloader = DataLoader(
        concat_ds,
        batch_size=training_config.get('batch_size', 4),
        shuffle=training_config.get('shuffle', True),
        num_workers=training_config.get('num_workers', 4),
        pin_memory=training_config.get('pin_memory', True),
        drop_last=training_config.get('drop_last', True),
        collate_fn=openearthmap_collate_fn
    )
    

    
    return dataloader, concat_ds



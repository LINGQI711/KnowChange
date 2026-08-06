#  generate_colorful_single.py
import argparse
from pathlib import Path
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn.functional as F
from diffusers import StableDiffusionInpaintPipeline, ControlNetModel
import glob
import rasterio
import pandas as pd
import numpy as np
import geopandas as gpd
import json
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage.measurements import label as connexLabel
from diffusers import StableDiffusionInpaintPipeline, StableDiffusionControlNetInpaintPipeline
from diffusers import AutoencoderKL
from transformers import CLIPTextModel
from transformers import CLIPTokenizer
from diffusers import UNet2DConditionModel
from diffusers import ControlNetModel,DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor
from typing import Union, Dict
import datetime
from safetensors.torch import load_file
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
import os
from matplotlib.patches import Patch
from PIL import Image
from collections import defaultdict
import cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm
from scipy.ndimage import label as connexLabel
import random
DEFAULT_CLASS_INFO = {
    0: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'},
    1: {'name': 'Bareland', 'color': [128, 0, 0], 'hex': '#800000'},
    2: {'name': 'Rangeland', 'color': [0, 255, 36], 'hex': '#00FF24'},
    3: {'name': 'Developedspace', 'color': [148, 148, 148], 'hex': '#949494'},
    4: {'name': 'Road', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
    5: {'name': 'Tree', 'color': [34, 97, 38], 'hex': '#226126'},
    6: {'name': 'Water', 'color': [0, 69, 255], 'hex': '#0045FF'},
    7: {'name': 'Agricultureland', 'color': [75, 181, 73], 'hex': '#4BB549'},
    8: {'name': 'Building', 'color': [222, 31, 7], 'hex': '#DE1F07'},
    9: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'}
}

class_names = {
        1: 'Building',
        2: 'Pervious Surface', 
        3: 'Impervious Surface',
        4: 'Bare Soil',
        5: 'Water',
        6: 'Coniferous',
        7: 'Deciduous', 
        8: 'Brushwood',
        9: 'Vineyard',
        10: 'Herbaceous Vegetation',
        11: 'Agricultural Land',
        12: 'Plowed Land',
        13: 'Swimming Pool',
        14: 'Snow',
        15: 'Clear Cut',
        16: 'Mixed',
        17: 'Ligneous',
        18: 'Greenhouse',
        19: 'Other'
    }
lut_colors_flair = {
        1   : '#db0e9a',  # building - 紫红色
        2   : '#938e7b',  # pervious surface - 灰褐色
        3   : '#f80c00',  # impervious surface - 红色
        4   : '#a97101',  # bare soil - 棕色
        5   : '#1553ae',  # water - 蓝色
        6   : '#194a26',  # coniferous - 深绿色
        7   : '#46e483',  # deciduous - 浅绿色
        8   : '#f3a60d',  # brushwood - 橙色
        9   : '#660082',  # vineyard - 深紫色
        10  : '#55ff00',  # herbaceous vegetation - 亮绿色
        11  : '#fff30d',  # agricultural land - 黄色
        12  : '#e4df7c',  # plowed land - 浅黄色
        13  : '#3de6eb',  # swimming_pool - 青色
        14  : '#ffffff',  # snow - 白色
        15  : '#8ab3a0',  # clear cut - 灰绿色
        16  : '#6b714f',  # mixed - 橄榄色
        17  : '#c5dc42',  # ligneous - 黄绿色
        18  : '#9999ff',  # greenhouse - 浅蓝色
        19  : '#000000'   # other - 黑色
}

class_names_openearthmap = {
    1: 'Bareland',
    2: 'Rangeland', 
    3: 'Developedspace',
    4: 'Road',
    5: 'Tree',
    6: 'Water',
    7: 'Agricultureland',
    8: 'Building',
    9: 'Unknown'
}

lut_colors_openearthmap = {
    1: '#800000',  # Bareland - 深红色
    2: '#00FF24',  # Rangeland - 绿色                                       MMM
    3: '#949494',  # Developedspace - 灰色
    4: '#FFFFFF',  # Road - 白色
    5: '#226126',  # Tree - 深绿色
    6: '#0045FF',  # Water - 蓝色
    7: '#4BB549',  # Agricultureland - 浅绿色
    8: '#DE1F07',  # Building - 红色
    9: '#000000'   # Unknown - 黑色
}



def create_color_legend(lut_colors, save_dir):
    """
    创建颜色映射图例
    """
    def hex_to_rgb_norm(hex_color):
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))
    
    # 类别名称映射
    global class_names 
    
    fig, ax = plt.subplots(figsize=(10, 12))
    
    y_pos = 0
    for class_id in sorted(lut_colors.keys()):
        color = hex_to_rgb_norm(lut_colors[class_id])
        class_name = class_names.get(class_id, f'Class {class_id}')
        
        # 绘制颜色块
        rect = plt.Rectangle((0, y_pos), 1, 0.8, facecolor=color, edgecolor='black', linewidth=0.5)
        ax.add_patch(rect)
        
        # 添加文本标签
        ax.text(1.1, y_pos + 0.4, f'{class_id}: {class_name}', 
                va='center', ha='left', fontsize=10)
        ax.text(0.5, y_pos + 0.4, str(class_id), 
                va='center', ha='center', fontsize=8, fontweight='bold', color='white')
        
        y_pos += 1
    
    ax.set_xlim(0, 6)
    ax.set_ylim(0, len(lut_colors))
    ax.set_title('Semantic Class Color Legend', fontsize=14, fontweight='bold', pad=20)
    ax.axis('off')
    
    legend_path = os.path.join(save_dir, f"color_legend.png")
    plt.tight_layout()
    plt.savefig(legend_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return legend_path

def print_semantic_change_stats(original_semantic, modified_semantic, mask, lut_colors):
    """
    打印语义变化的详细统计信息
    """
    print("\n" + "="*50)
    print("           语义标签变化统计")
    print("="*50)
    
    # 处理输入格式
    if len(original_semantic.shape) == 3:
        orig_map = original_semantic[0]
        mod_map = modified_semantic[0]
    else:
        orig_map = original_semantic
        mod_map = modified_semantic
    
    if len(mask.shape) == 3:
        mask_2d = mask[0]
    else:
        mask_2d = mask
    
    # 类别名称映射
    class_names = {
        1: 'Building', 2: 'Pervious Surface', 3: 'Impervious Surface',
        4: 'Bare Soil', 5: 'Water', 6: 'Coniferous', 7: 'Deciduous', 
        8: 'Brushwood', 9: 'Vineyard', 10: 'Herbaceous Vegetation',
        11: 'Agricultural Land', 12: 'Plowed Land', 13: 'Swimming Pool',
        14: 'Snow', 15: 'Clear Cut', 16: 'Mixed', 17: 'Ligneous',
        18: 'Greenhouse', 19: 'Other'
    }
    
    # 全图统计
    total_pixels = orig_map.size
    mask_pixels = np.sum(mask_2d > 0)
    
    print(f"图像总像素数: {total_pixels:,}")
    print(f"掩码覆盖像素数: {mask_pixels:,} ({mask_pixels/total_pixels*100:.2f}%)")
    print("-" * 50)
    
    # 掩码区域内的变化统计
    if mask_pixels > 0:
        mask_bool = mask_2d.astype(bool)
        orig_masked = orig_map[mask_bool]
        mod_masked = mod_map[mask_bool]
        
        # 原始类别分布
        orig_unique, orig_counts = np.unique(orig_masked, return_counts=True)
        print("掩码区域内原始类别分布:")
        for cls, count in zip(orig_unique, orig_counts):
            cls_name = class_names.get(cls, f'Unknown({cls})')
            percentage = count / mask_pixels * 100
            print(f"  {cls:2d} - {cls_name:<20}: {count:6,} 像素 ({percentage:5.1f}%)")
        
        print("-" * 50)
        
        # 修改后类别分布
        mod_unique, mod_counts = np.unique(mod_masked, return_counts=True)
        print("掩码区域内修改后类别分布:")
        for cls, count in zip(mod_unique, mod_counts):
            cls_name = class_names.get(cls, f'Unknown({cls})')
            percentage = count / mask_pixels * 100
            print(f"  {cls:2d} - {cls_name:<20}: {count:6,} 像素 ({percentage:5.1f}%)")
        
        print("-" * 50)
        
        # 变化分析
        changed_pixels = np.sum(orig_masked != mod_masked)
        unchanged_pixels = mask_pixels - changed_pixels
        
        print("变化统计:")
        print(f"  变化像素数: {changed_pixels:,} ({changed_pixels/mask_pixels*100:.1f}%)")
        print(f"  未变化像素数: {unchanged_pixels:,} ({unchanged_pixels/mask_pixels*100:.1f}%)")
        
        # 具体的类别转换
        if changed_pixels > 0:
            print("\n类别转换详情:")
            change_mask = orig_masked != mod_masked
            orig_changed = orig_masked[change_mask]
            mod_changed = mod_masked[change_mask]
            
            # 统计每种转换
            transitions = {}
            for orig_cls, mod_cls in zip(orig_changed, mod_changed):
                key = (orig_cls, mod_cls)
                transitions[key] = transitions.get(key, 0) + 1
            
            # 按转换数量排序显示
            sorted_transitions = sorted(transitions.items(), key=lambda x: x[1], reverse=True)
            for (orig_cls, mod_cls), count in sorted_transitions:
                orig_name = class_names.get(orig_cls, f'Unknown({orig_cls})')
                mod_name = class_names.get(mod_cls, f'Unknown({mod_cls})')
                percentage = count / changed_pixels * 100
                print(f"  {orig_cls:2d}→{mod_cls:2d} ({orig_name} → {mod_name}): {count:,} 像素 ({percentage:.1f}%)")
    
    print("="*50)
def save_results(result, save_dir,  save_semantic_comparison=True, lut_colors=None, show_stats=True,class_info = None):
    """
    保存处理结果，可选择是否保存语义图RGB对比
    
    Args:
        result: process_single_image_geographic函数的返回结果
        save_dir: 保存目录
        original_img_path: 原始图片路径
        image_id: 图像ID，如果为None则从文件名提取
        save_semantic_comparison: 是否保存语义图对比
        lut_colors: 颜色映射字典
        show_stats: 是否显示统计信息
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    modified_semantic = result['modified_semantic']
    image_id = result['image_id']
    generated_img = result['generated_image']
    original_img = result['original_image']
    mask = result['mask']
    transform = result.get('transform')
    crs = result.get('crs')
    gen_path = os.path.join(save_dir, f"{image_id}_generated_full.tif")
    save_image_as_tif(generated_img, gen_path, transform, crs)
    print(f"生成图片已保存: {gen_path}")
    
    orig_path = os.path.join(save_dir, f"{image_id}_original.tif")
    save_image_as_tif(original_img, orig_path, transform, crs)
    print(f"原始图片已保存: {orig_path}")
    convert_tif_to_png_for_display(orig_path,save_dir)
    convert_tif_to_png_for_display(gen_path,save_dir)
    mask_path = os.path.join(save_dir, f"{image_id}_mask_full.tif")
    save_image_as_tif(mask, mask_path, transform, crs)
    print(f"掩码已保存: {mask_path}")
    # generated_msk_path = os.path.join(save_dir, "MSK", f"{image_id}.tif")
    # generated_lbl_path = os.path.join(save_dir, "LBL", f"{image_id}_semantic_raw.png")
    # with rasterio.open(
    #     generated_msk_path,
    #     'w',
    #     driver='GTiff',
    #     height=modified_semantic.shape[1],
    #     width=modified_semantic.shape[2],
    #     count=1,
    #     dtype=modified_semantic.dtype,
    #     crs=crs,
    #     transform=transform,
    #     compress='lzw'
    # ) as dst:
    #     dst.write(modified_semantic[0], 1)  # 写入第一个通道
    
    # print(f"✅ 已保存生成图像的MSK标签图: {generated_msk_path}")
    # semantic_gray = modified_semantic[0].astype(np.uint8)
    # cv2.imwrite(generated_lbl_path, semantic_gray)
    saved_paths = {
        'generated': gen_path,
        'original': orig_path,
        'mask': mask_path,
    }
    
    # 如果需要保存语义图对比
    if save_semantic_comparison and 'original_semantic' in result and 'modified_semantic' in result:
        # 使用默认颜色映射
        if lut_colors is None:
            if class_info is None:
                lut_colors = {
                    1   : '#db0e9a',  # building - 紫红色
                    2   : '#938e7b',  # pervious surface - 灰褐色
                    3   : '#f80c00',  # impervious surface - 红色
                    4   : '#a97101',  # bare soil - 棕色
                    5   : '#1553ae',  # water - 蓝色
                    6   : '#194a26',  # coniferous - 深绿色
                    7   : '#46e483',  # deciduous - 浅绿色
                    8   : '#f3a60d',  # brushwood - 橙色
                    9   : '#660082',  # vineyard - 深紫色
                    10  : '#55ff00',  # herbaceous vegetation - 亮绿色
                    11  : '#fff30d',  # agricultural land - 黄色
                    12  : '#e4df7c',  # plowed land - 浅黄色
                    13  : '#3de6eb',  # swimming_pool - 青色
                    14  : '#ffffff',  # snow - 白色
                    15  : '#8ab3a0',  # clear cut - 灰绿色
                    16  : '#6b714f',  # mixed - 橄榄色
                    17  : '#c5dc42',  # ligneous - 黄绿色
                    18  : '#9999ff',  # greenhouse - 浅蓝色
                    19  : '#000000'   # other - 黑色
                }
            else:
                lut_colors = {k: v['hex'] for k, v in class_info.items()}
        
        print("=== 开始生成语义图RGB对比 ===")
        
        original_semantic = result['original_semantic']
        modified_semantic = result['modified_semantic']
        
        # 转换为RGB (返回格式为 (3, H, W)，归一化到[0,1])
        original_rgb = semantic_to_rgb(original_semantic, lut_colors, normalize=True)
        modified_rgb = semantic_to_rgb(modified_semantic, lut_colors, normalize=True)
        
        # 转换为 (H, W, 3) 格式用于保存和显示
        if isinstance(original_rgb, torch.Tensor):
            original_rgb_hwc = original_rgb.cpu().numpy().transpose(1, 2, 0)
            modified_rgb_hwc = modified_rgb.cpu().numpy().transpose(1, 2, 0)
        else:
            original_rgb_hwc = original_rgb.transpose(1, 2, 0)
            modified_rgb_hwc = modified_rgb.transpose(1, 2, 0)
        
        # 确保掩码是2D的
        display_mask = mask[0] if len(mask.shape) == 3 and mask.shape[0] == 1 else mask
        


        original_semantic_path = os.path.join(save_dir, f"{image_id}_original_semantic.png")
        modified_semantic_path = os.path.join(save_dir, f"{image_id}_modified_semantic.png")
        mask_semantic_path = os.path.join(save_dir, f"{image_id}_mask_semantic.png")
        
        plt.imsave(original_semantic_path, original_rgb_hwc)
        plt.imsave(modified_semantic_path, modified_rgb_hwc)
        plt.imsave(mask_semantic_path, display_mask, cmap='gray')
        
        # 创建详细的对比图
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Semantic Label Comparison - {image_id}', fontsize=16, fontweight='bold')
        
        # 第一行：原始图像、修改图像、掩码
        axes[0, 0].imshow(original_rgb_hwc)
        axes[0, 0].set_title('Original Semantic Map', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(modified_rgb_hwc)
        axes[0, 1].set_title('Modified Semantic Map', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(display_mask, cmap='gray')
        axes[0, 2].set_title('Applied Mask', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        # 第二行：差异分析
        # 计算像素级差异
        diff_map = np.any(np.abs(original_rgb_hwc - modified_rgb_hwc) > 0.01, axis=2)
        axes[1, 0].imshow(diff_map, cmap='Reds')
        axes[1, 0].set_title('Pixel-level Differences', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        
        # 原始图像 + 掩码叠加
        overlay_original = original_rgb_hwc.copy()
        mask_overlay = np.stack([display_mask, display_mask, display_mask], axis=2)
        # 红色叠加表示掩码区域
        overlay_original = np.where(mask_overlay > 0.5, 
                                  overlay_original * 0.7 + np.array([1.0, 0.0, 0.0]) * 0.3, 
                                  overlay_original)
        axes[1, 1].imshow(np.clip(overlay_original, 0, 1))
        axes[1, 1].set_title('Original + Mask (Red)', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        # 修改图像 + 掩码叠加
        overlay_modified = modified_rgb_hwc.copy()
        # 绿色叠加表示掩码区域
        overlay_modified = np.where(mask_overlay > 0.5, 
                                   overlay_modified * 0.7 + np.array([0.0, 1.0, 0.0]) * 0.3, 
                                   overlay_modified)
        axes[1, 2].imshow(np.clip(overlay_modified, 0, 1))
        axes[1, 2].set_title('Modified + Mask (Green)', fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')
        
        # 保存对比图
        comparison_path = os.path.join(save_dir, f"{image_id}_comparison.png")
        plt.tight_layout()
        plt.savefig(comparison_path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        
        # 统计信息
        if show_stats:
            print_semantic_change_stats(original_semantic, modified_semantic, mask, lut_colors)
        
        # 创建颜色图例
        legend_path = create_color_legend(lut_colors, save_dir)
        
        print(f"✓ 语义图RGB对比已保存:")
        print(f"  - 原始语义图: {original_semantic_path}")
        print(f"  - 修改语义图: {modified_semantic_path}")
        print(f"  - 掩码图: {mask_semantic_path}")
        print(f"  - 对比图: {comparison_path}")
        print(f"  - 颜色图例: {legend_path}")
        
        # 添加语义对比结果到返回字典
        saved_paths.update({
            'original_semantic': original_semantic_path,
            'modified_semantic': modified_semantic_path,
            'mask_semantic': mask_semantic_path,
            'comparison': comparison_path,
            'legend': legend_path
        })
    
    return saved_paths
# def save_results(
#     result,
#     save_dir,
#     save_semantic_comparison=True,
#     lut_colors=None,
#     show_stats=True,
#     class_info=None
# ):
#     """
#     保存处理结果到结构化目录，并生成类别映射 JSON。
    
#     目录结构:
#     save_dir/
#     ├── images/
#     │   ├── original/          # 原始图像
#     │   └── generated/         # 生成图像
#     ├── labels/
#     │   └── semantic/
#     │       ├── original/      # 原始语义图
#     │       └── modified/      # 修改后语义图
#     ├── masks/                 # 掩码
#     ├── metadata/              # class_mapping.json
#     └── (可选) comparison/     # 对比图（若启用）
#     """
#     # --- 1. 创建所有子目录 ---
#     dirs = {
#             'orig_img': os.path.join(save_dir, 'images', 'original'),
#             'gen_img': os.path.join(save_dir, 'images', 'generated'),
#             'lbl_orig': os.path.join(save_dir, 'labels', 'semantic_original'),
#             'lbl_mod': os.path.join(save_dir, 'labels', 'semantic_modified'),
#             'lbl_mask': os.path.join(save_dir, 'labels', 'masks'),
#             'meta': os.path.join(save_dir, 'metadata'),
#             'preview': os.path.join(save_dir, 'preview'),  # 👀 专门给人看的
#             'visualization': os.path.join(save_dir, 'visualization'),
#         }
#     if save_semantic_comparison:
#         dirs['comp_dir'] = os.path.join(save_dir, 'comparison')
    
#     for d in dirs.values():
#         os.makedirs(d, exist_ok=True)
#     image_id = result['image_id']
#     generated_img = result['generated_image']
#     original_img = result['original_image']
#     mask = result['mask']
#     modified_semantic = result['modified_semantic']
#     transform = result.get('transform')
#     crs = result.get('crs')
#     sem_orig = result.get('original_semantic')
#     sem_mod = result['modified_semantic']
#     orig_img_tif = os.path.join(dirs['orig_img'], f"{image_id}.tif")
#     gen_img_tif = os.path.join(dirs['gen_img'], f"{image_id}.tif")
#     save_image_as_tif(original_img, orig_img_tif, transform, crs)
#     save_image_as_tif(generated_img, gen_img_tif, transform, crs)
#     sem_orig_2d = sem_orig[0] if sem_orig is not None and sem_orig.ndim == 3 else sem_orig
#     sem_mod_2d = sem_mod[0] if sem_mod.ndim == 3 else sem_mod
#     mask_2d = mask[0] if mask.ndim == 3 else mask

#     # 原始语义 label（灰度）
#     if sem_orig_2d is not None:
#         cv2.imwrite(os.path.join(dirs['lbl_orig'], f"{image_id}.png"), sem_orig_2d.astype(np.uint8))
#         save_single_band_tif(sem_orig_2d, os.path.join(dirs['lbl_orig'], f"{image_id}.tif"), transform, crs)
    
#     # 修改后语义 label（灰度）
#     cv2.imwrite(os.path.join(dirs['lbl_mod'], f"{image_id}.png"), sem_mod_2d.astype(np.uint8))
#     save_single_band_tif(sem_mod_2d, os.path.join(dirs['lbl_mod'], f"{image_id}.tif"), transform, crs)
#     save_single_band_tif(mask_2d, os.path.join(dirs['lbl_mask'], f"{image_id}.tif"), transform, crs)

#     if lut_colors is None:
#         if class_info:
#             lut_colors = {k: v['hex'] for k, v in class_info.items()}
#         else:
#             lut_colors = { ... }  # 你的默认颜色

#     preview_paths = {}
#     if sem_orig_2d is not None:
#         orig_rgb = semantic_to_rgb(sem_orig_2d[None, ...], lut_colors, normalize=False)
#         orig_rgb_hwc = _to_hwc_uint8(orig_rgb)
#         orig_rgb_path = os.path.join(dirs['preview'], f"{image_id}_original_semantic_rgb.png")
#         cv2.imwrite(orig_rgb_path, cv2.cvtColor(orig_rgb_hwc, cv2.COLOR_RGB2BGR))
#         preview_paths['original_rgb'] = orig_rgb_path

#     mod_rgb = semantic_to_rgb(sem_mod_2d[None, ...], lut_colors, normalize=False)
#     mod_rgb_hwc = _to_hwc_uint8(mod_rgb)
#     mod_rgb_path = os.path.join(dirs['preview'], f"{image_id}_modified_semantic_rgb.png")
#     cv2.imwrite(mod_rgb_path, cv2.cvtColor(mod_rgb_hwc, cv2.COLOR_RGB2BGR))
#     preview_paths['modified_rgb'] = mod_rgb_path

#     # --- 4. 保存对比图到 preview/ ---
#     if save_semantic_comparison and sem_orig is not None:
#         # 注意：这里使用原始的 3D 形式输入 semantic_to_rgb（如 (1, H, W)）
#         original_semantic = sem_orig  # shape: (1, H, W) or (H, W)
#         modified_semantic = sem_mod    # shape: (1, H, W) or (H, W)

#         # 转换为RGB (返回格式为 (3, H, W)，归一化到[0,1])
#         original_rgb = semantic_to_rgb(original_semantic, lut_colors, normalize=True)
#         modified_rgb = semantic_to_rgb(modified_semantic, lut_colors, normalize=True)
        
#         # 转换为 (H, W, 3) 格式用于保存和显示
#         if isinstance(original_rgb, torch.Tensor):
#             original_rgb_hwc = original_rgb.cpu().numpy().transpose(1, 2, 0)
#             modified_rgb_hwc = modified_rgb.cpu().numpy().transpose(1, 2, 0)
#         else:
#             original_rgb_hwc = original_rgb.transpose(1, 2, 0)
#             modified_rgb_hwc = modified_rgb.transpose(1, 2, 0)
        
#         # 确保掩码是2D的
#         display_mask = mask[0] if len(mask.shape) == 3 and mask.shape[0] == 1 else mask

#         # 保存单独的语义图和掩码到 preview/
#         original_semantic_path = os.path.join(dirs['preview'], f"{image_id}_original_semantic.png")
#         modified_semantic_path = os.path.join(dirs['preview'], f"{image_id}_modified_semantic.png")
#         mask_semantic_path = os.path.join(dirs['preview'], f"{image_id}_mask_semantic.png")
        
#         plt.imsave(original_semantic_path, original_rgb_hwc)
#         plt.imsave(modified_semantic_path, modified_rgb_hwc)
#         plt.imsave(mask_semantic_path, display_mask, cmap='gray')
        
#         # 创建详细的对比图
#         fig, axes = plt.subplots(2, 3, figsize=(18, 12))
#         fig.suptitle(f'Semantic Label Comparison - {image_id}', fontsize=16, fontweight='bold')
        
#         # 第一行：原始图像、修改图像、掩码
#         axes[0, 0].imshow(original_rgb_hwc)
#         axes[0, 0].set_title('Original Semantic Map', fontsize=12, fontweight='bold')
#         axes[0, 0].axis('off')
        
#         axes[0, 1].imshow(modified_rgb_hwc)
#         axes[0, 1].set_title('Modified Semantic Map', fontsize=12, fontweight='bold')
#         axes[0, 1].axis('off')
        
#         axes[0, 2].imshow(display_mask, cmap='gray')
#         axes[0, 2].set_title('Applied Mask', fontsize=12, fontweight='bold')
#         axes[0, 2].axis('off')
        
#         # 第二行：差异分析
#         # 计算像素级差异（基于 RGB 差异，按你原逻辑）
#         diff_map = np.any(np.abs(original_rgb_hwc - modified_rgb_hwc) > 0.01, axis=2)
#         axes[1, 0].imshow(diff_map, cmap='Reds')
#         axes[1, 0].set_title('Pixel-level Differences', fontsize=12, fontweight='bold')
#         axes[1, 0].axis('off')
        
#         # 原始图像 + 掩码叠加
#         overlay_original = original_rgb_hwc.copy()
#         mask_overlay = np.stack([display_mask, display_mask, display_mask], axis=2)
#         # 红色叠加表示掩码区域
#         overlay_original = np.where(mask_overlay > 0.5, 
#                                   overlay_original * 0.7 + np.array([1.0, 0.0, 0.0]) * 0.3, 
#                                   overlay_original)
#         axes[1, 1].imshow(np.clip(overlay_original, 0, 1))
#         axes[1, 1].set_title('Original + Mask (Red)', fontsize=12, fontweight='bold')
#         axes[1, 1].axis('off')
        
#         # 修改图像 + 掩码叠加
#         overlay_modified = modified_rgb_hwc.copy()
#         # 绿色叠加表示掩码区域
#         overlay_modified = np.where(mask_overlay > 0.5, 
#                                    overlay_modified * 0.7 + np.array([0.0, 1.0, 0.0]) * 0.3, 
#                                    overlay_modified)
#         axes[1, 2].imshow(np.clip(overlay_modified, 0, 1))
#         axes[1, 2].set_title('Modified + Mask (Green)', fontsize=12, fontweight='bold')
#         axes[1, 2].axis('off')
        
#         # 保存对比图到 preview/
#         comparison_path = os.path.join(dirs['preview'], f"{image_id}_comparison.png")
#         plt.tight_layout()
#         plt.savefig(comparison_path, dpi=200, bbox_inches='tight', facecolor='white')
#         plt.close()
        
#         # 保存颜色图例（如果你有 create_color_legend 函数）
#         legend_path = create_color_legend(lut_colors, dirs['preview'])
        
#         # 更新 preview_paths
#         preview_paths.update({
#             'original_semantic': original_semantic_path,
#             'modified_semantic': modified_semantic_path,
#             'mask_semantic': mask_semantic_path,
#             'comparison': comparison_path,
#             'legend': legend_path
#         })

#     class_json = os.path.join(dirs['meta'], 'class_mapping.json')
#     color_json = os.path.join(dirs['meta'], 'color_mapping.json')

#     saved_paths = {
#         # labels（下游用）
#         'label_original': os.path.join(dirs['lbl_orig'], f"{image_id}.png") if sem_orig_2d is not None else None,
#         'label_modified': os.path.join(dirs['lbl_mod'], f"{image_id}.png"),
#         'mask': os.path.join(dirs['lbl_mask'], f"{image_id}.tif"),
#         'preview_original_rgb': preview_paths.get('original_rgb'),
#         'preview_modified_rgb': preview_paths.get('modified_rgb'),
#         'preview_comparison': preview_paths.get('comparison'),
#         'preview_legend': preview_paths.get('legend'),
#         'class_mapping_json': class_json,
#         'color_mapping_json': color_json,
#         'visualization': os.path.join(dirs['visualization'])
#     }

#     return saved_paths


# --- 辅助函数 ---
def save_single_band_tif(data, path, transform, crs):
    """保存单波段 GeoTIFF"""
    with rasterio.open(
        path, 'w',
        driver='GTiff',
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        compress='lzw'
    ) as dst:
        dst.write(data, 1)

def _to_hwc_uint8(rgb):
    """输入: (3, H, W) float [0,1] 或 torch.Tensor → 输出: (H, W, 3) uint8"""
    if isinstance(rgb, torch.Tensor):
        rgb = rgb.cpu().numpy()
    if rgb.ndim == 3 and rgb.shape[0] == 3:
        rgb = rgb.transpose(1, 2, 0)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
# 如果你还没有 convert_tif_to_png_for_display，这里提供一个安全版本
def convert_tif_to_png_for_display(tif_path, output_dir):
    """仅当图像是 3 通道 uint8/uint16 时转 PNG"""
    with rasterio.open(tif_path) as src:
        if src.count != 3:
            return  # 不处理非 RGB
        img = src.read([1,2,3])  # (3, H, W)
        img = np.transpose(img, (1, 2, 0))
        if img.dtype == np.uint16:
            img = (img / 256).astype(np.uint8)
        elif img.dtype != np.uint8:
            img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
        png_path = os.path.join(output_dir, os.path.splitext(os.path.basename(tif_path))[0] + '.png')
        cv2.imwrite(png_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def save_image_as_tif(image_array, save_path, transform=None, crs=None):
    """
    将numpy数组保存为TIF文件
    """
    # 处理数组格式
    if len(image_array.shape) == 3:
        if image_array.shape[2] <= 4:  # (H, W, C) 格式
            image_array = np.moveaxis(image_array, 2, 0)  # 转为 (C, H, W)
    elif len(image_array.shape) == 2:  # (H, W) 格式
        image_array = image_array[None, :, :]  # 转为 (1, H, W)
    
    # 转换数据类型
    if image_array.dtype != np.uint8:
        if image_array.max() <= 1.0:
            image_array = (image_array * 255).astype(np.uint8)
        else:
            image_array = image_array.astype(np.uint8)
    
    # 保存
    channels, height, width = image_array.shape
    with rasterio.open(
        save_path, 'w',
        driver='GTiff',
        height=height, width=width, count=channels,
        dtype=rasterio.uint8,
        crs=crs, transform=transform
    ) as dst:
        for i in range(channels):
            dst.write(image_array[i], i + 1)

def load_models(vae_path, text_encoder_path, tokenizer_path, unet_path, controlnet_path, scheduler_path, feature_extractor_path,device="cuda",allow_pickle = False , use_safetensors = False,safe_checker = False):
    """分别传入各组件路径的精简版模型加载函数"""
    from diffusers import (
        AutoencoderKL, 
        UNet2DConditionModel, 
        ControlNetModel,
        DDIMScheduler,
        StableDiffusionControlNetInpaintPipeline
    )
    from transformers import CLIPTextModel, CLIPTokenizer,CLIPImageProcessor
    
    # 加载各个组件
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32,allow_pickle=False,use_safetensors = use_safetensors,local_files_only=True).to(device)
    text_encoder = CLIPTextModel.from_pretrained(text_encoder_path, torch_dtype=torch.float32).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(tokenizer_path)
    unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=torch.float32).to(device)
    controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.float32).to(device)
    scheduler = DDIMScheduler.from_pretrained(scheduler_path)
    feature_extractor = CLIPImageProcessor.from_pretrained(feature_extractor_path)
    # 创建pipeline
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
    
    return pipe



def load_models_with_diffusers_lora(
    vae_path,
    text_encoder_path,
    tokenizer_path,
    unet_lora_path,
    controlnet_lora_path,
    scheduler_path,
    feature_extractor_path,
    controlnet_path,
    unet_path,
    device="cuda"
):
    # Step 1: 加载基础组件
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32)
    text_encoder = CLIPTextModel.from_pretrained(text_encoder_path, torch_dtype=torch.float32)
    tokenizer = CLIPTokenizer.from_pretrained(tokenizer_path)
    scheduler = DDIMScheduler.from_pretrained(scheduler_path)
    feature_extractor = CLIPImageProcessor.from_pretrained(feature_extractor_path)

    # Step 2: 加载 UNet 和 ControlNet 基础模型
    unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=torch.float32)
    controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.float32)
    def create_lora_config(model_type="unet"):
        if model_type == "unet":
            rank = 64
            alpha = 128
            target_modules = [
                "to_k", "to_q", "to_v", "to_out.0",
                "proj_in", "proj_out",
                "ff.net.0.proj", "ff.net.2"
            ]
        elif model_type == "controlnet":
            rank = 32
            alpha = 64
            target_modules = ["to_k", "to_q", "to_v", "to_out.0"]
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        return LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=0.1,
            bias="none"
        )

    def apply_lora_and_load_weights(model, lora_path, model_type="unet"):
        if not lora_path or not os.path.exists(lora_path):
            print(f"⚠️  LoRA路径不存在，跳过: {lora_path}")
            return model
            
        try:
            print(f"正在为{model_type}应用LoRA: {lora_path}")
            
            # 创建 LoRA 配置并注入到模型中
            config = create_lora_config(model_type)
            peft_model = get_peft_model(model, config)


            if lora_path.endswith(".safetensors"):
                state_dict = load_file(lora_path)
            else:
                state_dict = torch.load(lora_path, map_location="cpu")

            # 设置权重
            set_peft_model_state_dict(peft_model, state_dict, adapter_name="default")
            print(f"✅ 成功加载 {model_type} LoRA: {lora_path}")
            return peft_model
            
        except Exception as e:
            print(f"❌ LoRA加载失败 ({model_type}): {str(e)}")
            return model
    if unet_lora_path:
        unet = apply_lora_and_load_weights(unet, unet_lora_path, model_type="unet")
    # 确保 ControlNet 是单个模型，不是 MultiControlNet
    if hasattr(controlnet, 'nets'):
        controlnet = controlnet.nets[0]
    pipe = StableDiffusionControlNetInpaintPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        controlnet=controlnet,
        scheduler=scheduler,
        feature_extractor=feature_extractor,
        safety_checker=None,
        requires_safety_checker=False
    )

    pipe = pipe.to(device)
    return pipe



def generate_unique_filename(image_type, base_name=None, image_id=None):
    """
    生成具有区分度的图片文件名
    
    Args:
        image_type: 图像类型 ('generated', 'mask', 'overlay', 'input')
        base_name: 原始文件名（可选）
        image_id: 图像编号（可选）
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 图像类型前缀映射
    type_prefixes = {
        'input': 'INPUT',
        'generated': 'GEN',
        'mask': 'MASK', 
        'overlay': 'OVERLAY',
        'inpaint': 'INPAINT',
        'outpaint': 'OUTPAINT'
    }
    
    prefix = type_prefixes.get(image_type, 'IMG')
    
    # 构建文件名
    if image_id:
        filename = f"{prefix}_{image_id:04d}_{timestamp}"
    else:
        filename = f"{prefix}_{timestamp}"
    
    # 如果有原始文件名，提取其基础名称（不含扩展名）
    if base_name:
        base_without_ext = os.path.splitext(base_name)[0]
        filename += f"_{base_without_ext}"
        
    return filename

def semantic_to_rgb(semantic_map: Union[np.ndarray, torch.Tensor], 
                   lut_colors: Dict[int, str] = None,
                   normalize: bool = True) -> Union[np.ndarray, torch.Tensor]:
    """
    将语义标签图转换为RGB彩色图
    
    Args:
        semantic_map: 语义标签图，形状为 (H, W) 或 (1, H, W)
        lut_colors: 类别到颜色的映射字典
        normalize: 是否将RGB值归一化到[0,1]范围
    
    Returns:
        rgb_map: RGB彩色图，形状为 (3, H, W) 或 (H, W, 3)
    """
    
    # 默认颜色映射表
    if lut_colors is None:
        lut_colors = {
            1   : '#db0e9a',  # building - 紫红色
            2   : '#938e7b',  # pervious surface - 灰褐色
            3   : '#f80c00',  # impervious surface - 红色
            4   : '#a97101',  # bare soil - 棕色
            5   : '#1553ae',  # water - 蓝色
            6   : '#194a26',  # coniferous - 深绿色
            7   : '#46e483',  # deciduous - 浅绿色
            8   : '#f3a60d',  # brushwood - 橙色
            9   : '#660082',  # vineyard - 深紫色
            10  : '#55ff00',  # herbaceous vegetation - 亮绿色
            11  : '#fff30d',  # agricultural land - 黄色
            12  : '#e4df7c',  # plowed land - 浅黄色
            13  : '#3de6eb',  # swimming_pool - 青色
            14  : '#ffffff',  # snow - 白色
            15  : '#8ab3a0',  # clear cut - 灰绿色
            16  : '#6b714f',  # mixed - 橄榄色
            17  : '#c5dc42',  # ligneous - 黄绿色
            18  : '#9999ff',  # greenhouse - 浅蓝色
            19  : '#000000'   # other - 黑色
        }
    
    # 判断输入类型
    is_torch = isinstance(semantic_map, torch.Tensor)
    
    # 转换为numpy处理
    if is_torch:
        semantic_np = semantic_map.cpu().numpy()
    else:
        semantic_np = semantic_map.copy()
    
    # 处理形状：确保是 (H, W)
    if len(semantic_np.shape) == 3:
        if semantic_np.shape[0] == 1:
            semantic_np = semantic_np[0]  # (1, H, W) -> (H, W)
        else:
            raise ValueError(f"不支持的语义图形状: {semantic_np.shape}")
    elif len(semantic_np.shape) != 2:
        raise ValueError(f"语义图必须是2D或3D数组，当前形状: {semantic_np.shape}")
    
    height, width = semantic_np.shape
    
    # 创建RGB图像
    rgb_map = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 将十六进制颜色转换为RGB
    def hex_to_rgb(hex_color):
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    # 为每个类别分配颜色
    unique_classes = np.unique(semantic_np)
    print(f"语义图中的类别: {unique_classes}")
    
    for class_id in unique_classes:
        if class_id == 0:
            # 背景类设为黑色
            rgb_color = (0, 0, 0)
        elif class_id in lut_colors:
            rgb_color = hex_to_rgb(lut_colors[class_id])
        else:
            # 未知类别设为灰色
            rgb_color = (128, 128, 128)
            print(f"警告: 类别 {class_id} 不在颜色映射表中，使用灰色")
        
        # 应用颜色
        mask = (semantic_np == class_id)
        rgb_map[mask] = rgb_color
    
    # 转换为 (3, H, W) 格式
    rgb_map = np.moveaxis(rgb_map, 2, 0)  # (H, W, 3) -> (3, H, W)
    
    # 归一化到 [0, 1]
    if normalize:
        rgb_map = rgb_map.astype(np.float32) / 255.0
    
    # 转换回原始类型
    if is_torch:
        rgb_map = torch.from_numpy(rgb_map).to(semantic_map.device)
        if semantic_map.dtype != torch.uint8 and not normalize:
            rgb_map = rgb_map.to(semantic_map.dtype)
    
    return rgb_map


def create_targeted_semantic_mask(ctrl, source_class, target_class, min_area=100, max_area=10000, 
                                 replacement_ratio=1.0, select_mode='random',
                                 erosion_enabled=False, erosion_kernel_size=3, erosion_iterations=1):
    """
    创建针对性的语义类别掩码，将指定源类别的部分区域替换为目标类别
    
    Args:
        ctrl: 语义标签图 (C, H, W) 或 (H, W)
        source_class: 源类别ID（要被替换的类别）
        target_class: 目标类别ID（替换后的类别）
        min_area: 最小连通区域面积
        max_area: 最大连通区域面积
        replacement_ratio: 替换比例 (0.0-1.0)，1.0表示替换所有符合条件的区域
        select_mode: 区域选择模式 ('random', 'largest', 'smallest', 'all')
        erosion_enabled: 是否启用腐蚀操作
        erosion_kernel_size: 腐蚀核大小 (奇数，如3, 5, 7)
        erosion_iterations: 腐蚀迭代次数
    
    Returns:
        mask: 生成的二值化掩码（标记被替换的区域）
        replaced_ctrl: 替换后的语义图
        replacement_info: 替换信息字典
    """
    # 获取语义图
    semantic_map = ctrl[0] if len(ctrl.shape) == 3 else ctrl
    replaced_ctrl = ctrl.copy()
    replaced_semantic = semantic_map.copy()
    
    print(f"🎯 目标替换: 类别 {source_class} -> 类别 {target_class}")
    if erosion_enabled:
        print(f"🔧 腐蚀设置: 核大小={erosion_kernel_size}, 迭代次数={erosion_iterations}")
    
    # 检查源类别是否存在
    if source_class not in semantic_map:
        print(f"❌ 错误: 源类别 {source_class} 在语义图中不存在")
        return np.zeros_like(semantic_map, dtype=np.uint8), ctrl, {
            'success': False, 'reason': f'源类别 {source_class} 不存在'
        }
    
    # 创建源类别的二值掩码
    source_mask = (semantic_map == source_class).astype(np.uint8)
    total_source_pixels = np.sum(source_mask)
    print(f"📊 源类别 {source_class} 总像素数: {total_source_pixels}")
    
    if total_source_pixels == 0:
        print(f"❌ 源类别 {source_class} 没有像素")
        return np.zeros_like(semantic_map, dtype=np.uint8), ctrl, {
            'success': False, 'reason': f'源类别 {source_class} 没有像素'
        }
    
    # 查找连通区域
    labeled_mask, num_features = connexLabel(source_mask)
    print(f"🔍 找到 {num_features} 个连通区域")
    
    if num_features == 0:
        print(f"❌ 源类别 {source_class} 没有连通区域")
        return np.zeros_like(semantic_map, dtype=np.uint8), ctrl, {
            'success': False, 'reason': f'源类别 {source_class} 没有连通区域'
        }
    
    # 分析所有连通区域
    regions_info = []
    for region_id in range(1, num_features + 1):
        region_mask = (labeled_mask == region_id)
        area = np.sum(region_mask)
        
        # 如果启用腐蚀，对每个区域进行腐蚀处理
        if erosion_enabled:
            # 创建腐蚀核
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                             (erosion_kernel_size, erosion_kernel_size))
            
            # 执行腐蚀操作
            eroded_mask = cv2.erode(region_mask.astype(np.uint8), kernel, 
                                  iterations=erosion_iterations)
            eroded_mask = eroded_mask.astype(bool)
            
            # 计算腐蚀后的面积
            eroded_area = np.sum(eroded_mask)
            
            regions_info.append({
                'id': region_id,
                'mask': eroded_mask,  # 使用腐蚀后的掩码
                'original_mask': region_mask,  # 保存原始掩码
                'area': eroded_area,  # 使用腐蚀后的面积
                'original_area': area,  # 保存原始面积
                'valid': min_area <= eroded_area <= max_area,
                'erosion_applied': True,
                'pixels_removed': area - eroded_area
            })
        else:
            regions_info.append({
                'id': region_id,
                'mask': region_mask,
                'area': area,
                'valid': min_area <= area <= max_area,
                'erosion_applied': False,
                'pixels_removed': 0
            })
    
    # 打印腐蚀统计信息
    if erosion_enabled:
        total_pixels_removed = sum(r['pixels_removed'] for r in regions_info)
        print(f"🔧 腐蚀统计: 总共移除 {total_pixels_removed} 个像素")
        for i, region in enumerate(regions_info):
            if region['pixels_removed'] > 0:
                reduction_pct = (region['pixels_removed'] / region.get('original_area', 1)) * 100
                print(f"   区域 {i+1}: {region['original_area']} -> {region['area']} "
                      f"(减少 {region['pixels_removed']} 像素, {reduction_pct:.1f}%)")
    
    # 过滤有效区域
    valid_regions = [r for r in regions_info if r['valid']]
    print(f"✅ 符合面积要求的区域数: {len(valid_regions)}")
    
    if len(valid_regions) == 0:
        print(f"⚠️ 没有符合面积要求 ({min_area}-{max_area}) 的区域")
        # 选择最接近要求的区域
        if regions_info:
            closest_region = min(regions_info, 
                                key=lambda r: min(abs(r['area'] - min_area), abs(r['area'] - max_area)))
            valid_regions = [closest_region]
            print(f"📝 选择最接近的区域，面积: {closest_region['area']}")
        else:
            return np.zeros_like(semantic_map, dtype=np.uint8), ctrl, {
                'success': False, 'reason': '没有可用的连通区域'
            }
    
    # 根据选择模式确定要替换的区域
    if select_mode == 'all':
        selected_regions = valid_regions
    elif select_mode == 'largest':
        selected_regions = [max(valid_regions, key=lambda r: r['area'])]
    elif select_mode == 'smallest':
        selected_regions = [min(valid_regions, key=lambda r: r['area'])]
    elif select_mode == 'random':
        # 根据替换比例随机选择区域
        num_to_select = max(1, int(len(valid_regions) * replacement_ratio))
        selected_regions = np.random.choice(valid_regions, size=num_to_select, replace=False).tolist()
    else:
        print(f"⚠️ 未知的选择模式: {select_mode}，使用随机模式")
        num_to_select = max(1, int(len(valid_regions) * replacement_ratio))
        selected_regions = np.random.choice(valid_regions, size=num_to_select, replace=False).tolist()
    
    print(f"🎯 选择了 {len(selected_regions)} 个区域进行替换")
    
    # 创建最终掩码并执行替换
    final_mask = np.zeros_like(semantic_map, dtype=np.uint8)
    total_replaced_pixels = 0
    
    for i, region in enumerate(selected_regions):
        region_mask = region['mask']
        final_mask = np.logical_or(final_mask, region_mask)
        
        # 执行替换
        replaced_semantic[region_mask] = target_class
        total_replaced_pixels += region['area']
        
        if erosion_enabled and 'original_area' in region:
            print(f"  区域 {i+1}: 原始面积 {region['original_area']} -> "
                  f"腐蚀后面积 {region['area']} 像素")
        else:
            print(f"  区域 {i+1}: 面积 {region['area']} 像素")
    
    # 更新替换后的控制图
    if len(ctrl.shape) == 3:
        replaced_ctrl[0] = replaced_semantic
    else:
        replaced_ctrl = replaced_semantic
    
    final_mask = final_mask.astype(np.uint8)
    
    # 生成替换信息
    replacement_info = {
        'success': True,
        'source_class': source_class,
        'target_class': target_class,
        'total_source_pixels': total_source_pixels,
        'total_replaced_pixels': total_replaced_pixels,
        'replacement_ratio_actual': total_replaced_pixels / total_source_pixels,
        'num_regions_found': num_features,
        'num_valid_regions': len(valid_regions),
        'num_selected_regions': len(selected_regions),
        'selected_regions_info': [{'area': r['area']} for r in selected_regions],
        'erosion_enabled': erosion_enabled,
        'erosion_kernel_size': erosion_kernel_size if erosion_enabled else None,
        'erosion_iterations': erosion_iterations if erosion_enabled else None,
        'total_pixels_removed_by_erosion': sum(r.get('pixels_removed', 0) for r in regions_info) if erosion_enabled else 0
    }
    
    print(f"✅ 替换完成:")
    print(f"   - 总替换像素: {total_replaced_pixels}")
    print(f"   - 实际替换比例: {replacement_info['replacement_ratio_actual']:.2%}")
    if erosion_enabled:
        print(f"   - 腐蚀移除像素: {replacement_info['total_pixels_removed_by_erosion']}")
    
    return final_mask, replaced_ctrl, replacement_info



def create_multiple_targeted_semantic_masks(ctrl, replacement_specs, min_area=100, max_area=10000):
    """
    创建多个针对性的语义类别替换掩码
    
    Args:
        ctrl: 语义标签图
        replacement_specs: 替换规格列表，每个元素包含:
            {
                'source_class': int,      # 源类别
                'target_class': int,      # 目标类别
                'replacement_ratio': float, # 替换比例 (0.0-1.0)
                'select_mode': str,       # 选择模式
                'min_area': int,          # 可选，覆盖全局min_area
                'max_area': int           # 可选，覆盖全局max_area
            }
    
    Returns:
        masks: 掩码列表
        final_ctrl: 最终替换后的语义图
        replacement_infos: 替换信息列表
    """
    current_ctrl = ctrl.copy()
    masks = []
    replacement_infos = []
    
    print(f"🎯 开始执行 {len(replacement_specs)} 个目标替换任务")
    
    for i, spec in enumerate(replacement_specs):
        print(f"\n--- 执行替换任务 {i+1}/{len(replacement_specs)} ---")
        
        # 提取参数
        source_class = spec['source_class']
        target_class = spec['target_class']
        replacement_ratio = spec.get('replacement_ratio', 1.0)
        select_mode = spec.get('select_mode', 'random')
        task_min_area = spec.get('min_area', min_area)
        task_max_area = spec.get('max_area', max_area)
        
        # 执行单个替换
        mask, current_ctrl, info = create_targeted_semantic_mask(
            ctrl=current_ctrl,
            source_class=source_class,
            target_class=target_class,
            min_area=task_min_area,
            max_area=task_max_area,
            replacement_ratio=replacement_ratio,
            select_mode=select_mode
        )
        
        if info['success'] and mask.sum() > 0:
            masks.append(mask[None, :, :])  # 添加通道维度
            replacement_infos.append(info)
            print(f"✅ 任务 {i+1} 完成")
        else:
            print(f"❌ 任务 {i+1} 失败: {info.get('reason', '未知原因')}")
    
    print(f"\n🎯 所有替换任务完成，成功 {len(masks)}/{len(replacement_specs)} 个")
    
    return masks, current_ctrl, replacement_infos

def prepare_pipeline_inputs(instance_image_tensor, mask_tensor, instance_labels, device):
    # 转换到正确设备
    instance_image_tensor = instance_image_tensor.to(device)
    mask_tensor = mask_tensor.to(device)
    instance_labels = instance_labels.to(device)
    
    # 确保数据类型
    instance_image_tensor = instance_image_tensor.float()
    mask_tensor = mask_tensor.float()
    instance_labels = instance_labels.float()
    img_id = 1
    save_tensor_as_image(instance_labels, "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/scripts", f"semantic_{1}")
    # 确保维度正确 (batch_size, channels, height, width)
    if len(instance_image_tensor.shape) == 3:
        instance_image_tensor = instance_image_tensor.unsqueeze(0)
    
    if len(mask_tensor.shape) == 2:
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)
    elif len(mask_tensor.shape) == 3:
        mask_tensor = mask_tensor.unsqueeze(0)
    
    if len(instance_labels.shape) == 3:
        instance_labels = instance_labels.unsqueeze(0)
    
    # 确保数值范围
    instance_image_tensor = torch.clamp(instance_image_tensor, 0, 1)
    mask_tensor = torch.clamp(mask_tensor, 0, 1)
    instance_labels = torch.clamp(instance_labels, 0, 1)
    
    return instance_image_tensor, mask_tensor, instance_labels


def save_tensor_as_image(tensor, save_path, filename):
    """
    直接将张量转换为图片保存
    
    Args:
        tensor: 输入张量 [C, H, W] 或 [B, C, H, W]
        save_path: 保存路径
        filename: 文件名（不含扩展名）
    """
    try:
        # 确保保存目录存在
        os.makedirs(save_path, exist_ok=True)
        
        # 转换为numpy
        if isinstance(tensor, torch.Tensor):
            tensor_np = tensor.detach().cpu().numpy()
        else:
            tensor_np = tensor
        
        # 移除batch维度
        if len(tensor_np.shape) == 4:
            tensor_np = tensor_np[0]  # [B, C, H, W] -> [C, H, W]
        
        print(f"张量形状: {tensor_np.shape}, 数值范围: [{tensor_np.min():.3f}, {tensor_np.max():.3f}]")
        
        # 根据通道数处理
        if tensor_np.shape[0] == 3:
            # 3通道，转换为RGB图像: [3, H, W] -> [H, W, 3]
            image_np = np.transpose(tensor_np, (1, 2, 0))
            
            # 转换到0-255范围
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
            else:
                image_np = np.clip(image_np, 0, 255).astype(np.uint8)
            
            # 保存RGB图像
            image = Image.fromarray(image_np, mode='RGB')
            filepath = os.path.join(save_path, f"{filename}.png")
            image.save(filepath)
            print(f"✅ 已保存RGB图像: {filepath}")
            
        elif tensor_np.shape[0] == 1:
            # 单通道，保存为灰度图
            image_np = tensor_np[0]
            
            # 转换到0-255范围
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
            else:
                image_np = np.clip(image_np, 0, 255).astype(np.uint8)
            
            # 保存灰度图像
            image = Image.fromarray(image_np, mode='L')
            filepath = os.path.join(save_path, f"{filename}.png")
            image.save(filepath)
            print(f"✅ 已保存灰度图像: {filepath}")
            
        else:
            # 多通道，分别保存每个通道
            for i in range(tensor_np.shape[0]):
                channel_data = tensor_np[i]
                
                # 转换到0-255范围
                if channel_data.max() <= 1.0:
                    channel_data = (channel_data * 255).astype(np.uint8)
                else:
                    channel_data = np.clip(channel_data, 0, 255).astype(np.uint8)
                
                # 保存每个通道
                image = Image.fromarray(channel_data, mode='L')
                filepath = os.path.join(save_path, f"{filename}_channel_{i}.png")
                image.save(filepath)
            
            print(f"✅ 已保存{tensor_np.shape[0]}个通道图像: {filename}_channel_*.png")
            
    except Exception as e:
        print(f"❌ 保存张量图像时出错: {e}")



def replace_area_by_mask(sem_map: np.ndarray,
                         mask: np.ndarray,
                         target_class: int) -> np.ndarray:
    """
    在语义图上，根据掩码图的区域，将像素替换为指定的类别。

    为了安全起见，此函数会返回一个新的修改后的数组，而不会改变原始输入的数组。

    参数:
        sem_map (np.ndarray): 输入的语义图，形状为 [H, W]。
        mask (np.ndarray): 输入的掩码图，形状应与 sem_map 一致。
                           掩码中非零（通常为1）的像素点表示需要被替换的区域。
        target_class (int): 要替换成的新类别 ID。

    返回:
        np.ndarray: 一个新的、修改后的语义图。
    """
    # 检查输入尺寸是否匹配
    if sem_map.shape != mask.shape:
        raise ValueError(f"语义图和掩码图的尺寸不匹配! "
                         f"语义图尺寸: {sem_map.shape}, 掩码图尺寸: {mask.shape}")

    # 为避免修改原始数组，我们先创建一个副本进行操作
    modified_map = sem_map.copy()

    # 使用布尔索引，将掩码中非零值对应的区域，在副本中替换为 target_class
    # mask.astype(bool) 会将掩码中所有非零值转为 True, 零值转为 False
    modified_map[mask.astype(bool)] = target_class

    return modified_map



def save_classification_legend(class_names, lut_colors, output_dir, filename=None, columns=2):
    """
    根据类别名称和颜色查找表，生成并保存一个图例图片。

    参数:
    - class_names (dict): 类别ID到类别名称的映射字典。
    - lut_colors (dict): 类别ID到十六进制颜色代码的映射字典。
    - output_dir (str): 保存图例图片的【文件夹路径】 (例如 'output_images/')。
    - filename (str, optional): 图片的【文件名】。如果为None，则自动生成带时间戳的文件名。
    - columns (int): 图例显示的列数。
    """
    # --- 1. 设置matplotlib以支持中文显示 ---
    plt.rcParams['axes.unicode_minus'] = False

    # --- 2. 创建图例所需的元素 ---
    legend_elements = []
    sorted_ids = sorted(class_names.keys())
    for class_id in sorted_ids:
        color = lut_colors[class_id]
        label = f"{class_id}: {class_names[class_id]}"
        patch = Patch(color=color, label=label)
        legend_elements.append(patch)

    # --- 3. 创建图表 ---
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis('off')

    # --- 4. 添加图例 ---
    ax.legend(
        handles=legend_elements,
        loc='center',
        ncol=columns,
        fontsize='large',
        frameon=False
    )

    # --- 5. 准备文件名和完整路径 ---
    # 如果未提供文件名，则自动生成一个
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"地物分类图例_{timestamp}.png"
        print(f"未指定文件名，将自动命名为: {filename}")

    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建目录: {output_dir}")

    # 使用 os.path.join 来组合路径和文件名，这是最安全的方式
    full_output_path = os.path.join(output_dir, filename)

    # --- 6. 保存图例为图片 ---
    fig.savefig(
        full_output_path,
        bbox_inches='tight',
        pad_inches=0.2,
        dpi=300
    )
    
    plt.close(fig)
    print(f"图例已成功保存到: {full_output_path}")

def get_default_replacement_specs():
    """获取默认的替换规格"""
    return [
        {
            'source_class': 5,        # 水体 -> 农田
            'target_class': 11,
            'replacement_ratio': 0.5,
            'select_mode': 'random',
            'min_area': 500,
            'max_area': 10000,
            'rule_type': 'default'
        }
    ]


def generate_dynamic_replacement_specs(semantic_map, dataset_type='openearthmap', num_replacements=3, replacement_ratio_range=(0.3, 0.8)):
    """
    根据语义图中实际存在的类别动态生成替换规格，支持不同数据集
    
    Args:
        semantic_map: 语义标签图 (H, W) 或 (1, H, W)
        dataset_type: 数据集类型 ('flair' 或 'openearthmap')
        num_replacements: 期望的替换任务数量
        replacement_ratio_range: 替换比例范围 (min, max)
    
    Returns:
        replacement_specs: 动态生成的替换规格列表
    """
    # 处理输入格式
    if len(semantic_map.shape) == 3:
        semantic_2d = semantic_map[0]
    else:
        semantic_2d = semantic_map
    
    # 获取实际存在的类别及其像素数量
    unique_classes, counts = np.unique(semantic_2d, return_counts=True)
    class_stats = dict(zip(unique_classes, counts))
    
    # 根据数据集类型设置不同的参数
    if dataset_type.lower() == 'flair':
        return generate_flair_replacement_specs(semantic_2d, class_stats, num_replacements, replacement_ratio_range)
    elif dataset_type.lower() == 'openearthmap':
        return generate_openearthmap_replacement_specs(semantic_2d, class_stats, num_replacements, replacement_ratio_range)
    else:
        print(f"⚠️ 未知数据集类型: {dataset_type}，使用默认FLAIR规格")
        return generate_flair_replacement_specs(semantic_2d, class_stats, num_replacements, replacement_ratio_range)

def create_random_square_mask_and_replace(semantic_map, target_class, width, height):
    """
    在语义图上随机选择一个矩形区域，创建二值化掩码，并将该区域内所有语义标签替换为目标类别。
    此函数确保返回的 mask 是一个包含单个 (1, H, W) 掩码的列表，与 create_multiple_targeted_semantic_masks 的输出格式保持一致。

    Args:
        semantic_map (np.ndarray): 输入的语义标签图，形状为 (H, W) 或 (1, H, W)。
        target_class (int): 要将矩形区域内所有像素替换为的目标类别ID。
        width (int): 矩形区域的宽度（像素）。
        height (int): 矩形区域的高度（像素）。

    Returns:
        tuple: 包含 (masks, modified_semantic, replacement_info)
            - masks (list): 掩码列表，包含一个 (1, H, W) 的二值化掩码。
            - modified_semantic (np.ndarray): 修改后的语义图，形状与输入相同。
            - replacement_info (dict): 替换信息字典，包含成功状态和区域信息。
    """
    # ------------------- 1. 输入处理与形状推断 -------------------
    original_shape = semantic_map.shape
    if len(original_shape) == 2:
        H, W = original_shape
        semantic_2d = semantic_map.copy()
        is_3d_input = False
    elif len(original_shape) == 3 and original_shape[0] == 1:
        _, H, W = original_shape
        semantic_2d = semantic_map[0].copy()
        is_3d_input = True
    else:
        raise ValueError(f"输入语义图的形状 {original_shape} 不支持。期望 (H, W) 或 (1, H, W)。")

    # 检查尺寸是否合理
    if width <= 0 or height <= 0:
        raise ValueError("width 和 height 必须大于0")
    if width > W or height > H:
        raise ValueError(f"矩形尺寸 ({width}x{height}) 不能大于图像尺寸 ({W}x{H})")

    # ------------------- 2. 随机生成矩形区域 -------------------
    x = np.random.randint(0, W - width + 1)
    y = np.random.randint(0, H - height + 1)
    print(f"🎯 随机选择矩形区域: 左上角坐标 (x={x}, y={y}), 大小 {width}x{height}")

    # ------------------- 3. 创建掩码和修改语义图 -------------------
    mask_2d = np.zeros((H, W), dtype=np.uint8)
    mask_2d[y:y+height, x:x+width] = 1

    modified_semantic_2d = semantic_2d.copy()
    modified_semantic_2d[y:y+height, x:x+width] = target_class

    # ------------------- 4. 确保输出形状和格式一致 -------------------
    # 创建 (1, H, W) 的掩码
    mask_3d = mask_2d[None, :, :]
    
    # 将掩码放入列表中，使其输出格式与 create_multiple_targeted_semantic_masks 一致
    masks = [mask_3d]

    # 恢复修改后语义图的原始形状
    if is_3d_input:
        modified_semantic = np.zeros_like(semantic_map)
        modified_semantic[0] = modified_semantic_2d
    else:
        modified_semantic = modified_semantic_2d

    # 创建 replacement_info 字典
    area = width * height
    replacement_info = {
        'success': True,
        'source_class': 0,  # 标记为随机矩形
        'target_class': target_class,
        'total_replaced_pixels': int(mask_2d.sum()),
        'replacement_ratio_actual': int(mask_2d.sum()) / (H * W),
        'num_selected_regions': 1,
        'selected_regions_info': [{'area': area}]
    }

    return masks, modified_semantic, replacement_info


def generate_flair_replacement_specs(semantic_map, class_stats, num_replacements=3, replacement_ratio_range=(0.3, 0.8)):
    """
    为FLAIR数据集生成替换规格
    FLAIR类别：1-19 (建筑、不透水表面、透水表面、裸土、水体、针叶林、阔叶林、草本植被、耕地、葡萄园、游泳池等)
    """
    # FLAIR类别名称映射
    flair_class_names = {
        1: 'building', 2: 'pervious surface', 3: 'impervious surface', 4: 'bare soil',
        5: 'water', 6: 'coniferous', 7: 'deciduous', 8: 'brushwood',
        9: 'vineyard', 10: 'herbaceous vegetation', 11: 'agricultural areas',
        12: 'plowed land', 13: 'swimming pool', 14: 'snow', 15: 'clear cut',
        16: 'mixed', 17: 'ligneous', 18: 'greenhouse', 19: 'other'
    }
    
    # 过滤掉像素数量过少的类别
    min_pixels = 1000  # FLAIR数据集最小像素数阈值
    valid_classes = [cls for cls, count in class_stats.items() 
                    if cls >= 1 and cls <= 19 and count >= min_pixels]
    
    print(f"🔍 FLAIR图像中的有效类别: {valid_classes}")
    for cls in valid_classes:
        cls_name = flair_class_names.get(cls, f'Unknown({cls})')
        print(f"  类别 {cls} ({cls_name}): {class_stats[cls]:,} 像素")
    
    if len(valid_classes) < 2:
        print("⚠️ 有效类别数量不足，使用默认FLAIR替换规格")
        return get_default_flair_replacement_specs()
    
    # FLAIR数据集的替换映射规则
    flair_replacement_rules = {
        # 城市化进程：自然到人工
        'urbanization': {
            'sources': [2, 4, 10, 11, 12],  # 透水表面、裸土、草本植被、农业区、耕地
            'targets': [1, 3, 18],  # 建筑、不透水表面、温室
            'priority': 0.9,
            'description': '城市化发展'
        },
        # 森林砍伐与重新造林
        'deforestation_reforestation': {
            'sources': [6, 7, 16],  # 针叶林、阔叶林、混合林
            'targets': [15, 4, 11, 12],  # 砍伐地、裸土、农业区、耕地
            'priority': 0.8,
            'description': '森林变化'
        },
        # 反向：重新造林
        'reforestation': {
            'sources': [15, 4, 11, 12],  # 砍伐地、裸土、农业区、耕地
            'targets': [6, 7, 16, 10],  # 针叶林、阔叶林、混合林、草本植被
            'priority': 0.7,
            'description': '生态恢复'
        },
        # 农业用地变化
        'agricultural_change': {
            'sources': [11, 12, 9],  # 农业区、耕地、葡萄园
            'targets': [10, 2, 1, 3],  # 草本植被、透水表面、建筑、不透水表面
            'priority': 0.7,
            'description': '农业用地转换'
        },
        # 水体变化（季节性或人为）
        'water_change': {
            'sources': [5],  # 水体
            'targets': [4, 2, 11, 12],  # 裸土、透水表面、农业区、耕地
            'priority': 0.8,
            'description': '水体变化'
        },
        # 植被演替
        'vegetation_succession': {
            'sources': [10, 8],  # 草本植被、灌木
            'targets': [6, 7, 16, 17],  # 针叶林、阔叶林、混合林、木本植被
            'priority': 0.6,
            'description': '植被演替'
        },
        # 基础设施建设
        'infrastructure_development': {
            'sources': [2, 4, 10],  # 透水表面、裸土、草本植被
            'targets': [3, 1, 13],  # 不透水表面、建筑、游泳池
            'priority': 0.8,
            'description': '基础设施建设'
        }
    }
    
    return generate_replacement_specs_from_rules(
        flair_replacement_rules, valid_classes, class_stats, flair_class_names,
        num_replacements, replacement_ratio_range, 'FLAIR'
    )


def generate_openearthmap_replacement_specs(semantic_map, class_stats, num_replacements=3, replacement_ratio_range=(0.3, 0.8)):
    """
    为OpenEarthMap数据集生成替换规格
    OpenEarthMap类别：1-9 (裸地、草地、发达空间、道路、树木、水体、农业用地、建筑、未知)
    """
    # OpenEarthMap类别名称映射
    openearthmap_class_names = {
        1: 'Bareland', 2: 'Rangeland', 3: 'Developedspace', 4: 'Road',
        5: 'Tree', 6: 'Water', 7: 'Agricultureland', 8: 'Building', 9: 'Unknown'
    }
    
    # 过滤掉像素数量过少的类别和未知类别
    min_pixels = 800  # OpenEarthMap数据集最小像素数阈值（相对较小）
    valid_classes = [cls for cls, count in class_stats.items() 
                    if cls >= 1 and cls <= 8 and count >= min_pixels]  # 排除Unknown(9)
    
    print(f"🔍 OpenEarthMap图像中的有效类别: {valid_classes}")
    for cls in valid_classes:
        cls_name = openearthmap_class_names.get(cls, f'Unknown({cls})')
        print(f"  类别 {cls} ({cls_name}): {class_stats[cls]:,} 像素")
    
    if len(valid_classes) < 2:
        print("⚠️ 有效类别数量不足，使用默认OpenEarthMap替换规格")
        return get_default_openearthmap_replacement_specs()
    
    # OpenEarthMap数据集的替换映射规则
    # OpenEarthMap数据集的简化替换映射规则（仅保留明显地貌替换）
    openearthmap_replacement_rules = {
        # 城市扩张：自然到城市
        'urban_expansion': {
            'sources': [1, 2, 7],      # 裸地、草地、农业用地
            'targets': [8],         # 发达空间、建筑（不包括道路）
            'priority': 0.9,
            'description': '城市扩张'
        },
        # 农业开发：自然到农业
        'agricultural_development': {
            'sources': [1, 2],         # 裸地、草地
            'targets': [8],            # 农业用地
            'priority': 0.8,
            'description': '农业开发'
        },
        # 生态恢复：裸地到植被
        'ecological_restoration': {
            'sources': [1],            # 裸地
            'targets': [8],         # 草地、树木
            'priority': 0.7,
            'description': '生态恢复'
        },
        # 森林砍伐
        'deforestation': {
            'sources': [8],            # 树木
            'targets': [5],         # 裸地、草地
            'priority': 0.8,
            'description': '森林砍伐'
        },
        # 水体变化
        'water_body_change': {
            'sources': [4],            # 水体
            'targets': [6,3],         # 裸地、农业用地（例如干涸）
            'priority': 0.6,
            'description': '水体变化'
        }
    }
    
    return generate_replacement_specs_from_rules(
        openearthmap_replacement_rules, valid_classes, class_stats, openearthmap_class_names,
        num_replacements, replacement_ratio_range, 'OpenEarthMap'
    )


def generate_replacement_specs_from_rules(replacement_rules, valid_classes, class_stats, class_names, 
                                        num_replacements, replacement_ratio_range, dataset_name):
    """
    根据替换规则生成具体的替换规格
    """
    replacement_specs = []
    used_sources = set()
    
    # 按优先级排序规则
    sorted_rules = sorted(replacement_rules.items(), 
                         key=lambda x: x[1]['priority'], reverse=True)
    
    for rule_name, rule_config in sorted_rules:
        if len(replacement_specs) >= num_replacements:
            break
            
        # 找到该规则中实际存在的源类别
        available_sources = [cls for cls in rule_config['sources'] 
                           if cls in valid_classes and cls not in used_sources]
        available_targets = [cls for cls in rule_config['targets'] 
                           if cls in valid_classes]
        
        if not available_sources or not available_targets:
            continue
        
        # 选择像素数量最多的源类别（更容易成功替换）
        source_class = max(available_sources, key=lambda x: class_stats[x])
        
        # 随机选择目标类别，但避免选择自己
        possible_targets = [t for t in available_targets if t != source_class]
        if not possible_targets:
            continue
            
        target_class = np.random.choice(possible_targets)
        
        # 根据源类别的像素数量和数据集特点调整参数
        source_pixels = class_stats[source_class]
        
        # 根据数据集调整参数
        if dataset_name == 'FLAIR':
            # FLAIR数据集通常图像较大，分辨率较高
            if source_pixels > 100000:  # 大面积类别
                ratio = np.random.uniform(0.2, 0.4)
                min_area = 2000
                max_area = min(200000, source_pixels // 5)
            elif source_pixels > 20000:  # 中等面积类别
                ratio = np.random.uniform(0.3, 0.6)
                min_area = 1000
                max_area = min(100000, source_pixels // 4)
            else:  # 小面积类别
                ratio = np.random.uniform(0.4, 0.8)
                min_area = 500
                max_area = min(50000, source_pixels // 3)
        else:  # OpenEarthMap
            # OpenEarthMap数据集图像相对较小
            if source_pixels > 50000:  # 大面积类别
                ratio = np.random.uniform(0.2, 0.5)
                min_area = 1000
                max_area = min(100000, source_pixels // 4)
            elif source_pixels > 10000:  # 中等面积类别
                ratio = np.random.uniform(0.3, 0.7)
                min_area = 500
                max_area = min(50000, source_pixels // 3)
            else:  # 小面积类别
                ratio = np.random.uniform(0.5, 1.0)
                min_area = 200
                max_area = min(20000, source_pixels // 2)
        
        # 选择模式：大面积用random，小面积用largest
        # select_mode = 'random' if source_pixels > (50000 if dataset_name == 'FLAIR' else 20000) else 'largest'
        select_mode = 'largest'
        spec = {
            'source_class': source_class,
            'target_class': target_class,
            'replacement_ratio': ratio,
            'select_mode': select_mode,
            'min_area': min_area,
            'max_area': max_area,
            'rule_type': rule_name,
            'description': rule_config['description']
        }
        
        replacement_specs.append(spec)
        used_sources.add(source_class)
        
        source_name = class_names.get(source_class, f'Unknown({source_class})')
        target_name = class_names.get(target_class, f'Unknown({target_class})')
        print(f"✅ {dataset_name} 替换规格: {source_class}({source_name}) -> {target_class}({target_name})")
        print(f"   📋 {rule_config['description']}, 比例={ratio:.1%}, 模式={select_mode}")
    
    # 如果生成的替换规格不够，补充随机替换
    while len(replacement_specs) < num_replacements and len(valid_classes) >= 2:
        remaining_sources = [cls for cls in valid_classes if cls not in used_sources]
        if not remaining_sources:
            break
            
        source_class = np.random.choice(remaining_sources)
        possible_targets = [cls for cls in valid_classes if cls != source_class]
        target_class = np.random.choice(possible_targets)
        
        ratio = np.random.uniform(*replacement_ratio_range)
        source_pixels = class_stats[source_class]
        
        # 根据数据集调整随机替换的参数
        if dataset_name == 'FLAIR':
            min_area = max(500, source_pixels // 20)
            max_area = min(100000, source_pixels // 2)
        else:  # OpenEarthMap
            min_area = max(200, source_pixels // 20)
            max_area = min(50000, source_pixels // 2)
        
        spec = {
            'source_class': source_class,
            'target_class': target_class,
            'replacement_ratio': ratio,
            'select_mode': 'random',
            'min_area': min_area,
            'max_area': max_area,
            'rule_type': 'random',
            'description': '随机替换'
        }
        
        replacement_specs.append(spec)
        used_sources.add(source_class)
        
        source_name = class_names.get(source_class, f'Unknown({source_class})')
        target_name = class_names.get(target_class, f'Unknown({target_class})')
        print(f"🎲 {dataset_name} 随机补充: {source_class}({source_name}) -> {target_class}({target_name}), 比例={ratio:.1%}")
    
    if not replacement_specs:
        print(f"⚠️ 无法生成有效的{dataset_name}替换规格，使用默认规格")
        return get_default_replacement_specs(dataset_name)
    
    print(f"🎯 {dataset_name} 共生成 {len(replacement_specs)} 个替换规格")
    return replacement_specs


def get_default_flair_replacement_specs():
    """FLAIR数据集的默认替换规格"""
    return [
        {
            'source_class': 11, 'target_class': 1, 'replacement_ratio': 0.5,
            'select_mode': 'random', 'min_area': 1000, 'max_area': 50000,
            'rule_type': 'default', 'description': '农业区转建筑'
        },
        {
            'source_class': 10, 'target_class': 6, 'replacement_ratio': 0.4,
            'select_mode': 'largest', 'min_area': 500, 'max_area': 30000,
            'rule_type': 'default', 'description': '草本植被转针叶林'
        },
        {
            'source_class': 2, 'target_class': 3, 'replacement_ratio': 0.6,
            'select_mode': 'random', 'min_area': 800, 'max_area': 40000,
            'rule_type': 'default', 'description': '透水表面转不透水表面'
        }
    ]


def get_default_openearthmap_replacement_specs():
    """OpenEarthMap数据集的默认替换规格"""
    return [
        {
            'source_class': 1, 'target_class': 8, 'replacement_ratio': 0.5,
            'select_mode': 'random', 'min_area': 500, 'max_area': 20000,
            'rule_type': 'default', 'description': '裸地转建筑'
        },
        {
            'source_class': 2, 'target_class': 7, 'replacement_ratio': 0.4,
            'select_mode': 'largest', 'min_area': 300, 'max_area': 15000,
            'rule_type': 'default', 'description': '草地转农业用地'
        },
        {
            'source_class': 5, 'target_class': 1, 'replacement_ratio': 0.6,
            'select_mode': 'random', 'min_area': 400, 'max_area': 25000,
            'rule_type': 'default', 'description': '树木转裸地'
        }
    ]


def get_default_replacement_specs(dataset_name='flair'):
    """根据数据集类型返回默认替换规格"""
    if dataset_name.lower() == 'flair':
        return get_default_flair_replacement_specs()
    elif dataset_name.lower() == 'openearthmap':
        return get_default_openearthmap_replacement_specs()
    else:
        return get_default_flair_replacement_specs()

def convert_tif_to_png_for_display(tif_path, save_dir):
        """将TIF文件转换为PNG用于markdown显示"""
        # 生成PNG文件名
        base_name = os.path.splitext(os.path.basename(tif_path))[0]
        png_filename = f"{base_name}_display.png"
        png_path = os.path.join(save_dir, png_filename)
        try:
            with rasterio.open(tif_path) as src:
                data = src.read() # Shape: (C, H, W)
                print(f"  📄 正在处理 TIF 文件: {tif_path}, 波段数: {data.shape[0]}")

                # --- 修改开始：正确处理不同波段数 ---
                if data.shape[0] >= 3:
                    # 假设前3个波段是RGB
                    img_data = data[0:3, :, :]  # 取前3个波段 -> (3, H, W)
                    img_data = np.moveaxis(img_data, 0, -1) # -> (H, W, 3)
                    print(f"    🎨 提取前3个波段作为RGB，形状: {img_data.shape}")
                elif data.shape[0] == 1:
                    # 单波段图像
                    img_data = data[0, :, :] # -> (H, W)
                    print(f"    ⚪ 提取单波段，形状: {img_data.shape}")
                else:
                    print(f"    ⚠️  警告: TIF文件 {tif_path} 波段数 ({data.shape[0]}) 异常 (<1 或 2)，跳过转换。")
                    return os.path.basename(tif_path) # 返回原tif文件名
                # --- 修改结束 ---

                # 处理数据范围 (这部分逻辑基本正确)
                # 检查数据类型并进行归一化
                if img_data.dtype == np.uint16 or img_data.dtype == np.int16:
                    # 常见于卫星数据，需要归一化
                    print(f"    🔁 数据类型 {img_data.dtype}, 执行百分位数拉伸...")
                    p2, p98 = np.percentile(img_data, (2, 98))
                    if p98 > p2:
                        img_data = np.clip((img_data.astype(np.float32) - p2) / (p98 - p2), 0, 1)
                    else:
                        # 所有值相同或接近
                        img_data = np.zeros_like(img_data, dtype=np.float32)
                elif img_data.dtype == np.float32 or img_data.dtype == np.float64:
                    # 如果是浮点型，假设已经是 [0, 1] 或需要归一化
                    print(f"    🔁 数据类型 {img_data.dtype}, 检查并归一化到 [0, 1]...")
                    # 可以加一个检查，如果范围合理就不动？
                    # 为了安全起见，还是归一化一下
                    min_val = img_data.min()
                    max_val = img_data.max()
                    if max_val > min_val:
                        img_data = (img_data - min_val) / (max_val - min_val)
                    else:
                        img_data = np.zeros_like(img_data)
                elif img_data.dtype == np.uint8:
                    # uint8 通常已经是在 0-255 范围内了，但为了统一处理，也转成 float [0,1]
                    print(f"    🔁 数据类型 {img_data.dtype}, 转换为 [0, 1] 浮点数...")
                    img_data = img_data.astype(np.float32) / 255.0
                else:
                    # 其他类型，尝试安全转换
                    print(f"    ⚠️  未知数据类型 {img_data.dtype}, 尝试转换为 float32 并归一化...")
                    img_data = img_data.astype(np.float32)
                    min_val = img_data.min()
                    max_val = img_data.max()
                    if max_val > min_val:
                        img_data = (img_data - min_val) / (max_val - min_val)
                    else:
                        img_data = np.zeros_like(img_data)


                # 保存为PNG
                # 确保 img_data 在 [0, 1] 范围内
                img_data = np.clip(img_data, 0, 1)
                if len(img_data.shape) == 3 and img_data.shape[2] == 3: # RGB
                    # matplotlib 直接接受 [0, 1] float 的 RGB 数据
                    plt.imsave(png_path, img_data)
                    print(f"    💾 已保存 RGB PNG: {png_path}")
                elif len(img_data.shape) == 2: # Grayscale
                    # matplotlib 直接接受 [0, 1] float 的灰度数据
                    plt.imsave(png_path, img_data, cmap='gray')
                    print(f"    💾 已保存 灰度 PNG: {png_path}")
                else:
                    print(f"    ⚠️  警告: 处理后的 img_data 形状 {img_data.shape} 不支持，跳过转换。")
                    return os.path.basename(tif_path) # 返回原tif文件名

            print(f"  ✅ 已将 {tif_path} 转换为 {png_filename}")
            return png_filename

        except Exception as e:
            print(f"  ❌ TIF转PNG失败 ({tif_path}): {str(e)}")
            import traceback
            traceback.print_exc() # 打印详细错误信息，便于调试
            # 转换失败则链接原文件（可能无法在markdown中正确显示）
            return os.path.basename(tif_path)

def create_experiment_results_report(save_dir, output_filename="experiment_results.md"):
    """
    创建专门展示实验结果的简化markdown报告

    Args:
        save_dir: 保存目录
        output_filename: 输出markdown文件名
    """
    # 确保 save_dir 存在
    if not os.path.exists(save_dir):
        print(f"警告: 目录 {save_dir} 不存在。")
        return None

    # 收集所有相关文件
    all_files = glob.glob(os.path.join(save_dir, "*"))

    # 按图片ID分组
    image_groups = defaultdict(dict)

    # 定义需要展示的关键文件及其展示顺序和标题
    key_files = [
        ('original.tif', '📷 原始图像'),
        ('generated_full.tif', '✨ 生成图像'),
        ('generated_full_annotated_color_change_512x512.png', '🔍 变化区域图'),
        ('_visualized_scores.png', '📈 评分热力图'),  # 新增：评分图，使用后缀匹配
        ('comparison.png', '📊 完整对比分析')
    ]

    # 解析文件并分组
    for file_path in all_files:
        if os.path.isdir(file_path):
            continue

        filename = os.path.basename(file_path)

        # 查找关键文件 - 使用后缀匹配
        for key_pattern, title in key_files:
            if filename.endswith(key_pattern):
                image_id = filename[:-len(key_pattern)]
                if image_id.endswith('_'):
                    image_id = image_id[:-1]
                if not image_id:  # 如果image_id为空，使用文件名（无扩展）作为ID
                    image_id = os.path.splitext(filename)[0]

                image_groups[image_id][key_pattern] = {
                    'path': file_path,
                    'filename': filename,
                }
                break
    complete_experiments = {}
    required_files = [key_pattern for key_pattern, _ in key_files]
    for image_id, files in image_groups.items():
        if all(required_file in files for required_file in required_files):
            complete_experiments[image_id] = files
        else:
            missing_files = [req_file for req_file in required_files if req_file not in files]
            print(f"⚠️  实验 {image_id} 缺少文件: {missing_files}，跳过该实验")
    report_path = os.path.join(save_dir, output_filename)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 🧪 地理图像语义变化生成实验结果\n\n")
        f.write(f"**实验时间**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**实验样本数**: {len(complete_experiments)}\n\n")

        # 实验概述
        f.write("## 🎯 实验概述\n\n")
        f.write("本实验使用ControlNet引导的Stable Diffusion模型，通过目标语义替换的方式生成地理图像的变化场景。\n")
        f.write("以下展示了原始图像、语义变化过程和最终生成结果的对比效果。\n\n")

        f.write("---\n\n")

        # 实验结果展示
        f.write("## 🔬 实验结果展示\n\n")

        sorted_image_ids = sorted(complete_experiments.keys())

        for i, image_id in enumerate(sorted_image_ids, 1):
            files = complete_experiments[image_id]
            f.write(f"### 实验 {i}: {image_id}\n\n")

            # 在每个实验前插入颜色图例
            legend_path = os.path.join(save_dir, "color_legend.png")
            if os.path.exists(legend_path):
                f.write("#### 🎨 语义类别图例\n\n")
                f.write(f"![语义类别颜色图例](color_legend.png)\n\n")

            # 按照 key_files 定义的顺序展示图片
            for key_pattern, title in key_files:
                if key_pattern in files:
                    file_info = files[key_pattern]
                    f.write(f"#### {title}\n\n")

                    if key_pattern.endswith('.tif'):
                        # 对于TIF文件，先转换为PNG
                        display_filename = convert_tif_to_png_for_display(file_info['path'], save_dir)
                        f.write(f"![{title}]({display_filename})\n\n")
                    else:
                        # 对于PNG等其他格式，直接链接
                        f.write(f"![{title}]({file_info['filename']})\n\n")

            # 在每个实验结果后加分隔线（除了最后一个）
            if i < len(sorted_image_ids):
                f.write("---\n\n")

        f.write(f"\n*实验报告生成于 {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")

    print(f"✅ 实验结果报告已生成: {report_path}")
    print(f"🔬 包含 {len(complete_experiments)} 个完整实验的结果展示")

    return report_path

import torch
import torch.nn.functional as F
import cv2
from PIL import Image, ImageDraw, ImageFont
import os
import numpy as np
import rasterio
from pathlib import Path

# 确保这些全局变量在你的脚本中已定义
# lut_colors_openearthmap = {...}
# class_names_openearthmap = {...}

def hex_to_bgr(hex_color: str) -> tuple:
    """将十六进制颜色字符串转换为 BGR 元组 (用于 OpenCV)"""
    hex_color = hex_color.lstrip('#')
    rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (rgb[2], rgb[1], rgb[0]) # RGB -> BGR

def hex_to_bgr(hex_color: str) -> tuple:
    """将十六进制颜色字符串转换为 BGR 元组 (用于 OpenCV)"""
    hex_color = hex_color.lstrip('#')
    rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (rgb[2], rgb[1], rgb[0]) # RGB -> BGR

def hex_to_rgb(hex_color: str) -> tuple:
    """将十六进制颜色字符串转换为 RGB 元组 (用于 PIL)"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def visualize_changes_on_generated_image(
    result: dict,
    generated_tif_path: str,
    save_dir: str,
    target_size: tuple = (512, 512),
    class_info: dict = None,        # 新增参数: 包含名称和颜色的完整类别信息
    lut_colors: dict = None,
    class_names: dict = None,
    alpha: float = 0.6,
    font_path: str = None,
    font_scale: float = 0.3,
    font_color: tuple = (255, 255, 255), # BGR
    font_background_color: tuple = (0, 0, 0), # BGR
    legend_box_size: int = 10,      # 图例中每个色块的大小 (像素)
    legend_text_offset: int = 2,    # 色块与文字的间距
    legend_margin: int = 2,        # 图例与图像边缘的间距
):
    """
    在生成的 .tif 图像上，用类别对应的颜色可视化语义替换的变化区域，并保存为 .png。
    语义图先上采样到 target_size，然后在此尺寸上计算变化并叠加到调整大小的生成图像上。
    在图像上添加颜色图例。

    Args:
        result (dict): process_single_image_custom_pipeline 的输出。
        generated_tif_path (str): 生成的 .tif 图像文件路径。
        save_dir (str): 保存结果的目录。
        target_size (tuple): 用于叠加的图像和语义图的目标尺寸 (width, height)。
        class_info (dict, optional): 包含名称和颜色的完整类别信息。如果提供，将忽略 lut_colors 和 class_names。
        lut_colors (dict, optional): 类别 ID 到十六进制颜色的映射。
        class_names (dict, optional): 类别 ID 到名称的映射。
        alpha (float): 变化区域颜色叠加的透明度 (0.0 - 1.0)。
        font_path (str, optional): 字体文件路径，用于支持中文。
        font_scale (float): 字体大小 (OpenCV)。
        font_color (tuple): 字体颜色 (B, G, R)。
        font_background_color (tuple): 字体背景颜色 (B, G, R)。
        legend_box_size (int): 图例中每个色块的边长（像素）。
        legend_text_offset (int): 色块与文字之间的间距（像素）。
        legend_margin (int): 图例与图像边缘的间距（像素）。
    """
    print(f"\n🎨 开始在生成的 .tif 图像上用颜色绘制变化区域 (目标尺寸: {target_size})...")

    # --- 0. 确定颜色和名称映射 ---
    if class_info:
        print("ℹ️  检测到 class_info 输入，将从中提取颜色和类别名称。")
        try:
            lut_colors = {k: v['hex'] for k, v in class_info.items()}
            class_names = {k: v['name'] for k, v in class_info.items()}
            print("    ✅ 已从 class_info 成功提取 lut_colors 和 class_names。")
        except (TypeError, KeyError) as e:
            print(f"❌ 错误：提供的 class_info 格式不正确，无法提取 'hex' 或 'name'。错误：{e}")
            return
    else:
        print("ℹ️  未提供 class_info，将检查 lut_colors 和 class_names 参数或全局变量。")
        if lut_colors is None:
            if 'lut_colors_openearthmap' in globals():
                lut_colors = globals()['lut_colors_openearthmap']
                print("ℹ️  使用全局变量 lut_colors_openearthmap 作为颜色映射。")
            else:
                print("❌ 错误：未提供 lut_colors 或 class_info，且未找到全局变量 lut_colors_openearthmap。")
                return
        else:
            print("ℹ️  使用传入的 lut_colors 作为颜色映射。")

        if class_names is None:
            if 'class_names_openearthmap' in globals():
                class_names = globals()['class_names_openearthmap']
                print("ℹ️  使用全局变量 class_names_openearthmap 作为类别名称映射。")
            else:
                class_names = {
                    1: 'Bareland', 2: 'Rangeland', 3: 'Developedspace', 4: 'Road',
                    5: 'Tree', 6: 'Water', 7: 'Agricultureland', 8: 'Building', 9: 'Unknown'
                }
                print("⚠️  未找到 class_names_openearthmap 或 class_info，使用默认类别名称映射。")
        else:
            print("ℹ️  使用传入的 class_names 作为类别名称映射。")


    # --- 1. 准备语义数据 (原始尺寸) ---
    original_semantic_np = result['original_semantic'][0].astype(np.int64)
    modified_semantic_np = result['modified_semantic'][0].astype(np.int64)
    image_id = result['image_id']
    replacement_infos = result['replacement_infos']

    # --- 2. 上采样语义图到 target_size ---
    target_h, target_w = target_size
    print(f"📏 将语义图上采样到 {target_w} x {target_h}...")
    
    original_semantic_tensor = torch.from_numpy(original_semantic_np)[None, None, :, :].float()
    modified_semantic_tensor = torch.from_numpy(modified_semantic_np)[None, None, :, :].float()
    
    original_semantic_upsampled_tensor = F.interpolate(original_semantic_tensor, size=(target_h, target_w), mode='nearest-exact')
    modified_semantic_upsampled_tensor = F.interpolate(modified_semantic_tensor, size=(target_h, target_w), mode='nearest-exact')
    
    original_semantic_up = original_semantic_upsampled_tensor.squeeze().numpy().astype(np.uint8)
    modified_semantic_up = modified_semantic_upsampled_tensor.squeeze().numpy().astype(np.uint8)
    
    print(f"✅ 上采样完成。原始语义图尺寸: {original_semantic_up.shape}, 修改后语义图尺寸: {modified_semantic_up.shape}")

    # --- 3. 在上采样后的尺寸上生成变化掩码 ---
    change_mask_up = (original_semantic_up != modified_semantic_up).astype(np.uint8)
    print(f"🔍 在 {target_w}x{target_h} 尺寸上生成变化掩码，变化像素数: {np.sum(change_mask_up)}")

    if np.sum(change_mask_up) == 0:
        print("⚠️ 未检测到任何变化区域，跳过可视化。")
        return

    # --- 4. 读取并准备 .tif 图像 ---
    try:
        with rasterio.open(generated_tif_path) as src:
            tif_data = src.read() 
            print(f"📄 读取的 .tif 图像形状: {tif_data.shape}")
            
            if tif_data.shape[0] < tif_data.shape[-1]:
                 tif_data = np.moveaxis(tif_data, 0, -1)
            
            profile = src.profile
            print(f"📄 .tif 图像 Profile: {profile}")
            
        if tif_data.shape[2] > 3:
            print(f"⚠️  .tif 图像有 {tif_data.shape[2]} 个波段，只取前3个 (RGB)。")
            tif_data = tif_data[:, :, :3]
        elif tif_data.shape[2] < 3:
             print(f"⚠️  .tif 图像只有 {tif_data.shape[2]} 个波段，无法处理为 RGB。")
             return

        tif_data = tif_data.astype(np.float32)
        p2, p98 = np.percentile(tif_data, (2, 98))
        if p98 > p2:
            tif_data = np.clip((tif_data - p2) / (p98 - p2), 0, 1)
        else:
            min_val = tif_data.min()
            max_val = tif_data.max()
            if max_val > min_val:
                tif_data = (tif_data - min_val) / (max_val - min_val)
            else:
                tif_data = np.zeros_like(tif_data)
        
        vis_image_original = (tif_data * 255).astype(np.uint8)
        print(f"🖼️  转换后的可视化图像原始形状: {vis_image_original.shape}, 数据类型: {vis_image_original.dtype}")

        vis_image_bgr_original = cv2.cvtColor(vis_image_original, cv2.COLOR_RGB2BGR)

    except Exception as e:
        print(f"❌ 读取或处理 .tif 图像时出错: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- 5. 将生成的图像调整到 target_size ---
    print(f"📏 将生成图像调整到 {target_w} x {target_h}...")
    vis_image_bgr_resized = cv2.resize(vis_image_bgr_original, (target_w, target_h), interpolation=cv2.INTER_AREA)
    print(f"✅ 生成图像调整完成，新形状: {vis_image_bgr_resized.shape}")

    # --- 6. 创建叠加层 (在 target_size 尺寸上) ---
    overlay = vis_image_bgr_resized.copy()
    print("🔄 创建颜色叠加层...")

    # --- 7. 根据 replacement_infos 填充颜色 (在 target_size 尺寸上) ---
    target_classes_in_changes = set()
    for i, info in enumerate(replacement_infos):
        src_cls = info['source_class']
        tgt_cls = info['target_class']
        target_classes_in_changes.add(tgt_cls)
        
        tgt_hex_color = lut_colors.get(tgt_cls, '#000000')
        try:
            tgt_color_bgr = hex_to_bgr(tgt_hex_color)
        except ValueError:
            print(f"⚠️  类别 {tgt_cls} 的颜色 '{tgt_hex_color}' 无效，使用黑色。")
            tgt_color_bgr = (0, 0, 0)
            
        tgt_name = class_names.get(tgt_cls, f"Class {tgt_cls}")
        print(f"  🎨 处理替换 {i+1}: {class_names.get(src_cls, src_cls)} -> {tgt_name} (颜色: {tgt_color_bgr})")

        specific_change_mask_up = np.logical_and(
            modified_semantic_up == tgt_cls,
            original_semantic_up != tgt_cls
        ).astype(np.uint8)

        if np.sum(specific_change_mask_up) == 0:
            print(f"    ⚠️  替换 {i+1} 没有找到对应的像素，跳过。")
            continue

        for c in range(3):
             overlay[:, :, c] = np.where(specific_change_mask_up == 1, tgt_color_bgr[c], overlay[:, :, c])

    # --- 8. 将叠加层与调整后的原图混合 (在 target_size 尺寸上) ---
    print(f"🔄 将颜色叠加层以 alpha={alpha} 混合到调整后的原图...")
    vis_image_bgr_final = cv2.addWeighted(vis_image_bgr_resized, 1 - alpha, overlay, alpha, 0)

    # --- 9. 准备字体 ---
    pil_font = None
    if font_path and os.path.exists(font_path):
        try:
            pil_font = ImageFont.truetype(font_path, int(font_scale * 40)) 
            print(f"🔤 使用字体: {font_path}")
        except Exception as e:
            print(f"⚠️  加载字体 {font_path} 失败: {e}")
    if pil_font is None:
        try:
            pil_font = ImageFont.load_default()
            print("🔤 使用默认字体 (可能不支持中文)。")
        except:
            pil_font = None
            print("⚠️  无法加载默认字体。")

    # --- 10. 生成标签文本 ---
    labels = []
    for info in replacement_infos:
        src_cls = info['source_class']
        tgt_cls = info['target_class']
        src_name = class_names.get(src_cls, f"Class {src_cls}")
        tgt_name = class_names.get(tgt_cls, f"Class {tgt_cls}")
        labels.append(f"{src_name} -> {tgt_name}")

    combined_label = " | ".join(labels)
    print(f"🏷️  准备添加标签: {combined_label}")

    # --- 11. 绘制文本和图例 (使用 PIL) ---
    pil_image = Image.fromarray(cv2.cvtColor(vis_image_bgr_final, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)

    # --- 11a. 绘制顶部文本标签 ---
    text_position = (15, 15) 
    if pil_font:
        try:
            bbox = draw.textbbox(text_position, combined_label, font=pil_font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        except:
            text_width, text_height = draw.textsize(combined_label, font=pil_font)

        draw.rectangle([text_position, (text_position[0] + text_width, text_position[1] + text_height)], fill=font_background_color)
        draw.text(text_position, combined_label, font=pil_font, fill=font_color)
        print("✅ 标签文本 (PIL) 绘制完成。")
    else:
        print("⚠️  无法绘制顶部文本标签 (缺少字体)。")

    # --- 11b. 绘制右侧图例 ---
    if target_classes_in_changes and pil_font:
        print("📊 开始绘制图例...")
        legend_start_x = target_w - legend_margin - 200 # 固定宽度为200像素
        legend_start_y = legend_margin
        legend_height = len(target_classes_in_changes) * (legend_box_size + 5) + 10
        
        draw.rectangle(
            [legend_start_x, legend_start_y, target_w - legend_margin, legend_start_y + legend_height],
            fill=(50, 50, 50, 200), outline=(200, 200, 200), width=1
        )
        
        y_offset = legend_start_y + 5
        sorted_target_classes = sorted(list(target_classes_in_changes))
        for cls_id in sorted_target_classes:
            cls_name = class_names.get(cls_id, f"Class {cls_id}")
            cls_hex_color = lut_colors.get(cls_id, '#000000')
            try:
                cls_rgb_color = hex_to_rgb(cls_hex_color)
            except ValueError:
                cls_rgb_color = (0, 0, 0)
            
            box_coords = [
                legend_start_x + 5, y_offset,
                legend_start_x + 5 + legend_box_size, y_offset + legend_box_size
            ]
            draw.rectangle(box_coords, fill=cls_rgb_color, outline=(255, 255, 255), width=1)
            
            text_x = legend_start_x + 5 + legend_box_size + legend_text_offset
            text_y = y_offset + (legend_box_size // 2) - (int(font_scale * 20) // 2)
            draw.text((text_x, text_y), f"{cls_id}: {cls_name}", font=pil_font, fill=(255, 255, 255))
            
            y_offset += legend_box_size + 5
            
        print("✅ 图例绘制完成。")
    else:
        if not pil_font:
             print("⚠️  无法绘制图例 (缺少字体)。")
        else:
             print("ℹ️  没有变化类别需要绘制图例。")

    vis_image_bgr_final = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    # --- 12. 保存图像为 .png ---
    os.makedirs(save_dir, exist_ok=True)
    tif_name = Path(generated_tif_path).stem
    save_path = os.path.join(save_dir, f"{tif_name}_annotated_color_change_{target_w}x{target_h}.png")
    
    success = cv2.imwrite(save_path, vis_image_bgr_final, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
    if success:
        print(f"💾 带颜色注释和图例的图像已保存至: {save_path}")
    else:
        print(f"❌ 保存带颜色注释和图例的图像失败: {save_path}")


import numpy as np
from scipy.ndimage import label

def extract_class_mask_numpy(sem_map,
                             target_class: int,
                             area_thresh: int,
                             connectivity: int = 4) -> np.ndarray:
    """
    根据语义图提取指定类别的掩码，并去除小面积连通域。

    参数:
        sem_map: np.ndarray, shape [H,W] 或 [1,H,W]
        target_class: 需要提取的类别 id
        area_thresh: 面积阈值 (>=该值的连通域被保留)
        connectivity: 4 或 8
    返回:
        mask: np.uint8 0/1 掩码, shape [H,W]
    """
    if sem_map.ndim == 3:
        if sem_map.shape[0] != 1:
            raise ValueError("仅支持 [H,W] 或 [1,H,W] 输入")
        sem_map = sem_map[0]

    sem_map = np.asarray(sem_map)
    mask = (sem_map == target_class).astype(np.uint8)

    if mask.sum() == 0:
        return mask  # 无该类别

    if connectivity == 4:
        structure = np.array([[0,1,0],
                              [1,1,1],
                              [0,1,0]], dtype=np.uint8)
    elif connectivity == 8:
        structure = np.ones((3,3), dtype=np.uint8)
    else:
        raise ValueError("connectivity 仅支持 4 或 8")

    labeled, num = label(mask, structure=structure)
    if num == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    # 统计每个 label 的像素数量：注意 bincount 第 0 项对应背景
    counts = np.bincount(labeled.ravel())
    # 找到满足面积的标签
    keep_labels = np.where(counts >= area_thresh)[0]
    # 去掉背景标签 0
    keep_labels = keep_labels[keep_labels != 0]
    if len(keep_labels) == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    # 构造保留掩码
    keep_mask = np.isin(labeled, keep_labels).astype(np.uint8)
    mask_image_data = keep_mask * 255

    # 使用 Pillow 将 NumPy 数组转换为图片对象
    image_to_save = Image.fromarray(mask_image_data)

    # 保存图片到文件
    output_filename = "generated_mask.png"
    image_to_save.save(output_filename)

    print(f"掩码已成功保存为 '{output_filename}'")
    return keep_mask[np.newaxis, ...]


def create_change_visualization(
    original_semantic: np.ndarray,
    modified_semantic: np.ndarray,
    generated_image: np.ndarray, # 注意：这里期望是 HWC 格式 (H, W, C)
    mask: np.ndarray,
    # lut_colors: dict, # 类别ID到十六进制颜色的映射 (如果使用这个)
    class_info: dict, # 类别ID到名称和颜色信息的映射 (推荐使用这个, 与你的脚本一致)
    output_path: str,
    contour_thickness: int = 3,
    text_scale: float = 0.6,
    text_thickness: int = 2
):
    """
    在生成图像上通过描边和文字标注变化区域。

    Args:
        original_semantic (np.ndarray): 原始语义图 (H, W)。
        modified_semantic (np.ndarray): 修改后语义图 (H, W)。
        generated_image (np.ndarray): 生成的图像 (H, W, C)，假设是 RGB [0, 1] float 或 [0, 255] uint8。
        mask (np.ndarray): 应用于生成的掩码 (H, W)，0 或 1。
        class_info (dict): 类别ID到信息的映射，例如 {1: {'name': 'Bareland', 'color': [128, 0, 0], 'hex': '#800000'}, ...}
        output_path (str): 保存可视化结果的路径。
        contour_thickness (int): 轮廓线的粗细。
        text_scale (float): 文字大小。
        text_thickness (int): 文字粗细。
    """
    print("=== 生成变化区域可视化图 (描边+标注) ===")
    
    # 1. 确保输入格式正确
    if generated_image.ndim != 3 or generated_image.shape[2] not in [3, 4]:
        raise ValueError("generated_image 必须是 (H, W, 3) 或 (H, W, 4) 的 RGB(A) 图像")
    
    # 确保图像数据是 [0, 255] uint8 的 BGR 格式 (OpenCV 使用 BGR)
    if generated_image.dtype != np.uint8:
        if generated_image.max() <= 1.0:
            vis_image = (generated_image * 255).astype(np.uint8)
        else:
            vis_image = np.clip(generated_image, 0, 255).astype(np.uint8)
    else:
        vis_image = generated_image.copy()
    
    # 转换为 BGR (因为 OpenCV 用 BGR)
    if vis_image.shape[2] >= 3:
        vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
    else:
        # 如果只有1或2个通道，复制到3通道
        vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)

    # 确保语义图是 2D
    if original_semantic.ndim == 3:
        orig_sem = original_semantic[0]
    else:
        orig_sem = original_semantic
    if modified_semantic.ndim == 3:
        mod_sem = modified_semantic[0]
    else:
        mod_sem = modified_semantic

    # 确保掩码是 2D
    if mask.ndim == 3:
        mask_2d = mask[0] > 0.5 # 转为 bool
    else:
        mask_2d = mask > 0.5

    # 2. 找出发生变化的像素 (且在掩码区域内)
    change_mask = (orig_sem != mod_sem) & mask_2d

    if not np.any(change_mask):
        print("  警告: 没有检测到任何变化像素。")
        # 仍然保存原始生成图像或一个副本
        cv2.imwrite(output_path, vis_image_bgr)
        print(f"  已保存无变化标注的可视化图: {output_path}")
        return

    # 3. 找出所有唯一的 "变化对" (from_class, to_class)
    # 使用 np.unique 找到 change_mask 区域内所有唯一的 (from, to) 组合
    change_indices = np.where(change_mask)
    from_classes = orig_sem[change_indices]
    to_classes = mod_sem[change_indices]
    
    # 创建变化对数组并找出唯一对
    change_pairs = np.array(list(zip(from_classes, to_classes)))
    unique_pairs = np.unique(change_pairs, axis=0)

    print(f"  检测到的变化对: {unique_pairs}")

    # 4. 为每种变化对绘制轮廓和标注
    annotated_image = vis_image_bgr.copy()
    processed_regions = [] # 记录已处理的变化区域，避免重复绘制

    for from_cls, to_cls in unique_pairs:
        # 创建特定变化对的掩码
        specific_change_mask = (orig_sem == from_cls) & (mod_sem == to_cls) & mask_2d

        if not np.any(specific_change_mask):
            continue

        # --- 绘制轮廓 ---
        # 将掩码转换为 uint8 用于 findContours
        contour_mask_uint8 = (specific_change_mask * 255).astype(np.uint8)
        
        # 查找轮廓 (使用 cv2.RETR_EXTERNAL 只查找外轮廓)
        contours, _ = cv2.findContours(contour_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            continue

        # 获取目标类别的颜色信息 (用于轮廓颜色)
        # 优先使用 class_info 中的 'color' (BGR格式)，如果没有则尝试从 'hex' 转换
        to_class_info = class_info.get(to_cls, {})
        color_bgr = to_class_info.get('color', [0, 255, 0]) # 默认绿色 BGR
        if len(color_bgr) == 3:
             # 确保是 BGR
             pass
        elif 'hex' in to_class_info:
            # 从 hex 转换为 BGR
            hex_color = to_class_info['hex'].lstrip('#')
            rgb_color = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            color_bgr = (rgb_color[2], rgb_color[1], rgb_color[0]) # RGB -> BGR
        else:
             color_bgr = (0, 255, 0) # 默认 BGR 绿色

        # 绘制所有找到的轮廓
        cv2.drawContours(annotated_image, contours, -1, color_bgr, contour_thickness)

        # --- 添加文字标注 ---
        # 为每个轮廓添加标注可能会很拥挤。我们为每种变化对添加一个总体标注。
        # 策略：找到变化区域的中心点，在该点附近放置文字。
        
        # 合并所有轮廓点，计算整体边界框和中心
        all_points = np.vstack(contours) # Shape: (N, 1, 2)
        x, y, w, h = cv2.boundingRect(all_points)
        center_x = x + w // 2
        center_y = y + h // 2

        # 获取类别名称
        from_name = class_info.get(from_cls, {}).get('name', f'Class {from_cls}')
        to_name = class_info.get(to_cls, {}).get('name', f'Class {to_cls}')
        label_text = f"{from_name}->{to_name}"

        # --- 放置文字 ---
        # 1. 确定文字大小
        (text_width, text_height), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, text_scale, text_thickness)
        
        # 2. 确定文字放置位置 (尝试放在变化区域中心上方)
        text_x = max(0, min(center_x - text_width // 2, annotated_image.shape[1] - text_width))
        text_y = max(text_height + baseline, min(center_y - 10, annotated_image.shape[0] - baseline)) # 稍微向上偏移

        # 3. 绘制文字背景 (可选，提高可读性)
        # 背景矩形
        cv2.rectangle(
            annotated_image,
            (text_x - 5, text_y - text_height - baseline - 5),
            (text_x + text_width + 5, text_y + baseline + 5),
            (0, 0, 0), # 黑色背景
            -1 # 填充
        )

        # 4. 绘制文字本身
        cv2.putText(
            annotated_image,
            label_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            (255, 255, 255), # 白色文字
            text_thickness,
            cv2.LINE_AA
        )

        processed_regions.append((from_cls, to_cls))

    # 5. 保存结果
    try:
        success = cv2.imwrite(output_path, annotated_image)
        if success:
            print(f"  ✅ 已保存变化可视化图: {output_path}")
        else:
            print(f"  ❌ 保存变化可视化图失败: {output_path}")
    except Exception as e:
        print(f"  ❌ 保存图像时出错: {e}")

def random_drop_classes(semantic_map, class_info, drop_rate=0.2, background_id=0):
    """
    随机选择语义图中的某些类别并将其替换为背景。
    """
    unique_ids = np.unique(semantic_map)
    # 过滤掉背景 ID 本身
    candidate_ids = [i for i in unique_ids if i != background_id]
    
    # 计算需要删除的类别数量
    num_to_drop = int(len(candidate_ids) * drop_rate)
    
    if num_to_drop > 0:
        ids_to_drop = random.sample(candidate_ids, num_to_drop)
        new_semantic = semantic_map.copy()
        for idx in ids_to_drop:
            new_semantic[new_semantic == idx] = background_id
        return new_semantic, ids_to_drop
    return semantic_map, []
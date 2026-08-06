# skysa_load.py
import torch
import numpy as np
from PIL import Image
from typing import Union, Dict
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rasterio
import matplotlib.pyplot as plt
import glob
import json
from models import CustomDualEncoderInpaintPipeline
from models import MaskgetPipeline
from .generate_colorful_single import visualize_changes_on_generated_image    
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import json
from matplotlib.colors import to_hex
import shutil
import cv2
class_info_openearthmap = {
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

class_info_Vaihingen = {
    0: {'name': 'impermeable surface', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
    1: {'name': 'building', 'color': [0, 0, 255], 'hex': '#0000FF'},
    2: {'name': 'low vegetation', 'color': [0, 255, 255], 'hex': '#00FFFF'},
    3: {'name': 'tree', 'color': [0, 255, 0], 'hex': '#00FF00'},
    4: {'name': 'car', 'color': [255, 204, 0], 'hex': '#FFCC00'},
    5: {'name': 'clutter', 'color': [255, 0, 0], 'hex': '#FF0000'},
    6: {'name': 'clutter', 'color': [255, 0, 0], 'hex': '#FF0000'}
}

class_info_DeepGlobe = {
    0: {'name': 'urban_land', 'color': [0, 255, 255], 'hex': '#00FFFF'},
    1: {'name': 'agriculture_land', 'color': [255, 255, 0], 'hex': '#FFFF00'},
    2: {'name': 'rangeland', 'color': [255, 0, 255], 'hex': '#FF00FF'},
    3: {'name': 'forest_land', 'color': [0, 255, 0], 'hex': '#00FF00'},
    4: {'name': 'water', 'color': [0, 0, 255], 'hex': '#0000FF'},
    5: {'name': 'barren_land', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
    255: {'name': 'ignore', 'color': [0, 0, 0], 'hex': '#000000'}
}


class_info_flair = {
    0: {'name': 'background', 'color': [0, 0, 0], 'hex': '#000000'},
    1: {'name': 'building', 'color': [219, 14, 154], 'hex': '#db0e9a'},
    2: {'name': 'pervious surface', 'color': [147, 142, 123], 'hex': '#938e7b'},
    3: {'name': 'road', 'color': [248, 12, 0], 'hex': '#f80c00'},
    4: {'name': 'bare soil', 'color': [169, 113, 1], 'hex': '#a97101'},
    5: {'name': 'water', 'color': [21, 83, 174], 'hex': '#1553ae'},
    6: {'name': 'coniferous trees', 'color': [25, 74, 38], 'hex': '#194a26'},
    7: {'name': 'deciduous trees', 'color': [70, 228, 131], 'hex': '#46e483'},
    8: {'name': 'brushwood', 'color': [243, 166, 13], 'hex': '#f3a60d'},
    9: {'name': 'vineyard', 'color': [102, 0, 130], 'hex': '#660082'},
    10: {'name': 'grass', 'color': [85, 255, 0], 'hex': '#55ff00'},
    11: {'name': 'agricultural vegetation', 'color': [255, 243, 13], 'hex': '#fff30d'},
    12: {'name': 'plowed land', 'color': [228, 223, 124], 'hex': '#e4df7c'},
    13: {'name': 'swimming pool', 'color': [61, 230, 235], 'hex': '#3de6eb'},
    14: {'name': 'snow', 'color': [255, 255, 255], 'hex': '#ffffff'},
    15: {'name': 'cut', 'color': [138, 179, 160], 'hex': '#8ab3a0'},
    16: {'name': 'mixed', 'color': [107, 113, 79], 'hex': '#6b714f'},
    17: {'name': 'lignous', 'color': [197, 220, 66], 'hex': '#c5dc42'},
    18: {'name': 'greenhouse', 'color': [153, 153, 255], 'hex': '#9999ff'},
    19: {'name': 'other', 'color': [0, 0, 0], 'hex': '#000000'}
}
class_info_gid = {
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

class_info_combined = {
    0: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'},
    1: {'name': 'Bareland', 'color': [128, 0, 0], 'hex': '#800000'},
    2: {'name': 'Rangeland', 'color': [0, 255, 36], 'hex': '#00FF24'},
    3: {'name': 'Developedspace', 'color': [148, 148, 148], 'hex': '#949494'},
    4: {'name': 'Road', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
    5: {'name': 'Tree', 'color': [34, 97, 38], 'hex': '#226126'},
    6: {'name': 'Water', 'color': [0, 69, 255], 'hex': '#0045FF'},
    7: {'name': 'Agricultureland', 'color': [75, 181, 73], 'hex': '#4BB549'},
    8: {'name': 'Building', 'color': [222, 31, 7], 'hex': '#DE1F07'},
    9: {'name': 'impermeable surface', 'color': [200, 200, 200], 'hex': '#C8C8C8'},
    10: {'name': 'low vegetation', 'color': [144, 238, 144], 'hex': '#90EE90'},
    11: {'name': 'car', 'color': [255, 204, 0], 'hex': '#FFCC00'},
    12: {'name': 'clutter', 'color': [255, 0, 0], 'hex': '#FF0000'},
    13: {'name': 'clutter', 'color': [255, 0, 0], 'hex': '#FF0000'},
    14: {'name': 'pervious surface', 'color': [210, 180, 140], 'hex': '#D2B48C'},
    15: {'name': 'bare soil', 'color': [169, 113, 1], 'hex': '#A97101'},
    16: {'name': 'coniferous trees', 'color': [25, 74, 38], 'hex': '#194A26'},
    17: {'name': 'deciduous trees', 'color': [70, 228, 131], 'hex': '#46E483'},
    18: {'name': 'brushwood', 'color': [243, 166, 13], 'hex': '#F3A60D'},
    19: {'name': 'vineyard', 'color': [102, 0, 130], 'hex': '#660082'},
    20: {'name': 'grass', 'color': [85, 255, 0], 'hex': '#55FF00'},
    21: {'name': 'agricultural vegetation', 'color': [255, 243, 13], 'hex': '#FFF30D'},
    22: {'name': 'plowed land', 'color': [228, 223, 124], 'hex': '#E4DF7C'},
    23: {'name': 'swimming pool', 'color': [61, 230, 235], 'hex': '#3DE6EB'},
    24: {'name': 'snow', 'color': [240, 240, 255], 'hex': '#F0F0FF'},
    25: {'name': 'cut', 'color': [138, 179, 160], 'hex': '#8AB3A0'},
    26: {'name': 'mixed', 'color': [107, 113, 79], 'hex': '#6B714F'},
    27: {'name': 'lignous', 'color': [197, 220, 66], 'hex': '#C5DC42'},
    28: {'name': 'greenhouse', 'color': [153, 153, 255], 'hex': "#1E1E33"},
    29: {'name': 'other', 'color': [0, 0, 0], 'hex': '#000000'},
    30: {'name': 'waterbody', 'color': [0, 119, 190], 'hex': '#0077BE'},
    31: {'name': 'mountain range', 'color': [139, 137, 137], 'hex': '#8B8989'},
    32: {'name': 'industrial land', 'color': [102, 111, 87], 'hex': '#666F57'},
    33: {'name': 'urban residential', 'color': [151, 187, 86], 'hex': '#97BB56'},
    34: {'name': 'rural residential', 'color': [166, 210, 216], 'hex': '#A6D2D8'},
    35: {'name': 'traffic land', 'color': [136, 159, 183], 'hex': '#889FB7'},
    36: {'name': 'paddy field', 'color': [167, 123, 113], 'hex': '#A77B71'},
    37: {'name': 'irrigated land', 'color': [185, 178, 211], 'hex': '#B9B2D3'},
    38: {'name': 'dry cropland', 'color': [156, 134, 147], 'hex': '#9C8693'},
    39: {'name': 'garden plot', 'color': [197, 175, 198], 'hex': '#C5AFC6'},
    40: {'name': 'arbor woodland', 'color': [144, 172, 197], 'hex': '#90ACC5'},
    41: {'name': 'shrub land', 'color': [182, 146, 106], 'hex': '#B6926A'},
    42: {'name': 'natural grassland', 'color': [157, 192, 130], 'hex': '#9DC082'},
    43: {'name': 'artificial grassland', 'color': [173, 135, 179], 'hex': '#AD87B3'},
    44: {'name': 'river', 'color': [168, 157, 197], 'hex': '#A89DC5'},
    45: {'name': 'lake', 'color': [141, 166, 148], 'hex': '#8DA694'},
    46: {'name': 'pond', 'color': [156, 176, 146], 'hex': '#9CB092'},
    47: {'name': 'background', 'color': [0, 0, 0], 'hex': '#000000'},
    48: {'name': 'wetland', 'color': [0, 150, 136], 'hex': '#009688'},  # 新增：湿地
    49: {'name': 'collapsed buildings', 'color': [76, 175, 80], 'hex': '#4CAF50'},  # 新增：城市公园（混合植被+人工）
    50: {'name': 'airport runway', 'color': [96, 125, 139], 'hex': '#607D8B'},  # 新增：交通基础设施
    51: {'name': 'solar farm', 'color': [255, 152, 0], 'hex': '#FF9800'},  # 新增：新能源设施
    52: {'name': 'urban_land', 'color': [0, 255, 255], 'hex': '#00FFFF'},
    53: {'name': 'agriculture_land', 'color': [255, 255, 0], 'hex': '#FFFF00'},
    54: {'name': 'rangeland', 'color': [255, 0, 255], 'hex': '#FF00FF'},
    55: {'name': 'forest_land', 'color': [0, 255, 0], 'hex': '#00FF00'},
    56: {'name': 'water', 'color': [0, 0, 255], 'hex': '#0000FF'},
    57: {'name': 'barren_land', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
    255: {'name': 'ignore', 'color': [0, 0, 0], 'hex': '#000000'}
}


def convert_pipeline_class_info_to_t2l_format(pipeline_class_info: Dict[int, Dict[str, Any]]) -> Dict[int, str]:
    t2l_class_info = {}
    for class_id, class_data in pipeline_class_info.items():
        if isinstance(class_data, dict):
            class_name = class_data.get('name', f'Unknown_{class_id}')
        else:
            class_name = str(class_data)
        t2l_class_info[class_id] = class_name
    return t2l_class_info

def save_used_classes_legend(
    semantic_map: np.ndarray,
    class_info: Dict[int, Dict[str, Any]],
    save_path: str,
    title: str = "Used Classes Legend"
):
    """
    仅保存语义图中实际出现的类别的图例。
    
    Args:
        semantic_map: 语义分割图，shape (H, W) 或 (1, H, W)
        class_info: 完整的类别信息 {id: {'name', 'color', ...}}
        save_path: 保存路径
        title: 图例标题
    """
    # 确保是 2D
    if semantic_map.ndim == 3:
        if semantic_map.shape[0] == 1:
            semantic_map = semantic_map[0]
        else:
            # 如果是 one-hot 或多通道，这里不适用；假设是整数标签图
            raise ValueError("语义图应为整数标签图 (H, W) 或 (1, H, W)")
    
    # 获取唯一类别 ID（忽略 255 等 ignore label，只保留 class_info 中定义的）
    unique_ids = np.unique(semantic_map)
    used_class_info = {}
    
    for cls_id in unique_ids:
        cls_id = int(cls_id)
        # 跳过无效值（如 255）或不在 class_info 中的 ID
        if cls_id in class_info:
            used_class_info[cls_id] = class_info[cls_id]
    
    if not used_class_info:
        print("⚠️ 语义图中未找到有效的类别，跳过图例保存")
        return

    # 按类别 ID 排序
    sorted_items = sorted(used_class_info.items(), key=lambda x: x[0])
    names = [item[1]['name'] for item in sorted_items]
    colors = [np.array(item[1]['color']) / 255.0 for item in sorted_items]  # 归一化到 [0,1]

    # 创建图例
    fig, ax = plt.subplots(figsize=(6, max(2, len(names) * 0.35)))
    ax.axis('off')
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[i], edgecolor='black', linewidth=0.5)
        for i in range(len(names))
    ]
    ax.legend(
        legend_elements,
        names,
        loc='center',
        frameon=True,
        fancybox=True,
        shadow=False,
        fontsize=10,
        title=title,
        title_fontsize=12
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ 已保存实际使用类别的图例: {save_path}")

def build_class_info_for_image(base_name: str, color_scheme: str = "tab10",JSONL_PATH = "/home/user/datasets/dataset_release/skysa_dataset.jsonl") -> Dict[int, Dict[str, Any]]:
    """
    根据 JSONL 文件中当前图像的 ann_list，构建 class_info 字典。
    
    Args:
        base_name: 图像的 base 名称（不含扩展名），如 "millionaid_P0009151"
        color_scheme: matplotlib 颜色方案，如 "tab10", "Set3", "hsv" 等
    
    Returns:
        dict: {category_id: {'name': str, 'color': [R,G,B], 'hex': str}}
    """
    # Step 1: 从 JSONL 中查找当前图像的 ann_list
    ann_list = None
    if not os.path.exists(JSONL_PATH):
        raise FileNotFoundError(f"JSONL 文件不存在: {JSONL_PATH}")
    
    with open(JSONL_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except:
                continue
            flickr_url = data.get("flickr_url", "")
            if flickr_url.startswith("img_dir/"):
                candidate_base = os.path.splitext(flickr_url[len("img_dir/"):])[0]
            else:
                candidate_base = os.path.splitext(os.path.basename(flickr_url))[0]
            
            if candidate_base == base_name:
                ann_list = data.get("ann_list", [])
                break

    if ann_list is None or len(ann_list) == 0:
        print(f"⚠️ 未找到图像 {base_name} 的标注信息，返回空 class_info")
        return {}

    cat_id_to_name = {}
    for item in ann_list:
        cat_id = item['category_id']
        cat_name = item['category_name']
        if cat_id in cat_id_to_name:
            if cat_id_to_name[cat_id] != cat_name:
                print(f"⚠️ 类别 ID {cat_id} 有多个名称: {cat_id_to_name[cat_id]} vs {cat_name}，保留第一个")
        else:
            cat_id_to_name[cat_id] = cat_name

    sorted_items = sorted(cat_id_to_name.items())
    category_ids = [cid for cid, _ in sorted_items]
    category_names = [name for _, name in sorted_items]
    n_classes = len(category_ids)
    try:
        cmap = plt.get_cmap(color_scheme)
        if hasattr(cmap, 'colors') and len(cmap.colors) >= n_classes:
            colors = cmap.colors[:n_classes]
        else:
            colors = [cmap(i / max(1, n_classes - 1)) for i in range(n_classes)]
    except:
        # fallback
        cmap = plt.get_cmap('tab20')
        colors = [cmap(i / max(1, n_classes - 1)) for i in range(n_classes)]
    class_info = {}
    for i, (cat_id, cat_name) in enumerate(sorted_items):
        color_float = colors[i][:3]  # 忽略 alpha
        color_rgb = [int(c * 255) for c in color_float]
        color_hex = to_hex(color_float)
        class_info[cat_id] = {
            'name': cat_name,
            'color': color_rgb,
            'hex': color_hex
        }

    return class_info


def load_jsonl_map(jsonl_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """加载 JSONL 文件，返回 {base_name: ann_list} 的映射"""
    jsonl_map = {}
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"JSONL 文件不存在: {jsonl_path}")
    with open(jsonl_path, 'r', encoding='utf-8') as f:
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
    print(f"✅ 加载了 {len(jsonl_map)} 条标注记录")
    return jsonl_map

def build_extended_class_info(class_info_current: Dict[int, Dict[str, Any]], 
                             return_string_format: bool = False) -> Dict[int, str]:
    """
    将当前图像的 class_info_current 合并到全局 class_info_combined 中。
    如果类别名称已存在，则复用；否则追加新类别。
    
    Args:
        class_info_current: 当前图像的类别信息，格式为 {id: {'name': str, 'color': list, 'hex': str}}
        return_string_format: 如果为 True，返回 {id: class_name}；如果为 False，返回 {id: {'name': str, 'color': list, 'hex': str}}
    
    Returns:
        新的 extended_class_info
    """
    # 创建深拷贝（避免修改原始 combined）
    if return_string_format:
        # 返回字符串格式 {id: class_name}
        extended = {k: v for k, v in class_info_combined.items()}
        
        if not class_info_current:
            return extended

        # 构建 name -> id 的反向映射，用于快速查找
        name_to_existing = {v: k for k, v in extended.items() if isinstance(v, str)}

        # 获取下一个可用 ID（用于新类别）
        next_id = max(extended.keys()) + 1 if extended else 0

        # 按原始 category_id 排序，保证处理顺序一致
        sorted_items = sorted(class_info_current.items())

        for orig_id, info in sorted_items:
            name = info['name']
            if name in name_to_existing:
                # 已存在：可选打印提示
                existing_id = name_to_existing[name]
                print(f"[跳过] '{name}' (原ID: {orig_id}) 已存在，ID: {existing_id}")
            else:
                # 新类别：追加
                extended[next_id] = name
                name_to_existing[name] = next_id  # 更新映射
                print(f"[新增] '{name}' (原ID: {orig_id}) → 新ID: {next_id}")
                next_id += 1

        return extended
    else:
        # 返回字典格式（原始行为）
        extended = {k: v.copy() if isinstance(v, dict) else v for k, v in class_info_combined.items()}
        
        if not class_info_current:
            return extended

        # 构建 name -> (id, info) 的反向映射，用于快速查找
        name_to_existing = {}
        for cid, info in extended.items():
            if isinstance(info, dict) and 'name' in info:
                name_to_existing[info['name']] = (cid, info)

        # 获取下一个可用 ID（用于新类别）
        next_id = max(extended.keys()) + 1 if extended else 0

        # 按原始 category_id 排序，保证处理顺序一致
        sorted_items = sorted(class_info_current.items())

        for orig_id, info in sorted_items:
            name = info['name']
            if name in name_to_existing:
                # 已存在：可选打印提示，或校验颜色一致性
                existing_id, existing_info = name_to_existing[name]
                # 可选：检查颜色是否一致（如果不一致可 warning）
                if existing_info.get('color') != info['color']:
                    print(f"⚠️ 类别 '{name}' 颜色不一致: "
                          f"已存在 {existing_info.get('color')} vs 当前 {info['color']}")
                # 不做任何操作，复用已有条目
                print(f"[跳过] '{name}' (原ID: {orig_id}) 已存在，ID: {existing_id}")
            else:
                # 新类别：追加
                extended[next_id] = {
                    'name': name,
                    'color': info['color'],
                    'hex': info['hex']
                }
                name_to_existing[name] = (next_id, extended[next_id])  # 更新映射
                print(f"[新增] '{name}' (原ID: {orig_id}) → 新ID: {next_id}")
                next_id += 1

        return extended

def convert_semantic_map_to_combined(
    semantic_map: Union[np.ndarray, torch.Tensor],
    dataset_name: str,
    skysa_ann_list: Optional[List[Dict[str, Any]]] = None,
    skysa_class_info: Optional[Dict[int, Union[Dict[str, Any], str]]] = None  # 支持字符串或字典
) -> np.ndarray:
    if isinstance(semantic_map, torch.Tensor):
        semantic_map = semantic_map.cpu().numpy()
    input_map_numpy = semantic_map

    if dataset_name.lower() == 'skysa':
        if skysa_ann_list is None:
            raise ValueError("当 dataset_name='skysa' 时，必须提供 skysa_ann_list")
        if skysa_class_info is None:
            raise ValueError("当 dataset_name='skysa' 时，必须提供 skysa_class_info")

        name_to_local_id = {}
        for local_id, info in skysa_class_info.items():
            if isinstance(info, str):
                # 字符串格式: {id: "class_name"}
                name_to_local_id[info.lower().strip()] = local_id
            elif isinstance(info, dict) and 'name' in info:
                # 字典格式: {id: {'name': "class_name", ...}}
                name_to_local_id[info['name'].lower().strip()] = local_id
            else:
                # 未知格式，跳过
                continue

        # Step 2: 从 ann_list 构建原始 category_id -> name
        cat_id_to_name = {}
        for item in skysa_ann_list:
            cat_id = item['category_id']
            name = item['category_name'].lower().strip()
            if cat_id in cat_id_to_name:
                if cat_id_to_name[cat_id] != name:
                    print(f"⚠️ skysa 中 category_id {cat_id} 有多个名称: {cat_id_to_name[cat_id]} vs {name}")
            else:
                cat_id_to_name[cat_id] = name

        if not cat_id_to_name:
            return np.zeros_like(input_map_numpy, dtype=np.int32)

        # Step 3: 构建原始 ID → local ID 的映射
        src_id_to_local_id = {}
        background_id = name_to_local_id.get('background', 0)  # fallback

        for src_id, name in cat_id_to_name.items():
            if name in name_to_local_id:
                src_id_to_local_id[src_id] = name_to_local_id[name]
            else:
                # 如果 ann_list 中的 name 不在 class_info 中（理论上不应发生）
                print(f"⚠️ 类别名称 '{name}' 在 skysa_class_info 中未找到，映射到 background ({background_id})")
                src_id_to_local_id[src_id] = background_id

        # Step 4: 构建 lookup table
        max_src_id = max(src_id_to_local_id.keys()) if src_id_to_local_id else 0
        lookup_size = max(max_src_id + 1, 256)  # 至少覆盖 0-255
        lookup_table = np.full(lookup_size, fill_value=background_id, dtype=np.int32)

        for src_id, local_id in src_id_to_local_id.items():
            if src_id < len(lookup_table):
                lookup_table[src_id] = local_id

        # Step 5: 应用映射
        valid_mask = (input_map_numpy >= 0) & (input_map_numpy < len(lookup_table))
        converted_map = np.where(
            valid_mask,
            lookup_table[input_map_numpy.astype(np.int32)],
            background_id
        )
        return converted_map

    # ========== 非 skysa 数据集（支持字符串格式的 class_info_combined）==========
    source_class_infos = {
        'openearthmap': class_info_openearthmap,
        'vaihingen': class_info_Vaihingen,
        'flair': class_info_flair,
        'gid': class_info_gid,
        'postdam': class_info_Vaihingen,  # 假设 postdam 使用与 vaihingen 相同的 class_info
        'deepglobe':class_info_DeepGlobe
    }
    
    if dataset_name.lower() not in source_class_infos:
        raise ValueError(f"数据集名称 '{dataset_name}' 无效。请从 {list(source_class_infos.keys())} 中选择。")
    
    source_info = source_class_infos[dataset_name.lower()]
    
    # 构建 combined_class_name_to_id 映射（支持字符串格式的 class_info_combined）
    combined_name_to_id = {}
    for combined_id, combined_info in class_info_combined.items():
        if isinstance(combined_info, str):
            # 字符串格式: {id: "class_name"}
            combined_name_to_id[combined_info.lower()] = combined_id
        elif isinstance(combined_info, dict) and 'name' in combined_info:
            # 字典格式: {id: {'name': "class_name", ...}}
            combined_name_to_id[combined_info['name'].lower()] = combined_id
    
    default_combined_id = combined_name_to_id.get('background', 0)
    
    max_source_id = max(source_info.keys())
    lookup_table = np.full(max_source_id + 1, fill_value=default_combined_id, dtype=np.int32)
    
    for source_id, source_data in source_info.items():
        if isinstance(source_data, str):
            # 字符串格式: {id: "class_name"}
            source_name = source_data.lower()
        elif isinstance(source_data, dict) and 'name' in source_data:
            # 字典格式: {id: {'name': "class_name", ...}}
            source_name = source_data['name'].lower()
        else:
            # 未知格式，跳过
            continue
            
        combined_id = combined_name_to_id.get(source_name, default_combined_id)
        lookup_table[source_id] = combined_id
        # print(f"映射: {source_name} (源ID: {source_id}) -> 组合ID: {combined_id}")
    
    if input_map_numpy.ndim == 2 or input_map_numpy.ndim == 3:
        converted_map = lookup_table[input_map_numpy.astype(np.int32)]
    else:
        raise ValueError(f"不支持的输入形状: {input_map_numpy.shape}")
    
    return converted_map


def dataset_type_get(img_path):
    filename = os.path.basename(img_path)
    current_dataset = None
    if filename.startswith("flair"):
        current_dataset = "flair"
    elif filename.startswith("openearthmap"):
        current_dataset = "openearthmap"
    else:
        current_dataset = "openearthmap" # 默认兜底
        print(f"⚠️  未知文件前缀，默认使用: {current_dataset}")
    return current_dataset

def save_visualization_pair(img_path: str, mask_array: np.ndarray, save_dir: str):
    """
    保存原图和Mask到指定目录，用于可视化检查
    Args:
        img_path: 原始图片路径
        mask_array: Mask 数组 (可以是 bool, 0-1, 或 0-255)
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    
    # ===========================
    # 1. 处理并保存 Mask
    # ===========================
    # 确保是单通道 (H, W)
    if mask_array.ndim == 3:
        mask_array = mask_array[:, :, 0]
        
    # 归一化为 0-255 的 uint8
    if mask_array.dtype == bool:
        mask_uint8 = (mask_array * 255).astype(np.uint8)
    elif mask_array.max() <= 1:
        mask_uint8 = (mask_array * 255).astype(np.uint8)
    else:
        mask_uint8 = mask_array.astype(np.uint8)

    save_mask_name = f"{base_name}_mask.png"
    save_mask_path = os.path.join(save_dir, save_mask_name)
    Image.fromarray(mask_uint8).save(save_mask_path)
    
    # ===========================
    # 2. 保存原图 (副本)
    # ===========================
    # 读取原图并保存为 PNG，方便查看
    try:
        original_img = Image.open(img_path).convert("RGB")
        save_img_name = f"{base_name}_orig.png"
        save_img_path = os.path.join(save_dir, save_img_name)
        original_img.save(save_img_path)
        
        print(f"💾 [保存成功]\n   ├─ 原图: {save_img_name}\n   └─ Mask: {save_mask_name}")
    except Exception as e:
        print(f"⚠️ 保存原图副本失败: {e}")

# ==============================================================================
# 🛠️ [新增] 结果保存与可视化工具函数
# ==============================================================================

def colorize_semantic_map(semantic_map, class_info):
    """将语义图 ID 映射为 RGB 颜色"""
    if semantic_map.ndim == 3:
        semantic_map = semantic_map[0]  # (1, H, W) -> (H, W)
    elif semantic_map.ndim == 4:
        semantic_map = semantic_map[0, 0] # 防御性编程

    h, w = semantic_map.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)

    for cid, info in class_info.items():
        # 获取颜色，兼容不同格式的 class_info
        if isinstance(info, dict) and 'color' in info:
            color = info['color']
        else:
            # 如果没有颜色信息，生成一个固定的随机色
            np.random.seed(int(cid))
            color = np.random.randint(0, 255, 3).tolist()
        
        # 赋值颜色 (OpenCV使用BGR，PIL使用RGB，这里默认生成RGB)
        color_img[semantic_map == int(cid)] = color
        
    return color_img

def save_experiment_results(
    save_dir,
    base_name,
    original_img_path,
    generated_img_np,
    original_semantic,   
    t2l_semantic,        
    final_semantic,      
    combined_masks,
    class_info,
    log_data
):
    """保存所有实验过程文件，包含三阶段语义图可视化 + 图例"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. 保存原图 (t1)
    shutil.copy(original_img_path, os.path.join(save_dir, f"{base_name}_1_original_img.png"))
    
    # 2. 保存生成图 (t2)
    if isinstance(generated_img_np, list): generated_img_np = generated_img_np[0]
    if generated_img_np.ndim == 4: generated_img_np = generated_img_np[0]
    
    if generated_img_np.max() <= 1.0:
        gen_img = (generated_img_np * 255).astype(np.uint8)
    else:
        gen_img = generated_img_np.astype(np.uint8)
        
    Image.fromarray(gen_img).save(os.path.join(save_dir, f"{base_name}_2_generated_img.png"))
    
    # 3. 保存语义图的三阶段演变 (自动上色)
    # (A) 原始输入
    vis_original = colorize_semantic_map(original_semantic, class_info)
    Image.fromarray(vis_original).save(os.path.join(save_dir, f"{base_name}_3_semantic_A_original.png"))
    
    # (B) Flux 布局生成后
    vis_flux = colorize_semantic_map(t2l_semantic, class_info)
    Image.fromarray(vis_flux).save(os.path.join(save_dir, f"{base_name}_3_semantic_B_flux.png"))
    
    # (C) VLM 修改后 (最终)
    vis_final = colorize_semantic_map(final_semantic, class_info)
    Image.fromarray(vis_final).save(os.path.join(save_dir, f"{base_name}_3_semantic_C_final.png"))
    
    # 4. 保存 Mask (可视化重绘区域)
    final_mask_vis = np.zeros_like(vis_original[:,:,0], dtype=np.float32)
    
    # 兼容性处理：Mask 可能是 None, List, Array, Tensor
    if combined_masks is not None:
        masks_to_process = combined_masks if isinstance(combined_masks, list) else [combined_masks]
            
        for m in masks_to_process:
            if isinstance(m, torch.Tensor): m = m.cpu().numpy()
            m = np.array(m)
            
            if m.ndim == 4: m = m[0, 0]
            elif m.ndim == 3: m = m[0]
            
            if m.shape != final_mask_vis.shape:
                m = cv2.resize(m, (final_mask_vis.shape[1], final_mask_vis.shape[0]), interpolation=cv2.INTER_NEAREST)
                
            final_mask_vis = np.maximum(final_mask_vis, m)
            
    Image.fromarray((final_mask_vis * 255).astype(np.uint8)).save(os.path.join(save_dir, f"{base_name}_4_inpainting_mask.png"))
    
    # 5. 🔥 [新增] 保存图例 (Legend)
    legend_path = os.path.join(save_dir, f"{base_name}_0_legend.png") # 0开头方便排序在前面
    try:
        create_visual_legend(class_info, legend_path)
    except Exception as e:
        print(f"⚠️ 图例生成失败: {e}")

    # 6. 保存详细日志
    log_path = os.path.join(save_dir, f"{base_name}_log.json")
    def convert_numpy(obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=4, ensure_ascii=False, default=convert_numpy)
        
    print(f"✅ 结果已保存至: {save_dir} (含图例)")

def create_visual_legend(class_info, save_path):
    """
    根据 class_info 生成可视化的图例图片
    """
    # 配置参数
    block_size = 40      # 色块大小
    padding = 10         # 间距
    text_size = 20       # 字体预留高度
    row_height = block_size + padding
    
    # 计算画布大小
    num_classes = len(class_info)
    # 假设单列显示
    img_height = num_classes * row_height + padding
    img_width = 300      # 固定宽度
    
    # 创建白色背景
    legend_img = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
    
    # 简单的字体绘制需要 OpenCV 或 PIL (这里用 OpenCV 比较方便配合 numpy)
    # 如果没有 cv2.putText 也可以用 PIL.ImageDraw
    
    y_offset = padding
    
    sorted_ids = sorted(class_info.keys())
    
    for cid in sorted_ids:
        info = class_info[cid]
        
        # 获取颜色
        if isinstance(info, dict) and 'color' in info:
            color = info['color'] # RGB
        else:
            # 如果没有预设颜色，使用随机种子生成固定颜色
            np.random.seed(int(cid))
            color = np.random.randint(0, 255, 3).tolist()
            
        # 获取名称
        if isinstance(info, dict):
            name = info.get('name', str(cid))
        else:
            name = str(info)
            
        # 绘制色块 (OpenCV 使用 BGR，所以要转换一下)
        # color is RGB -> BGR for cv2
        bgr_color = (int(color[2]), int(color[1]), int(color[0]))
        
        # 画矩形
        cv2.rectangle(legend_img, 
                     (padding, y_offset), 
                     (padding + block_size, y_offset + block_size), 
                     bgr_color, 
                     -1) # -1 表示填充
                     
        # 画边框
        cv2.rectangle(legend_img, 
                     (padding, y_offset), 
                     (padding + block_size, y_offset + block_size), 
                     (0, 0, 0), 
                     1)
        
        # 写文字
        text = f"ID {cid}: {name}"
        cv2.putText(legend_img, text, 
                   (padding + block_size + padding, y_offset + block_size - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 0, 0), 1, cv2.LINE_AA)
        
        y_offset += row_height
        
    cv2.imwrite(save_path, legend_img)

import os
import cv2
import json
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Optional

def save_dataset_sample(
    save_dir,
    base_name,
    original_img_path,
    generated_img_np,
    original_semantic,   
    t2l_semantic,        
    final_semantic,      
    combined_masks,      # <--- 这个参数需要被保存
    class_info,
    log_data,
    mask_transition: Optional[np.ndarray] = None, 
    mask_style: Optional[np.ndarray] = None,
    flux_semantic: Optional[np.ndarray] = None 
):
    """
    生成标准数据集格式，保存 VLM 掩码、Flux 中间结果、联合掩码，并自动生成类别图例。
    """
    
    # --- 1. 定义标准数据集目录结构 ---
    sub_dirs = {
        "img1":            os.path.join(save_dir, "img1"),
        "img2":            os.path.join(save_dir, "img2"),
        "label1":          os.path.join(save_dir, "label1"),
        "label2":          os.path.join(save_dir, "label2"),
        "label_rgb1":      os.path.join(save_dir, "label_rgb1"),
        "label_rgb2":      os.path.join(save_dir, "label_rgb2"),
        "change":          os.path.join(save_dir, "change"),
        "change_building": os.path.join(save_dir, "change_building"),
        "log":             os.path.join(save_dir, "log"),
        "mask_transition": os.path.join(save_dir, "mask_transition"),
        "mask_style":      os.path.join(save_dir, "mask_style"),
        # 🔥 [新增] 联合掩码保存路径
        "mask_combined":   os.path.join(save_dir, "mask_combined"),
        "legend":          os.path.join(save_dir, "legend"),
        "flux_semantic":   os.path.join(save_dir, "flux_semantic") 
    }
    
    for path in sub_dirs.values():
        os.makedirs(path, exist_ok=True)

    # --- 2. 内部辅助函数 ---
    def to_numpy_hw(data):
        """将任意维度的 Tensor/Array 转换为 (H, W) 的 uint8 索引图"""
        if hasattr(data, 'cpu'): data = data.cpu().numpy()
        if isinstance(data, list): data = np.array(data)
        if isinstance(data, np.ndarray):
            # 如果是 (1, H, W) 或 (C, H, W)，取第一个通道作为索引
            while data.ndim > 2: 
                data = data[0] 
        return data.astype(np.uint8)

    def to_numpy_hwc(data):
        if hasattr(data, 'cpu'): data = data.cpu().numpy()
        if isinstance(data, list): data = np.array(data)
        if data.ndim == 4: data = data[0]
        if data.ndim == 3 and data.shape[0] in [1, 3]: 
            data = np.transpose(data, (1, 2, 0))
        if data.max() <= 1.05: 
            data = (data * 255).clip(0, 255)
        return data.astype(np.uint8)

    # 颜色获取函数
    def get_color_for_id(uid):
        if uid == 0: return (0, 0, 0) 
        if class_info and uid in class_info:
            info = class_info[uid]
            if isinstance(info, dict) and 'color' in info:
                return tuple(info['color'])
        np.random.seed(int(uid) * 10)
        return tuple(np.random.randint(50, 255, 3).tolist())

    # 图例绘制函数
    from PIL import ImageDraw, ImageFont 
    def create_visual_legend(class_info_dict):
        item_height = 40
        width = 300
        height = len(class_info_dict) * item_height + 20
        legend_img = Image.new('RGB', (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(legend_img)
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except IOError:
            font = ImageFont.load_default()

        for idx, (cid, info) in enumerate(class_info_dict.items()):
            name = info['name'] if isinstance(info, dict) else str(info)
            color = get_color_for_id(int(cid))
            y_start = idx * item_height + 10
            draw.rectangle([10, y_start, 50, y_start + 30], fill=color, outline="black")
            draw.text((60, y_start + 5), f"{cid}: {name}", fill=(0, 0, 0), font=font)
        return legend_img

    # --- 3. 数据准备 ---
    img_t2 = to_numpy_hwc(generated_img_np)
    lbl_t1 = to_numpy_hw(original_semantic)
    lbl_t2 = to_numpy_hw(final_semantic)

    h, w = lbl_t1.shape
    if img_t2.shape[:2] != (h, w):
        img_t2 = cv2.resize(img_t2, (w, h), interpolation=cv2.INTER_LINEAR)
    if lbl_t2.shape != (h, w):
        lbl_t2 = cv2.resize(lbl_t2, (w, h), interpolation=cv2.INTER_NEAREST)

    save_name = os.path.splitext(base_name)[0] + ".png"

    # --- 4. 保存基础文件 ---
    shutil.copy(original_img_path, os.path.join(sub_dirs["img1"], save_name))
    Image.fromarray(img_t2).save(os.path.join(sub_dirs["img2"], save_name))
    Image.fromarray(lbl_t1).save(os.path.join(sub_dirs["label1"], save_name))
    Image.fromarray(lbl_t2).save(os.path.join(sub_dirs["label2"], save_name))

    # --- 5. 生成 SCD ---
    change_mask = (lbl_t1 != lbl_t2).astype(np.uint8) * 255
    Image.fromarray(change_mask).save(os.path.join(sub_dirs["change"], save_name))

    # --- 6. 生成 BCD ---
    building_keywords = ['building', 'house', 'residence', 'construction', 'roof']
    building_ids = []
    for cid, info in class_info.items():
        name = info['name'].lower() if isinstance(info, dict) else str(info).lower()
        if any(k in name for k in building_keywords):
            building_ids.append(cid)
    
    if not building_ids:
        bcd_mask = np.zeros_like(lbl_t1)
    else:
        is_b_t1 = np.isin(lbl_t1, building_ids)
        is_b_t2 = np.isin(lbl_t2, building_ids)
        bcd_mask = np.logical_xor(is_b_t1, is_b_t2).astype(np.uint8) * 255
    Image.fromarray(bcd_mask).save(os.path.join(sub_dirs["change_building"], save_name))

    # --- 7. 保存可视化 (统一上色逻辑) ---
    def simple_color_consistent(mask):
        if mask.ndim == 3 and mask.shape[2] == 3: return mask
        c_mask = np.zeros((h, w, 3), dtype=np.uint8)
        unique_ids = np.unique(mask)
        for uid in unique_ids:
            if uid == 0: continue 
            color = get_color_for_id(uid)
            c_mask[mask == uid] = color 
        return c_mask
    
    vis_t1 = simple_color_consistent(lbl_t1)
    vis_t2 = simple_color_consistent(lbl_t2)
    Image.fromarray(vis_t1).save(os.path.join(sub_dirs["label_rgb1"], save_name))
    Image.fromarray(vis_t2).save(os.path.join(sub_dirs["label_rgb2"], save_name))

    # --- 8. 保存 Flux Semantic ---
    if flux_semantic is not None:
        fs = to_numpy_hw(flux_semantic)
        if fs.shape != (h, w):
            fs = cv2.resize(fs, (w, h), interpolation=cv2.INTER_NEAREST)
        vis_flux = simple_color_consistent(fs)
        Image.fromarray(vis_flux).save(os.path.join(sub_dirs["flux_semantic"], save_name))

    # --- 9. 保存独立 VLM 掩码 ---
    if mask_transition is not None:
        mt = to_numpy_hw(mask_transition)
        if mt.shape != (h, w): mt = cv2.resize(mt, (w, h), interpolation=cv2.INTER_NEAREST)
        if mt.max() <= 1: mt = mt * 255
        Image.fromarray(mt).save(os.path.join(sub_dirs["mask_transition"], save_name))

    if mask_style is not None:
        ms = to_numpy_hw(mask_style)
        if ms.shape != (h, w): ms = cv2.resize(ms, (w, h), interpolation=cv2.INTER_NEAREST)
        if ms.max() <= 1: ms = ms * 255
        Image.fromarray(ms).save(os.path.join(sub_dirs["mask_style"], save_name))

    # 🔥 [新增] 保存联合掩码 (Combined Mask) ---
    if combined_masks is not None:
        mc = to_numpy_hw(combined_masks)
        # 尺寸对齐
        if mc.shape != (h, w): 
            mc = cv2.resize(mc, (w, h), interpolation=cv2.INTER_NEAREST)
        # 归一化到 0-255 可视化
        if mc.max() <= 1: 
            mc = mc * 255
        Image.fromarray(mc.astype(np.uint8)).save(os.path.join(sub_dirs["mask_combined"], save_name))

    # --- 10. 保存图例 ---
    if class_info:
        legend_img = create_visual_legend(class_info)
        legend_img.save(os.path.join(sub_dirs["legend"], save_name))

    # --- 11. 保存日志 ---
    def convert_obj(obj):
        if isinstance(obj, (np.int64, np.int32)): return int(obj)
        if isinstance(obj, (np.float64, np.float32)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    log_path = os.path.join(sub_dirs["log"], f"{os.path.splitext(base_name)[0]}.json")
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=4, ensure_ascii=False, default=convert_obj)

    print(f"💾 Dataset Saved: {save_name}")



# openearthmap.py
from matplotlib.colors import hex2color
import numpy as np
import pandas as pd

# OpenEarthMap 8类颜色映射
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

# FLAIR数据集的原始颜色映射
flair_colors = {
    1: '#db0e9a',   # building
    2: '#938e7b',   # pervious surface
    3: '#f80c00',   # impervious surface
    4: '#a97101',   # bare soil
    5: '#1553ae',   # water
    6: '#194a26',   # coniferous
    7: '#46e483',   # deciduous
    8: '#f3a60d',   # brushwood
    9: '#660082',   # vineyard
    10: '#55ff00',  # herbaceous vegetation
    11: '#fff30d',  # agricultural land
    12: '#e4df7c',  # plowed land
    13: '#3de6eb',  # swimming_pool
    14: '#ffffff',  # snow
    15: '#8ab3a0',  # clear cut
    16: '#6b714f',  # mixed
    17: '#c5dc42',  # ligneous
    18: '#9999ff',  # greenhouse
    19: '#000000'   # other
}

vaihingen_colors = {
    0: '#ffffff',  # ImSurf     - 白色
    1: '#0000ff',  # Building   - 蓝色
    2: '#00ffff',  # LowVeg     - 青色
    3: '#00ff00',  # Tree       - 绿色
    4: '#ffcc00',  # Car        - 橙黄色
    5: '#ff0000'   # Clutter    - 红色
}


gid_colors = {
    0:  '#000000',  # background
    1:  '#FF4500',  # industrial land
    2:  '#FFA500',  # urban residential
    3:  '#FFD700',  # rural residential
    4:  '#8B4513',  # traffic land
    5:  '#006400',  # paddy field
    6:  '#228B22',  # irrigated land
    7:  '#32CD32',  # dry cropland
    8:  '#9ACD32',  # garden plot
    9:  '#008000',  # arbor woodland
    10: '#2E8B57',  # shrub land
    11: '#ADFF2F',  # natural grassland
    12: '#7FFF00',  # artificial grassland
    13: '#00BFFF',  # river
    14: '#1E90FF',  # lake
    15: '#87CEEB'   # pond
}
# OpenEarthMap类别名称
lut_classes = {
    1: 'bareland',
    2: 'rangeland', 
    3: 'developedspace',
    4: 'road',
    5: 'tree',
    6: 'water',
    7: 'agricultureland',
    8: 'building',
    9: 'unknown'
}

# FLAIR类别名称
flair_classes = {
    1: 'building',
    2: 'pervious surface',
    3: 'impervious surface',
    4: 'bare soil',
    5: 'water',
    6: 'coniferous',
    7: 'deciduous',
    8: 'brushwood',
    9: 'vineyard',
    10: 'herbaceous vegetation',
    11: 'agricultural land',
    12: 'plowed land',
    13: 'swimming_pool',
    14: 'snow',
    15: 'clear cut',
    16: 'mixed',
    17: 'ligneous',
    18: 'greenhouse',
    19: 'other'
}

# FLAIR 19类到OpenEarthMap 8类的映射关系
FLAIR_TO_OPENEARTHMAP = {
    1: 7,   # building -> building
    2: 2,   # pervious surface -> developedspace  
    3: 3,   # impervious surface -> road
    4: 0,   # bare soil -> bareland
    5: 5,   # water -> water
    6: 4,   # coniferous -> tree
    7: 4,   # deciduous -> tree
    8: 4,   # brushwood -> tree
    9: 6,   # vineyard -> agricultureland
    10: 1,  # herbaceous vegetation -> rangeland
    11: 6,  # agricultural land -> agricultureland
    12: 6,  # plowed land -> agricultureland
    13: 5,  # swimming_pool -> water
    14: 8,  # snow -> unknown
    15: 0,  # clear cut -> bareland
    16: 4,  # mixed -> tree
    17: 4,  # ligneous -> tree
    18: 7,  # greenhouse -> building
    19: 8   # other -> unknown
}

# OpenEarthMap到FLAIR的反向映射（选择最具代表性的类别）
OPENEARTHMAP_TO_FLAIR = {
    0: 4,   # bareland -> bare soil
    1: 10,  # rangeland -> herbaceous vegetation
    2: 2,   # developedspace -> pervious surface
    3: 3,   # road -> impervious surface
    4: 6,   # tree -> coniferous (可选择6-coniferous, 7-deciduous, 8-brushwood等)
    5: 5,   # water -> water
    6: 11,  # agricultureland -> agricultural land
    7: 1,   # building -> building
    8: 19   # unknown -> other
}

# 类别的语义描述
class_descriptions = {
    0: 'bare land or exposed soil',
    1: 'grassland and rangeland areas',
    2: 'developed urban spaces', 
    3: 'roads and pathways',
    4: 'trees and forested areas',
    5: 'water bodies including rivers and lakes',
    6: 'agricultural land and farmland',
    7: 'buildings and structures',
    8: 'unknown or unclassified regions'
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

def convert_openearthmap_to_color(arr_2d: np.ndarray) -> np.ndarray:
    """
    将OpenEarthMap标签直接转换为彩色图像
    
    Args:
        arr_2d: OpenEarthMap格式的2D标签数组 (0-8)
        
    Returns:
        3D RGB数组 (H, W, 3)
    """
    return convert_to_color(arr_2d, lut_colors)

def convert_vaihingen_to_color(arr_2d: np.ndarray) -> np.ndarray:
    """
    将vaihingen标签直接转换为彩色图像
    
    Args:
        arr_2d: vaihingen格式的2D标签数组 (0-8)
        
    Returns:
        3D RGB数组 (H, W, 3)
    """
    return convert_to_color(arr_2d, vaihingen_colors)

def convert_gid_to_color(arr_2d: np.ndarray) -> np.ndarray:
    """
    将OpenEarthMap标签直接转换为彩色图像
    
    Args:
        arr_2d: OpenEarthMap格式的2D标签数组 (0-8)
        
    Returns:
        3D RGB数组 (H, W, 3)
    """
    return convert_to_color(arr_2d, gid_colors)


def convert_openearthmap_to_flair_color(arr_2d: np.ndarray) -> np.ndarray:
    """
    将OpenEarthMap标签映射到FLAIR颜色体系并上色
    
    Args:
        arr_2d: OpenEarthMap格式的2D标签数组 (0-8)
        
    Returns:
        3D RGB数组 (H, W, 3) - 使用FLAIR颜色
    """
    # 首先转换标签
    flair_labels = convert_openearthmap_to_flair(arr_2d)
    # 然后使用FLAIR颜色映射
    return convert_to_color(flair_labels, flair_colors)

def convert_flair_to_openearthmap(flair_labels: np.ndarray) -> np.ndarray:
    """
    将FLAIR 19类标签转换为OpenEarthMap 8类标签
    
    Args:
        flair_labels: FLAIR格式的标签数组 (1-19)
        
    Returns:
        OpenEarthMap格式的标签数组 (0-8)
    """
    openearthmap_labels = np.zeros_like(flair_labels, dtype=np.uint8)
    
    for flair_class, oem_class in FLAIR_TO_OPENEARTHMAP.items():
        mask = (flair_labels == flair_class)
        openearthmap_labels[mask] = oem_class
    
    return openearthmap_labels

def convert_openearthmap_to_flair(oem_labels: np.ndarray) -> np.ndarray:
    """
    将OpenEarthMap 8类标签转换为FLAIR 19类标签
    
    Args:
        oem_labels: OpenEarthMap格式的标签数组 (0-8)
        
    Returns:
        FLAIR格式的标签数组 (1-19)
    """
    flair_labels = np.zeros_like(oem_labels, dtype=np.uint8)
    
    for oem_class, flair_class in OPENEARTHMAP_TO_FLAIR.items():
        mask = (oem_labels == oem_class)
        flair_labels[mask] = flair_class
    
    return flair_labels

def fast_hist(a, b, n):
    """快速计算混淆矩阵的直方图"""
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)

def get_hist(image, label, num_class):
    """获取预测和真实标签之间的混淆矩阵"""
    hist = np.zeros((num_class, num_class))
    hist += fast_hist(image.flatten(), label.flatten(), num_class)
    return hist

def cal_kappa(hist):
    """计算Kappa系数"""
    if hist.sum() == 0:
        po = 0
        pe = 1
        kappa = 0
    else:
        po = np.diag(hist).sum() / hist.sum()
        pe = np.matmul(hist.sum(1), hist.sum(0).T) / hist.sum() ** 2
        if pe == 1:
            kappa = 0
        else:
            kappa = (po - pe) / (1 - pe)
    return kappa

def calculate_metrics(pred, target, num_classes=9):
    """
    计算语义分割的评估指标
    
    Args:
        pred: 预测标签
        target: 真实标签  
        num_classes: 类别数量
        
    Returns:
        dict: 包含各种指标的字典
    """
    hist = get_hist(pred, target, num_classes)
    
    # 计算各类别的IoU
    ious = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist) + 1e-10)
    
    # 计算平均IoU
    miou = np.nanmean(ious)
    
    # 计算像素准确率
    pixel_acc = np.diag(hist).sum() / hist.sum()
    
    # 计算Kappa系数
    kappa = cal_kappa(hist)
    
    return {
        'mIoU': miou,
        'pixel_accuracy': pixel_acc,
        'kappa': kappa,
        'class_ious': ious,
        'confusion_matrix': hist
    }

def get_class_info(class_id, dataset='openearthmap'):
    """
    获取指定类别的完整信息
    
    Args:
        class_id: 类别ID
        dataset: 数据集类型 ('openearthmap' 或 'flair')
    """
    if dataset == 'openearthmap' and class_id in lut_classes:
        return {
            'id': class_id,
            'name': lut_classes[class_id],
            'color_hex': lut_colors[class_id],
            'color_rgb': tuple(int(i * 255) for i in hex2color(lut_colors[class_id])),
            'description': class_descriptions[class_id]
        }
    elif dataset == 'flair' and class_id in flair_classes:
        return {
            'id': class_id,
            'name': flair_classes[class_id],
            'color_hex': flair_colors[class_id],
            'color_rgb': tuple(int(i * 255) for i in hex2color(flair_colors[class_id]))
        }
    return None

def print_color_comparison():
    """打印OpenEarthMap和FLAIR颜色对比"""
    print("OpenEarthMap vs FLAIR 颜色映射对比:")
    print("=" * 80)
    
    for oem_id, flair_id in OPENEARTHMAP_TO_FLAIR.items():
        oem_info = get_class_info(oem_id, 'openearthmap')
        flair_info = get_class_info(flair_id, 'flair')
        
        print(f"OEM {oem_id}: {oem_info['name']:<15} {oem_info['color_hex']} {oem_info['color_rgb']}")
        print(f"    ↓ 映射到")
        print(f"FLAIR {flair_id:2d}: {flair_info['name']:<15} {flair_info['color_hex']} {flair_info['color_rgb']}")
        print("-" * 80)

def visualize_all_modes(oem_labels: np.ndarray):
    """
    演示所有可视化模式
    
    Args:
        oem_labels: OpenEarthMap标签数组
        
    Returns:
        dict: 包含不同可视化结果的字典
    """
    results = {}
    
    # 1. OpenEarthMap原生颜色
    results['oem_native'] = convert_openearthmap_to_color(oem_labels)
    
    # 2. 映射到FLAIR颜色
    results['oem_to_flair_color'] = convert_openearthmap_to_flair_color(oem_labels)
    
    # 3. 转换后的FLAIR标签
    flair_labels = convert_openearthmap_to_flair(oem_labels)
    results['flair_labels'] = flair_labels
    results['flair_native'] = convert_to_color(flair_labels, flair_colors)
    
    return results

# 示例使用
if __name__ == "__main__":
    # 打印颜色对比
    print_color_comparison()
    
    # 创建示例OpenEarthMap标签
    oem_sample = np.array([
        [0, 1, 2],  # bareland, rangeland, developedspace
        [3, 4, 5],  # road, tree, water
        [6, 7, 8]   # agricultureland, building, unknown
    ])
    
    print(f"\n原始OpenEarthMap标签:\n{oem_sample}")
    
    # 演示所有可视化模式
    vis_results = visualize_all_modes(oem_sample)
    
    print(f"\n1. OpenEarthMap原生颜色图像形状: {vis_results['oem_native'].shape}")
    print(f"2. OpenEarthMap->FLAIR颜色图像形状: {vis_results['oem_to_flair_color'].shape}")
    print(f"3. 转换后的FLAIR标签:\n{vis_results['flair_labels']}")
    print(f"4. FLAIR原生颜色图像形状: {vis_results['flair_native'].shape}")
    
    # 示例：直接对OpenEarthMap上色
    print(f"\n直接OpenEarthMap上色:")
    oem_colored = convert_openearthmap_to_color(oem_sample)
    print(f"彩色图像形状: {oem_colored.shape}")
    print(f"第一个像素RGB值: {oem_colored[0,0]}")  # bareland的RGB值
    
    # 示例：OpenEarthMap映射到FLAIR颜色
    print(f"\nOpenEarthMap映射到FLAIR颜色:")
    oem_flair_colored = convert_openearthmap_to_flair_color(oem_sample)
    print(f"FLAIR风格彩色图像形状: {oem_flair_colored.shape}")
    print(f"第一个像素RGB值: {oem_flair_colored[0,0]}")  # 对应FLAIR bare soil的RGB值

# MaskgetPipeline.py
import os
import numpy as np
from PIL import Image
from typing import Union, List, Optional,Tuple,Dict,Any
import rasterio
from tqdm import tqdm
from scipy import ndimage
from sklearn.cluster import KMeans
import glob
import random
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from scipy.ndimage import rotate
from typing import Dict, Any
FOREGROUND_KEYWORDS = {
    'Building','building'
}

BACKGROUND_KEYWORDS = {
    'bare', 'soil', 'land', 'ground', 'unknown', 'background', 'clutter', 'other',
    'mountain', 'range', 'snow', 'cut', 'mixed', 'lignous', 'brushwood', 'vineyard',
    'grass', 'natural grassland', 'artificial grassland', 'shrub', 'woodland'
}


from typing import Dict, Any

def get_class_info_for_dataset(dataset_type: str) -> Dict[int, Dict[str, Any]]:
    """根据数据集类型返回类别信息"""
    # 统一转换为小写以匹配
    dataset_type = dataset_type.lower()
    
    if dataset_type == 'openearthmap':
        return {
            0: {'name': 'unknown', 'color': [0, 0, 0], 'hex': '#000000'},
            1: {'name': 'bareland', 'color': [128, 0, 0], 'hex': '#800000'},
            2: {'name': 'rangeland', 'color': [0, 255, 36], 'hex': '#00FF24'},
            3: {'name': 'developed space', 'color': [148, 148, 148], 'hex': '#949494'},
            4: {'name': 'road', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
            5: {'name': 'tree', 'color': [34, 97, 38], 'hex': '#226126'},
            6: {'name': 'water', 'color': [0, 69, 255], 'hex': '#0045FF'},
            7: {'name': 'agriculture land', 'color': [75, 181, 73], 'hex': '#4BB549'},
            8: {'name': 'building', 'color': [222, 31, 7], 'hex': '#DE1F07'},
            9: {'name': 'unknown', 'color': [0, 0, 0], 'hex': '#000000'}
        }
    elif dataset_type == 'flair':
        return {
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
    elif dataset_type == 'xbd':
        return {
            0: {'name': 'background', 'color': [0, 0, 0], 'hex': '#000000'},
            1: {'name': 'minor damage building', 'color': [154, 205, 50], 'hex': '#9ACD32'}, # 黄绿色
            2: {'name': 'major damage building', 'color': [255, 140, 0], 'hex': '#FF8C00'},  # 深橙色
            3: {'name': 'destroyed building', 'color': [255, 0, 0], 'hex': '#FF0000'},       # 红色
            4: {'name': 'unclassified building', 'color': [200, 200, 200], 'hex': '#C8C8C8'} # 浅灰色
        }
    elif dataset_type == 'second':
        return {
            0: {'name': 'non-change', 'color': [0, 0, 0], 'hex': '#000000'},                   # 黑色
            1: {'name': 'low vegetation', 'color': [0, 255, 0], 'hex': '#00FF00'},               # 亮绿色
            2: {'name': 'non-vegetated ground surface', 'color': [128, 128, 128], 'hex': '#808080'}, # 灰色
            3: {'name': 'tree', 'color': [0, 100, 0], 'hex': '#006400'},                         # 深绿色
            4: {'name': 'water', 'color': [0, 0, 255], 'hex': '#0000FF'},                        # 蓝色
            5: {'name': 'building', 'color': [255, 0, 0], 'hex': '#FF0000'},                     # 红色
            6: {'name': 'playground', 'color': [255, 0, 255], 'hex': '#FF00FF'}                  # 紫红色 (显眼)
        }
    else:
        raise ValueError(f"不支持的数据集类型: {dataset_type}")


class MaskgetPipeline:
    """
    掩码提取管道类，用于从语义分割结果中提取特定类别的掩码并保存为PNG文件
    """

    def __init__(self, mask_save_path: str = "/home/user/datasets/mask", dataset = None ,class_info = None):
        """
        初始化MaskgetPipeline
        
        Args:
            mask_save_path (str): 掩码保存路径，默认为"./masks"
        """
        # 1. 设置mask保存路径
        self.mask_save_path = mask_save_path
        
        # 确保保存目录存在
        os.makedirs(self.mask_save_path, exist_ok=True)
        self.image_channels = 3
        self.class_info_openearthmap = {
            0: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'},  # 黑色表示未知区域
            1: {'name': 'Bareland', 'color': [128, 0, 0], 'hex': '#800000'},
            2: {'name': 'Rangeland', 'color': [0, 255, 36], 'hex': '#00FF24'},
            3: {'name': 'Developedspace', 'color': [148, 148, 148], 'hex': '#949494'},
            4: {'name': 'Road', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
            5: {'name': 'Tree', 'color': [34, 97, 38], 'hex': '#226126'},
            6: {'name': 'Water', 'color': [0, 69, 255], 'hex': '#0045FF'},
            7: {'name': 'Agricultureland', 'color': [75, 181, 73], 'hex': '#4BB549'},
            8: {'name': 'Building', 'color': [222, 31, 7], 'hex': '#DE1F07'},
            9: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'}  # 黑色表示未知区域krnUCkU=UWR73q
        }
        self.class_info_vaihinge = {
            0: {'name': 'impermeable surface',     'color': [255, 255, 255], 'hex': '#FFFFFF'},  # 白色
            1: {'name': 'building',   'color': [0, 0, 255],     'hex': '#0000FF'},  # 蓝色
            2: {'name': 'low vegetation',     'color': [0, 255, 255],   'hex': '#00FFFF'},  # 青色
            3: {'name': 'tree',       'color': [0, 255, 0],     'hex': '#00FF00'},  # 绿色
            4: {'name': 'car',        'color': [255, 204, 0],   'hex': '#FFCC00'},  # 橙黄
            5: {'name': 'clutter',    'color': [255, 0, 0],     'hex': '#FF0000'}   # 红色
        }
        self.class_info_flair = {
            0: {'name': 'background', 'color': [0, 0, 0], 'hex': '#000000'},  # 背景，保持不变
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
        if dataset == "openearthmap":
            self.class_info = self.class_info_openearthmap
        elif dataset == "vaihingen":
            self.class_info = self.class_info_vaihinge
            print("使用Vaihingen数据集")
        elif dataset == "flair":
            self.class_info = self.class_info_flair 

        if class_info != None:
            self.class_info = class_info
        self.valid_class_ids = list(self.class_info.keys())
        self.instance_image = None # 当前正在处理的语义图
        self.instance_path = None

    def extract_mask(self, 
        input_mask: Union[np.ndarray, List], 
        target_class: int, 
        filename: Optional[str] = None) -> str:
        """
        从输入掩码中提取特定类别的掩码并保存为PNG文件
        如果目标类别在图像中不存在，则不保存文件，返回空字符串。
        
        Args:
            input_mask: 输入掩码，支持[1,H,W]或[H,W]格式
            target_class: 目标类别ID (0-9)
            filename: 保存文件名，如果不指定则使用instance_path的文件名
            
        Returns:
            str: 保存的文件路径；如果目标类别不存在，则返回空字符串 ""
            
        Raises:
            ValueError: 当target_class不在有效范围内时
            ValueError: 当输入掩码格式不正确时
            ValueError: 当instance_path为None且filename为None时
        """
        # 验证目标类别
        if target_class not in self.valid_class_ids:
            raise ValueError(f"target_class必须在{self.valid_class_ids}范围内，得到: {target_class}")
        
        # 转换为numpy数组
        if isinstance(input_mask, list):
            input_mask = np.array(input_mask)
        
        # 处理输入维度
        if input_mask.ndim == 3:
            if input_mask.shape[0] == 1:
                # [1,H,W] -> [H,W]
                mask_2d = input_mask[0]
            else:
                raise ValueError(f"3D输入的第一维必须为1，得到形状: {input_mask.shape}")
        elif input_mask.ndim == 2:
            # [H,W]
            mask_2d = input_mask
        else:
            raise ValueError(f"输入掩码必须是2D或3D数组，得到维度: {input_mask.ndim}")
        
        # 提取特定类别的掩码 (二值化)
        binary_mask = (mask_2d == target_class).astype(np.uint8) * 255

        # 🆕 新增：检查目标类别是否存在
        if np.sum(binary_mask) == 0:
            print(f"警告: 图像中不存在类别 {target_class} ({self.class_info[target_class]['name']})，跳过保存。")
            return ""  # 返回空字符串表示未保存文件

        # 根据target_class创建子目录
        class_name = self.class_info[target_class]['name'].lower()  # 转换为小写
        class_dir = os.path.join(self.mask_save_path, class_name)
        
        # 确保类别子目录存在
        os.makedirs(class_dir, exist_ok=True)
        
        # 生成文件名
        if filename is None:
            if self.instance_path is None:
                raise ValueError("instance_path为None，无法自动生成文件名，请提供filename参数或先调用load_semanic方法")
            
            # 从instance_path获取原始文件名（不含扩展名）
            original_filename = os.path.splitext(os.path.basename(self.instance_path))[0]
            filename = f"{original_filename}_{class_name}_mask.png"
        
        # 确保文件名以.png结尾
        if not filename.endswith('.png'):
            filename += '.png'
        
        # 完整保存路径 (在类别子目录中)
        save_path = os.path.join(class_dir, filename)
        
        # 保存为PNG文件
        mask_image = Image.fromarray(binary_mask, mode='L')  # 'L'模式表示灰度图
        mask_image.save(save_path)
        
        print(f"已保存 {self.class_info[target_class]['name']} 类别掩码到: {save_path}")
        
        return save_path

    def load_semanic(self, path: str) -> np.ndarray:
        """
        从PNG文件加载语义图

        Args:
            path (str): PNG文件路径

        Returns:
            np.ndarray: 加载的掩码数组
        """
        with rasterio.open(path) as src:
            instance_image = src.read()[:self.image_channels]
        self.instance_image = instance_image
        self.instance_path = path
        return instance_image
    def batch_extract_masks(self, 
                         input_folder: str, 
                         target_classes: Union[int, List[int]], 
                         file_extensions: List[str] = ['.tif', '.tiff', '.png', '.jpg', '.jpeg'],
                         recursive: bool = False) -> dict:
        """
        批量处理文件夹下的所有文件，提取指定类别的掩码
        
        Args:
            input_folder (str): 输入文件夹路径
            target_classes (Union[int, List[int]]): 要提取的目标类别ID，可以是单个类别或类别列表
            file_extensions (List[str]): 支持的文件扩展名列表
            recursive (bool): 是否递归搜索子文件夹
            
        Returns:
            dict: 处理结果统计信息
            
        Raises:
            ValueError: 当输入文件夹不存在时
            ValueError: 当target_classes包含无效类别时
        """
        # 验证输入文件夹
        if not os.path.exists(input_folder):
            raise ValueError(f"输入文件夹不存在: {input_folder}")
        
        # 处理target_classes参数
        if isinstance(target_classes, int):
            target_classes = [target_classes]
        
        # 验证所有目标类别
        for target_class in target_classes:
            if target_class not in self.valid_class_ids:
                raise ValueError(f"target_class必须在{self.valid_class_ids}范围内，得到: {target_class}")
        
        # 获取所有符合条件的文件
        all_files = []
        for ext in file_extensions:
            if recursive:
                pattern = os.path.join(input_folder, '**', f'*{ext}')
                files = glob.glob(pattern, recursive=True)
            else:
                pattern = os.path.join(input_folder, f'*{ext}')
                files = glob.glob(pattern)
            all_files.extend(files)
        
        if not all_files:
            print(f"在文件夹 {input_folder} 中未找到任何符合条件的文件")
            return {'processed_files': 0, 'successful_files': 0, 'failed_files': 0, 'extracted_masks': 0}
        
        print(f"找到 {len(all_files)} 个文件待处理")
        print(f"目标类别: {[self.class_info[cls]['name'] for cls in target_classes]}")
        
        # 初始化统计信息
        stats = {
            'processed_files': 0,
            'successful_files': 0,
            'failed_files': 0,
            'extracted_masks': 0,
            'failed_file_list': []
        }
        
        # 批量处理文件
        for file_path in tqdm(all_files, desc="处理文件"):

            # 加载语义图
            instance_image = self.load_semanic(file_path)
            
            # 为每个目标类别提取掩码
            for target_class in target_classes:
                extracted_path = self.extract_mask(instance_image, target_class)
                stats['extracted_masks'] += 1

            
            stats['successful_files'] += 1
                
            
            stats['processed_files'] += 1
        
        # 打印处理结果
        print(f"\n批量处理完成!")
        print(f"处理文件数: {stats['processed_files']}")
        print(f"成功文件数: {stats['successful_files']}")
        print(f"失败文件数: {stats['failed_files']}")
        print(f"提取掩码数: {stats['extracted_masks']}")
        
        if stats['failed_files'] > 0:
            print(f"\n失败的文件:")
            for failed_file in stats['failed_file_list']:
                print(f"  - {failed_file}")
        
        return stats

    def extract_all_classes(self, 
                         input_mask: Union[np.ndarray, List], 
                         exclude_classes: List[int] = [0, 9]) -> List[str]:
        """
        提取所有类别的掩码（除了指定排除的类别）
        
        Args:
            input_mask: 输入掩码，支持[1,H,W]或[H,W]格式
            exclude_classes: 要排除的类别列表，默认排除Unknown类别(0, 9)
            
        Returns:
            List[str]: 所有保存的文件路径列表
        """
        saved_paths = []
        
        # 获取要处理的类别
        classes_to_extract = [cls for cls in self.valid_class_ids if cls not in exclude_classes]
        
        print(f"提取类别: {[self.class_info[cls]['name'] for cls in classes_to_extract]}")
        
        for target_class in classes_to_extract:
            saved_path = self.extract_mask(input_mask, target_class)
            saved_paths.append(saved_path)
        
        return saved_paths
    def extract_mask_by_connected_components(self, 
                                        input_mask: Union[np.ndarray, List], 
                                        target_class: int,
                                        min_area: int = 100,
                                        max_area: int = 10000,
                                        num_regions: int = 3,
                                        selection_method: str = 'largest',
                                        connectivity: int = 8,
                                        filename_prefix: Optional[str] = None) -> str:
        """
        基于连通域分析提取指定类别的多个区域掩码，并保存到单个mask文件中
        
        Args:
            input_mask: 输入掩码，支持[1,H,W]或[H,W]格式
            target_class: 目标类别ID (0-9)
            min_area: 最小连通域面积阈值
            max_area: 最大连通域面积阈值
            num_regions: 要提取的区域数量 (2-3个)
            selection_method: 区域选择方法 ('largest', 'random', 'distributed')
            connectivity: 连通性 (4 or 8)
            filename_prefix: 文件名前缀，如果不指定则使用instance_path的文件名
            
        Returns:
            str: 保存的文件路径
            
        Raises:
            ValueError: 当参数不在有效范围内时
        """
        # 参数验证
        if target_class not in self.valid_class_ids:
            raise ValueError(f"target_class必须在{self.valid_class_ids}范围内，得到: {target_class}")
        
        if not 2 <= num_regions <= 3:
            raise ValueError(f"num_regions必须在2-3范围内，得到: {num_regions}")
        
        if selection_method not in ['largest', 'random', 'distributed']:
            raise ValueError(f"selection_method必须是 'largest', 'random', 'distributed' 之一，得到: {selection_method}")
        
        if connectivity not in [4, 8]:
            raise ValueError(f"connectivity必须是4或8，得到: {connectivity}")
        
        # 转换为numpy数组并处理维度
        if isinstance(input_mask, list):
            input_mask = np.array(input_mask)
        
        if input_mask.ndim == 3:
            if input_mask.shape[0] == 1:
                mask_2d = input_mask[0]
            else:
                raise ValueError(f"3D输入的第一维必须为1，得到形状: {input_mask.shape}")
        elif input_mask.ndim == 2:
            mask_2d = input_mask
        else:
            raise ValueError(f"输入掩码必须是2D或3D数组，得到维度: {input_mask.ndim}")
        
        # 提取特定类别的二值掩码
        binary_mask = (mask_2d == target_class).astype(np.uint8)
        
        if np.sum(binary_mask) == 0:
            print(f"未找到类别 {target_class} ({self.class_info[target_class]['name']}) 的像素")
            return ""
        
        # 连通域分析
        if connectivity == 4:
            structure = ndimage.generate_binary_structure(2, 1)  # 4连通
        else:
            structure = ndimage.generate_binary_structure(2, 2)  # 8连通
        
        labeled_array, num_features = ndimage.label(binary_mask, structure=structure)
        
        if num_features == 0:
            print(f"未找到任何连通域")
            return ""
        
        print(f"找到 {num_features} 个连通域")
        
        # 计算每个连通域的面积和属性
        regions_info = []
        for i in range(1, num_features + 1):
            region_mask = (labeled_array == i)
            area = np.sum(region_mask)
            
            # 面积筛选
            if min_area <= area <= max_area:
                # 计算质心
                coords = np.where(region_mask)
                centroid_y = np.mean(coords[0])
                centroid_x = np.mean(coords[1])
                
                regions_info.append({
                    'label': i,
                    'area': area,
                    'centroid': (centroid_x, centroid_y),
                    'mask': region_mask
                })
        
        if len(regions_info) == 0:
            print(f"没有符合面积要求 ({min_area}-{max_area}) 的连通域")
            return ""
        
        print(f"符合面积要求的连通域: {len(regions_info)} 个")
        
        # 根据选择方法筛选区域
        selected_regions = self._select_regions(regions_info, num_regions, selection_method)
        
        if len(selected_regions) == 0:
            print("未选择到任何区域")
            return ""
        
        print(f"选择了 {len(selected_regions)} 个区域进行保存")
        
        # 创建组合掩码 - 将所有选中的区域合并到一个mask中
        combined_mask = np.zeros_like(mask_2d, dtype=np.uint8)
        
        # 将所有选中区域的像素设置为255（白色）
        for region in selected_regions:
            combined_mask[region['mask']] = 255
        
        # 保存组合掩码
        class_name = self.class_info[target_class]['name'].lower()
        class_dir = os.path.join(self.mask_save_path, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # 生成文件名
        if filename_prefix is None:
            if self.instance_path is None:
                raise ValueError("instance_path为None，无法自动生成文件名，请提供filename_prefix参数")
            original_filename = os.path.splitext(os.path.basename(self.instance_path))[0]
            
            # 构建区域信息字符串
            areas_str = "_".join([str(region['area']) for region in selected_regions])
            filename = f"{original_filename}_{class_name}_combined_{len(selected_regions)}regions_areas_{areas_str}.png"
        else:
            areas_str = "_".join([str(region['area']) for region in selected_regions])
            filename = f"{filename_prefix}_{class_name}_combined_{len(selected_regions)}regions_areas_{areas_str}.png"
        
        # 保存路径
        save_path = os.path.join(class_dir, filename)
        
        # 保存为PNG文件
        mask_image = Image.fromarray(combined_mask, mode='L')
        mask_image.save(save_path)
        
        # 打印保存信息
        print(f"已保存组合掩码到: {save_path}")
        print(f"包含 {len(selected_regions)} 个区域:")
        for idx, region in enumerate(selected_regions):
            print(f"  区域 {idx+1}: 面积={region['area']}, 质心=({region['centroid'][0]:.1f}, {region['centroid'][1]:.1f})")
        
        return save_path
    
    def visualize_semantic_mask(self, 
                        mask_input: Union[str, np.ndarray, List],
                        title: Optional[str] = None,
                        figsize: tuple = (12, 8),
                        show_legend: bool = True,
                        save_path: Optional[str] = None,
                        dpi: int = 150,
                        show_class_counts: bool = True,
                        highlight_classes: Optional[List[int]] = None) -> None:
        """
        可视化语义图，根据类别信息显示不同颜色
        
        Args:
            mask_input: 语义图输入，可以是文件路径、numpy数组或列表
            title: 图像标题
            figsize: 图像大小 (width, height)
            show_legend: 是否显示图例
            save_path: 保存路径，如果不指定则只显示
            dpi: 保存图像的分辨率
            show_class_counts: 是否显示每个类别的像素数量
            highlight_classes: 需要高亮显示的类别列表
            
        Returns:
            None
        """
        # 处理输入
        if isinstance(mask_input, str):
            # 文件路径输入
            if not os.path.exists(mask_input):
                raise ValueError(f"文件不存在: {mask_input}")
            
            # 根据文件扩展名选择加载方式
            if mask_input.lower().endswith(('.tif', '.tiff')):
                mask_array = self.load_semanic(mask_input)
            else:
                mask_img = Image.open(mask_input)
                mask_array = np.array(mask_img)
            
            if title is None:
                title = f"语义图可视化: {os.path.basename(mask_input)}"
        
        elif isinstance(mask_input, (list, np.ndarray)):
            # 数组输入
            mask_array = np.array(mask_input)
            if title is None:
                title = "语义图可视化"
        else:
            raise ValueError("mask_input必须是文件路径、numpy数组或列表")
        
        # 处理数组维度
        if mask_array.ndim == 3:
            if mask_array.shape[0] == 1:
                mask_2d = mask_array[0]
            elif mask_array.shape[2] == 1:
                mask_2d = mask_array[:, :, 0]
            else:
                raise ValueError(f"3D数组的形状不支持: {mask_array.shape}")
        elif mask_array.ndim == 2:
            mask_2d = mask_array
        else:
            raise ValueError(f"输入数组维度不支持: {mask_array.ndim}")
        
        # 获取唯一类别
        unique_classes = np.unique(mask_2d)
        print(f"图像中包含的类别: {unique_classes}")
        
        # 创建颜色映射
        colors = []
        class_names = []
        class_counts = {}
        
        # 计算每个类别的像素数量
        total_pixels = mask_2d.size
        for class_id in range(10):  # 0-9类别
            count = np.sum(mask_2d == class_id)
            class_counts[class_id] = count
            
            if class_id in unique_classes:
                # 归一化颜色值 (0-255 -> 0-1)
                color = [c/255.0 for c in self.class_info[class_id]['color']]
                colors.append(color)
                
                if show_class_counts:
                    percentage = (count / total_pixels) * 100
                    class_names.append(f"{self.class_info[class_id]['name']} ({count}, {percentage:.1f}%)")
                else:
                    class_names.append(self.class_info[class_id]['name'])
            else:
                # 不存在的类别用透明色
                colors.append([0, 0, 0, 0])
                class_names.append("")
        
        # 创建自定义颜色映射
        cmap = ListedColormap(colors)
        
        # 创建图像
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        
        # 显示语义图
        im = ax.imshow(mask_2d, cmap=cmap, vmin=0, vmax=9, interpolation='nearest')
        
        # 高亮显示指定类别
        if highlight_classes:
            for class_id in highlight_classes:
                if class_id in unique_classes:
                    # 创建高亮边框
                    highlight_mask = (mask_2d == class_id)
                    contours = plt.contour(highlight_mask, levels=[0.5], colors='yellow', linewidths=2)
                    ax.clabel(contours, inline=True, fontsize=8, fmt=f'Class {class_id}')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(f'宽度 (像素): {mask_2d.shape[1]}')
        ax.set_ylabel(f'高度 (像素): {mask_2d.shape[0]}')
        
        # 显示图例
        if show_legend:
            legend_elements = []
            for class_id in unique_classes:
                if class_counts[class_id] > 0:
                    color = [c/255.0 for c in self.class_info[class_id]['color']]
                    legend_elements.append(
                        mpatches.Patch(color=color, label=class_names[class_id])
                    )
            
            if legend_elements:
                ax.legend(handles=legend_elements, 
                        bbox_to_anchor=(1.05, 1), 
                        loc='upper left',
                        fontsize=10)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存或显示
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', 
                        facecolor='white', edgecolor='none')
            print(f"可视化结果已保存到: {save_path}")
        
        plt.show()
        
        # 打印统计信息
        print("\n=== 语义图统计信息 ===")
        print(f"图像尺寸: {mask_2d.shape}")
        print(f"总像素数: {total_pixels}")
        print("\n各类别像素统计:")
        for class_id in sorted(unique_classes):
            count = class_counts[class_id]
            percentage = (count / total_pixels) * 100
            print(f"  {class_id}: {self.class_info[class_id]['name']} - {count} 像素 ({percentage:.2f}%)")

    def _select_regions(self, regions_info: List[dict], num_regions: int, selection_method: str) -> List[dict]:
        """
        根据指定方法选择区域
        
        Args:
            regions_info: 区域信息列表
            num_regions: 要选择的区域数量
            selection_method: 选择方法
            
        Returns:
            List[dict]: 选择的区域列表
        """
        if len(regions_info) <= num_regions:
            return regions_info
        
        if selection_method == 'largest':
            # 选择面积最大的几个区域
            sorted_regions = sorted(regions_info, key=lambda x: x['area'], reverse=True)
            return sorted_regions[:num_regions]
        
        elif selection_method == 'random':
            # 随机选择
            import random
            return random.sample(regions_info, num_regions)
        
        elif selection_method == 'distributed':
            # 基于空间分布选择，尽量选择分散的区域
            if len(regions_info) <= num_regions:
                return regions_info
            
            # 使用K-means聚类来选择空间上分散的区域
            centroids = np.array([region['centroid'] for region in regions_info])
            
            if len(centroids) < num_regions:
                return regions_info
            
            # K-means聚类
            kmeans = KMeans(n_clusters=num_regions, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(centroids)
            
            # 从每个聚类中选择面积最大的区域
            selected_regions = []
            for cluster_id in range(num_regions):
                cluster_regions = [regions_info[i] for i in range(len(regions_info)) 
                                if cluster_labels[i] == cluster_id]
                if cluster_regions:
                    # 选择该聚类中面积最大的区域
                    best_region = max(cluster_regions, key=lambda x: x['area'])
                    selected_regions.append(best_region)
            
            return selected_regions
        return regions_info[:num_regions]
    

    def replace_mask_from_library(self,
                input_mask: Union[np.ndarray, List],
                target_class: Union[int, List[int]],
                mask_library_path: Optional[str] = None,
                replacement_area: Union[str, List[str]] = 'both',
                min_mask_area: Union[int, List[int], Tuple[int, ...]] = 50,
                max_mask_area: Union[int, List[int], Tuple[int, ...]] = 5000,
                num_replacements: Union[int, List[int], Tuple[int, ...]] = 3,
                area_selection: Union[str, List[str]] = 'largest',
                position_strategy: Union[str, List[str]] = 'random',
                max_library_files: Union[int, List[int], Tuple[int, ...]] = 50,
                max_masks_per_file: Union[int, List[int], Tuple[int, ...]] = 10,
                filename_prefix: Optional[str] = None,
                save_file: bool = False,
                source_dataset_type = None,
                ) -> tuple[np.ndarray, List[np.ndarray], List[dict]]:
        """
        从掩码库中选择合适的掩码形状，替换到语义图的指定区域
        支持单个或多个类别的替换，支持每个类别单独定义所有参数
        
        Args:
            input_mask: 输入语义图掩码
            target_class: 目标替换类别ID，可以是单个int或int列表 (0-9)
            mask_library_path: 掩码库路径，如果不指定则使用默认的mask_save_path
            replacement_area: 替换区域类型，可以是单个str或str列表
                            - str: 所有类别使用相同的替换区域 ('background', 'foreground', 'both')
                            - List[str]: 每个类别对应的替换区域，长度需与target_class匹配
            min_mask_area: 从库中选择的最小掩码面积
                        - int: 所有类别使用相同的最小面积
                        - List[int]/Tuple[int]: 每个类别对应的最小面积，长度需与target_class匹配
            max_mask_area: 从库中选择的最大掩码面积
                        - int: 所有类别使用相同的最大面积
                        - List[int]/Tuple[int]: 每个类别对应的最大面积，长度需与target_class匹配
            num_replacements: 每个类别替换的掩码数量
                            - int: 所有类别使用相同的替换数量
                            - List[int]/Tuple[int]: 每个类别对应的替换数量，长度需与target_class匹配
            area_selection: 可替换区域选择策略，可以是单个str或str列表
                        - str: 所有类别使用相同的选择策略 ('largest', 'topk', 'random')
                        - List[str]: 每个类别对应的选择策略，长度需与target_class匹配
            position_strategy: 掩码放置策略，可以是单个str或str列表
                            - str: 所有类别使用相同的放置策略 ('random', 'center', 'corner')
                            - List[str]: 每个类别对应的放置策略，长度需与target_class匹配
            max_library_files: 最大加载的掩码文件数量
                            - int: 所有类别使用相同的文件数量限制
                            - List[int]/Tuple[int]: 每个类别对应的文件数量限制，长度需与target_class匹配
            max_masks_per_file: 每个文件最大提取掩码数量
                            - int: 所有类别使用相同的掩码数量限制
                            - List[int]/Tuple[int]: 每个类别对应的掩码数量限制，长度需与target_class匹配
            filename_prefix: 保存文件名前缀
            save_file: 是否保存文件到磁盘
            
        Returns:
            Tuple[np.ndarray, List[np.ndarray], List[dict]]: 
                - modified_mask: 修改后的语义图 (3D numpy array)
                - change_masks: 每个类别的变化区域遮罩列表 (3D numpy arrays)
                - replace_infos: 每个类别的替换信息字典列表
        """
        
        # 统一处理target_class为列表
        if isinstance(target_class, int):
            target_classes = [target_class]
        else:
            target_classes = list(target_class)
        
        num_classes = len(target_classes)
        min_areas = self._normalize_parameter(min_mask_area, num_classes, "min_mask_area")
        max_areas = self._normalize_parameter(max_mask_area, num_classes, "max_mask_area")
        replacement_counts = self._normalize_parameter(num_replacements, num_classes, "num_replacements")
        replacement_areas = self._normalize_parameter(replacement_area, num_classes, "replacement_area")
        area_selections = self._normalize_parameter(area_selection, num_classes, "area_selection")
        position_strategies = self._normalize_parameter(position_strategy, num_classes, "position_strategy")
        max_library_files_list = self._normalize_parameter(max_library_files, num_classes, "max_library_files")
        max_masks_per_file_list = self._normalize_parameter(max_masks_per_file, num_classes, "max_masks_per_file")
        for i in range(num_classes):
            tc = target_classes[i]
            min_area = min_areas[i]
            max_area = max_areas[i]
            repl_count = replacement_counts[i]
            repl_area = replacement_areas[i]
            area_sel = area_selections[i]
            pos_strategy = position_strategies[i]
            max_lib_files = max_library_files_list[i]
            max_masks_file = max_masks_per_file_list[i]
            
            # 验证target_class
            if tc not in self.valid_class_ids:
                raise ValueError(f"target_class[{i}]必须在{self.valid_class_ids}范围内，得到: {tc}")
            
            # 验证面积参数
            if min_area >= max_area:
                raise ValueError(f"类别 {tc} 的 min_mask_area ({min_area}) 必须小于 max_mask_area ({max_area})")
            if min_area < 0 or max_area < 0:
                raise ValueError(f"类别 {tc} 的面积参数必须为正数，得到 min={min_area}, max={max_area}")
            
            # 验证替换数量
            if repl_count <= 0:
                raise ValueError(f"类别 {tc} 的 num_replacements ({repl_count}) 必须为正数")
            
            # 验证字符串参数
            if repl_area not in ['background', 'foreground', 'both']:
                raise ValueError(f"类别 {tc} 的 replacement_area 必须是 'background', 'foreground', 'both' 之一，得到: {repl_area}")
            
            if area_sel not in ['largest', 'topk', 'random']:
                raise ValueError(f"类别 {tc} 的 area_selection 必须是 'largest', 'topk', 'random' 之一，得到: {area_sel}")
            
            if pos_strategy not in ['random', 'center', 'corner']:
                raise ValueError(f"类别 {tc} 的 position_strategy 必须是 'random', 'center', 'corner' 之一，得到: {pos_strategy}")
            
            # 验证数量参数
            if max_lib_files <= 0:
                raise ValueError(f"类别 {tc} 的 max_library_files ({max_lib_files}) 必须为正数")
            
            if max_masks_file <= 0:
                raise ValueError(f"类别 {tc} 的 max_masks_per_file ({max_masks_file}) 必须为正数")
        
        # 处理输入掩码
        if isinstance(input_mask, list):
            input_mask = np.array(input_mask)
        
        if input_mask.ndim == 3:
            if input_mask.shape[0] == 1:
                mask_2d = input_mask[0].copy()
            else:
                raise ValueError(f"3D输入的第一维必须为1，得到形状: {input_mask.shape}")
        elif input_mask.ndim == 2:
            mask_2d = input_mask.copy()
        else:
            raise ValueError(f"输入掩码必须是2D或3D数组，得到维度: {input_mask.ndim}")
        
        # 保存原始掩码用于计算变化
        original_mask = mask_2d.copy()
        current_mask = mask_2d.copy()  # 当前工作掩码，会逐步修改
        
        # 设置掩码库路径
        foreground_classes = []
        background_classes = []
        if mask_library_path is None:
            mask_library_path = self.mask_save_path
        for cid in self.valid_class_ids:
            cat_type = self._classify_class_as_foreground_or_background(cid)
            if cat_type == 'foreground':
                foreground_classes.append(cid)
            else:
                background_classes.append(cid)
        print(f"前景类别: {foreground_classes}")
        print(f"背景类别: {background_classes}")
        replace_infos = []
        individual_change_masks = []
        total_changed_pixels = 0
        total_successful_replacements = 0
        
        print(f"开始处理 {len(target_classes)} 个目标类别: {target_classes}")
        print(f"面积范围设置: {[(min_a, max_a) for min_a, max_a in zip(min_areas, max_areas)]}")
        print(f"替换数量设置: {replacement_counts}")
        print(f"替换区域设置: {replacement_areas}")
        print(f"区域选择策略: {area_selections}")
        print(f"位置策略设置: {position_strategies}")
        print(f"最大文件数设置: {max_library_files_list}")
        print(f"每文件最大掩码数: {max_masks_per_file_list}")
        
        # 逐个处理每个目标类别
        for idx, tc in enumerate(target_classes):
            # 获取当前类别的所有参数
            min_area = min_areas[idx]
            max_area = max_areas[idx]
            repl_count = replacement_counts[idx]
            repl_area = replacement_areas[idx]
            area_sel = area_selections[idx]
            pos_strategy = position_strategies[idx]
            max_lib_files = max_library_files_list[idx]
            max_masks_file = max_masks_per_file_list[idx]
            
            print(f"\n--- 处理类别 {tc} ({idx+1}/{len(target_classes)}) ---")
            print(f"面积范围: {min_area} - {max_area}")
            print(f"替换数量: {repl_count}")
            print(f"替换区域: {repl_area}")
            print(f"区域选择: {area_sel}")
            print(f"位置策略: {pos_strategy}")
            print(f"最大文件数: {max_lib_files}")
            print(f"每文件最大掩码数: {max_masks_file}")
            
            class_name = self.class_info[tc]['name'].lower()
            class_mask_dir = os.path.join(mask_library_path, class_name)
            
            # 创建当前类别的replace_info模板
            replace_info = {
                'success': False,
                'target_class': tc,
                'source_class': 0,  # 将在实际替换时更新
                'class_name': class_name,
                'changed_pixels': 0,
                'change_percentage': 0.0,
                'added_pixels': 0,
                'num_replacements_applied': 0,
                'library_masks_found': 0,
                'replacement_regions_found': 0,
                'replacement_area': repl_area,
                'area_selection': area_sel,
                'position_strategy': pos_strategy,
                'min_mask_area': min_area,
                'max_mask_area': max_area,
                'num_replacements_requested': repl_count,
                'max_library_files': max_lib_files,
                'max_masks_per_file': max_masks_file
            }
        
            library_masks = self._load_masks_from_library(
                class_mask_dir, min_area, max_area, 
                max_lib_files, max_masks_file
            )
            
            replace_info['library_masks_found'] = len(library_masks)
            if not library_masks:
                print(f"在掩码库 {class_mask_dir} 中未找到面积在 {min_area}-{max_area} 范围内的掩码")
                replace_info['reason'] = f'在掩码库中未找到合适大小的掩码 (面积范围: {min_area}-{max_area})'
                replace_infos.append(replace_info)
                individual_change_masks.append(np.zeros_like(mask_2d, dtype=np.uint8))
                continue
            
            print(f"从掩码库中找到 {len(library_masks)} 个合适的掩码")
            replacement_regions = self._find_replacement_regions(
                current_mask, tc, repl_area, 
                background_classes, foreground_classes, area_sel
            )
            replace_info['replacement_regions_found'] = len(replacement_regions)
            if not replacement_regions:
                print("未找到合适的替换区域")
                replace_info['reason'] = '未找到合适的替换区域'
                replace_infos.append(replace_info)
                individual_change_masks.append(np.zeros_like(mask_2d, dtype=np.uint8))
                continue
            
            print(f"找到 {len(replacement_regions)} 个可替换区域")
            mask_before_replacement = current_mask.copy()
            current_mask = self._apply_mask_replacements(
                current_mask, replacement_regions, library_masks, 
                tc, repl_count, pos_strategy
            )
            class_change_mask = (mask_before_replacement != current_mask).astype(np.uint8)
            class_change_mask = np.where(class_change_mask > 0, 1, 0).astype(np.uint8)
            individual_change_masks.append(class_change_mask)
            class_changed_pixels = np.sum(class_change_mask)
            class_change_percentage = (class_changed_pixels / class_change_mask.size) * 100
            class_added_pixels = np.sum(current_mask == tc) - np.sum(mask_before_replacement == tc)
            
            # 更新replace_info
            replace_info.update({
                'success': True,
                'changed_pixels': int(class_changed_pixels),
                'change_percentage': float(class_change_percentage),
                'added_pixels': int(class_added_pixels),
                'num_replacements_applied': min(repl_count, len(replacement_regions))
            })
            
            # 更新source_class（被替换的主要类别）
            if class_changed_pixels > 0:
                # 找到被替换最多的类别
                changed_area = mask_before_replacement[class_change_mask == 1]
                if len(changed_area) > 0:
                    unique_classes, counts = np.unique(changed_area, return_counts=True)
                    main_source_class = unique_classes[np.argmax(counts)]
                    replace_info['source_class'] = int(main_source_class)
            
            replace_infos.append(replace_info)
            total_changed_pixels += class_changed_pixels
            total_successful_replacements += 1
            
            print(f"类别 {tc} 替换完成:")
            print(f"  - 变化像素数: {class_changed_pixels}")
            print(f"  - 变化比例: {class_change_percentage:.2f}%")
            print(f"  - 新增 {class_name} 像素: {class_added_pixels}")
            print(f"  - 实际替换数量: {min(repl_count, len(replacement_regions))}/{repl_count}")
        
        # 计算总变化遮罩
        total_change_mask = (original_mask != current_mask).astype(np.uint8)
        total_change_mask = np.where(total_change_mask > 0, 1, 0).astype(np.uint8)
        
        # 打印总体统计
        total_change_percentage = (total_changed_pixels / original_mask.size) * 100
        total_requested_replacements = sum(replacement_counts)
        total_applied_replacements = sum([info['num_replacements_applied'] for info in replace_infos if info['success']])
        
        print(f"\n=== 总体替换结果 ===")
        print(f"成功处理的类别数: {total_successful_replacements}/{len(target_classes)}")
        print(f"总变化像素数: {total_changed_pixels}")
        print(f"总变化比例: {total_change_percentage:.2f}%")
        print(f"总替换数量: {total_applied_replacements}/{total_requested_replacements}")
        
        # 准备返回值
        modified_mask_3d = np.expand_dims(current_mask, axis=0)
        

        change_masks_3d = [np.expand_dims(total_change_mask, axis=0)]
        for class_change_mask in individual_change_masks:
            change_masks_3d.append(np.expand_dims(class_change_mask, axis=0))
        
        return modified_mask_3d, change_masks_3d, replace_infos

    def generate_irregular_mask(self, min_area: int, max_area: int, target_height: int = 512, target_width: int = 512) -> dict:
        """
        生成一个高度不规则形状的二值掩码，用于在掩码库为空时作为替补。
        本版本从随机噪声出发，通过形态学操作生成有机、自然的不规则形状。
        
        Args:
            min_area (int): 生成掩码的最小面积。
            max_area (int): 生成掩码的最大面积。
            target_height (int): 生成掩码的目标高度（默认512）。
            target_width (int): 生成掩码的目标宽度（默认512）。
            
        Returns:
            dict: 包含掩码信息的字典，格式与从库中加载的掩码一致。
                {
                    'mask': np.ndarray,  # 二值掩码数组 (H_crop, W_crop)，数据类型为 bool
                    'area': int,         # 掩码的实际像素面积
                    'height': int,       # 掩码裁剪后的高度
                    'width': int,        # 掩码裁剪后的宽度
                    'source_file': str,  # 标记为 "dynamically_generated"
                    'region_id': int     # 标记为 0
                }
        """
        # 确保 min_area 和 max_area 是合理的
        if min_area >= max_area:
            max_area = min_area + 100
        target_area = random.randint(min_area, max_area)

        # 创建画布
        mask = np.zeros((target_height, target_width), dtype=np.uint8)

        # --- 核心：从随机噪声生成不规则形状 ---
        # 步骤1: 生成随机点云
        num_points = random.randint(20, 50)  # 随机点的数量
        points_y = np.random.randint(0, target_height, size=num_points)
        points_x = np.random.randint(0, target_width, size=num_points)

        # 步骤2: 在每个随机点上画一个大小和形状随机的斑点
        for i in range(num_points):
            pt_y, pt_x = points_y[i], points_x[i]
            
            # 随机选择斑点类型和大小
            shape_type = random.choice(['circle', 'ellipse', 'blob'])
            base_size = random.randint(10, 40)
            
            if shape_type == 'circle':
                radius = base_size
                cv2.circle(mask, (pt_x, pt_y), radius, 1, -1)
                
            elif shape_type == 'ellipse':
                axes = (base_size, random.randint(base_size//2, base_size))
                angle = random.randint(0, 180)
                cv2.ellipse(mask, (pt_x, pt_y), axes, angle, 0, 360, 1, -1)
                
            else:  # 'blob' - 通过多次小膨胀模拟墨水扩散效果
                temp_blob = np.zeros_like(mask)
                blob_radius = random.randint(5, 15)
                cv2.circle(temp_blob, (pt_x, pt_y), blob_radius, 1, -1)
                
                # 对这个小圆进行随机次数的膨胀，制造不规则边缘
                blob_kernel_size = random.choice([3, 5])
                blob_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blob_kernel_size, blob_kernel_size))
                num_blob_ops = random.randint(1, 4)
                for _ in range(num_blob_ops):
                    if random.random() > 0.3:  # 70%概率膨胀，30%概率腐蚀，制造孔洞
                        temp_blob = cv2.dilate(temp_blob, blob_kernel, iterations=1)
                    else:
                        temp_blob = cv2.erode(temp_blob, blob_kernel, iterations=1)
                mask = np.logical_or(mask, temp_blob).astype(np.uint8)

        # 步骤3: 对整个点云聚合体进行全局形态学操作，使其融合成一个大区域
        global_kernel_size = random.choice([5, 7, 9])  # 使用更大的核
        global_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (global_kernel_size, global_kernel_size))
        
        # 先闭运算（先膨胀后腐蚀）连接附近的斑点
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, global_kernel, iterations=1)
        
        # 再进行随机的膨胀/腐蚀，增加边缘的不规则性
        num_global_ops = random.randint(3, 8)
        for _ in range(num_global_ops):
            op_kernel_size = random.choice([3, 5])
            op_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (op_kernel_size, op_kernel_size))
            if random.random() > 0.4:  # 60%膨胀，40%腐蚀
                mask = cv2.dilate(mask, op_kernel, iterations=1)
            else:
                mask = cv2.erode(mask, op_kernel, iterations=1)

        # --- 面积调整 ---
        current_area = np.sum(mask)
        adjustment_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 使用稍大的核调整
        attempts = 0
        while (current_area < min_area or current_area > max_area) and attempts < 15:  # 增加尝试次数
            if current_area < min_area:
                mask = cv2.dilate(mask, adjustment_kernel, iterations=1)
            else:  # current_area > max_area
                mask = cv2.erode(mask, adjustment_kernel, iterations=1)
            current_area = np.sum(mask)
            attempts += 1

        # --- 提取并确保是单一连通域 ---
        labeled_array, num_features = ndimage.label(mask)
        if num_features == 0:
            # 极端情况：生成一个矩形
            h = int(np.sqrt(target_area))
            w = max(1, target_area // h)
            final_mask = np.ones((h, w), dtype=bool)
            area = h * w
            cropped_mask = final_mask
        else:
            # 获取最大连通域
            sizes = ndimage.sum(mask, labeled_array, range(1, num_features + 1))
            max_label = np.argmax(sizes) + 1
            final_mask = (labeled_array == max_label)  # 直接返回布尔数组

            # 如果最大连通域面积还是太小，尝试对其单独进行膨胀
            area = int(sizes[max_label-1])
            if area < min_area:
                isolated_mask = final_mask.astype(np.uint8)
                for _ in range(5):  # 最多膨胀5次
                    if np.sum(isolated_mask) >= min_area:
                        break
                    isolated_mask = cv2.dilate(isolated_mask, adjustment_kernel, iterations=1)
                final_mask = isolated_mask.astype(bool)
                area = np.sum(final_mask)

            # 裁剪到最小外接矩形
            coords = np.where(final_mask)
            if len(coords[0]) == 0:
                h = w = int(np.sqrt(min_area))
                cropped_mask = np.ones((h, w), dtype=bool)
                area = h * w
            else:
                min_y, max_y = np.min(coords[0]), np.max(coords[0])
                min_x, max_x = np.min(coords[1]), np.max(coords[1])
                cropped_mask = final_mask[min_y:max_y+1, min_x:max_x+1]
                area = np.sum(cropped_mask)  # 重新计算裁剪后面积

        return {
            'mask': cropped_mask,  # bool 类型
            'area': int(area),
            'height': cropped_mask.shape[0],
            'width': cropped_mask.shape[1],
            'source_file': "dynamically_generated",
            'region_id': 0
        }
    
    def _normalize_parameter(self, param, num_classes, param_name):
        """
        统一处理参数，支持int、str、List、Tuple等类型
        
        Args:
            param: 输入参数，可以是单个值或列表
            num_classes: 目标类别数量
            param_name: 参数名称，用于错误信息
            
        Returns:
            List: 标准化后的参数列表
        """
        if isinstance(param, (int, str)):
            # 单个值，复制给所有类别
            return [param] * num_classes
        elif isinstance(param, (list, tuple)):
            param_list = list(param)
            if len(param_list) == num_classes:
                return param_list
            elif len(param_list) == 1:
                # 单元素列表，复制给所有类别
                return param_list * num_classes
            else:
                raise ValueError(f"{param_name} 列表长度 ({len(param_list)}) 必须等于目标类别数量 ({num_classes}) 或为1")
        else:
            raise ValueError(f"{param_name} 必须是 int/str 或 int/str 的列表/元组，得到类型: {type(param)}")


    def _normalize_area_parameter(self, param, num_classes, param_name):
        """
        处理面积和数量相关参数（保持向后兼容）
        
        Args:
            param: 输入参数
            num_classes: 目标类别数量  
            param_name: 参数名称
            
        Returns:
            List[int]: 标准化后的参数列表
        """
        return self._normalize_parameter(param, num_classes, param_name)



    def _load_masks_from_library(self, class_mask_dir: str, min_area: int, max_area: int,
                         max_files: int = 10, max_masks_per_file: int = 10) -> List[dict]:
        """
        从掩码库中加载合适大小的掩码，限制加载数量
        Args:
            class_mask_dir: 类别掩码目录路径
            min_area: 最小掩码面积
            max_area: 最大掩码面积
            max_files: 最大加载文件数量
            max_masks_per_file: 每个文件最大提取掩码数量
        Returns:
            List[dict]: 掩码信息列表
        """
        library_masks = []
        mask_files = glob.glob(os.path.join(class_mask_dir, "*.png"))

        # 限制文件数量
        if len(mask_files) > max_files:
            print(f"掩码库中有 {len(mask_files)} 个文件，随机选择 {max_files} 个进行加载")
            mask_files = random.sample(mask_files, max_files)
        else:
            print(f"掩码库中有 {len(mask_files)} 个文件，全部加载")

        total_loaded_masks = 0
        max_total_masks = max_files * max_masks_per_file  # 总掩码数量上限

        for file_idx, mask_file in enumerate(mask_files):
            if total_loaded_masks >= max_total_masks:
                print(f"已达到最大掩码数量限制 ({max_total_masks})，停止加载")
                break

            mask_img = Image.open(mask_file)
            mask_array = np.array(mask_img)
            binary_mask = (mask_array > 128).astype(np.uint8)
            labeled_array, num_features = ndimage.label(binary_mask)
            file_mask_count = 0
            for i in range(1, num_features + 1):
                if file_mask_count >= max_masks_per_file:
                    break
                if total_loaded_masks >= max_total_masks:
                    break
                region_mask = (labeled_array == i)
                area = np.sum(region_mask)
                if min_area <= area <= max_area:
                    coords = np.where(region_mask)
                    min_y, max_y = np.min(coords[0]), np.max(coords[0])
                    min_x, max_x = np.min(coords[1]), np.max(coords[1])
                    cropped_mask = region_mask[min_y:max_y+1, min_x:max_x+1]
                    library_masks.append({
                        'mask': cropped_mask,
                        'area': area,
                        'height': max_y - min_y + 1,
                        'width': max_x - min_x + 1,
                        'source_file': mask_file,
                        'region_id': i
                    })
                    file_mask_count += 1
                    total_loaded_masks += 1
            if file_mask_count > 0:
                print(f"文件 {file_idx+1}/{len(mask_files)}: 从 {os.path.basename(mask_file)} 中提取了 {file_mask_count} 个掩码")
        if len(library_masks) == 0:
            print(f"在目录 {class_mask_dir} 中未找到任何掩码，将动态生成一个替补掩码...")
            generated_mask = self.generate_irregular_mask(min_area, max_area)
            library_masks.append(generated_mask)
            print(f"成功生成一个面积为 {generated_mask['area']} 的替补掩码。")


        print(f"掩码库加载完成: 总共加载了 {len(library_masks)} 个掩码")
        return library_masks

    def _find_replacement_regions(self, mask_2d: np.ndarray, target_class: int, 
                            replacement_area: str, background_classes: List[int], 
                            foreground_classes: List[int], area_selection: str) -> List[dict]:
        """
        找到可替换的区域
        """
        replacement_regions = []
        if target_class in background_classes:
            if replacement_area == 'background':
                replaceable_classes = background_classes
            elif replacement_area == 'foreground':
                replaceable_classes = foreground_classes
            else:
                replaceable_classes = background_classes + foreground_classes
        else:
            if replacement_area == 'background':
                replaceable_classes = background_classes
            elif replacement_area == 'foreground':
                replaceable_classes = foreground_classes
            else:  # both
                replaceable_classes = background_classes + foreground_classes
        replaceable_classes = [cls for cls in replaceable_classes if cls != target_class]
        for cls in replaceable_classes:
            class_mask = (mask_2d == cls).astype(np.uint8)
            if np.sum(class_mask) == 0:
                continue
            labeled_array, num_features = ndimage.label(class_mask)
            for i in range(1, num_features + 1):
                region_mask = (labeled_array == i)
                area = np.sum(region_mask)
                if area >= 100:
                    coords = np.where(region_mask)
                    min_y, max_y = np.min(coords[0]), np.max(coords[0])
                    min_x, max_x = np.min(coords[1]), np.max(coords[1])
                    replacement_regions.append({
                        'mask': region_mask,
                        'area': area,
                        'class': cls,
                        'bounds': (min_y, max_y, min_x, max_x),
                        'center': (np.mean(coords[0]), np.mean(coords[1]))
                    })
        if area_selection == 'largest':
            replacement_regions.sort(key=lambda x: x['area'], reverse=True)
            replacement_regions = replacement_regions[:5]  # 取前5个最大的
        elif area_selection == 'topk':
            replacement_regions.sort(key=lambda x: x['area'], reverse=True)
            replacement_regions = replacement_regions[:10]  # 取前10个
        elif area_selection == 'random':
            if len(replacement_regions) > 10:
                replacement_regions = random.sample(replacement_regions, 10)
        return replacement_regions

    def _apply_mask_replacements(self, mask_2d: np.ndarray, replacement_regions: List[dict],
                            library_masks: List[dict], target_class: int,
                            num_replacements: int, position_strategy: str) -> np.ndarray:
        """
        执行掩码替换
        """
        modified_mask = mask_2d.copy()
        successful_replacements = 0
        
        for region in replacement_regions:
            if successful_replacements >= num_replacements:
                break
            library_mask = random.choice(library_masks)
            mask_to_place = library_mask['mask']
            min_y, max_y, min_x, max_x = region['bounds']
            region_height = max_y - min_y + 1
            region_width = max_x - min_x + 1
            
            # 检查掩码是否能放入区域
            if (library_mask['height'] > region_height or 
                library_mask['width'] > region_width):
                continue
            if position_strategy == 'center':
                start_y = min_y + (region_height - library_mask['height']) // 2
                start_x = min_x + (region_width - library_mask['width']) // 2
            elif position_strategy == 'corner':
                start_y = min_y
                start_x = min_x
            else:  # random
                max_start_y = max_y - library_mask['height'] + 1
                max_start_x = max_x - library_mask['width'] + 1
                start_y = random.randint(min_y, max(min_y, max_start_y))
                start_x = random.randint(min_x, max(min_x, max_start_x))

            end_y = start_y + mask_to_place.shape[0]
            end_x = start_x + mask_to_place.shape[1] 
            target_region = modified_mask[start_y:end_y, start_x:end_x]
            if target_region.shape == mask_to_place.shape:
                new_region = target_region.copy()
                new_region[mask_to_place] = target_class
                modified_mask[start_y:end_y, start_x:end_x] = new_region
                successful_replacements += 1
                print(f"成功替换第 {successful_replacements} 个掩码，位置: ({start_y}, {start_x}), 大小: {np.sum(mask_to_place)} 像素")
            else:
                print(f"警告: 掩码形状 {mask_to_place.shape} 与目标区域形状 {target_region.shape} 不匹配，跳过此替换。")
            end_y = start_y + library_mask['height']
            end_x = start_x + library_mask['width']
            
            mask_region = modified_mask[start_y:end_y, start_x:end_x]
            mask_region[mask_to_place] = target_class
            
            successful_replacements += 1
            print(f"成功替换第 {successful_replacements} 个掩码，位置: ({start_y}, {start_x}), 大小: {library_mask['area']}")
        
        print(f"总共成功替换了 {successful_replacements} 个掩码")
        return modified_mask

    def _save_modified_mask(self, modified_mask: np.ndarray, target_class: int,
                        filename_prefix: Optional[str], num_regions: int,
                        num_replacements: int) -> str:
        """
        保存修改后的语义图
        """
        # 创建保存目录
        output_dir = os.path.join(self.mask_save_path, "modified_semantic")
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成文件名
        if filename_prefix is None:
            if self.instance_path is None:
                raise ValueError("instance_path为None，无法自动生成文件名，请提供filename_prefix参数")
            original_filename = os.path.splitext(os.path.basename(self.instance_path))[0]
            filename = f"{original_filename}_modified_{self.class_info[target_class]['name'].lower()}_{num_replacements}masks.png"
        else:
            filename = f"{filename_prefix}_modified_{self.class_info[target_class]['name'].lower()}_{num_replacements}masks.png"
        
        save_path = os.path.join(output_dir, filename)
        
        # 保存为PNG文件 (保持原始类别值)
        modified_image = Image.fromarray(modified_mask.astype(np.uint8), mode='L')
        modified_image.save(save_path)
        
        print(f"已保存修改后的语义图到: {save_path}")
        return save_path
    def replace_specific_connected_components(
        self,
        input_mask: Union[np.ndarray, List],
        target_classes: List[int],
        new_class_ids: List[int],
        component_indices: Optional[Union[List[Optional[Union[int, List[int]]]], List[None]]] = None,
        min_areas: Optional[List[Optional[int]]] = None,
        max_areas: Optional[List[Optional[int]]] = None,
        num_components_list: Optional[List[Optional[int]]] = None,
        erode_iterations_list: Optional[List[int]] = None,
        dilate_iterations_list: Optional[List[int]] = None,
        filename_prefix: Optional[str] = None,
        save_file: bool = False
    ) -> Tuple[np.ndarray, List[np.ndarray], List[dict]]:
        """
        批量替换多个类别的连通域。

        Args:
            input_mask: 输入语义图 [H,W] 或 [1,H,W]
            target_classes: 要替换的源类别 ID 列表
            new_class_ids: 对应的目标类别 ID 列表
            component_indices: 每个类别的 component_index 列表（可为 None）
            min_areas / max_areas: 每个类别的面积范围（可为 None）
            num_components_list: 每个类别的 num_components（可为 None）
            erode_iterations_list / dilate_iterations_list: 每个类别的形态学参数
            ... 其他参数同原函数

        Returns:
            modified_mask, change_masks, replace_infos
        """
        if len(target_classes) != len(new_class_ids):
            raise ValueError("target_classes 和 new_class_ids 长度必须相同。")
        
        n_ops = len(target_classes)
        
        # 默认参数处理
        if component_indices is None:
            component_indices = [None] * n_ops
        if min_areas is None:
            min_areas = [None] * n_ops
        if max_areas is None:
            max_areas = [None] * n_ops
        if num_components_list is None:
            num_components_list = [None] * n_ops
        if erode_iterations_list is None:
            erode_iterations_list = [0] * n_ops
        if dilate_iterations_list is None:
            dilate_iterations_list = [0] * n_ops

        # 标准化输入 mask
        if isinstance(input_mask, list):
            input_mask = np.array(input_mask)
        if input_mask.ndim == 3:
            if input_mask.shape[0] == 1:
                mask_2d = input_mask[0].copy()
            else:
                raise ValueError(f"3D输入的第一维必须为1，得到形状: {input_mask.shape}")
        elif input_mask.ndim == 2:
            mask_2d = input_mask.copy()
        else:
            raise ValueError(f"输入掩码必须是2D或3D数组，得到维度: {input_mask.ndim}")

        original_mask = mask_2d.copy()
        modified_mask = mask_2d.copy()
        all_change_masks = []
        all_replace_infos = []

        # 为每个替换操作独立处理（基于原始 mask）
        for i in range(n_ops):
            target_class = target_classes[i]
            new_class_id = new_class_ids[i]
            comp_idx = component_indices[i]
            min_a = min_areas[i]
            max_a = max_areas[i]
            num_comp = num_components_list[i]
            erode_it = erode_iterations_list[i]
            dilate_it = dilate_iterations_list[i]

            # 验证类别
            if target_class not in self.valid_class_ids:
                raise ValueError(f"target_class {target_class} 不在有效类别 {self.valid_class_ids} 范围内。")
            if new_class_id not in self.valid_class_ids:
                raise ValueError(f"new_class_id {new_class_id} 不在有效类别 {self.valid_class_ids} 范围内。")

            # 在原始 mask 上提取目标类别
            binary_mask = (original_mask == target_class).astype(np.uint8)
            if np.sum(binary_mask) == 0:
                print(f"⚠️ 跳过：类别 {target_class} ({self.class_info[target_class]['name']}) 在图像中不存在。")
                continue

            labeled_array, num_features = ndimage.label(binary_mask, structure=ndimage.generate_binary_structure(2, 2))
            if num_features == 0:
                print(f"⚠️ 跳过：类别 {target_class} 中未找到连通域。")
                continue

            regions_info = []
            for label_id in range(1, num_features + 1):
                region_mask = (labeled_array == label_id)
                area = np.sum(region_mask)
                coords = np.where(region_mask)
                centroid = (np.mean(coords[0]), np.mean(coords[1]))
                regions_info.append({
                    'label': label_id,
                    'area': area,
                    'centroid': centroid,
                    'mask': region_mask
                })

            regions_info.sort(key=lambda x: x['area'], reverse=True)

            # 确定目标连通域
            target_regions = []
            if comp_idx is not None:
                if isinstance(comp_idx, int):
                    comp_idx = [comp_idx]
                for idx in comp_idx:
                    if 0 <= idx < len(regions_info):
                        target_regions.append(regions_info[idx])
                    else:
                        # 超出范围时，回退到索引 0（确保至少有一个区域）
                        corrected_idx = 0
                        target_regions.append(regions_info[corrected_idx])
                        print(f"⚠️ Warning: component_index {idx} 超出范围 [0, {len(regions_info)-1}]，已修正为 {corrected_idx}")
            elif num_comp is not None:
                if num_comp <= 0:
                    raise ValueError("num_components 必须大于 0。")
                target_regions = regions_info[:num_comp]
            elif min_a is not None and max_a is not None:
                target_regions = [r for r in regions_info if min_a <= r['area'] <= max_a]
                if not target_regions:
                    print(f"⚠️ 跳过：类别 {target_class} 无面积在 [{min_a}, {max_a}] 的连通域。")
                    continue
            else:
                raise ValueError("每个替换操作必须指定 component_index、num_components 或 min_area/max_area。")

            # 形态学核
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)) if (erode_it > 0 or dilate_it > 0) else None

            for j, region in enumerate(target_regions):
                morph_mask = region['mask'].astype(np.uint8)
                original_area = int(region['area'])

                if erode_it > 0:
                    morph_mask = cv2.erode(morph_mask, kernel, iterations=erode_it)
                if dilate_it > 0:
                    morph_mask = cv2.dilate(morph_mask, kernel, iterations=dilate_it)

                final_area = int(np.sum(morph_mask))

                # 应用替换到 modified_mask
                modified_mask[morph_mask > 0] = new_class_id

                # 记录 change mask
                change_mask = np.zeros_like(mask_2d, dtype=np.uint8)
                change_mask[morph_mask > 0] = 1
                all_change_masks.append(np.expand_dims(change_mask, axis=0))

                # 记录 info
                info = {
                    'success': True,
                    'source_class': target_class,
                    'source_class_name': self.class_info[target_class]['name'],
                    'target_class': new_class_id,
                    'target_class_name': self.class_info[new_class_id]['name'],
                    'component_index': regions_info.index(region),
                    'original_area': original_area,
                    'final_area': final_area,
                    'centroid': region['centroid'],
                    'erode_iterations': erode_it,
                    'dilate_iterations': dilate_it,
                    'changed_pixels': final_area
                }
                all_replace_infos.append(info)

                print(f"[操作 {i+1}-{j+1}] 将 '{info['source_class_name']}' (ID: {target_class}) "
                    f"替换为 '{info['target_class_name']}' (ID: {new_class_id})，面积: {original_area} → {final_area}")

        print(f"共完成 {len(all_replace_infos)} 个连通域替换。")
        if save_file and all_replace_infos:
            if filename_prefix is None:
                filename_prefix = "modified" if self.instance_path is None else os.path.splitext(os.path.basename(self.instance_path))[0]
            save_dir = os.path.join(self.mask_save_path, "modified_semantic")
            os.makedirs(save_dir, exist_ok=True)
            filename = f"{filename_prefix}_multi_replace.png"
            save_path = os.path.join(save_dir, filename)
            Image.fromarray(modified_mask.astype(np.uint8), mode='L').save(save_path)
            print(f"修改后的语义图已保存至: {save_path}")
            for info in all_replace_infos:
                info['saved_path'] = save_path
        return np.expand_dims(modified_mask, axis=0), all_change_masks, all_replace_infos
    

    def merge_replacement_results(
        self,
        ctrl1: np.ndarray,
        masks1: List[np.ndarray],
        infos1: List[Dict],
        ctrl2: np.ndarray,
        masks2: List[np.ndarray],
        infos2: List[Dict]
    ) -> Tuple[np.ndarray, List[np.ndarray], List[Dict]]:
        """
        合并两次替换操作的结果，并将所有掩码合并为一个综合变化区域掩码（取并集）。
        
        假设：第二次操作（ctrl2）是在第一次操作结果（ctrl1）基础上进行的，
            因此最终语义图应为 ctrl2。
        
        Args:
            ctrl1, masks1, infos1: 第一次操作的输出
            ctrl2, masks2, infos2: 第二次操作的输出
        
        Returns:
            final_ctrl: 最终语义图（即 ctrl2）
            merged_masks: 合并后的单一掩码列表 [combined_mask]，shape (1, H, W)
            all_infos: 合并后的所有信息列表 [info1..., info2...]
        """
        # 最终语义图是第二次操作的结果
        final_ctrl = ctrl2
        
        # 合并 infos
        all_infos = infos1 + infos2

        # 获取图像尺寸（从 ctrl2 推断）
        if len(final_ctrl.shape) == 3:
            _, h, w = final_ctrl.shape
        else:
            h, w = final_ctrl.shape

        # 如果没有任何 mask，返回全零掩码
        if len(masks1) == 0 and len(masks2) == 0:
            combined_mask = np.zeros((1, h, w), dtype=np.float32)
            return final_ctrl, [combined_mask], all_infos

        # 初始化综合掩码
        combined_mask = np.zeros((h, w), dtype=np.float32)

        # 遍历所有 masks（masks1 + masks2），取并集
        for mask_list in [masks1, masks2]:
            for m in mask_list:
                # 处理 (1, H, W) 或 (H, W) 形状
                if m.ndim == 3:
                    if m.shape[0] == 1:
                        m_hw = m[0]
                    else:
                        # 如果是多通道，可考虑取 max 或 any；这里保守取 any
                        m_hw = np.any(m > 0.5, axis=0).astype(np.float32)
                else:
                    m_hw = m

                # 转为二值（>0 即视为变化区域），然后取并集
                combined_mask = np.logical_or(combined_mask, m_hw > 0.5)

        # 转回 float32 并增加 batch 维度 (1, H, W)
        combined_mask = combined_mask.astype(np.float32)[None, :, :]  # shape: (1, H, W)

        return final_ctrl, [combined_mask], all_infos
    
    def _classify_class_as_foreground_or_background(self, class_id: int) -> str:
        """
        根据类别名称判断是前景还是背景。
        
        Args:
            class_id: 类别 ID
            
        Returns:
            str: 'foreground' 或 'background'
        """
        if class_id not in self.class_info:
            return 'background'  # 默认
        
        class_name = self.class_info[class_id]['name'].lower()
        
        # 检查是否包含前景关键词
        for kw in FOREGROUND_KEYWORDS:
            if kw in class_name:
                return 'foreground'
        
        # 检查是否包含背景关键词
        for kw in BACKGROUND_KEYWORDS:
            if kw in class_name:
                return 'background'
        
        # 默认：如果都不匹配，视为前景（更安全，因为多数 object 是前景）
        return 'background'
    def _generate_l_shaped_mask(self, min_area: int, max_area: int, base_size: int = 64) -> dict:
        """生成 L 形状掩码（适合房屋）"""
        target_area = random.randint(min_area, max_area)
        # 确保 L 形面积 ≈ target_area
        side = int(np.sqrt(target_area * 0.6))
        arm = max(10, int(side * 0.6))
        h = w = side + arm
        mask = np.zeros((h, w), dtype=bool)
        # 竖臂
        mask[:side, :arm] = True
        # 横臂
        mask[:arm, :side] = True
        area = np.sum(mask)
        return {
            'mask': mask,
            'area': int(area),
            'height': h,
            'width': w,
            'source_file': "l-shaped",
            'region_id': 0
        }
    def extract_target_class_masks_by_area(
        self,
        input_mask: Union[np.ndarray, List],
        target_classes: List[int],
        min_area: int = 0,
        max_area: Optional[int] = None,
        enhancement_value: float = 1.0,
    ) -> Tuple[np.ndarray, List[np.ndarray], List[dict]]:
        """
        提取指定类别中面积在 [min_area, max_area] 范围内的所有连通域，生成增强掩码（不修改原图）。

        Args:
            input_mask: 输入语义图，形状 (H, W) 或 (1, H, W)
            target_classes: 要提取的类别 ID 列表
            min_area: 连通域最小面积（像素数），默认 0
            max_area: 连通域最大面积，None 表示无上限
            enhancement_value: 掩码中有效区域的值（如 1.0 表示强增强，0.2 表示弱增强）

        Returns:
            original_mask (unchanged), [enhancement_mask], [info_per_class]
        """
        # 标准化输入
        if isinstance(input_mask, list):
            input_mask = np.array(input_mask)
        if input_mask.ndim == 3:
            if input_mask.shape[0] == 1:
                semantic = input_mask[0]
            else:
                raise ValueError(f"3D mask 第一维必须为1，得到: {input_mask.shape}")
        elif input_mask.ndim == 2:
            semantic = input_mask
        else:
            raise ValueError("输入必须是2D或3D数组")

        h, w = semantic.shape
        enhancement_mask = np.zeros((h, w), dtype=np.float32)
        all_infos = []

        max_area = max_area or float('inf')

        for cls_id in target_classes:
            if cls_id not in self.valid_class_ids:
                print(f"⚠️ 跳过无效类别: {cls_id}")
                continue

            # 提取该类别二值掩码
            binary = (semantic == cls_id).astype(np.uint8)
            if binary.sum() == 0:
                print(f"⚠️ 类别 {cls_id} ({self.class_info[cls_id]['name']}) 不存在")
                continue

            # 连通域分析
            labeled, num_features = ndimage.label(
                binary, structure=ndimage.generate_binary_structure(2, 2)
            )
            if num_features == 0:
                continue

            selected_mask = np.zeros_like(binary, dtype=bool)
            total_selected_area = 0
            num_selected = 0

            for label_id in range(1, num_features + 1):
                region_mask = (labeled == label_id)
                area = np.sum(region_mask)
                if min_area <= area <= max_area:
                    selected_mask |= region_mask
                    total_selected_area += area
                    num_selected += 1

            if num_selected == 0:
                print(f"⚠️ 类别 {cls_id} 无面积在 [{min_area}, {max_area}] 的连通域")
                continue

            # 写入增强掩码
            enhancement_mask[selected_mask] = enhancement_value

            info = {
                'class_id': cls_id,
                'class_name': self.class_info[cls_id]['name'],
                'num_selected_components': num_selected,
                'total_selected_area': int(total_selected_area),
                'min_area_threshold': min_area,
                'max_area_threshold': max_area if max_area != float('inf') else None,
                'enhancement_value': enhancement_value
            }
            all_infos.append(info)

        return (
            np.expand_dims(semantic, axis=0),      # 原始 ctrl，未修改
            [enhancement_mask[None, :, :]],        # list of (1, H, W) float32
            all_infos
        )
    def _generate_compact_mask(self, min_area: int, max_area: int) -> dict:
        """生成近似矩形、带随机旋转的紧凑掩码（非正方形，非完全规则）"""
        target_area = random.randint(min_area, max_area)
        
        # Step 1: 随机生成长宽比 (0.5 ~ 2.0)，避免极端细长
        aspect_ratio = random.uniform(0.5, 2.0)
        
        # 计算宽高（w >= h 或 h >= w 都可能）
        w = int(np.sqrt(target_area * aspect_ratio))
        h = int(np.sqrt(target_area / aspect_ratio))
        
        # 确保至少 3x3
        w = max(w, 3)
        h = max(h, 3)
        
        # Step 2: 创建矩形掩码
        base_mask = np.ones((h, w), dtype=bool)
        
        # Step 3: 随机旋转（-45° 到 +45°，避免过度倾斜）
        angle = random.uniform(-45, 45)
        rotated = rotate(base_mask, angle, order=0, reshape=True, cval=False)  # order=0 for nearest (bool)
        
        # 转回 bool
        mask = rotated > 0.5
        
        # Step 4: 裁剪到最小边界框（去除全 False 的边）
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not np.any(rows) or not np.any(cols):
            # fallback: return small square if something went wrong
            mask = np.ones((3, 3), dtype=bool)
        else:
            mask = mask[np.ix_(rows, cols)]
                # Step 4.5: 轻度形态学操作，使边缘更自然
        from scipy.ndimage import binary_erosion, binary_dilation
        
        # 使用 3x3 结构元素（十字形或方形）
        structure = np.ones((3, 3), dtype=bool)
        
        # 先腐蚀再膨胀（开运算），软化边缘
        mask_eroded = binary_erosion(mask, structure=structure)
        mask_opened = binary_dilation(mask_eroded, structure=structure)
        
        # 确保不变成空掩码
        if np.any(mask_opened):
            mask = mask_opened
        else:
            # 如果开运算后为空，回退到原始（或轻微膨胀）
            mask = binary_dilation(mask, structure=structure[:2, :2])  # 更小的核
        
        # 重新计算裁剪（因为形态学可能引入新的全 False 边）
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if np.any(rows) and np.any(cols):
            mask = mask[np.ix_(rows, cols)]
        else:
            mask = np.ones((3, 3), dtype=bool)
        actual_area = int(np.sum(mask))
        
        # Step 5: 如果面积偏差太大（>±30%），可选择重试或接受（这里选择接受，因旋转必然损失）
        # 可选：若严格要求面积，可缩放，但会破坏“方”的特性，故不推荐
        
        return {
            'mask': mask,
            'area': actual_area,
            'height': mask.shape[0],
            'width': mask.shape[1],
            'source_file': "rectangular_rotated",
            'region_id': 0
        }

    def _get_preset_transitions(self, dataset_type: str) -> Dict[str, List[Tuple[int, int]]]:
        """
        定义自然演变规则库。
        包含：
        1. 类别变换 (A -> B): 如荒漠化、城市扩张。
        2. 同类重绘 (A -> A): 保持标签不变，但强制重绘纹理 (如不同季节的森林)。
        """
        if dataset_type == 'openearthmap':
            # 1:Bareland, 2:Rangeland, 5:Tree, 6:Water, 7:Agri
            return {
                # --- 类别变换任务 ---
                'deforestation': [(5, 1), (5, 2)],      # 森林 -> 裸地/草地
                'reforestation': [(1, 5), (2, 5)],      # 裸地/草地 -> 森林
                'desertification': [(2, 1), (7, 1)],    # 草地/农田 -> 裸地
                'urban_expansion': [(1, 3), (7, 3)],    # 裸地/农田 -> 开发区
                'cultivation': [(1, 7), (2, 7)],        # 裸地/草地 -> 农田
                'water_fluctuation': [(6, 1), (1, 6)],  # 水体 <-> 裸地
                
                # --- 同类重绘任务 (风格/纹理变化) ---
                # 即使标签不变，也生成 mask 强制 SD 重绘
                'seasonal_change': [(5, 5), (2, 2), (7, 7)], # 森林变森林(换季), 草地变草地
                'texture_variation': [(1, 1), (6, 6)]        # 裸地重绘(沙地变泥地), 水体重绘
            }
        elif dataset_type == 'flair':
            # 4:BareSoil, 5:Water, 6/7:Trees, 10:Grass, 11/12:Agri
            return {
                # --- 类别变换任务 ---
                'seasonal_wither': [(10, 4), (11, 12)], 
                'seasonal_growth': [(4, 10), (12, 11)],
                'scrub_growth': [(10, 8), (4, 8)],
                
                # --- 同类重绘任务 ---
                'forest_style': [(6, 6), (7, 7)],       # 针叶林/阔叶林内部纹理变化
                'field_style': [(11, 11), (12, 12)],    # 农田纹理变化 (不同作物)
                'water_style': [(5, 5)],                # 水体颜色变化
                'grass_style': [(10, 10)]               # 草地疏密变化
            }
        return {}
    def _generate_polygon_mask(self, min_area: int, max_area: int, num_vertices: int = 6) -> dict:
        """生成随机多边形掩码"""
        target_area = random.randint(min_area, max_area)
        radius = int(np.sqrt(target_area / np.pi))
        center = (radius + 10, radius + 10)
        img_size = (radius * 2 + 20, radius * 2 + 20)
        mask = np.zeros(img_size, dtype=np.uint8)
        # 随机多边形顶点
        angles = np.sort(np.random.rand(num_vertices) * 2 * np.pi)
        pts = []
        for angle in angles:
            r = radius * (0.7 + 0.3 * np.random.rand())
            x = int(center[1] + r * np.cos(angle))
            y = int(center[0] + r * np.sin(angle))
            pts.append([x, y])
        pts = np.array([pts], dtype=np.int32)
        cv2.fillPoly(mask, pts, 1)
        # 转为 bool 并裁剪
        bool_mask = mask.astype(bool)
        coords = np.where(bool_mask)
        if len(coords[0]) == 0:
            return self._generate_compact_mask(min_area, max_area)
        min_y, max_y = coords[0].min(), coords[0].max()
        min_x, max_x = coords[1].min(), coords[1].max()
        cropped = bool_mask[min_y:max_y+1, min_x:max_x+1]
        return {
            'mask': cropped,
            'area': int(np.sum(cropped)),
            'height': cropped.shape[0],
            'width': cropped.shape[1],
            'source_file': "polygon",
            'region_id': 0
        }
    
    def generate_global_background_mask(
        self,
        input_ctrl: Union[np.ndarray, List],
        input_masks: Optional[List[np.ndarray]] = None,
        custom_foreground_ids: Optional[List[int]] = None,
        background_ratio: float = 0.9,  # 背景选 80%
        foreground_ratio: float = 0.1,  # 前景选 20%
        block_scale: int = 100           # 控制背景斑块的大小，越小斑块越碎，越大越整
    ) -> Tuple[np.ndarray, List[np.ndarray], List[dict]]:
        """
        生成“硬朗大块”的混合掩码：
        1. 前景：基于连通域 (Connected Components)，保证建筑物完整性。
        2. 背景：基于低频硬阈值 (Hard Thresholding)，保证背景是大块连续区域，无平滑过渡。
        """
        import cv2
        
        # 1. 标准化输入
        if isinstance(input_ctrl, list):
            input_ctrl = np.array(input_ctrl)
        if input_ctrl.ndim == 3:
            ctrl_2d = input_ctrl[0]
        else:
            ctrl_2d = input_ctrl
            
        h, w = ctrl_2d.shape

        # 2. 识别前景/背景 ID
        target_ids = []
        if custom_foreground_ids is not None:
            target_ids = custom_foreground_ids
        else:
            for cid in self.valid_class_ids:
                if self._classify_class_as_foreground_or_background(cid) == 'foreground':
                    target_ids.append(cid)
        
        # 生成基础布尔掩码
        is_foreground = np.isin(ctrl_2d, target_ids)
        is_background = ~is_foreground

        # =====================================================
        # 策略 A: 前景 (按连通域完整选择)
        # =====================================================
        final_fg_mask = np.zeros_like(ctrl_2d, dtype=bool)
        
        if np.any(is_foreground):
            # 1. 连通域分析：给每个独立的建筑物打上不同的标签
            # connectivity=8 表示 8 邻域 (对角线也算相连)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                is_foreground.astype(np.uint8), connectivity=8
            )
            
            # stats: [x, y, width, height, area]
            # labels: 0 是背景，1...N 是组件
            
            # 获取所有组件的索引 (排除 0 号背景)
            component_indices = list(range(1, num_labels))
            random.shuffle(component_indices) # 打乱顺序
            
            total_fg_pixels = np.sum(is_foreground)
            target_fg_pixels = total_fg_pixels * foreground_ratio
            
            current_pixels = 0
            selected_indices = []
            
            # 2. 贪心累加：一个个建筑物往里加，直到达到 20%
            for idx in component_indices:
                area = stats[idx, cv2.CC_STAT_AREA]
                # 如果加上这个建筑物没超过太多 (或者你可以允许稍微超过)
                if current_pixels < target_fg_pixels:
                    selected_indices.append(idx)
                    current_pixels += area
                else:
                    break
            
            # 3. 生成前景掩码
            # np.isin 效率比循环快
            final_fg_mask = np.isin(labels, selected_indices)
            
            print(f"🏢 前景处理: 选中了 {len(selected_indices)}/{len(component_indices)} 个完整连通域 (目标 {foreground_ratio:.0%})")

        # =====================================================
        # 策略 B: 背景 (大块连续区域硬切分)
        # =====================================================
        final_bg_mask = np.zeros_like(ctrl_2d, dtype=bool)
        
        if np.any(is_background):
            # 1. 生成极低分辨率的随机网格 (例如 1000x1000 的图，生成 64x64 的网格)
            low_h = max(2, h // block_scale)
            low_w = max(2, w // block_scale)
            
            noise_map = np.random.rand(low_h, low_w)
            
            # 2. 放大回原图尺寸
            # 使用 Linear 插值获得形状，但稍后我们会用硬阈值把它变成硬边
            # 如果想要更方块的感觉，可以用 cv2.INTER_NEAREST
            noise_large = cv2.resize(noise_map, (w, h), interpolation=cv2.INTER_CUBIC)
            
            # 3. 只在背景区域内计算阈值
            bg_values = noise_large[is_background]
            
            if bg_values.size > 0:
                # 计算 80% 的分位点 (保留数值较大的 80%)
                # percentile 接受 0-100，我们要保留 top 80%，所以阈值设在 20% 处
                threshold = np.percentile(bg_values, 100 * (1 - background_ratio))
                
                # 4. 硬阈值截断 (Hard Threshold) & 限制在背景区域内
                # 结果是二值的：True/False，没有中间值
                final_bg_mask = is_background & (noise_large >= threshold)
            
            print(f"🌍 背景处理: 大块连续区域切分 (Scale={block_scale}, 目标 {background_ratio:.0%})")

        # =====================================================
        # 合并结果
        # =====================================================
        final_mask = (final_fg_mask | final_bg_mask).astype(np.float32)
        
        # 扩展维度
        binary_mask_3d = np.expand_dims(final_mask, axis=0)

        if input_masks is None:
            modified_masks = [binary_mask_3d]
        else:
            modified_masks = [m.copy() for m in input_masks]
            modified_masks.append(binary_mask_3d)

        info = {
            'type': 'hard_connected_mask',
            'fg_method': 'connected_components',
            'bg_method': 'hard_threshold_noise',
            'total_white_pixels': int(np.sum(final_mask)),
            'ratio': np.mean(final_mask)
        }

        return np.expand_dims(ctrl_2d, axis=0), modified_masks, [info]
    def generate_global_style_transfer_with_transitions(
        self,
        input_ctrl: Union[np.ndarray, List],
        input_masks: Optional[List[np.ndarray]] = None,
        custom_foreground_ids: Optional[List[int]] = None,
        num_transition_tasks: int = 2,
        transition_ratio: float = 0.3,
        min_area: int = 300,
        seed: Optional[int] = None,
        foreground_keywords: Optional[List[str]] = None,
        # 🔥【新增】控制开关
        enable_global_style: bool = True,      # 开关：是否生成全局背景重绘 Mask
        enable_class_transition: bool = True   # 开关：是否进行局部类别替换
    ) -> Tuple[np.ndarray, List[np.ndarray], List[dict]]:
        """
        通用版：【全局背景重绘 + 局部类别演变】混合增强（支持独立控制）。
        
        Args:
            input_ctrl: 输入语义图
            input_masks: 已有的遮罩列表
            custom_foreground_ids: 手动指定的前景/保护类别ID列表
            num_transition_tasks: 尝试执行几种背景类别的互换
            transition_ratio: 类别变换的强度
            enable_global_style: If True, 生成全图背景重绘遮罩（挖掉前景）。
            enable_class_transition: If True, 修改语义图中的部分背景类别。
            
        Returns:
            modified_ctrl (3D): 修改后的语义图
            modified_masks (List[3D]): 追加了新生成的 mask（如果 enable_global_style=False，则追加全黑mask）
            infos (List[dict]): 变换详情
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # 1. 标准化输入 input_ctrl
        if isinstance(input_ctrl, list):
            input_ctrl = np.array(input_ctrl)
        if input_ctrl.ndim == 3:
            mask_2d = input_ctrl[0].copy()
        else:
            mask_2d = input_ctrl.copy()
        
        h, w = mask_2d.shape
        
        # 2. 处理 input_masks
        if input_masks is None:
            modified_masks = []
        else:
            modified_masks = [m.copy() for m in input_masks]

        # 确保 class_info 已加载
        if not hasattr(self, 'class_info') or not self.class_info:
            raise ValueError("class_info 为空，请在初始化 Pipeline 时指定 dataset 或手动传入 class_info")
        
        self.valid_class_ids = list(self.class_info.keys())

        # 3. 自动识别 [前景/保护类别] 和 [背景/可变类别]
        if foreground_keywords is None:
            foreground_keywords = {'building'} # 默认保护建筑
        
        final_protected_ids = []
        background_ids = [] 

        if custom_foreground_ids is not None:
            final_protected_ids = custom_foreground_ids
            background_ids = [cid for cid in self.valid_class_ids if cid not in final_protected_ids and cid != 0 and cid != 255]
        else:
            for cid, info in self.class_info.items():
                name = info['name'].lower()
                if cid == 0 or cid == 255 or 'unknown' in name:
                    final_protected_ids.append(cid)
                    continue
                is_foreground = any(kw in name for kw in foreground_keywords)
                if is_foreground:
                    final_protected_ids.append(cid)
                else:
                    background_ids.append(cid)

        final_protected_ids = list(set(final_protected_ids))
        
        all_infos = []

        # =========================================================
        # 🔥 阶段一：局部类别变换 (Class Transition)
        # =========================================================
        if enable_class_transition:
            if num_transition_tasks > 0 and len(background_ids) >= 2:
                unique_in_image = np.unique(mask_2d)
                present_bg_ids = [cid for cid in unique_in_image if cid in background_ids]
                
                if present_bg_ids:
                    num_tasks = min(num_transition_tasks, len(present_bg_ids))
                    source_classes = random.sample(present_bg_ids, num_tasks)
                    
                    print(f"🔀 [Class Transition] 执行 {len(source_classes)} 个背景变换任务...")

                    for src_id in source_classes:
                        possible_targets = [t for t in background_ids if t != src_id]
                        if not possible_targets:
                            continue
                        
                        dst_id = random.choice(possible_targets)
                        
                        # 连通域分析
                        binary_mask = (mask_2d == src_id).astype(np.uint8)
                        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                            binary_mask, connectivity=8
                        )
                        
                        valid_indices = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= min_area]
                        
                        if not valid_indices:
                            continue
                            
                        num_to_change = max(1, int(len(valid_indices) * transition_ratio))
                        selected_indices = random.sample(valid_indices, num_to_change)
                        
                        src_name = self.class_info[src_id]['name']
                        dst_name = self.class_info[dst_id]['name']
                        print(f"  -> [变换] {len(selected_indices)} 处: {src_name} -> {dst_name}")
                        
                        for idx in selected_indices:
                            region_mask = (labels == idx)
                            mask_2d[region_mask] = dst_id # 修改语义图
                            
                            all_infos.append({
                                'task': 'auto_transition',
                                'source_class': src_id,
                                'source_name': src_name,
                                'target_class': dst_id,
                                'target_name': dst_name,
                                'area': int(stats[idx, cv2.CC_STAT_AREA]),
                                'centroid': (centroids[idx][0], centroids[idx][1])
                            })
            else:
                print("⚠️ [Class Transition] 背景类别不足或任务数为0，跳过变换。")
        else:
            print("⏭️ [Class Transition] 开关已关闭，跳过类别变换。")

        # =========================================================
        # 🔥 阶段二：全局重绘 Mask (Global Style Transfer)
        # =========================================================
        # 逻辑：全图置1，挖掉 protected_ids
        # 如果 enable_global_style 为 False，则生成全黑 Mask (不重绘)
        
        global_redraw_mask = np.zeros((h, w), dtype=np.uint8) # 默认为黑
        total_bg_pixels = 0

        if enable_global_style:
            global_redraw_mask.fill(1) # 先全白
            
            # 挖掉保护区域 (使用修改后的 mask_2d，确保逻辑一致性)
            for pid in final_protected_ids:
                global_redraw_mask[mask_2d == pid] = 0
                
            total_bg_pixels = np.sum(global_redraw_mask)
            print(f"🎨 [Global Style] 全局重绘范围: {total_bg_pixels} 像素 (占全图 {total_bg_pixels/(h*w):.1%})")
        else:
            print("⏭️ [Global Style] 开关已关闭，生成全黑 Mask (不重绘)。")

        # 6. 结果整理
        # 返回修改后的语义图 (3D)
        modified_ctrl = np.expand_dims(mask_2d, axis=0)
        
        # 将新生成的 global_redraw_mask (3D) 追加到 mask 列表中
        # 即使是全黑 Mask 也要追加，保持列表长度逻辑一致，方便下游 Pipeline 处理
        global_mask_3d = np.expand_dims(global_redraw_mask.astype(np.float32), axis=0)
        modified_masks.append(global_mask_3d)
        
        summary_info = {
            'type': 'global_style_transfer_v2',
            'enabled_global_style': enable_global_style,
            'enabled_class_transition': enable_class_transition,
            'redraw_ratio': total_bg_pixels/(h*w),
            'num_transitions': len(all_infos)
        }
        all_infos.insert(0, summary_info)
        
        return modified_ctrl, modified_masks, all_infos

    def replace_from_shape_params(self,
        input_mask: np.ndarray,
        custom_params: dict,
        filename_prefix: Optional[str] = None,
        save_file: bool = False
    ) -> Tuple[np.ndarray, List[np.ndarray], List[dict]]:
        """
        根据 LLM 生成的 custom_params（含 shape_type）执行替换，并返回标准 info 列表。
        """
        required_keys = ['generate_classes', 'replacement_area', 'min_mask_area',
                        'max_mask_area', 'num_replacements', 'position_strategy', 'shape_type']
        for k in required_keys:
            if k not in custom_params:
                raise ValueError(f"custom_params 缺少字段: {k}")

        target_classes = custom_params['generate_classes']
        replacement_areas = custom_params['replacement_area']
        min_areas = custom_params['min_mask_area']
        max_areas = custom_params['max_mask_area']
        num_replacements = custom_params['num_replacements']
        position_strategies = custom_params['position_strategy']
        shape_types = custom_params['shape_type']

        n = len(target_classes)
        for lst in [replacement_areas, min_areas, max_areas, num_replacements, position_strategies, shape_types]:
            if len(lst) != n:
                raise ValueError("所有字段长度必须一致")

        if isinstance(input_mask, list):
            input_mask = np.array(input_mask)
        if input_mask.ndim == 3 and input_mask.shape[0] == 1:
            mask_2d = input_mask[0].copy()
        elif input_mask.ndim == 2:
            mask_2d = input_mask.copy()
        else:
            raise ValueError("输入掩码格式错误")

        original_mask = mask_2d.copy()
        current_mask = mask_2d.copy()

        all_change_masks = []
        all_replace_infos = []

        for i in range(n):
            tc = target_classes[i]  # target_class (new)
            repl_area_str = replacement_areas[i]  # e.g., "paddy field"
            min_a = min_areas[i]
            max_a = max_areas[i]
            num_rep = num_replacements[i]
            pos_strat = position_strategies[i]
            shape_type = shape_types[i]

            # 1. 找到 replacement_area 对应的 source_class_id
            source_class_id = None
            for cid, info in self.class_info.items():
                if info['name'] == repl_area_str:
                    source_class_id = cid
                    break
            if source_class_id is None:
                print(f"⚠️ 跳过：未找到 replacement_area '{repl_area_str}' 对应的类别")
                continue

            # 2. 在 current_mask 中找到该 host 区域（连通域）
            host_mask = (current_mask == source_class_id)
            if not np.any(host_mask):
                print(f"⚠️ 跳过：图像中无 '{repl_area_str}' 区域")
                continue

            labeled, num_feat = ndimage.label(host_mask, structure=ndimage.generate_binary_structure(2, 2))
            regions = []
            for label_id in range(1, num_feat + 1):
                reg_mask = (labeled == label_id)
                area = np.sum(reg_mask)
                if area >= min_a * 2:  # host 必须足够大
                    coords = np.where(reg_mask)
                    regions.append({
                        'mask': reg_mask,
                        'bounds': (coords[0].min(), coords[0].max(), coords[1].min(), coords[1].max()),
                        'area': area,
                        'centroid': (np.mean(coords[0]), np.mean(coords[1]))
                    })
            if not regions:
                print(f"⚠️ 跳过：'{repl_area_str}' 中无足够大的区域")
                continue

            # 3. 为每个替换生成 shape-specific 掩码
            for rep_idx in range(num_rep):
                if rep_idx >= len(regions):
                    break
                region = regions[rep_idx]
                min_y, max_y, min_x, max_x = region['bounds']
                region_h = max_y - min_y + 1
                region_w = max_x - min_x + 1

                # 生成掩码
                gen_mask_info = self.generate_shape_specific_mask(shape_type, min_a, max_a)
                gen_mask = gen_mask_info['mask']

                # 检查是否能放入
                if gen_mask.shape[0] > region_h or gen_mask.shape[1] > region_w:
                    continue

                # 放置位置
                if pos_strat == 'center':
                    start_y = min_y + (region_h - gen_mask.shape[0]) // 2
                    start_x = min_x + (region_w - gen_mask.shape[1]) // 2
                elif pos_strat == 'corner':
                    start_y, start_x = min_y, min_x
                else:  # random
                    start_y = random.randint(min_y, max_y - gen_mask.shape[0] + 1)
                    start_x = random.randint(min_x, max_x - gen_mask.shape[1] + 1)

                # 执行替换
                end_y = start_y + gen_mask.shape[0]
                end_x = start_x + gen_mask.shape[1]
                current_mask[start_y:end_y, start_x:end_x][gen_mask] = tc

                # 记录 change mask
                change_mask = np.zeros_like(mask_2d, dtype=np.uint8)
                change_mask[start_y:end_y, start_x:end_x][gen_mask] = 1
                all_change_masks.append(np.expand_dims(change_mask, axis=0))

                # ✅ 构建标准 info（与 replace_specific_connected_components 一致）
                info = {
                    'success': True,
                    'source_class': source_class_id,
                    'source_class_name': self.class_info[source_class_id]['name'],
                    'target_class': tc,
                    'target_class_name': self.class_info[tc]['name'],
                    # 以下字段可选，但为了结构一致保留
                    'component_index': rep_idx,
                    'original_area': region['area'],
                    'final_area': gen_mask_info['area'],
                    'centroid': region['centroid'],
                    'erode_iterations': 0,
                    'dilate_iterations': 0,
                    'changed_pixels': gen_mask_info['area']
                }
                all_replace_infos.append(info)

        # 保存（可选）
        if save_file and all_replace_infos:
            output_dir = os.path.join(self.mask_save_path, "modified_from_shape")
            os.makedirs(output_dir, exist_ok=True)
            if filename_prefix is None:
                filename_prefix = "shape_replaced"
            save_path = os.path.join(output_dir, f"{filename_prefix}.png")
            Image.fromarray(current_mask.astype(np.uint8), mode='L').save(save_path)
            print(f"✅ 已保存 shape 替换结果: {save_path}")

        modified_3d = np.expand_dims(current_mask, axis=0)
        return modified_3d, all_change_masks, all_replace_infos
    
    def generate_shape_specific_mask(self, shape_type: str, min_area: int, max_area: int) -> dict:
        """
        根据 shape_type 调用对应的掩码生成函数。
        """
        if shape_type == "l-shaped":
            return self._generate_l_shaped_mask(min_area, max_area)
        elif shape_type == "compact":
            return self._generate_compact_mask(min_area, max_area)
        elif shape_type == "polygon":
            return self._generate_polygon_mask(min_area, max_area)
        elif shape_type == "irregular":
            return self.generate_irregular_mask(min_area, max_area)  # 已有
        else:
            # 默认 fallback
            print(f"未知 shape_type: {shape_type}，使用 irregular 代替")
            return self.generate_irregular_mask(min_area, max_area)


    def generate_disaster_guided_style_transfer( 
        self,
        input_semantic: np.ndarray,          
        input_mask: Optional[Union[np.ndarray, List[np.ndarray]]],    
        class_info: Dict,                    
        transition_plan: List[Dict],         
        mask_plan: List[Dict],
        damage_plan: List[Dict] = None,      # 🆕 新增: 专门接收损伤计划
        min_area: int = 300,                 
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        🏗️ [Renamed] 灾害引导式风格迁移生成 (Disaster Guided Style Transfer)
        
        功能:
        1. 整合 transition_plan (常规) 和 damage_plan (损伤)。
        2. 基于 VLM 比例对连通域进行采样替换。
        3. 生成精确的风格重绘掩码 (Mask Style)。
        """
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # --- 1. 数据预处理 ---
        if isinstance(input_semantic, list):
            input_semantic = np.array(input_semantic)
        if input_semantic.ndim == 3:
            semantic_2d = input_semantic[0].copy()
        else:
            semantic_2d = input_semantic.copy()
            
        h, w = semantic_2d.shape

        # 建立 Name -> ID 映射 (支持大小写和去空格)
        name_to_id = {}
        for cid, info in class_info.items():
            if isinstance(info, str): clean_name = info.lower().strip()
            elif isinstance(info, dict): clean_name = info['name'].lower().strip()
            else: continue
            name_to_id[clean_name] = cid
            if clean_name.endswith('s'): name_to_id[clean_name[:-1]] = cid

        def get_id_by_name(name_str):
            if not name_str: return None
            norm_name = name_str.lower().strip()
            if norm_name in name_to_id: return name_to_id[norm_name]
            if norm_name.endswith('s') and norm_name[:-1] in name_to_id:
                return name_to_id[norm_name[:-1]]
            return None

        # 🔥 定义受保护的类别 (防止背景重绘覆盖)
        protected_names = ["building", "construction", "house"]
        protected_ids = [get_id_by_name(n) for n in protected_names if get_id_by_name(n) is not None]
        
        all_infos = []

        # 2. 准备基础 Mask 容器
        total_mask = np.zeros((h, w), dtype=np.uint8)
        mask_transition = np.zeros((h, w), dtype=np.uint8)
        mask_style = np.zeros((h, w), dtype=np.uint8)

        # 合并 input_mask
        if input_mask is not None:
            masks_to_merge = input_mask if isinstance(input_mask, list) else [input_mask]
            for m in masks_to_merge:
                if hasattr(m, 'cpu'): m_np = m.cpu().numpy()
                else: m_np = np.array(m)
                if m_np.ndim >= 3: m_np = m_np.squeeze()
                if m_np.shape != (h, w):
                    m_np = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_NEAREST)
                total_mask = np.maximum(total_mask, (m_np > 0.1).astype(np.uint8))

        # --- 3. [类别替换 & 损伤模拟] (Component Level) ---
        print(f"\n🔄 [Disaster Guided] 执行语义替换与损伤模拟...")
        
        # 合并计划
        full_transition_list = []
        if transition_plan: full_transition_list.extend(transition_plan)
        if damage_plan: full_transition_list.extend(damage_plan) # 合并损伤计划

        for plan in full_transition_list:
            src_name = plan.get('source')
            dst_name = plan.get('target')
            vlm_ratio = plan.get('ratio', 0.3) 
            
            src_id = get_id_by_name(src_name)
            dst_id = get_id_by_name(dst_name)
            
            if src_id is None:
                # print(f"⚠️ 跳过: 源类别 ID 未找到 [{src_name}]")
                continue
            if dst_id is None:
                print(f"⚠️ 跳过: 目标类别 ID 未找到 [{dst_name}] (请检查 class_info 是否更新)")
                continue
            if src_id not in semantic_2d:
                continue 
            
            # 提取连通域
            binary_mask = (semantic_2d == src_id).astype(np.uint8)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
            
            valid_indices = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= min_area]
            if not valid_indices: continue
            
            # 🔥 根据 Ratio 计算数量
            num_to_change = max(1, int(len(valid_indices) * vlm_ratio))
            selected_indices = random.sample(valid_indices, num_to_change)
            
            changed_pixels_count = 0
            
            for idx in selected_indices:
                region_mask = (labels == idx)
                
                # 修改语义
                semantic_2d[region_mask] = dst_id 
                
                # 更新 Mask (无膨胀)
                mask_transition[region_mask] = 1
                total_mask[region_mask] = 1
                
                area = int(stats[idx, cv2.CC_STAT_AREA])
                changed_pixels_count += area
            
            print(f"  -> 变换: {src_name}({src_id}) -> {dst_name}({dst_id}) | Ratio: {vlm_ratio:.2f} | 连通域: {len(selected_indices)}/{len(valid_indices)}")
                
            all_infos.append({
                'type': 'transition', 
                'source': src_name, 
                'target': dst_name, 
                'ratio_used': vlm_ratio,
                'total_area': int(changed_pixels_count),
                'count': len(selected_indices)
            })


        print(f"\n🎨 [Disaster Guided] 执行风格重绘 (Background)...")
        mask_area_added = 0

        for plan in mask_plan:
            cat_name = plan.get('category')
            cat_id = get_id_by_name(cat_name)
            if cat_id is None: continue
            
            cat_mask = (semantic_2d == cat_id).astype(np.uint8)
            if np.sum(cat_mask) == 0: continue
            
            if cat_id not in protected_ids:
                for pid in protected_ids:
                    cat_mask[semantic_2d == pid] = 0
            
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cat_mask, connectivity=8)
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] >= int(min_area * 0.5): 
                    region_mask = (labels == i)
                    mask_style[region_mask] = 1
                    total_mask[region_mask] = 1
                    mask_area_added += stats[i, cv2.CC_STAT_AREA]

        if mask_area_added > 0:
             print(f"  -> 风格遮罩覆盖面积: {mask_area_added}")

        # --- 5. 结果整合 ---
        modified_ctrl = np.expand_dims(semantic_2d, axis=0)
        final_mask_3d = np.expand_dims(total_mask.astype(np.float32), axis=0)
        mask_transition_3d = np.expand_dims(mask_transition.astype(np.float32), axis=0)
        mask_style_3d = np.expand_dims(mask_style.astype(np.float32), axis=0)

        summary_info = {
            'type': 'disaster_guided_style_transfer',
            'style_redraw_ratio': mask_area_added / (h * w),
            'num_transitions': len(all_infos)
        }
        all_infos.insert(0, summary_info)

        return modified_ctrl, final_mask_3d, mask_transition_3d, mask_style_3d, all_infos
    
    
    def generate_vlm_guided_style_transfer( 
        self,
        input_semantic: np.ndarray,          
        input_mask: Optional[Union[np.ndarray, List[np.ndarray]]],    
        class_info: Dict,                    
        transition_plan: List[Dict],         
        mask_plan: List[Dict],               
        min_area: int = 300,                 
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        VLM 指导版（连续切割范式 + Input Mask 融合）：
        1. 融合 input_mask：确保原有变化区域被保留，且不被风格化覆盖。
        2. 连通域采样：面积降序排列，优先整块替换。
        3. 线性切割机制：当块面积过大无法直接替换时，沿 X/Y 轴连续切割。
        """
        import math
        import random
        import cv2
        import numpy as np
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # --- 内部辅助函数：连续性局部切割 ---
        def generate_continuous_cut_mask(base_mask, ratio):
            y_indices, x_indices = np.where(base_mask)
            if len(y_indices) == 0: return np.zeros_like(base_mask)
            
            cut_mode = random.randint(0, 2)
            if cut_mode == 0: vals = x_indices
            elif cut_mode == 1: vals = y_indices
            else: vals = x_indices + y_indices
                
            threshold = np.percentile(vals, ratio * 100)
            h, w = base_mask.shape
            yy, xx = np.mgrid[:h, :w]
            
            if cut_mode == 0: cut_condition = (xx <= threshold)
            elif cut_mode == 1: cut_condition = (yy <= threshold)
            else: cut_condition = ((xx + yy) <= threshold)
                
            return (base_mask > 0) & cut_condition

        # --- 1. 数据预处理 ---
        if isinstance(input_semantic, list):
            input_semantic = np.array(input_semantic)
        semantic_2d = input_semantic[0].copy() if input_semantic.ndim == 3 else input_semantic.copy()
        h, w = semantic_2d.shape

        # [新增] 处理 input_mask (已有的变化区域)
        existing_change_mask = np.zeros((h, w), dtype=np.uint8)
        if input_mask is not None:
            # 兼容 List 或 Numpy
            temp_mask = input_mask[0] if isinstance(input_mask, list) else input_mask
            if isinstance(temp_mask, np.ndarray):
                # 压缩维度 (1, H, W) -> (H, W)
                if temp_mask.ndim == 3: temp_mask = temp_mask.squeeze()
                # 尺寸对齐
                if temp_mask.shape != (h, w):
                    temp_mask = cv2.resize(temp_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                existing_change_mask = (temp_mask > 0).astype(np.uint8)

        # 映射逻辑
        name_to_id = {}
        for cid, info in class_info.items():
            clean_name = info if isinstance(info, str) else info.get('name', '')
            name_to_id[str(clean_name).lower().strip()] = int(cid)

        def get_id_by_name(name_str):
            if not name_str: return None
            return name_to_id.get(name_str.lower().strip(), None)

        protected_ids = [get_id_by_name("building"), get_id_by_name("road")]
        protected_ids = [i for i in protected_ids if i is not None]
        
        mask_transition = np.zeros((h, w), dtype=np.uint8)
        mask_style = np.zeros((h, w), dtype=np.uint8)

        # --- 2. [类别替换] (Semantic Transition) ---
        print(f"\n🔄 [VLM Guided] 执行连续切割替换逻辑...")
        all_infos = []

        for plan in transition_plan:
            src_name, dst_name = plan.get('source'), plan.get('target')
            vlm_ratio = plan.get('ratio', 0.5) 
            
            src_id = get_id_by_name(src_name)
            dst_id = get_id_by_name(dst_name)
            if src_id is None or dst_id is None or src_id not in semantic_2d: continue
            
            # 提取并排序连通域
            binary_mask = (semantic_2d == src_id).astype(np.uint8)
            
            # [关键] 如果原本的 input_mask 已经覆盖了部分区域，应该在计算连通域前排除吗？
            # 策略：通常 input_mask 是 ground truth change，我们生成的是额外的 synthetic change。
            # 这里我们允许叠加，但为了计算准确，可以先暂不排除，依靠最后的 maximum 合并。
            
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
            
            regions = []
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    regions.append({'id': i, 'area': stats[i, cv2.CC_STAT_AREA]})
            
            if not regions: continue
            regions = sorted(regions, key=lambda x: x['area'], reverse=True) # 面积大者优先
            
            total_src_pixels = np.sum(binary_mask)
            target_pixels = total_src_pixels * vlm_ratio
            current_pixels = 0
            selected_mode = "None"

            for r in regions:
                # 场景 A: 整块替换
                if current_pixels + r['area'] <= target_pixels * 1.1:
                    region_mask = (labels == r['id'])
                    semantic_2d[region_mask] = dst_id
                    mask_transition[region_mask] = 1
                    current_pixels += r['area']
                    selected_mode = "Whole-Block"
                
                # 场景 B: 线性切割
                elif current_pixels < target_pixels:
                    needed_ratio = (target_pixels - current_pixels) / r['area']
                    needed_ratio = max(0.05, min(0.95, needed_ratio))
                    
                    full_block_mask = (labels == r['id']).astype(np.uint8)
                    partial_mask = generate_continuous_cut_mask(full_block_mask, needed_ratio)
                    
                    semantic_2d[partial_mask > 0] = dst_id
                    mask_transition[partial_mask > 0] = 1
                    current_pixels += np.sum(partial_mask)
                    selected_mode = "Linear-Cut"
                    break 
            
            print(f"  -> {src_name} -> {dst_name} | Mode: {selected_mode} | Ratio: {current_pixels/total_src_pixels:.2%}")
            all_infos.append({'source': src_name, 'target': dst_name, 'ratio': current_pixels/total_src_pixels, 'mode': selected_mode})

        # --- 3. [风格重绘] (Style Transfer) ---
        for plan in mask_plan:
            cat_id = get_id_by_name(plan.get('category'))
            if cat_id is None: continue
            
            # A. 获取类别区域
            cat_mask = (semantic_2d == cat_id).astype(np.uint8)
            
            # B. [核心修复] 剔除保护区 + 变化区
            # 必须剔除 'mask_transition' (合成的变化) 和 'existing_change_mask' (原本的变化)
            # 任何属于 "变化" 的地方，都不应该进行 "背景风格增强"
            combined_change = np.maximum(mask_transition, existing_change_mask)
            cat_mask[combined_change > 0] = 0

            # C. 剔除语义保护区 (Building/Road)
            for pid in protected_ids: 
                cat_mask[semantic_2d == pid] = 0
            
            mask_style[cat_mask > 0] = 1

        # --- 4. 结果包装 ---
        # 最终 mask = 原本的变化 U 合成的语义变化 U 合成的风格增强
        # 使用 np.maximum 相当于逻辑 OR
        total_mask = np.maximum(np.maximum(mask_transition, mask_style), existing_change_mask)
        
        return (
            np.expand_dims(semantic_2d, axis=0),
            np.expand_dims(total_mask.astype(np.float32), axis=0),
            np.expand_dims(mask_transition.astype(np.float32), axis=0),
            np.expand_dims(mask_style.astype(np.float32), axis=0),
            all_infos
        )

        
    def generate_vlm_guided_style_transfer_V2( 
        self,
        input_semantic: np.ndarray,          
        input_mask: Optional[Union[np.ndarray, List[np.ndarray]]],    
        class_info: Dict,                    
        transition_plan: List[Dict],         
        mask_plan: List[Dict],               
        min_area: int = 300,                 
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        🧩 【从小到大·整块置换版】 + 【Input Mask 合并修复】
        """
        import math
        import random
        import cv2
        import numpy as np

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # --- 1. 数据预处理 ---
        # A. 处理语义图
        if isinstance(input_semantic, list):
            input_semantic = np.array(input_semantic)
        semantic_2d = input_semantic[0].copy() if input_semantic.ndim == 3 else input_semantic.copy()
        h, w = semantic_2d.shape

        # B. 🔥 处理 Input Mask (Flux Mask)
        # 必须标准化为 (H, W) 的 0/1 uint8 矩阵，用于后续合并
        current_input_mask = np.zeros((h, w), dtype=np.uint8)
        if input_mask is not None:
            temp_mask = np.array(input_mask)
            # 处理可能的维度 (1, H, W) -> (H, W)
            if temp_mask.ndim == 3:
                temp_mask = temp_mask[0]
            # 二值化 (兼容 0-1 或 0-255)
            current_input_mask = (temp_mask > 0).astype(np.uint8)

        # 映射逻辑 (Name -> ID)
        name_to_id = {}
        for cid, info in class_info.items():
            clean_name = info if isinstance(info, str) else info.get('name', '')
            name_to_id[str(clean_name).lower().strip()] = int(cid)

        def get_id_by_name(name_str):
            if not name_str: return None
            return name_to_id.get(name_str.lower().strip(), None)

        # 保护列表
        protected_ids = [get_id_by_name("building"), get_id_by_name("road")]
        protected_ids = [i for i in protected_ids if i is not None]
        
        # 初始化掩码
        mask_transition = np.zeros((h, w), dtype=np.uint8)
        mask_style = np.zeros((h, w), dtype=np.uint8)

        # --- 2. [整块连通域替换] ---
        print(f"\n🧩 [Block-Swap] 执行连通域整块置换 (小面积优先)...")
        all_infos = []

        for plan in transition_plan:
            src_name = plan.get('source')
            dst_name = plan.get('target')
            ratio = plan.get('ratio', 0.5)
            
            src_id = get_id_by_name(src_name)
            dst_id = get_id_by_name(dst_name)
            
            if src_id is None or dst_id is None or src_id == dst_id: continue
            if src_id not in semantic_2d: continue
            
            # A. 提取源类别连通域
            binary_mask = (semantic_2d == src_id).astype(np.uint8)
            
            # 🔥 剔除掉 Input Mask 覆盖的区域 (避免 VLM 修改了 Flux 刚刚生成好的区域)
            # 逻辑：如果 Flux 生成了 Playground，我们不应该把这个 Playground 下面原本的“Low Vegetation”再变成“Tree”
            binary_mask[current_input_mask > 0] = 0 

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
            
            # B. 筛选
            candidate_indices = []
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    candidate_indices.append(i)
            
            total_blobs = len(candidate_indices)
            if total_blobs == 0: continue

            # C. 计算数量
            num_to_change = math.ceil(total_blobs * ratio)
            num_to_change = min(num_to_change, total_blobs)

            # D. 排序 (Small -> Large)
            candidate_indices.sort(key=lambda idx: stats[idx, cv2.CC_STAT_AREA], reverse=False)
            selected_indices = candidate_indices[:num_to_change]
            
            # E. 替换
            changed_pixels = 0
            for idx in selected_indices:
                blob_mask = (labels == idx)
                current_area = stats[idx, cv2.CC_STAT_AREA]
                
                semantic_2d[blob_mask] = dst_id
                mask_transition[blob_mask] = 1
                changed_pixels += current_area

            print(f"  -> {src_name} >> {dst_name} | 块数: {total_blobs}选{num_to_change} | Ratio: {ratio}")
            
            all_infos.append({
                'source': src_name,
                'target': dst_name,
                'blobs_changed': num_to_change,
                'pixels_changed': changed_pixels
            })

        # --- 3. [风格重绘] ---
        for plan in mask_plan:
            cat_id = get_id_by_name(plan.get('category'))
            if cat_id is None: continue
            
            cat_mask = (semantic_2d == cat_id).astype(np.uint8)
            
            # 保护逻辑
            for pid in protected_ids: 
                cat_mask[semantic_2d == pid] = 0
            
            # 🔥 剔除 Input Mask 区域 (Flux生成的区域通常不需要再做风格迁移，或者应该保留原样)
            cat_mask[current_input_mask > 0] = 0

            mask_style[cat_mask > 0] = 1

        # --- 4. 结果包装 (关键修改) ---
        # 合并所有掩码：Transition + Style
        total_mask = np.maximum(mask_transition, mask_style)
        
        # 🔥🔥🔥 [CRITICAL FIX] 将 Input Mask (Flux Mask) 合并进来 🔥🔥🔥
        # 如果不合并，Diffusion 这一步就不会重绘 Flux 刚才“圈地”的区域
        total_mask = np.maximum(total_mask, current_input_mask)
        
        return (
            np.expand_dims(semantic_2d, axis=0),
            np.expand_dims(total_mask.astype(np.float32), axis=0),
            np.expand_dims(mask_transition.astype(np.float32), axis=0),
            np.expand_dims(mask_style.astype(np.float32), axis=0),
            all_infos
        )
    
    def generate_vlm_guided_style_transfer_V3( 
        self,
        input_semantic: np.ndarray,          
        input_mask: Optional[Union[np.ndarray, List[np.ndarray]]],    
        class_info: Dict,                    
        transition_plan: List[Dict],         
        mask_plan: List[Dict],               
        min_area: int = 300,                 
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        🧩 【混合逻辑版 V8】
        1. 【类别替换】：改为向上取整 (math.ceil)，只要有块且ratio>0，至少换1块。
        2. 【风格重绘】：维持 Global-Top-1 策略 (全图所有类别加起来最多重绘 1 个最小区域)。
        """
        import math
        import random
        import cv2
        import numpy as np

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # --- 1. 数据预处理 ---
        if isinstance(input_semantic, list):
            input_semantic = np.array(input_semantic)
        semantic_2d = input_semantic[0].copy() if input_semantic.ndim == 3 else input_semantic.copy()
        h, w = semantic_2d.shape

        # 处理 Input Mask (Flux Mask)
        current_input_mask = np.zeros((h, w), dtype=np.uint8)
        if input_mask is not None:
            temp_mask = np.array(input_mask)
            if temp_mask.ndim == 3:
                temp_mask = temp_mask[0]
            current_input_mask = (temp_mask > 0).astype(np.uint8)

        # ID 映射
        name_to_id = {}
        for cid, info in class_info.items():
            clean_name = info if isinstance(info, str) else info.get('name', '')
            name_to_id[str(clean_name).lower().strip()] = int(cid)

        def get_id_by_name(name_str):
            if not name_str: return None
            return name_to_id.get(name_str.lower().strip(), None)

        protected_ids = [get_id_by_name("building"), get_id_by_name("road")]
        protected_ids = [i for i in protected_ids if i is not None]

        # 初始化掩码
        mask_transition = np.zeros((h, w), dtype=np.uint8)
        mask_style = np.zeros((h, w), dtype=np.uint8)

        all_infos = []

        # ==========================================
        # --- 2. [类别替换] (修改: math.ceil) ---
        # ==========================================
        print(f"\n🧩 [Block-Swap] 执行连通域置换 (向上取整 math.ceil)...")
        
        for plan in transition_plan:
            src_name = plan.get('source')
            dst_name = plan.get('target')
            ratio = plan.get('ratio', 0.5)
            
            src_id = get_id_by_name(src_name)
            dst_id = get_id_by_name(dst_name)
            
            if src_id is None or dst_id is None or src_id == dst_id: continue
            if src_id not in semantic_2d: continue
            
            # A. 提取源类别连通域
            binary_mask = (semantic_2d == src_id).astype(np.uint8)
            binary_mask[current_input_mask > 0] = 0 # 剔除 Input Mask

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
            
            # B. 筛选
            candidate_indices = []
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    candidate_indices.append(i)
            
            total_blobs = len(candidate_indices)
            if total_blobs == 0: continue

            # C. 计算数量 (🔥 修改为 math.ceil)
            # 例子: 3个块 * 0.1 = 0.3 -> ceil -> 1 (即使比例很小也至少换1个)
            num_to_change = math.ceil(total_blobs * ratio)
            num_to_change = min(num_to_change, total_blobs) # 不能超过总数
            
            if num_to_change == 0: continue

            # D. 排序并替换 (从小到大)
            candidate_indices.sort(key=lambda idx: stats[idx, cv2.CC_STAT_AREA], reverse=False)
            selected_indices = candidate_indices[:num_to_change]
            
            changed_pixels = 0
            for idx in selected_indices:
                blob_mask = (labels == idx)
                current_area = stats[idx, cv2.CC_STAT_AREA]
                
                semantic_2d[blob_mask] = dst_id
                mask_transition[blob_mask] = 1
                changed_pixels += current_area

            print(f"  -> {src_name} >> {dst_name} | Replaced: {num_to_change}/{total_blobs} (Ratio: {ratio})")
            
            all_infos.append({
                'source': src_name,
                'target': dst_name,
                'blobs_changed': num_to_change,
                'pixels_changed': changed_pixels
            })

        # ==========================================
        # --- 3. [风格重绘] (保持: Global Top-1) ---
        # ==========================================
        print(f"🎨 [Style-Redraw] 执行风格重绘 (Global Limit: 0-1)...")
        
        global_style_candidates = []

        # A. 收集所有 Mask Plan 的候选连通域
        for plan in mask_plan:
            cat_name = plan.get('category')
            cat_id = get_id_by_name(cat_name)
            if cat_id is None: continue
            
            # 注意：这里使用经过替换后的 semantic_2d
            cat_mask = (semantic_2d == cat_id).astype(np.uint8)
            
            # 保护逻辑 & Input Mask 剔除
            for pid in protected_ids: 
                cat_mask[semantic_2d == pid] = 0
            cat_mask[current_input_mask > 0] = 0

            # 提取连通域
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cat_mask)
            
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area >= min_area:
                    blob_mask = (labels == i)
                    global_style_candidates.append({
                        'area': area,
                        'mask': blob_mask,
                        'category': cat_name
                    })

        # B. 全局排序并取 Top 1
        if len(global_style_candidates) > 0:
            # 按面积从小到大排序，取最小的1个
            global_style_candidates.sort(key=lambda x: x['area'])
            
            # 🔥 只取 1 个
            best_style = global_style_candidates[0]
            mask_style[best_style['mask']] = 1
            
            print(f"  ✅ 选中唯一风格重绘: Category [{best_style['category']}] (Area: {best_style['area']})")
        else:
            print("  ⚠️ 没有找到符合条件的风格重绘区域。")

        # --- 4. 结果包装 ---
        total_mask = np.maximum(mask_transition, mask_style)
        total_mask = np.maximum(total_mask, current_input_mask)
        
        return (
            np.expand_dims(semantic_2d, axis=0),
            np.expand_dims(total_mask.astype(np.float32), axis=0),
            np.expand_dims(mask_transition.astype(np.float32), axis=0),
            np.expand_dims(mask_style.astype(np.float32), axis=0),
            all_infos
        )

    def generate_vlm_guided_style_transfer_V5(
        self,
        input_semantic: np.ndarray,
        input_mask: Optional[Union[np.ndarray, List[np.ndarray]]],
        class_info: Dict,
        transition_plan: List[Dict],
        mask_plan: List[Dict],
        min_area: int = 300,
        max_replacements: int = 2,
        min_replacements: int = 1,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        🧩 【增强版 V5】
        1. 【类别替换】：随机替换 2-5 个连通域（可配置）
        2. 【风格重绘】：🚫 完全禁用
        
        特点：
        - 如果 VLM 给出的 transition_plan 包含多个转换，随机选择 2-3 个执行
        - 每个转换随机替换 2-5 个连通域（根据可用性）
        - 随机选择连通域，增加变化多样性
        - 总替换数量严格限制在 [min_replacements, max_replacements] 范围内
        """
        import random
        import cv2
        import numpy as np

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # --- 1. 数据预处理 ---
        if isinstance(input_semantic, list):
            input_semantic = np.array(input_semantic)
        semantic_2d = input_semantic[0].copy() if input_semantic.ndim == 3 else input_semantic.copy()
        h, w = semantic_2d.shape

        # 处理 Input Mask (Flux Mask)
        current_input_mask = np.zeros((h, w), dtype=np.uint8)
        if input_mask is not None:
            temp_mask = np.array(input_mask)
            if temp_mask.ndim == 3:
                temp_mask = temp_mask[0]
            current_input_mask = (temp_mask > 0).astype(np.uint8)

        # ID 映射
        name_to_id = {}
        for cid, info in class_info.items():
            clean_name = info if isinstance(info, str) else info.get('name', '')
            name_to_id[str(clean_name).lower().strip()] = int(cid)

        def get_id_by_name(name_str):
            if not name_str: return None
            return name_to_id.get(name_str.lower().strip(), None)

        # 初始化掩码
        mask_transition = np.zeros((h, w), dtype=np.uint8)
        mask_style = np.zeros((h, w), dtype=np.uint8)

        all_infos = []
        total_replacements = 0

        # ==========================================
        # --- 2. [类别替换] (限制: 2-3 个连通域) ---
        # ==========================================
        print(f"\n🧩 [Block-Swap] 执行连通域置换 (限制: {min_replacements}-{max_replacements} 个)...")

        # 筛选有效的 transition_plan
        valid_plans = []
        for plan in transition_plan:
            src_name = plan.get('source')
            dst_name = plan.get('target')
            src_id = get_id_by_name(src_name)
            dst_id = get_id_by_name(dst_name)

            if src_id is None or dst_id is None or src_id == dst_id:
                continue
            if src_id not in semantic_2d:
                continue

            # 检查是否有可替换的连通域
            binary_mask = (semantic_2d == src_id).astype(np.uint8)
            binary_mask[current_input_mask > 0] = 0

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
            candidate_indices = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= min_area]

            if len(candidate_indices) > 0:
                valid_plans.append({
                    'plan': plan,
                    'src_id': src_id,
                    'dst_id': dst_id,
                    'src_name': src_name,
                    'dst_name': dst_name,
                    'candidate_indices': candidate_indices,
                    'stats': stats,
                    'labels': labels
                })

        if len(valid_plans) == 0:
            print("  ⚠️ 没有找到可替换的连通域。")
        else:
            # 随机选择要执行的转换数量（不超过 max_replacements）
            num_plans_to_execute = min(len(valid_plans), max_replacements)
            if num_plans_to_execute < min_replacements and len(valid_plans) >= min_replacements:
                num_plans_to_execute = min_replacements

            # 随机打乱并选择前 num_plans_to_execute 个
            random.shuffle(valid_plans)
            selected_plans = valid_plans[:num_plans_to_execute]

            print(f"  -> 从 {len(valid_plans)} 个有效转换中选择 {num_plans_to_execute} 个执行")

            # 执行选中的转换
            for plan_data in selected_plans:
                plan = plan_data['plan']
                src_id = plan_data['src_id']
                dst_id = plan_data['dst_id']
                src_name = plan_data['src_name']
                dst_name = plan_data['dst_name']
                candidate_indices = plan_data['candidate_indices']
                stats = plan_data['stats']
                labels = plan_data['labels']

                # 计算当前转换可以替换的最大数量
                max_possible = len(candidate_indices)
                remaining_quota = max_replacements - total_replacements
                
                # 随机决定替换数量：2-5 个连通域，但不超过剩余配额和最大可能数
                max_possible_for_this_plan = min(max_possible, remaining_quota)
                if max_possible_for_this_plan > 0:
                    # 随机选择替换数量，倾向于选择更多
                    num_to_change = random.randint(
                        min(1, max_possible_for_this_plan),  # 至少2个
                        min(3, max_possible_for_this_plan)   # 最多5个
                    )
                else:
                    num_to_change = 0

                if num_to_change == 0:
                    continue

                # 随机选择连通域，而不是按面积排序
                random.shuffle(candidate_indices)
                selected_indices = candidate_indices[:num_to_change]

                changed_pixels = 0
                for idx in selected_indices:
                    blob_mask = (labels == idx)
                    current_area = stats[idx, cv2.CC_STAT_AREA]

                    semantic_2d[blob_mask] = dst_id
                    mask_transition[blob_mask] = 1
                    changed_pixels += current_area
                    total_replacements += 1

                print(f"  -> {src_name} >> {dst_name} | Replaced: {num_to_change}/{max_possible}")

                all_infos.append({
                    'source': src_name,
                    'target': dst_name,
                    'blobs_changed': num_to_change,
                    'pixels_changed': changed_pixels
                })

                # 如果达到最大替换数量，停止
                if total_replacements >= max_replacements:
                    break

        print(f"  ✅ 总共替换了 {total_replacements} 个连通域 (最大限制: {max_replacements})")

        # ==========================================
        # --- 3. [风格重绘] (🚫 已禁用) ---
        # ==========================================
        print(f"🎨 [Style-Redraw] 🚫 已禁用风格重绘 (Skipped).")

        # --- 4. 结果包装 ---
        total_mask = np.maximum(mask_transition, mask_style)
        total_mask = np.maximum(total_mask, current_input_mask)

        return (
            np.expand_dims(semantic_2d, axis=0),
            np.expand_dims(total_mask.astype(np.float32), axis=0),
            np.expand_dims(mask_transition.astype(np.float32), axis=0),
            np.expand_dims(mask_style.astype(np.float32), axis=0),
            all_infos
        )


    def generate_vlm_guided_style_transfer_V4( 
        self,
        input_semantic: np.ndarray,          
        input_mask: Optional[Union[np.ndarray, List[np.ndarray]]],    
        class_info: Dict,                    
        transition_plan: List[Dict],         
        mask_plan: List[Dict],               
        min_area: int = 300,                 
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        🧩 【纯净版 V10 - No Logic】
        1. 【类别替换】：🚫 完全禁用。
        2. 【风格重绘】：🚫 完全禁用。
        
        作用：仅作为数据透传通道，直接使用外部传入的 Semantic (Label2+Flux) 和 Mask (Flux+Label2Correction)。
        """
        import numpy as np

        # --- 1. 数据预处理 ---
        if isinstance(input_semantic, list):
            input_semantic = np.array(input_semantic)
        
        # 复制一份语义图，确保维度正确 (H, W)
        semantic_2d = input_semantic[0].copy() if input_semantic.ndim == 3 else input_semantic.copy()
        h, w = semantic_2d.shape

        # 处理 Input Mask (Flux Mask + Label2 修正区域)
        current_input_mask = np.zeros((h, w), dtype=np.uint8)
        if input_mask is not None:
            temp_mask = np.array(input_mask)
            if temp_mask.ndim == 3:
                temp_mask = temp_mask[0]
            # 确保二值化
            current_input_mask = (temp_mask > 0).astype(np.uint8)

        # 初始化全黑掩码 (因为禁用了所有额外操作)
        mask_transition = np.zeros((h, w), dtype=np.uint8)
        mask_style = np.zeros((h, w), dtype=np.uint8)
        all_infos = []

        # ==========================================
        # --- 2. [类别替换] (🚫 已禁用) ---
        # ==========================================
        print(f"\n🧩 [Block-Swap] 🚫 已禁用类别替换 (Skipped).")

        # ==========================================
        # --- 3. [风格重绘] (🚫 已禁用) ---
        # ==========================================
        print(f"🎨 [Style-Redraw] 🚫 已禁用风格重绘 (Skipped).")

        # --- 4. 结果包装 ---
        # 最终 Mask 严格等于传入的 Input Mask
        total_mask = current_input_mask.copy()
        
        # 保持 3D 维度输出 (1, H, W)
        return (
            np.expand_dims(semantic_2d, axis=0),
            np.expand_dims(total_mask.astype(np.float32), axis=0),
            np.expand_dims(mask_transition.astype(np.float32), axis=0),
            np.expand_dims(mask_style.astype(np.float32), axis=0),
            all_infos
        )

if __name__ == "__main__":
    pipeline = MaskgetPipeline(dataset="flair")
    path = "/home/user/datasets/D004_2021/labels"
    # path = "/home/user/datasets/OpenEarthMap/"
    pipeline.batch_extract_masks(path,4,recursive=True)
    # _,_,modified_path = pipeline.replace_mask_from_library(
    #     instance_image,
    #     target_class=8,  # 建筑
    #     replacement_area='background',  # 在背景区域添加
    #     min_mask_area=1000,
    #     max_mask_area=3000,
    #     num_replacements=3,
    #     position_strategy='random'
    # )
    # pipeline.visualize_semantic_mask(
    #     instance_image,
    #     title="原始语义图",
    #     show_class_counts=True,
    #     highlight_classes=[8, 6],  # 高亮建筑和水体
    #     save_path="/home/user/KnowChange/models/visual.png"
    # )
    # pipeline.visualize_semantic_mask(
    #     modified_path,
    #     title="原始语义图",
    #     show_class_counts=True,
    #     highlight_classes=[8, 6],  # 高亮建筑和水体
    #     save_path="/home/user/KnowChange/models/visual1.png"
    # )
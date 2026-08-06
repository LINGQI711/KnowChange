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
from utils import flair 
from utils import openearthmap
import rasterio
from transformers import CLIPModel, CLIPProcessor
import torch.nn.functional as F
import time
from typing import List, Dict, Any,Optional, Union
class Vaihingen_dataset(Dataset):

    def __init__(self, data_config, training_config=None):
        self.data_root = "/home/user/datasets/Vaihingen"
        self.clip_path = "/home/user/KnowChange/models/clip-vit-base-patch32"
        self.prompts_csv = data_config.get('prompts_csv', None)
        self.image_size = data_config.get('image_size', 1000)
        self.style = data_config.get('style', 'descriptive')
        self.color_rechange = data_config.get('color_rechange',False)
        self.use_precomputed_embeddings = data_config.get('use_precomputed_embeddings', True)
        self.class_info = {
            0: {'name': 'impermeable surface',     'color': [255, 255, 255], 'hex': '#FFFFFF'},  # ç™½è‰²
            1: {'name': 'building',   'color': [0, 0, 255],     'hex': '#0000FF'},  # è“è‰²
            2: {'name': 'low vegetation',     'color': [0, 255, 255],   'hex': '#00FFFF'},  # é’è‰²
            3: {'name': 'tree',       'color': [0, 255, 0],     'hex': '#00FF00'},  # ç»¿è‰²
            4: {'name': 'car',        'color': [255, 204, 0],   'hex': '#FFCC00'},  # æ©™é»„
            5: {'name': 'clutter',    'color': [255, 0, 0],     'hex': '#FF0000'}   # çº¢è‰²
        }
        self.clip_embeddings_cache_dir = data_config.get('clip_embeddings_cache_dir', 
                                               "/home/user/datasets")
                                               
        self.class_descriptions = {
            0: 'impermeable surface, road, pavement, driveway',
            1: 'building, house, structure, construction',
            2: 'low vegetation, grass, shrub, lawn',
            3: 'tree, forest, woodland, canopy',
            4: 'car, vehicle, automobile, parking',
            5: 'clutter, noise, miscellaneous, unclassified'
        }
        self.prompt_replacement_ratio = data_config.get('prompt_replacement_ratio', 0.0)
        self.CLASSES_NAME = np.array(['ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter'])
        # ç”¨äºæç¤ºè¯ç”Ÿæˆçš„ç±»åˆ«æ˜ å°„
        self.class_prompts = {
            0: 'impermeable surface, road, pavement, driveway',
            1: 'building, house, structure, construction',
            2: 'low vegetation, grass, shrub, lawn',
            3: 'tree, forest, woodland, canopy',
            4: 'car, vehicle, automobile, parking',
            5: 'clutter, noise, miscellaneous, unclassified'
        }
        self.clip_index_file_path =  "/home/user/datasets/class_clip_embeddings_vaihingen.npy"
        self.pairing_mode = data_config.get('pairing_mode', 'filename')  # 'filename' æˆ– 'order'
        
        # å¦‚æœæä¾›äº†CSVæ–‡ä»¶ï¼Œè¯»å–è‡ªå®šä¹‰prompts
        self.custom_prompts_dict = {}
        if self.prompts_csv and os.path.exists(self.prompts_csv):
            self._load_custom_prompts()
        
        # æ‰«ææ‰€æœ‰æ–‡ä»¶å¤¹å¹¶æŸ¥æ‰¾å›¾åƒå¯¹
        self.available_images = self._scan_all_folders()
        
        print(f"Found {len(self.available_images)} valid image pairs across all folders")
        
        self.transform = self._setup_transforms()
        
    def _scan_all_folders(self):
        """æ‰«ædata_rootä¸‹çš„æ‰€æœ‰æ–‡ä»¶å¤¹ï¼ŒæŸ¥æ‰¾åŒ…å«images_1024å’Œmasks_1024å­æ–‡ä»¶å¤¹çš„ç›®å½•"""
        all_pairs = []

        if not os.path.exists(self.data_root):
            print(f"é”™è¯¯: æ•°æ®æ ¹ç›®å½•ä¸å­˜åœ¨: {self.data_root}")
            return []

        # è·å–data_rootä¸‹çš„ç›´æ¥å­ç›®å½•ï¼ˆå³ 'train', 'test'ï¼‰
        try:
            subdirs = [d for d in os.listdir(self.data_root)
                    if os.path.isdir(os.path.join(self.data_root, d))]
            print(f"åœ¨ {self.data_root} ä¸­æ‰¾åˆ° {len(subdirs)} ä¸ªå­ç›®å½•: {subdirs}")
        except Exception as e:
            print(f"è¯»å–æ ¹ç›®å½•æ—¶å‡ºé”™: {e}")
            return []

        for subdir in subdirs:
            subdir_path = os.path.join(self.data_root, subdir)
            # å›ºå®šå­æ–‡ä»¶å¤¹åç§°
            images_path = os.path.join(subdir_path, "images_1024")
            masks_path = os.path.join(subdir_path, "masks_1024")

            if not (os.path.exists(images_path) and os.path.exists(masks_path)):
                print(f"è·³è¿‡ {subdir}: ç¼ºå°‘ images_1024 æˆ– masks_1024 å­æ–‡ä»¶å¤¹")
                continue

            print(f"\nå¤„ç†æ•°æ®é›†åˆ†åŒº: {subdir}")
            print(f"  Imagesè·¯å¾„: {images_path}")
            print(f"  Masksè·¯å¾„: {masks_path}")

            # åªä½¿ç”¨æ–‡ä»¶ååŒ¹é…ï¼ˆåŸºäºåŒåï¼‰
            folder_pairs = self._find_pairs_by_filename(subdir, images_path, masks_path)
            all_pairs.extend(folder_pairs)
            print(f"  åœ¨ {subdir} ä¸­æ‰¾åˆ° {len(folder_pairs)} ä¸ªå›¾åƒå¯¹")

        return all_pairs
    
    def _find_pairs_by_order(self, folder_name, images_path, masks_path):
        """æŒ‰ç…§æ–‡ä»¶åœ¨æ–‡ä»¶å¤¹ä¸­çš„é¡ºåºä½ç½®è¿›è¡Œé…å¯¹"""
        pairs = []
        
        try:
            # è·å–æ‰€æœ‰å›¾åƒæ–‡ä»¶
            image_files = [f for f in os.listdir(images_path) 
                          if f.lower().endswith(('.tif', '.tiff'))]
            mask_files = [f for f in os.listdir(masks_path) 
                         if f.lower().endswith(('.tif', '.tiff'))]
            
            # æŒ‰æ–‡ä»¶åæ’åºï¼Œç¡®ä¿é¡ºåºä¸€è‡´
            image_files.sort()
            mask_files.sort()
            
        except Exception as e:
            print(f"    è¯»å–ç›®å½•æ—¶å‡ºé”™: {e}")
            return []
        
        print(f"    æ‰¾åˆ° {len(image_files)} ä¸ªå›¾åƒæ–‡ä»¶")
        print(f"    æ‰¾åˆ° {len(mask_files)} ä¸ªæ©ç æ–‡ä»¶")
        
        # æŒ‰é¡ºåºé…å¯¹æ–‡ä»¶
        min_count = min(len(image_files), len(mask_files))
        print(f"    å°†æŒ‰é¡ºåºé…å¯¹ {min_count} ä¸ªæ–‡ä»¶")
        
        for i in range(min_count):
            image_file = image_files[i]
            mask_file = mask_files[i]
            
            # ç”Ÿæˆä¸€ä¸ªåŸºäºæ–‡ä»¶å¤¹å’Œç´¢å¼•çš„ID
            base_id = f"{folder_name}_pair_{i:06d}"
            
            pairs.append({
                'base_id': base_id,
                'folder_name': folder_name,
                'image_file': image_file,
                'mask_file': mask_file,
                'images_path': images_path,
                'masks_path': masks_path,
                'is_dummy': False,
                'pair_index': i
            })

        for i, pair in enumerate(pairs[:3]):
            print(f"    é…å¯¹ {i+1}: {pair['image_file']} + {pair['mask_file']} -> ID: {pair['base_id']}")
        
        return pairs
    
    def _find_pairs_by_filename(self, folder_name, images_path, masks_path):
        """åŸºäºæ–‡ä»¶åï¼ˆä¸å«æ‰©å±•åï¼‰åŒ¹é…å›¾åƒå’Œæ©ç """
        pairs = []

        try:
            # è·å–æ‰€æœ‰PNGå›¾åƒæ–‡ä»¶
            image_files = [f for f in os.listdir(images_path) 
                      if f.lower().endswith(('.tif', '.tiff', '.png'))]
            mask_files = [f for f in os.listdir(masks_path) 
                        if f.lower().endswith(('.tif', '.tiff', '.png'))]
        except Exception as e:
            print(f"    è¯»å–ç›®å½•æ—¶å‡ºé”™: {e}")
            return []

        print(f"    æ‰¾åˆ° {len(image_files)} ä¸ªå›¾åƒæ–‡ä»¶")
        print(f"    æ‰¾åˆ° {len(mask_files)} ä¸ªæ©ç æ–‡ä»¶")

        # æ„å»ºä¸å¸¦æ‰©å±•åçš„æ˜ å°„
        image_dict = {os.path.splitext(f)[0]: f for f in image_files}
        mask_dict = {os.path.splitext(f)[0]: f for f in mask_files}

        # åŒ¹é…ç›¸åŒåŸºç¡€åçš„æ–‡ä»¶
        common_names = set(image_dict.keys()) & set(mask_dict.keys())
        print(f"    æ‰¾åˆ° {len(common_names)} ä¸ªåŒ¹é…çš„æ–‡ä»¶å¯¹")

        matched_pairs = set()
        for base_name in sorted(common_names):  # æ’åºç¡®ä¿é¡ºåºä¸€è‡´
            img_file = image_dict[base_name]
            mask_file = mask_dict[base_name]
            pair_key = (img_file, mask_file)
            if pair_key in matched_pairs:
                continue
            matched_pairs.add(pair_key)

            base_id = f"{folder_name}_{base_name}"  # å¦‚: train_top_mosaic_09cm_area1_0_0

            pairs.append({
                'base_id': base_id,
                'folder_name': folder_name,
                'image_file': img_file,
                'mask_file': mask_file,
                'images_path': images_path,
                'masks_path': masks_path,
                'is_dummy': False,
                'base_name': base_name
            })

        # æ‰“å°å‰3ä¸ªé…å¯¹ç¤ºä¾‹
        for i, pair in enumerate(pairs[:3]):
            print(f"    é…å¯¹ {i+1}: {pair['image_file']} + {pair['mask_file']} -> ID: {pair['base_id']}")

        return pairs

    def create_multiple_semantic_masks(self, ctrl, prob_full_mask=0.3, num_masks=3, 
                                      min_area=500, max_area=15000, allow_same_class=True):
        """
        ä¸€æ­¥åˆ°ä½ç‰ˆï¼šç›´æ¥è¿”å›åˆå¹¶åçš„ 2D æ©ç  (H, W)
        """
        import numpy as np
        import random
        from scipy import ndimage

        # 1. ç»Ÿä¸€è·å–è¯­ä¹‰å›¾å°ºå¯¸ (ç¡®ä¿æ˜¯ 2D)
        semantic_map = ctrl[0] if len(ctrl.shape) == 3 else ctrl
        H, W = semantic_map.shape
        
        # åˆå§‹åŒ–æœ€ç»ˆè¦è¿”å›çš„åˆå¹¶æ©ç  (2D)
        combined_mask_2d = np.zeros((H, W), dtype=np.uint8)

        # === å½¢å¼ A: è§¦å‘å…¨ç™½æ©ç  ===
        if random.random() < prob_full_mask:
            combined_mask_2d = np.ones((H, W), dtype=np.uint8)
            unique_classes = np.unique(semantic_map)
            valid_present = unique_classes[unique_classes >= 1].tolist()
            return combined_mask_2d, valid_present

        # === å½¢å¼ B: éšæœºå¤šè¯­ä¹‰åŒºåŸŸåˆå¹¶ ===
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
            
            # æå–è¯¥ç±»åˆ«çš„è¿é€šåŸŸ
            class_mask = (semantic_map == class_id).astype(np.uint8)
            labeled_mask, num_features = ndimage.label(class_mask)
            if num_features == 0: continue
            
            # ç­›é€‰ç¬¦åˆé¢ç§¯è¦æ±‚çš„åŒºåŸŸ
            valid_regions = []
            for region_id in range(1, num_features + 1):
                region_mask = (labeled_mask == region_id)
                area = np.sum(region_mask)
                if min_area <= area <= max_area:
                    valid_regions.append((region_id, area))
            
            # å¦‚æœæ²¡æœ‰ç¬¦åˆé¢ç§¯çš„ï¼Œé€‰æœ€å¤§çš„ï¼›å¦åˆ™é€‰æœ‰æ•ˆä¸­é¢ç§¯æœ€å¤§çš„
            if len(valid_regions) == 0:
                all_areas = [np.sum(labeled_mask == i) for i in range(1, num_features + 1)]
                if all_areas:
                    target_region_id = np.argmax(all_areas) + 1
                else: continue
            else:
                valid_regions.sort(key=lambda x: x[1], reverse=True)
                target_region_id = valid_regions[0][0]
            
            # æ ¸å¿ƒä¸€æ­¥ï¼šç›´æ¥åˆå¹¶åˆ° combined_mask_2d ä¸­
            region_binary = (labeled_mask == target_region_id)
            combined_mask_2d = np.logical_or(combined_mask_2d, region_binary)
            selected_classes.append(class_id)
            
        return combined_mask_2d.astype(np.uint8), selected_classes
    
    def build_class_based_prompt(self, class_analysis, prompt_style='natural'):
        """
        åŸºäºç±»åˆ«åˆ†ææ„å»ºprompt
        
        Args:
            class_analysis: ç±»åˆ«åˆ†æç»“æœ
            prompt_style: prompté£æ ¼ ('descriptive', 'simple', 'detailed', 'natural')
        
        Returns:
            str: æ„å»ºçš„prompt
        """
        present_classes = class_analysis.get('unique_classes', [])
        dominant_classes = class_analysis.get('dominant_classes', [])
        class_percentages = class_analysis.get('class_percentages', {})
        
        # å¦‚æœæ²¡æœ‰æœ‰æ•ˆçš„ç±»åˆ«åˆ†æï¼Œè¿”å›é»˜è®¤prompt
        if not present_classes:
            return "A remote sensing image"
        
        if prompt_style == 'simple':
            # ç®€å•é£æ ¼ï¼šåªåˆ—å‡ºä¸»è¦ç±»åˆ«
            if dominant_classes:
                class_names = [self.class_info[cls]['name'].lower() for cls in dominant_classes 
                            if cls in self.class_info]
                if class_names:
                    return f"A remote sensing image showing {', '.join(class_names)}"
            return "A remote sensing image"
        
        elif prompt_style == 'detailed':
            # è¯¦ç»†é£æ ¼ï¼šåŒ…å«ç™¾åˆ†æ¯”ä¿¡æ¯
            details = []
            for cls in sorted(present_classes):
                if cls in self.class_info and class_percentages.get(cls, 0) > 1.0:  # åªåŒ…å«å æ¯”>1%çš„ç±»åˆ«
                    name = self.class_info[cls]['name'].lower()
                    percentage = class_percentages[cls]
                    details.append(f"{name} ({percentage:.1f}%)")
            
            if details:
                return f"A remote sensing image containing {', '.join(details)}"
            else:
                return "A remote sensing image"
        
        elif prompt_style == 'natural':
            # è‡ªç„¶è¯­è¨€é£æ ¼ï¼šæ›´åƒäººç±»æè¿°
            if not dominant_classes:
                return "A remote sensing image showing mixed land cover types"
            
            # æ ¹æ®ä¸»è¦ç±»åˆ«ç”Ÿæˆè‡ªç„¶æè¿°
            descriptions = []
            for cls in dominant_classes:
                if cls in self.class_info:
                    desc = self.class_descriptions.get(cls×M=îÚ$z{-®éÜj×6VÖçF–5öÆ&VÅöÖÒ6VÖçF–5öÆ&VÅöÖç7VVW¦Rƒ’2³Â‚ÂuÒ(i"´‚ÂuĞĞ¢VÇ6S Ğ¢&—6RfÇVTW'&÷"†b.KˆŞiJşhÈy¨NŠúŞK˜Y»î[Ú.x«c¢·6VÖçF–5öÆ&VÅöÖç6†WŞûÈÎiÉşiÉ²´‚ÂuÒh‰b³Â‚ÂuÒ"Ğ¢VÆ–b6VÖçF–5öÆ&VÅöÖææF–ÒÒ# Ğ¢&—6RfÇVTW'&÷"†b.KˆŞiJşhÈy¨NŠúŞK˜Y»î[Ú.x«c¢·6VÖçF–5öÆ&VÅöÖç6†WŞûÈÎiÉşiÉ²´‚ÂuÒh‰b³Â‚ÂuÒ"Ğ Ğ¢‚ÂrÒ6VÖçF–5öÆ&VÅöÖç6†PĞ¢FWf–6RÒ6VÖçF–5öÆ&VÅöÖæFWf–6R2)ÈRˆz®Xª{º~h›şŠëîZHpĞ Ğ¢2ÓÓÒ7FW#¢XZy›ŞhêzjŠ[ÈşûÈjh.xè~ŠznXùûÈ“ÓÓĞĞ¢–b&æFöÒç&æFöÒ‚’Â&ö%ögVÆÅöÖ6³ Ğ¢&WGW&âF÷&6‚æöæW2ƒÂ‚ÂrÂGG—S×F÷&6‚æfÆöC3"ÂFWf–6SÖFWf–6RĞ Ğ¢2ÓÓÒ7FW3¢[˜:‹ùî˜	®YùşhêzjŠ[ÈòÓÓĞĞ¢2ˆë~XùniÈiX{¾XŠ²”@Ğ¢fÆ–Eö6FVv÷&–W2Ò¶—FVÕ²v6FVv÷'•ö–BuÒf÷"—FVÒ–âæåöÆ—7GĞĞ¢–bÆVâ‡fÆ–Eö6FVv÷&–W2’ÓÒ Ğ¢&WGW&âF÷&6‚ç¦W&÷2ƒÂ‚ÂrÂGG—S×F÷&6‚æfÆöC3"ÂFWf–6SÖFWf–6RĞ Ğ¢2	ùª²˜şXXŞy»NhêRæ7R‚’ZûÎˆ{NŠëîZH~Xˆ~hÚ.ûÈZh.iéÎYÊ‚uRKˆ®KÉ®hZ.ûÈĞ¢2KÛşyJ‚FWF6‚‚’²7R‚’iŠşZèXZy¨NûÈÎYºK‹®h‰KºÎŠhyJ‚66—’ææF–Öv^ûÈXú®iJşhÈ5^ûÈĞ¢Æ&VÅöçÒ6VÖçF–5öÆ&VÅöÖæFWF6‚‚’æ7R‚’æçV×’‚’2‹ÚÎK‹¢çV×’‹ù¾ŠÎ‹ùî˜	®YùşXˆnié Ğ Ğ¢2X‰¾[»®iÈiX{¾XŠ¾hêzûÉ®Y:®K©¾X8ş{J[îK¨îYk9^{¾XŠ¾ûÉğĞ¢Ö6µ÷fÆ–BÒçæ—6–â†Æ&VÅöçÂÆ—7B‡fÆ–Eö6FVv÷&–W2’Ğ Ğ¢–bæ÷BÖ6µ÷fÆ–Bæç’‚“ Ğ¢&WGW&âF÷&6‚ç¦W&÷2ƒÂ‚ÂrÂGG—S×F÷&6‚æfÆöC3"ÂFWf–6SÖFWf–6RĞ Ğ¢2‹ùî˜	®YùşXˆnié Ğ¢Æ&VÆVEö'&’ÂçVÕöfVGW&W2ÒÆ&VÂ†Ö6µ÷fÆ–B’2‹ùNY¹îj~zÛîY»îY(Î‹ùî˜	®Yùşi[˜xğĞ Ğ¢2Šêzé~jøşKŠ®‹ùî˜	®Yùşy¨NX8ş{Ji[ûÈ[ûŞyZ^ˆ8ÎišòûÈĞ¢&Vv–öå÷6—¦W2Òçæ&–æ6÷VçB†Æ&VÆVEö'&’æfÆGFVâ‚’•³¥Ò2³Â"ÂâââÂçVÕöfVGW&W5ĞĞ¢&Vv–öåö–G2Òçæ&ævRƒÂçVÕöfVGW&W2²Ğ Ğ¢2zÙ¾˜[®ZûYyny¨N‹ùî˜	®YùğĞ¢fÆ–E÷&Vv–öç2Ò°Ğ¢&–Bf÷"&–BÂ6—¦R–â¦—‡&Vv–öåö–G2Â&Vv–öå÷6—¦W2Ğ¢–bÖ–å÷—†VÅ÷F‡&W6†öÆBÃÒ6—¦RÃÒÖ…÷—†VÅ÷F‡&W6†öÆ@Ğ¢ĞĞ Ğ¢–bÆVâ‡fÆ–E÷&Vv–öç2’ÓÒ Ğ¢&WGW&âF÷&6‚ç¦W&÷2ƒÂ‚ÂrÂGG—S×F÷&6‚æfÆöC3"ÂFWf–6SÖFWf–6RĞ Ğ¢2™¨şiË®˜hºŠh˜î{Úy¨N‹ùî˜	®Yùşi[˜xğĞ¢å÷&Vv–öç5÷FõöÖ6²Ò&æFöÒç&æF–çB†Ö–å÷&Vv–öåö6÷VçBÂÖ–â†Ö…÷&Vv–öåö6÷VçBÂÆVâ‡fÆ–E÷&Vv–öç2’’Ğ¢6VÆV7FVE÷&Vv–öç2Ò&æFöÒç6×ÆR‡fÆ–E÷&Vv–öç2Âå÷&Vv–öç5÷FõöÖ6²Ğ Ğ¢2ièN[»®[˜:hêzûÉ£ŠzK®™ÈŠhKúîZHŞy¨NXË®YùğĞ¢Æö6ÅöÖ6²Òçæ—6–â†Æ&VÆVEö'&’Â6VÆV7FVE÷&Vv–öç2’æ7G—R†ççV–çC‚Ğ¢Ö6µ÷FVç6÷"ÒF÷&6‚æg&öÕöçV×’†Æö6ÅöÖ6²’æfÆöB‚’çVç7VVW¦Rƒ’çFò†FWf–6R’2³Â‚ÂuĞĞ¢&WGW&âÖ6µ÷FVç6÷ Ğ¢FVb÷&V6ö×WFUö6Æ75öVÖ&VFF–æw2‡6VÆbÂFWf–6SÒv7Rr“ Ğ¢"" Ğ¢š(NŠêzé~h˜iÈ{¾XŠ¾y¨D4Ä•ih~iÊÎ[XÎXZPĞ¢ Ğ¢&w3 Ğ¢FWf–6S¢Šêzé~ŠëîZHpĞ¢ Ğ¢&WGW&ç3 Ğ¢F–7C¢{¾XŠ´”NX‹4Ä•[XÎXZ^y¨NiŠ[@Ğ¢"" Ğ¢&–çB‚.š(NŠêzé~h˜iÈ{¾XŠ¾y¨D4Ä•[XÎXZRâââ"Ğ¢6Æ75öVÖ&VFF–æw2Ò·ĞĞ¢f÷"6Æ75ö–BÂ6Æ75ö–æfò–â6VÆbæ6Æ75ö–æfòæ—FV×2‚“ Ğ¢6Æ75öæÖRÒ6Æ75ö–æfõ²væÖRuĞĞ¢FW‡E÷f&–çG2Ò°Ğ¢6Æ75öæÖRæÆ÷vW"‚’ÀĞ¢ĞĞ¢VÖ&VFF–æw2ÒµĞĞ¢v—F‚F÷&6‚ææõöw&B‚“ Ğ¢f÷"FW‡B–âFW‡E÷f&–çG3 Ğ¢G'“ Ğ¢–çWG2Ò6VÆbæ6Æ—÷&ö6W76÷"‡FW‡CÕ·FW‡EÒÂ&WGW&å÷FVç6÷'3Ò'B"ÂFF–æsÕG'VRÂG'Væ6F–öãÕG'VRĞ¢–çWG2Ò¶³¢bçFò†FWf–6R’f÷"²Âb–â–çWG2æ—FV×2‚—ĞĞ¢FW‡EöfVGW&W2Ò6VÆbæ6Æ—öÖöFVÂævWE÷FW‡EöfVGW&W2‚¢¦–çWG2Ğ¢FW‡EöfVGW&W2Òbææ÷&ÖÆ—¦R‡FW‡EöfVGW&W2ÂÓ"ÂF–ÓÓ’2Ã.[Ù.KˆXÉ`Ğ¢VÖ&VFF–æw2æVæB‡FW‡EöfVGW&W2ç7VVW¦Rƒ’’2³S%ĞĞ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b.Šêzé~{¾XŠ²¶6Æ75ö–GÒy¨Nih~iÊÂw·FW‡GÒr[XÎXZ^i{nX{®™I“¢¶WÒ"Ğ¢6öçF–çVPĞ¢ Ğ¢–bVÖ&VFF–æw3 Ğ¢6Æ75öVÖ&VFF–æw5¶6Æ75ö–EÒÒVÖ&VFF–æw5³ĞĞ¢&–çB†b"{¾XŠ²¶6Æ75ö–GÒ‡¶6Æ75öæÖWÒ“¢[XÎXZ^Šêzé~h‰X©ò"Ğ¢VÇ6S Ğ¢6Æ75öVÖ&VFF–æw5¶6Æ75ö–EÒÒF÷&6‚ç¦W&÷2ƒS"ÂFWf–6SÖFWf–6RĞ¢&–çB†b"{¾XŠ²¶6Æ75ö–GÒ‡¶6Æ75öæÖWÒ“¢KÛşyJ™»nY	˜xşûÈŠêzé~ZK‹J^ûÈ’"Ğ¢ Ğ¢&–çB†b.š(NŠêzé~ZèÎh‰ûÈÎX[¶ÆVâ†6Æ75öVÖ&VFF–æw2—ÒKŠ®{¾XŠ¾[XÎXZR"Ğ¢&WGW&â6Æ75öVÖ&VFF–æw0Ğ¢FVbÆöE÷&V6ö×WFVEö6Æ—öVÖ&VFF–æw2‡6VÆbÂ6VÖçF–5÷F‚“ Ğ¢"".jhÚîŠúŞK˜Y»î‹zş[èNXª‹ÛŞš(NŠêzé~y¨D4Ä•[XÎXZR"" Ğ¢2ˆë~XùnŠúŞK˜Y»îih~K»nYĞĞ¢6VÖçF–5öf–ÆVæÖRÒ÷2çF‚æ&6VæÖR‡6VÖçF–5÷F‚Ğ¢2&–çB‡6VÖçF–5öf–ÆVæÖRĞ¢2ièN˜
Zû[©Ny¨Fç®ih~K»nYĞĞ¢ç¥öf–ÆVæÖRÒ6VÖçF–5öf–ÆVæÖRç&WÆ6R‚rçF–brÂræç¢r’ç&WÆ6R‚rçF–fbrÂræç¢rĞ¢ Ğ¢2ièN˜
ç®ih~K»ny¨NZèÎi[N‹zş[è@Ğ¢ç¥÷F‚Ò÷2çF‚æ¦ö–â‡6VÆbæ6Æ—öVÖ&VFF–æw5ö66†UöF—"Âç¥öf–ÆVæÖRĞ¢2&–çB†b.[	ŞŠù^Xª‹ÛŞš(NŠêzé~y¨D4Ä•[XÎXZS¢¶ç¥÷F‡Ò"Ğ¢2j8iú^ih~K»niŠşY
nZÙYÊ€Ğ¢–bæ÷B÷2çF‚æW†—7G2†ç¥÷F‚“ Ğ¢&–çB†b.ŠÚnY£¢iÊ®h›îX‹š(NŠêzé~y¨D4Ä•[XÎXZ^ih~K»c¢¶ç¥÷F‡Ò"Ğ¢&WGW&âæöæPĞ¢ Ğ¢2Xª‹ÛÖç®ih~K»`Ğ¢FFÒçæÆöB†ç¥÷F‚Ğ¢&WGW&â°Ğ¢v6Æ—öVÖ&VFF–æw2s¢F÷&6‚æg&öÕöçV×’†FF²v6Æ—öVÖ&VFF–æw2uÒĞ¢ĞĞ¢ Ğ¢FVb6ÆV%ö6Æ—öÖVÖ÷'’‡6VÆb“ Ğ¢"" Ğ¢kˆ^yd4Ä•jŠYè¾XÚyJy¨Ni‹îZÙY(ÎXh^ZÙ€Ğ¢"" Ğ¢&–çB‚/	ú{’[ÈZx¾kˆ^yd4Ä•jŠYè¾i‹îZÙ‚âââ"Ğ¢ Ğ¢2kˆ^yd4Ä•jŠYè°Ğ¢–b†6GG"‡6VÆbÂv6Æ—öÖöFVÂr“ Ğ¢G'“ Ğ¢2[njŠYè¾z{¾X‹5PĞ¢6VÆbæ6Æ—öÖöFVÂæ7R‚Ğ¢2XŠ™šNjŠYè¾[É^yJ€Ğ¢FVÂ6VÆbæ6Æ—öÖöFVÀĞ¢&–çB‚")ÈR4Ä•jŠYè¾[{.kˆ^yb"Ğ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b")ªûˆòkˆ^yd4Ä•jŠYè¾i{nX{®™I“¢¶WÒ"Ğ¢ Ğ¢2kˆ^yd4Ä•ZHNynYš€Ğ¢–b†6GG"‡6VÆbÂv6Æ—÷&ö6W76÷"r“ Ğ¢G'“ Ğ¢FVÂ6VÆbæ6Æ—÷&ö6W76÷ Ğ¢&–çB‚")ÈR4Ä•ZHNynYš[{.kˆ^yb"Ğ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b")ªûˆòkˆ^yd4Ä•ZHNynYši{nX{®™I“¢¶WÒ"Ğ¢ Ğ¢2kˆ^yn{¾XŠ¾[XÎXZ^{É>ZÙ€Ğ¢–b†6GG"‡6VÆbÂv6Æ75öVÖ&VFF–æw5ö66†Rr“ Ğ¢G'“ Ğ¢2[n{É>ZÙKŠŞy¨GFVç6÷.z{¾X‹5^[›nXŠ™š@Ğ¢f÷"6Æ75ö–BÂVÖ&VFF–ær–â6VÆbæ6Æ75öVÖ&VFF–æw5ö66†Ræ—FV×2‚“ Ğ¢–b—6–ç7Fæ6R†VÖ&VFF–ærÂF÷&6‚åFVç6÷"“ Ğ¢VÖ&VFF–æræ7R‚Ğ¢FVÂ6VÆbæ6Æ75öVÖ&VFF–æw5ö66†PĞ¢&–çB‚")ÈR{¾XŠ¾[XÎXZ^{É>ZÙ[{.kˆ^yb"Ğ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b")ªûˆòkˆ^yn{¾XŠ¾[XÎXZ^{É>ZÙi{nX{®™I“¢¶WÒ"Ğ¢ Ğ¢2[Ë®X‹nYè>YËîY¹îiK`Ğ¢–×÷'Bv0Ğ¢v2æ6öÆÆV7B‚Ğ¢ Ğ¢2kˆ^yd5TD{É>ZÙûÈZh.iéÎiÈ”5TDûÈĞ¢–bF÷&6‚æ7VFæ—5öf–Æ&ÆR‚“ Ğ¢F÷&6‚æ7VFæV×G•ö66†R‚Ğ¢&–çB‚")ÈR5TD{É>ZÙ[{.kˆ^yb"Ğ¢ Ğ¢&–çB‚/	øè’4Ä•jŠYè¾i‹îZÙkˆ^ynZèÎh‰ûÈ"Ğ¢FVbvWDÖ6¶VDö&¦V7G2‡6VÆbÆÆ&VÇ2ÆÖ6²“ Ğ¢g&WÒçæ&–æ6÷VçB‚†Æ&VÇ5³Ò¢Ö6²æ7G—R†–çB’’æfÆGFVâ‚’ÂÖ–æÆVæwFƒÓ’òÖ6²ç7VÒ‚Ğ¢g&W³ÒÒ Ğ¢6Æ76W2Ò6VÆbä4Ä54U5ôäÔU²†çææå÷FõöçVÒ†g&W“ã•ĞĞ¢&WGW&â"æB"æ¦ö–â†6Æ76W2Ğ¢ Ğ¢FVböVæ6öFUö6Æ75öFW67&—F–öç5÷v—F…ö6Æ—‡6VÆb“ Ğ¢"" Ğ¢KÛşyJ‚4Ä•Zû{¾XŠ¾høş‹û‹ù¾ŠÎ{ÉnzûÈÎ[›nKùŞZÙK‹¢æç’ih~K»`Ğ¢‹é>X{®[Ú.x«c¢†çVÕö6Æ76W2ÂS"Ğ¢"" Ğ¢2Xª‹ÛÒ4Ä•jŠYè¾Y(ÎZHNynYš€Ğ¢ÖöFVÂÒ4Ä•ÖöFVÂæg&öÕ÷&WG&–æVB‡6VÆbæ6Æ—÷F‚Ğ¢&ö6W76÷"Ò4Ä•&ö6W76÷"æg&öÕ÷&WG&–æVB‡6VÆbæ6Æ—÷F‚Ğ¢FWf–6RÒ&7VF"–bF÷&6‚æ7VFæ—5öf–Æ&ÆR‚’VÇ6R&7R Ğ¢ÖöFVÂÒÖöFVÂçFò†FWf–6RĞ Ğ¢2ˆë~Xùn{¾XŠ¾høş‹ûih~iÊÀĞ¢FW‡G2Ò·6VÆbæ6Æ75öFW67&—F–öç5¶•Òf÷"’–â&ævR†ÆVâ‡6VÆbæ6Æ75öFW67&—F–öç2’•ĞĞ¢&–çB‡FW‡G2Ğ¢2{Énzih~iÊÀĞ¢–çWG2Ò&ö6W76÷"‡FW‡C×FW‡G2Â&WGW&å÷FVç6÷'3Ò'B"ÂFF–æsÕG'VR’çFò†FWf–6RĞ¢v—F‚F÷&6‚ææõöw&B‚“ Ğ¢FW‡EöVÖ&VFF–æw2ÒÖöFVÂævWE÷FW‡EöfVGW&W2‚¢¦–çWG2’26†S¢¶çVÕö6Æ76W2ÂS%ĞĞ¢FW‡EöVÖ&VFF–æw5öçÒFW‡EöVÖ&VFF–æw2æ7R‚’æçV×’‚Ğ¢÷2æÖ¶VF—'2‡6VÆbæ6Æ—öVÖ&VFF–æw5ö66†UöF—"ÂW†—7Eöö³ÕG'VRĞ¢çç6fR‡6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‚ÂFW‡EöVÖ&VFF–æw5öçĞ Ğ¢&–çB†b%6fVB4Ä•FW‡BVÖ&VFF–æw2Fò·6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‡ÒÂ6†S¢·FW‡EöVÖ&VFF–æw5öçç6†WÒ"Ğ Ğ Ğ¢FVböÖ–&U÷&WÆ6U÷&ö×B‡6VÆbÂ&ö×B“ Ğ¢"" Ğ¢jhÚâ6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–òy¨Njh.xè~ûÈÎ[n‹é>XZ^y¨B&ö×Bi»şhÚ.K‹®z›®ZÙ~zÊnK‹.8 Ğ Ğ¢&w3 Ğ¢&ö×B‡7G"“¢XéşZx¾y¨B&ö×BZÙ~zÊnK‹.8 Ğ Ğ¢&WGW&ç3 Ğ¢7G#¢Xúşˆ;ŞŠ*¾i»şhÚ.Yîy¨B&ö×BZÙ~zÊnK‹.8 Ğ¢"" Ğ¢–b6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–òâãæB&æFöÒç&æFöÒ‚’Â6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–ó Ğ¢2&–çB†b%&WÆ6–ær&ö×C¢w·&ö×GÒrv—F‚V×G’7G&–ær‡×·6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–÷Ò’"’2Xúş˜ûÉ®yJK¨î‹>ŠùPĞ¢&WGW&â""2h‰nˆ^XúşKº^‹ùNY¹îKˆKŠ®Y»®Zé®y¨NXÚKØŞzÊnûÈÎZh"#Å4TÔåD”5ôôäÅ“â Ğ¢&WGW&â&ö×@Ğ¢ Ğ Ğ¢FVbvVæW&FUö6Æ—öVÖ&VFF–æw5ög&öÕöÆ&VÇ2‡6VÆbÂ6VÖçF–5öÆ&VÅöÖ“ Ğ¢"" Ğ¢jhÚîŠúŞK˜j~zÛîY»îY(Îš(NŠêzé~y¨N{¾XŠ´4Ä•[XÎXZRÎyIşh‰jøşKŠ®X8ş{JKØŞ{Úîy¨D4Ä•[XÎXZ^8 Ğ Ğ¢&w3 Ğ¢6VÖçF–5öÆ&VÅöÖ†çææF'&’÷"F÷&6‚åFVç6÷"“¢ Ğ¢ŠúŞK˜j~zÛîY»îûÈÎ[Ú.x«nK‹¢´‚ÂuÒh‰b³Â‚ÂuŞ8 Ğ¢X8ş{JXÎ[©NYÊ‚³ÂUÒˆÈ>Y»NXh^ûÈÎZû[©N{¾XŠ¾{J.[É^8 Ğ Ğ¢&WGW&ç3 Ğ¢F÷&6‚åFVç6÷#¢4Ä•[XÎXZ^[Ê˜xşûÈÎ[Ú.x«nK‹¢´‚ÂrÂS%ŞûÈÎYÊKˆî‹é>XZ^y»YÎy¨NŠëîZH~Kˆ®8 Ğ¢"" Ğ¢ Ğ¢2âzîZé®Šêzé~ŠëîZHpĞ¢–b—6–ç7Fæ6R‡6VÖçF–5öÆ&VÅöÖÂF÷&6‚åFVç6÷"“ Ğ¢–çWEöFWf–6RÒ6VÖçF–5öÆ&VÅöÖæFWf–6PĞ¢VÇ6S Ğ¢2Zh.iéÎ‹é>XZ^iŠòçV×’ÂZI®{«şzˆ¾KÛşyJ„5PĞ¢–çWEöFWf–6RÒF÷&6‚æFWf–6R‚&7R"Ğ¢ Ğ¢2"âXª‹ÛŞš(NŠêzé~y¨N{¾XŠ´4Ä•[XÎXZPĞ¢–bæ÷B÷2çF‚æW†—7G2‡6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‚“ Ğ¢&—6Rf–ÆTæ÷Df÷VæDW'&÷"†b$4Ä•{¾XŠ¾[XÎXZ^ih~K»niÊ®h›îX‹¢·6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‡Ò"Ğ Ğ¢6Æ75ö6Æ—öVÖ&VFF–æw5öçÒçæÆöB‡6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‚’26†S¢³bÂS%ĞĞ¢2&–çB†b%f–†–ævVâFF6WNy¨NŠúŞK˜[XÎXZ^K‹£¢¶6Æ75ö6Æ—öVÖ&VFF–æw5öçç6†WÒ"Ğ Ğ¢2‹ÚÎhÚ.K‹§F÷&6‚åFVç6÷.[›nz{¾XªX‹hÈ~Zé®ŠëîZHpĞ¢2zîKùŞYÊX‰¾[»§FVç6÷.i{n[iKîX‹jÚ>zîy¨NŠëîZH~Kˆ®ûÈÎ˜şXXŞYî{ºŞz{¾Xª[È™H Ğ¢6Æ75ö6Æ—öVÖ&VFF–æw2ÒF÷&6‚æg&öÕöçV×’†6Æ75ö6Æ—öVÖ&VFF–æw5öç’çFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æfÆöC3"’ Ğ Ğ¢26†S¢³ÂS%ĞĞ Ğ¢22âš(NZHNyn‹é>XZ^y¨NŠúŞK˜j~zÛîY»àĞ¢÷&–v–æÅ÷6†RÒ6VÖçF–5öÆ&VÅöÖç6†R–b†6GG"‡6VÖçF–5öÆ&VÅöÖÂw6†Rr’VÇ6Rçæ'&’‡6VÖçF–5öÆ&VÅöÖ’ç6†PĞ¢ Ğ¢–b—6–ç7Fæ6R‡6VÖçF–5öÆ&VÅöÖÂF÷&6‚åFVç6÷"“ Ğ¢2zîKùŞYÊjÚ>zîy¨NŠëîZH~Kˆ Ğ¢6VÖçF–5öÆ&VÇ5÷FVç6÷"Ò6VÖçF–5öÆ&VÅöÖçFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æÆöærĞ¢VÇ6S Ğ¢2[fçV×‹ÚÎhÚ.K‹§FVç6÷.[›niKîX‹ŠëîZH~Kˆ Ğ¢6VÖçF–5öÆ&VÇ5÷FVç6÷"ÒF÷&6‚æg&öÕöçV×’‡6VÖçF–5öÆ&VÅöÖ’çFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æÆöærĞ¢2zîKùŞiŠò´‚ÂuÒ[Ú.x«`Ğ¢–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ææF–ÒÓÒ3 Ğ¢–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†U³ÒÓÒ Ğ¢6VÖçF–5öÆ&VÇ5÷FVç6÷"Ò6VÖçF–5öÆ&VÇ5÷FVç6÷"ç7VVW¦Rƒ’2³Â‚ÂuÒÓâ´‚ÂpĞ¢VÇ6S Ğ¢2Zh.iéÎiŠşZI®˜	®˜>ûÈÎXúşˆ;Ş™ÈŠhx›jè®ZHNynûÈÎ‹ù˜xÎX~ŠëîiŠşXÙ^˜	®˜>j~zÛàĞ¢&—6RfÇVTW'&÷"†b.KˆŞiJşhÈy¨NŠúŞK˜Y»î[Ú.x«c¢·6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†WÒÂiÉşiÉ²´‚ÂuÒh‰b³Â‚ÂuÒ"Ğ¢VÆ–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ææF–ÒÒ# Ğ¢&—6RfÇVTW'&÷"†b.KˆŞiJşhÈy¨NŠúŞK˜Y»î[Ú.x«c¢·6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†WÒÂiÉşiÉ²´‚ÂuÒh‰b³Â‚ÂuÒ"Ğ Ğ¢‚ÂrÒ6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†PĞ¢ Ğ Ğ¢fÆEöÆ&VÇ2Ò6VÖçF–5öÆ&VÇ5÷FVç6÷"çf–Wr‚Ó’26†S¢´‚¥uĞĞ¢2KÛşyJ[^[›>Yîy¨Nj~zÛî{J.[É^{¾XŠ¾[XÎXZ^ûÈÎ[é~X‹´‚¥rÂS%ĞĞ¢2F÷&6‚–æFW†–ærWFöÖF–6ÆÇ’†æFÆW2FWf–6RÆ6VÖVçB–b&÷F‚FVç6÷'2&RöâF†R6ÖRFWf–6PĞ¢fÆEöVÖ&VFF–æw2Ò6Æ75ö6Æ—öVÖ&VFF–æw5¶fÆEöÆ&VÇ5Ò26†S¢´‚¥rÂS%ĞĞ Ğ¢2[n[^[›>Yîy¨N[XÎXZ^˜xŞZY¹â´‚ÂrÂS%ĞĞ¢6Æ—öVÖ&VFF–æw5ó6BÒfÆEöVÖ&VFF–æw2çf–Wr„‚ÂrÂS"’26†S¢´‚ÂrÂS%ĞĞ¢ Ğ¢&WGW&â6Æ—öVÖ&VFF–æw5ó6@Ğ¢FVbÇ•ö6Æ—öG&÷÷WB‡6VÆbÂ6Æ—öVÖ&VFF–æw2Â6VÖçF–5öÖÂ Ğ¢&ö%ögVÆÅöG&÷ÓãÂ Ğ¢&ö%÷&Vv–öåöG&÷Óã"Â Ğ¢&ö%ö6Æ75öG&÷Óã"“ Ğ¢"" Ğ¢Zû’4Ä•[XÎXZ^‹ù¾ŠÎ™¨şiË¢G&÷÷W@Ğ¢ Ğ¢&w3 Ğ¢6Æ—öVÖ&VFF–æw3¢´‚ÂrÂS%Òy¨N[Ê˜xğĞ¢6VÖçF–5öÖ¢´‚ÂuÒy¨NXéşZx¾ŠúŞK˜Y»àĞ¢"" Ğ¢‚ÂrÂ2Ò6Æ—öVÖ&VFF–æw2ç6†PĞ¢FWf–6RÒ6Æ—öVÖ&VFF–æw2æFWf–6PĞ¢2ZHŞX‹nKˆK»ŞûÈÎ˜şXXŞKúîiK{É>ZÙ€Ğ¢G&÷VEöVÖ&VFF–æw2Ò6Æ—öVÖ&VFF–æw2æ6ÆöæR‚Ğ Ğ¢&æE÷fÂÒ&æFöÒç&æFöÒ‚Ğ Ğ¢2jŠ[Èò¢ZèÎi[BG&÷÷WBƒRjh.xèr’ÒjŠYè¾˜XÉnK‹®{ªşih~iÊÂşhê~X‹nY»î[É^ZûÀĞ¢–b&æE÷fÂÂ&ö%ögVÆÅöG&÷ Ğ¢&WGW&âF÷&6‚ç¦W&÷5öÆ–¶R†G&÷VEöVÖ&VFF–æw2Ğ Ğ¢2jŠ[Èò#¢™¨şiË®XË®Yùş˜îy¹bƒ#Rjh.xèr’ÒjŠh¹ş[˜:YËynKúhş{Ë®ZKĞ¢VÆ–b&æE÷fÂÂ‡&ö%ögVÆÅöG&÷²&ö%÷&Vv–öåöG&÷“ Ğ¢Ö6²ÒF÷&6‚æöæW2‚„‚Âr’ÂFWf–6SÖFWf–6RĞ¢2™¨şiË®yIşh‰Ó2KŠ®˜îy¹nyú[Ú Ğ¢f÷"ò–â&ævR‡&æFöÒç&æF–çBƒÂ2’“ Ğ¢…÷6—¦RÂu÷6—¦RÒ&æFöÒç&æF–çB„‚òóBÂ‚òó"’Â&æFöÒç&æF–çB…ròóBÂròó"Ğ¢’Ò&æFöÒç&æF–çBƒÂ‚Ò…÷6—¦RĞ¢‚Ò&æFöÒç&æF–çBƒÂrÒu÷6—¦RĞ¢Ö6µ·“§’¶…÷6—¦RÂƒ§‚·u÷6—¦UÒÒ Ğ¢G&÷VEöVÖ&VFF–æw2ÒG&÷VEöVÖ&VFF–æw2¢Ö6²çVç7VVW¦R‚ÓĞ Ğ¢2jŠ[Èò3¢x›Zé®{¾XŠ¾˜îy¹bƒ#Rjh.xèr’ÒjŠh¹şZûiùK©¾xšKÙ>KˆŞŠêNŠø`Ğ¢VÆ–b&æE÷fÂÂ‡&ö%ögVÆÅöG&÷²&ö%÷&Vv–öåöG&÷²&ö%ö6Æ75öG&÷“ Ğ¢&W6VçEö6Æ76W2ÒççVæ—VR‡6VÖçF–5öÖæ7R‚’æçV×’‚’Ğ¢2™¨şiË®˜hº’Ó"KŠ®[Ù>X˜ŞZÙYÊy¨N{¾XŠ¾‹ù¾ŠÎ{Úî™»`Ğ¢–bÆVâ‡&W6VçEö6Æ76W2’â Ğ¢6Æ76W5÷FõöG&÷Ò&æFöÒç6×ÆR†Æ—7B‡&W6VçEö6Æ76W2’Â&æFöÒç&æF–çBƒÂ"’Ğ¢f÷"6Ç5ö–B–â6Æ76W5÷FõöG&÷ Ğ¢6Æ75öÖ6²Ò‡6VÖçF–5öÖÓÒ–çB†6Ç5ö–B’Ğ¢G&÷VEöVÖ&VFF–æw5¶6Æ75öÖ6µÒÒ Ğ Ğ¢&WGW&âG&÷VEöVÖ&VFF–æw0Ğ Ğ Ğ Ğ
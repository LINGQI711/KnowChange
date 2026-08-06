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
from typing import List, Dict, Any,Optional, Union
import time
class OpenEarthMapControlDataset(Dataset):
    """OpenEarthMapé¥æ„Ÿå›¾åƒControlNetæ•°æ®é›† - æ”¯æŒå¤šæ–‡ä»¶å¤¹ç»“æ„ï¼Œæ¯ä¸ªæ–‡ä»¶å¤¹å†…æœ‰imageså’Œmaskså­æ–‡ä»¶å¤¹"""
    def __init__(self, data_config, training_config=None):
        self.data_root = "/home/user/datasets/Openearthmap_split"
        self.clip_path = "/home/user/KnowChange/models/clip-vit-base-patch32"
        self.images_subdir = data_config.get('images_subdir', 'images')  
        self.masks_subdir = data_config.get('masks_subdir', 'masks')    
        self.prompts_csv = data_config.get('prompts_csv', None)
        self.image_size = data_config.get('image_size', 1000)
        self.style = data_config.get('style', 'descriptive')
        self.color_rechange = data_config.get('color_rechange',False)
        self.use_precomputed_embeddings = data_config.get('use_precomputed_embeddings', True)
        self.class_info = {
            0: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'},  # é»‘è‰²è¡¨ç¤ºæœªçŸ¥åŒºåŸŸ
            1: {'name': 'Bareland', 'color': [128, 0, 0], 'hex': '#800000'},
            2: {'name': 'Rangeland', 'color': [0, 255, 36], 'hex': '#00FF24'},
            3: {'name': 'Developedspace', 'color': [148, 148, 148], 'hex': '#949494'},
            4: {'name': 'Road', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
            5: {'name': 'Tree', 'color': [34, 97, 38], 'hex': '#226126'},
            6: {'name': 'Water', 'color': [0, 69, 255], 'hex': '#0045FF'},
            7: {'name': 'Agricultureland', 'color': [75, 181, 73], 'hex': '#4BB549'},
            8: {'name': 'Building', 'color': [222, 31, 7], 'hex': '#DE1F07'},
            9: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'}  # é»‘è‰²è¡¨ç¤ºæœªçŸ¥åŒºåŸŸ
        }
        self.clip_embeddings_cache_dir = data_config.get('clip_embeddings_cache_dir', 
                                               "/home/user/datasets/clip_embeddings_cache")
                                               
        self.class_descriptions = {
            0: 'Unknown',  # æ–°å¢æœªçŸ¥ç±»åˆ«æè¿°
            1: 'Bareland',
            2: 'Rangeland', 
            3: 'Developedspace',
            4: 'Road',
            5: 'Tree',
            6: 'Water',
            7: 'Agricultureland',
            8: 'Building',
            9: 'Unknown'  # æ–°å¢æœªçŸ¥ç±»åˆ«æè¿°
        }
        self.prompt_replacement_ratio = data_config.get('prompt_replacement_ratio', 0.0)
        self.CLASSES_NAME = np.array([
            'Unknown', 'Bareland', 'Rangeland', 'Developedspace', 'Road', 'Tree',
            'Water', 'Agricultureland', 'Building', 'Unknown'
        ])
        # ç”¨äºæç¤ºè¯ç”Ÿæˆçš„ç±»åˆ«æ˜ å°„
        self.class_prompts = {
            0: 'unknown or unclassified regions',
            1: 'bare soil, exposed earth, barren ground',
            2: 'grassland, pasture, rangeland, meadow',
            3: 'urban area, developed land, city space',
            4: 'road, street, pathway, pavement',
            5: 'forest, trees, woodland, vegetation',
            6: 'water, river, lake, pond, stream',
            7: 'farmland, crops, agricultural field',
            8: 'building, house, structure, construction',
            9: 'unidentified area, unclear region, mixed land use'
        }
        self.clip_index_file_path =  "/home/user/datasets/class_clip_embeddings_openearthmap.npy"
        self.pairing_mode = data_config.get('pairing_mode', 'smart_filename')  # 'smart_filename', 'filename' æˆ– 'order'
        
        # å¦‚æœæä¾›äº†CSVæ–‡ä»¶ï¼Œè¯»å–è‡ªå®šä¹‰prompts
        self.custom_prompts_dict = {}
        if self.prompts_csv and os.path.exists(self.prompts_csv):
            self._load_custom_prompts()
        
        # æ‰«ææ‰€æœ‰æ–‡ä»¶å¤¹å¹¶æŸ¥æ‰¾å›¾åƒå¯¹
        self.available_images = self._scan_all_folders()
        
        if len(self.available_images) == 0:
            print("è­¦å‘Š: æœªæ‰¾åˆ°åŒ¹é…çš„å›¾åƒå¯¹ï¼Œåˆ›å»ºè™šæ‹Ÿæ•°æ®é›†ç”¨äºæµ‹è¯•")
            self.available_images = self._create_dummy_dataset()
        
        print(f"Found {len(self.available_images)} valid image pairs across all folders")
        
        # è®¾ç½®å›¾åƒå˜æ¢
        self.transform = self._setup_transforms()
        
        # é¢„åˆ†ææ‰€æœ‰MSKæ–‡ä»¶çš„ç±»åˆ«åˆ†å¸ƒï¼ˆå¯é€‰ï¼Œç”¨äºç»Ÿè®¡ï¼‰
        self.global_class_stats = self._analyze_global_class_distribution()
    
    def _extract_base_name(self, filename, is_mask=False):
        """
        ä»æ–‡ä»¶åä¸­æå–åŸºç¡€åç§°ï¼Œç”¨äºåŒ¹é…
        
        Args:
            filename: æ–‡ä»¶å (å¦‚: "000000_bielefeld_22_0.png" æˆ– "000000_mask_bielefeld_22_0.png")
            is_mask: æ˜¯å¦ä¸ºæ©ç æ–‡ä»¶
            
        Returns:
            åŸºç¡€åç§°ç”¨äºåŒ¹é…
        """
        # å»æ‰æ‰©å±•å
        base = os.path.splitext(filename)[0]
        
        if is_mask:
            # æ©ç æ–‡ä»¶ï¼šç§»é™¤å„ç§å¯èƒ½çš„æ©ç æ ‡è¯†
            mask_patterns = ['_mask', '_label', '_gt', '_seg', '_annotation', '_target']
            for pattern in mask_patterns:
                if pattern in base:
                    base = base.replace(pattern, '')
                    break
        
        return base
    
    def _scan_all_folders(self):
        """æ‰«ædata_rootä¸‹çš„æ‰€æœ‰æ–‡ä»¶å¤¹,æŸ¥æ‰¾åŒ…å«imageså’Œmaskså­æ–‡ä»¶å¤¹çš„ç›®å½•"""
        all_pairs = []
        
        if not os.path.exists(self.data_root):
            print(f"é”™è¯¯: æ•°æ®æ ¹ç›®å½•ä¸å­˜åœ¨: {self.data_root}")
            return []
        
        # è·å–data_rootä¸‹çš„æ‰€æœ‰å­ç›®å½•
        try:
            subdirs = [d for d in os.listdir(self.data_root) 
                      if os.path.isdir(os.path.join(self.data_root, d))]
            print(f"åœ¨ {self.data_root} ä¸­æ‰¾åˆ° {len(subdirs)} ä¸ªå­ç›®å½•")
        except Exception as e:
            print(f"è¯»å–æ ¹ç›®å½•æ—¶å‡ºé”™: {e}")
            return []
        
        # éå†æ¯ä¸ªå­ç›®å½•
        for subdir in sorted(subdirs):  # æ’åºç¡®ä¿ä¸€è‡´æ€§
            subdir_path = os.path.join(self.data_root, subdir)
            images_path = os.path.join(subdir_path, self.images_subdir)
            masks_path = os.path.join(subdir_path, self.masks_subdir)
            
            # æ£€æŸ¥æ˜¯å¦å­˜åœ¨imageså’Œmaskså­æ–‡ä»¶å¤¹
            if not (os.path.exists(images_path) and os.path.exists(masks_path)):
                print(f"è·³è¿‡ {subdir}: ç¼ºå°‘ {self.images_subdir} æˆ– {self.masks_subdir} å­æ–‡ä»¶å¤¹")
                continue
            
            print(f"\nå¤„ç†æ–‡ä»¶å¤¹: {subdir}")
            print(f"  Imagesè·¯å¾„: {images_path}")
            print(f"  Masksè·¯å¾„: {masks_path}")
            
            # æ ¹æ®é…å¯¹æ¨¡å¼æŸ¥æ‰¾å›¾åƒå¯¹
            if self.pairing_mode == 'smart_filename':
                folder_pairs = self._find_pairs_by_smart_filename(subdir, images_path, masks_path)
            elif self.pairing_mode == 'order':
                folder_pairs = self._find_pairs_by_order(subdir, images_path, masks_path)
            else:
                folder_pairs = self._find_pairs_by_filename(subdir, images_path, masks_path)
            
            all_pairs.extend(folder_pairs)
            print(f"  åœ¨ {subdir} ä¸­æ‰¾åˆ° {len(folder_pairs)} ä¸ªå›¾åƒå¯¹")
        
        return all_pairs
    
    def _find_pairs_by_smart_filename(self, folder_name, images_path, masks_path):
        """
        æ™ºèƒ½æ–‡ä»¶ååŒ¹é…ï¼Œæ”¯æŒå¤„ç†æ©ç æ–‡ä»¶åä¸­çš„ç‰¹æ®Šæ ‡è¯†
        ä¾‹å¦‚: 000000_bielefeld_22_0.png <-> 000000_mask_bielefeld_22_0.png
        """
        pairs = []
        
        try:
            # è·å–æ‰€æœ‰å›¾åƒå’Œæ©ç æ–‡ä»¶ï¼Œæ”¯æŒå¤šç§æ ¼å¼
            supported_extensions = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')
            
            image_files = [f for f in os.listdir(images_path) 
                          if f.lower().endswith(supported_extensions)]
            mask_files = [f for f in os.listdir(masks_path) 
                         if f.lower().endswith(supported_extensions)]
            
            image_files.sort()
            mask_files.sort()
            
        except Exception as e:
            print(f"    è¯»å–ç›®å½•æ—¶å‡ºé”™: {e}")
            return []
        
        print(f"    æ‰¾åˆ° {len(image_files)} ä¸ªå›¾åƒæ–‡ä»¶")
        print(f"    æ‰¾åˆ° {len(mask_files)} ä¸ªæ©ç æ–‡ä»¶")
        
        # åˆ›å»ºåŸºç¡€åç§°åˆ°æ–‡ä»¶çš„æ˜ å°„
        image_base_map = {}
        mask_base_map = {}
        
        # å¤„ç†å›¾åƒæ–‡ä»¶
        for img_file in image_files:
            base_name = self._extract_base_name(img_file, is_mask=False)
            image_base_map[base_name] = img_file
        
        # å¤„ç†æ©ç æ–‡ä»¶
        for mask_file in mask_files:
            base_name = self._extract_base_name(mask_file, is_mask=True)
            mask_base_map[base_name] = mask_file
        
        print(f"    å›¾åƒåŸºç¡€åç§°æ•°é‡: {len(image_base_map)}")
        print(f"    æ©ç åŸºç¡€åç§°æ•°é‡: {len(mask_base_map)}")
        
        # æ˜¾ç¤ºåŒ¹é…ç¤ºä¾‹
        sample_matches = []
        for base_name in sorted(list(image_base_map.keys())[:3]):
            img_file = image_base_map.get(base_name)
            mask_file = mask_base_map.get(base_name)
            if img_file and mask_file:
                sample_matches.append(f"{img_file} <-> {mask_file}")
            elif img_file:
                sample_matches.append(f"{img_file} <-> [æ— åŒ¹é…æ©ç ]")
        
        if sample_matches:
            print("    åŒ¹é…ç¤ºä¾‹:")
            for match in sample_matches:
                print(f"      {match}")
        
        # åŸºäºåŸºç¡€åç§°è¿›è¡ŒåŒ¹é…
        matched_count = 0
        unmatched_images = []
        unmatched_masks = []
        
        # æ‰¾åˆ°æ‰€æœ‰å¯èƒ½çš„åŸºç¡€åç§°
        all_base_names = set(image_base_map.keys()) | set(mask_base_map.keys())
        
        for base_name in sorted(all_base_names):
            img_file = image_base_map.get(base_name)
            mask_file = mask_base_map.get(base_name)
            
            if img_file and mask_file:
                # æˆåŠŸåŒ¹é…
                pair_id = f"{folder_name}_{base_name}"
                
                pairs.append({
                    'base_id': pair_id,
                    'folder_name': folder_name,
                    'image_file': img_file,
                    'mask_file': mask_file,
                    'images_path': images_path,
                    'masks_path': masks_path,
                    'is_dummy': False,
                    'base_name': base_name,
                    'pair_index': matched_count
                })
                matched_count += 1
                
            elif img_file:
                unmatched_images.append(img_file)
            elif mask_file:
                unmatched_masks.append(mask_file)
        
        print(f"    æˆåŠŸåŒ¹é…: {matched_count} å¯¹")
        if unmatched_images:
            print(f"    æœªåŒ¹é…å›¾åƒ: {len(unmatched_images)} ä¸ª")
            for img in unmatched_images[:3]:
                print(f"      - {img}")
        if unmatched_masks:
            print(f"    æœªåŒ¹é…æ©ç : {len(unmatched_masks)} ä¸ª")
            for mask in unmatched_masks[:3]:
                print(f"      - {mask}")
        
        return pairs
    
    def _find_pairs_by_order(self, folder_name, images_path, masks_path):
        """æŒ‰ç…§æ–‡ä»¶åœ¨æ–‡ä»¶å¤¹ä¸­çš„é¡ºåºä½ç½®è¿›è¡Œé…å¯¹ï¼ˆä¸æ¨èï¼Œå®¹æ˜“å‡ºé”™ï¼‰"""
        pairs = []
        
        try:
            # è·å–æ‰€æœ‰å›¾åƒæ–‡ä»¶
            supported_extensions = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')
            
            image_files = [f for f in os.listdir(images_path) 
                          if f.lower().endswith(supported_extensions)]
            mask_files = [f for f in os.listdir(masks_path) 
                         if f.lower().endswith(supported_extensions)]
            
            # æŒ‰æ–‡ä»¶åæ’åºï¼Œç¡®ä¿é¡ºåºä¸€è‡´
            image_files.sort()
            mask_files.sort()
            
        except Exception as e:
            print(f"    è¯»å–ç›®å½•æ—¶å‡ºé”™: {e}")
            return []
        
        print(f"    æ‰¾åˆ° {len(image_files)} ä¸ªå›¾åƒæ–‡ä»¶")
        print(f"    æ‰¾åˆ° {len(mask_files)} ä¸ªæ©ç æ–‡ä»¶")
        
        # è­¦å‘Šï¼šæŒ‰é¡ºåºé…å¯¹å¯èƒ½ä¸å‡†ç¡®
        if len(image_files) != len(mask_files):
            print(f"    âš ï¸ è­¦å‘Š: å›¾åƒæ–‡ä»¶æ•°({len(image_files)}) != æ©ç æ–‡ä»¶æ•°({len(mask_files)})")
            print(f"    âš ï¸ æŒ‰é¡ºåºé…å¯¹å¯èƒ½å¯¼è‡´é”™è¯¯åŒ¹é…ï¼Œå»ºè®®ä½¿ç”¨ 'smart_filename' æ¨¡å¼")
        
        # æŒ‰é¡ºåºé…å¯¹æ–‡ä»¶
        min_count = min(len(image_files), len(mask_files))
        print(f"    å°†æŒ‰é¡ºåºé…å¯¹ {min_count} ä¸ªæ–‡ä»¶")
        
        for i in range(min_count):
            image_file = image_files[i]
            mask_file = mask_files[i]
            
            # ç”Ÿæˆä¸€ä¸ªåŸºäºæ–‡ä»¶å¤¹å’Œç´¢å¼•çš„ID
            base_id = f"{folder_name}_order_{i:06d}"
            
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

        # æ˜¾ç¤ºå‰å‡ ä¸ªé…å¯¹ç¤ºä¾‹
        for i, pair in enumerate(pairs[:3]):
            print(f"    é…å¯¹ {i+1}: {pair['image_file']} + {pair['mask_file']} -> ID: {pair['base_id']}")
        
        return pairs
    
    def _find_pairs_by_filename(self, folder_name, images_path, masks_path):
        """åŸºäºæ–‡ä»¶åè¿›è¡Œé…å¯¹ï¼ˆæ—§ç‰ˆæœ¬ï¼Œä¿ç•™å…¼å®¹æ€§ï¼‰"""
        pairs = []
        
        try:
            supported_extensions = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')
            
            image_files = [f for f in os.listdir(images_path) 
                          if×İ{æÚ$z{-®éÜj×S"ÂGG—S×F÷&6‚æfÆöC3"ÂFWf–6SÖFWf–6RĞ¢Væ—VUö6Æ76W2ÒççVæ—VR‡6VÖçF–5öçĞ¢&–çB†b.ŠúŞK˜Y»îXÈ^Y
¾y¨N{¾XŠ³¢·Væ—VUö6Æ76W2çFöÆ—7B‚—Ò"Ğ Ğ¢6Æ75÷—†VÅö6÷VçG2Ò·ĞĞ¢f÷"6Æ75ö–B–âVæ—VUö6Æ76W3 Ğ¢6Æ75ö–Eö–çBÒ–çB†6Æ75ö–BĞ¢6Æ75÷÷6—F–öç2Ò‡6VÖçF–5öçÓÒ6Æ75ö–BĞ¢—†VÅö6÷VçBÒçç7VÒ†6Æ75÷÷6—F–öç2Ğ¢6Æ75÷—†VÅö6÷VçG5¶6Æ75ö–Eö–çEÒÒ—†VÅö6÷Vç@Ğ Ğ¢–b—†VÅö6÷VçBâ Ğ¢–b6Æ75ö–Eö–çB–â6VÆbæ6Æ75öVÖ&VFF–æw5ö66†S Ğ¢6Æ75öVÖ&VFF–ærÒ6VÆbæ6Æ75öVÖ&VFF–æw5ö66†U¶6Æ75ö–Eö–çEĞĞ¢VÇ6S Ğ¢6Æ75öVÖ&VFF–ærÒ6VÆbåö6ö×WFU÷6–ævÆUö6Æ75öVÖ&VFF–ær†6Æ75ö–Eö–çBÂFWf–6RĞ¢6VÆbæ6Æ75öVÖ&VFF–æw5ö66†U¶6Æ75ö–Eö–çEÒÒ6Æ75öVÖ&VFF–æpĞ Ğ¢6Æ75÷÷6—F–öç5÷F÷&6‚ÒF÷&6‚æg&öÕöçV×’†6Æ75÷÷6—F–öç2’çFò†FWf–6RĞ¢6Æ—öVÖ&VFF–æw5¶6Æ75÷÷6—F–öç5÷F÷&6…ÒÒ6Æ75öVÖ&VFF–æpĞ Ğ¢6Æ75öæÖRÒ6VÆbæ6Æ75ö–æfòævWB†6Æ75ö–Eö–çBÂ·Ò’ævWB‚væÖRrÂuVæ¶æ÷vârĞ¢&–çB†b"{¾XŠ²¶6Æ75ö–Eö–çGÒ‡¶6Æ75öæÖWÒ“¢·—†VÅö6÷VçGÒX8ş{J"Ğ Ğ¢&–çB†b.yIşh‰y¨D4Ä•[XÎXZ^[Ê˜xş[Ú.x«c¢¶6Æ—öVÖ&VFF–æw2ç6†WÒ"Ğ¢&–çB†b.[XÎXZ^Y	˜xşˆÈ>Y»C¢·¶6Æ—öVÖ&VFF–æw2æÖ–â‚“¢ãFgÒÂ¶6Æ—öVÖ&VFF–æw2æÖ‚‚“¢ãFgÕÒ"Ğ Ğ¢&WGW&â6Æ—öVÖ&VFF–æw2Â6Æ75÷—†VÅö6÷VçG0Ğ¢ Ğ Ğ¢FVb÷&V6ö×WFUö6Æ75öVÖ&VFF–æw2‡6VÆbÂFWf–6SÒv7Rr“ Ğ¢"" Ğ¢š(NŠêzé~h˜iÈ{¾XŠ¾y¨D4Ä•ih~iÊÎ[XÎXZPĞ¢ Ğ¢&w3 Ğ¢FWf–6S¢Šêzé~ŠëîZHpĞ¢ Ğ¢&WGW&ç3 Ğ¢F–7C¢{¾XŠ´”NX‹4Ä•[XÎXZ^y¨NiŠ[@Ğ¢"" Ğ¢&–çB‚.š(NŠêzé~h˜iÈ{¾XŠ¾y¨D4Ä•[XÎXZRâââ"Ğ¢6Æ75öVÖ&VFF–æw2Ò·ĞĞ¢f÷"6Æ75ö–BÂ6Æ75ö–æfò–â6VÆbæ6Æ75ö–æfòæ—FV×2‚“ Ğ¢6Æ75öæÖRÒ6Æ75ö–æfõ²væÖRuĞĞ¢FW‡E÷f&–çG2Ò°Ğ¢6Æ75öæÖRæÆ÷vW"‚’ÀĞ¢ĞĞ¢VÖ&VFF–æw2ÒµĞĞ¢v—F‚F÷&6‚ææõöw&B‚“ Ğ¢f÷"FW‡B–âFW‡E÷f&–çG3 Ğ¢G'“ Ğ¢–çWG2Ò6VÆbæ6Æ—÷&ö6W76÷"‡FW‡CÕ·FW‡EÒÂ&WGW&å÷FVç6÷'3Ò'B"ÂFF–æsÕG'VRÂG'Væ6F–öãÕG'VRĞ¢–çWG2Ò¶³¢bçFò†FWf–6R’f÷"²Âb–â–çWG2æ—FV×2‚—ĞĞ¢FW‡EöfVGW&W2Ò6VÆbæ6Æ—öÖöFVÂævWE÷FW‡EöfVGW&W2‚¢¦–çWG2Ğ¢VÖ&VFF–æw2æVæB‡FW‡EöfVGW&W2ç7VVW¦Rƒ’’2³S%ĞĞ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b.Šêzé~{¾XŠ²¶6Æ75ö–GÒy¨Nih~iÊÂw·FW‡GÒr[XÎXZ^i{nX{®™I“¢¶WÒ"Ğ¢6öçF–çVPĞ¢ Ğ¢–bVÖ&VFF–æw3 Ğ¢6Æ75öVÖ&VFF–æw5¶6Æ75ö–EÒÒVÖ&VFF–æw5³ĞĞ¢&–çB†b"{¾XŠ²¶6Æ75ö–GÒ‡¶6Æ75öæÖWÒ“¢[XÎXZ^Šêzé~h‰X©ò"Ğ¢VÇ6S Ğ¢6Æ75öVÖ&VFF–æw5¶6Æ75ö–EÒÒF÷&6‚ç¦W&÷2ƒS"ÂFWf–6SÖFWf–6RĞ¢&–çB†b"{¾XŠ²¶6Æ75ö–GÒ‡¶6Æ75öæÖWÒ“¢KÛşyJ™»nY	˜xşûÈŠêzé~ZK‹J^ûÈ’"Ğ¢ Ğ¢&–çB†b.š(NŠêzé~ZèÎh‰ûÈÎX[¶ÆVâ†6Æ75öVÖ&VFF–æw2—ÒKŠ®{¾XŠ¾[XÎXZR"Ğ¢&WGW&â6Æ75öVÖ&VFF–æw0Ğ¢ Ğ Ğ Ğ¢FVbÆöE÷&V6ö×WFVEö6Æ—öVÖ&VFF–æw2‡6VÆbÂ6VÖçF–5÷F‚“ Ğ¢"".jhÚîŠúŞK˜Y»î‹zş[èNXª‹ÛŞš(NŠêzé~y¨D4Ä•[XÎXZR"" Ğ¢2ˆë~XùnŠúŞK˜Y»îih~K»nYĞĞ¢6VÖçF–5öf–ÆVæÖRÒ÷2çF‚æ&6VæÖR‡6VÖçF–5÷F‚Ğ¢2&–çB‡6VÖçF–5öf–ÆVæÖRĞ¢2ièN˜
Zû[©Ny¨Fç®ih~K»nYĞĞ¢ç¥öf–ÆVæÖRÒ6VÖçF–5öf–ÆVæÖRç&WÆ6R‚rçF–brÂræç¢r’ç&WÆ6R‚rçF–fbrÂræç¢rĞ¢ Ğ¢2ièN˜
ç®ih~K»ny¨NZèÎi[N‹zş[è@Ğ¢ç¥÷F‚Ò÷2çF‚æ¦ö–â‡6VÆbæ6Æ—öVÖ&VFF–æw5ö66†UöF—"Âç¥öf–ÆVæÖRĞ¢2&–çB†b.[	ŞŠù^Xª‹ÛŞš(NŠêzé~y¨D4Ä•[XÎXZS¢¶ç¥÷F‡Ò"Ğ¢2j8iú^ih~K»niŠşY
nZÙYÊ€Ğ¢–bæ÷B÷2çF‚æW†—7G2†ç¥÷F‚“ Ğ¢&–çB†b.ŠÚnY£¢iÊ®h›îX‹š(NŠêzé~y¨D4Ä•[XÎXZ^ih~K»c¢¶ç¥÷F‡Ò"Ğ¢&WGW&âæöæPĞ¢ Ğ¢2Xª‹ÛÖç®ih~K»`Ğ¢FFÒçæÆöB†ç¥÷F‚Ğ¢&WGW&â°Ğ¢v6Æ—öVÖ&VFF–æw2s¢F÷&6‚æg&öÕöçV×’†FF²v6Æ—öVÖ&VFF–æw2uÒĞ¢ĞĞ¢ Ğ¢FVb6ÆV%ö6Æ—öÖVÖ÷'’‡6VÆb“ Ğ¢"" Ğ¢kˆ^yd4Ä•jŠYè¾XÚyJy¨Ni‹îZÙY(ÎXh^ZÙ€Ğ¢"" Ğ¢&–çB‚/	ú{’[ÈZx¾kˆ^yd4Ä•jŠYè¾i‹îZÙ‚âââ"Ğ¢ Ğ¢2kˆ^yd4Ä•jŠYè°Ğ¢–b†6GG"‡6VÆbÂv6Æ—öÖöFVÂr“ Ğ¢G'“ Ğ¢2[njŠYè¾z{¾X‹5PĞ¢6VÆbæ6Æ—öÖöFVÂæ7R‚Ğ¢2XŠ™šNjŠYè¾[É^yJ€Ğ¢FVÂ6VÆbæ6Æ—öÖöFVÀĞ¢&–çB‚")ÈR4Ä•jŠYè¾[{.kˆ^yb"Ğ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b")ªûˆòkˆ^yd4Ä•jŠYè¾i{nX{®™I“¢¶WÒ"Ğ¢ Ğ¢2kˆ^yd4Ä•ZHNynYš€Ğ¢–b†6GG"‡6VÆbÂv6Æ—÷&ö6W76÷"r“ Ğ¢G'“ Ğ¢FVÂ6VÆbæ6Æ—÷&ö6W76÷ Ğ¢&–çB‚")ÈR4Ä•ZHNynYš[{.kˆ^yb"Ğ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b")ªûˆòkˆ^yd4Ä•ZHNynYši{nX{®™I“¢¶WÒ"Ğ¢ Ğ¢2kˆ^yn{¾XŠ¾[XÎXZ^{É>ZÙ€Ğ¢–b†6GG"‡6VÆbÂv6Æ75öVÖ&VFF–æw5ö66†Rr“ Ğ¢G'“ Ğ¢2[n{É>ZÙKŠŞy¨GFVç6÷.z{¾X‹5^[›nXŠ™š@Ğ¢f÷"6Æ75ö–BÂVÖ&VFF–ær–â6VÆbæ6Æ75öVÖ&VFF–æw5ö66†Ræ—FV×2‚“ Ğ¢–b—6–ç7Fæ6R†VÖ&VFF–ærÂF÷&6‚åFVç6÷"“ Ğ¢VÖ&VFF–æræ7R‚Ğ¢FVÂ6VÆbæ6Æ75öVÖ&VFF–æw5ö66†PĞ¢&–çB‚")ÈR{¾XŠ¾[XÎXZ^{É>ZÙ[{.kˆ^yb"Ğ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b")ªûˆòkˆ^yn{¾XŠ¾[XÎXZ^{É>ZÙi{nX{®™I“¢¶WÒ"Ğ¢ Ğ¢2[Ë®X‹nYè>YËîY¹îiK`Ğ¢–×÷'Bv0Ğ¢v2æ6öÆÆV7B‚Ğ¢ Ğ¢2kˆ^yd5TD{É>ZÙûÈZh.iéÎiÈ”5TDûÈĞ¢–bF÷&6‚æ7VFæ—5öf–Æ&ÆR‚“ Ğ¢F÷&6‚æ7VFæV×G•ö66†R‚Ğ¢&–çB‚")ÈR5TD{É>ZÙ[{.kˆ^yb"Ğ¢ Ğ¢&–çB‚/	øè’4Ä•jŠYè¾i‹îZÙkˆ^ynZèÎh‰ûÈ"Ğ¢FVbvWDÖ6¶VDö&¦V7G2‡6VÆbÆÆ&VÇ2ÆÖ6²“ Ğ¢g&WÒçæ&–æ6÷VçB‚†Æ&VÇ5³Ò¢Ö6²æ7G—R†–çB’’æfÆGFVâ‚’ÂÖ–æÆVæwFƒÓ’òÖ6²ç7VÒ‚Ğ¢g&W³ÒÒ Ğ¢6Æ76W2Ò6VÆbä4Ä54U5ôäÔU²†çææå÷FõöçVÒ†g&W“ã•ĞĞ¢&WGW&â"æB"æ¦ö–â†6Æ76W2Ğ¢FVböVæ6öFUö6Æ75öFW67&—F–öç5÷v—F…ö6Æ—‡6VÆb“ Ğ¢"" Ğ¢KÛşyJ‚4Ä•Zû{¾XŠ¾høş‹û‹ù¾ŠÎ{ÉnzûÈÎ[›n[n(	Îk*yJ(	Şy¨N{¾XŠ¾ûÈƒY(ÂûÈKùŞhÈK‹®XZ‚Y	˜xş8 Ğ¢KˆŞ‹ù¾ŠÎ[Ù.KˆXÉnûÈÎKùŞhÈXéşZx²4Ä•‹é>X{®8 Ğ¢‹é>X{®[Ú.x«c¢†çVÕö6Æ76W2ÂS"Ğ¢"" Ğ¢2Xª‹ÛÒ4Ä•jŠYè¾Y(ÎZHNynYš€Ğ¢ÖöFVÂÒ4Ä•ÖöFVÂæg&öÕ÷&WG&–æVB‡6VÆbæ6Æ—÷F‚Ğ¢&ö6W76÷"Ò4Ä•&ö6W76÷"æg&öÕ÷&WG&–æVB‡6VÆbæ6Æ—÷F‚Ğ¢FWf–6RÒ&7VF"–bF÷&6‚æ7VFæ—5öf–Æ&ÆR‚’VÇ6R&7R Ğ¢ÖöFVÂÒÖöFVÂçFò†FWf–6RĞ Ğ¢2Zé®K˜™ÈŠh{Énzy¨NiÈiX{¾XŠ¾{J.[ÉRƒÓ‚Ğ¢2Y(Â’{J.[É^YÊX‰ŞZx¾XÉni{nK‹¢ûÈÎK‰NKˆŞŠ*¾Šhny¹nûÈÎK¸îˆÎKùŞhÈXZ‚ Ğ¢fÆ–Eö6Æ75ö–æF–6W2Ò³Â"Â2ÂBÂRÂbÂrÂ…ĞĞ¢çVÕ÷F÷FÅö6Æ76W2Ò Ğ¢ Ğ¢2âX‰ŞZx¾XÉnXZ‚yú™‹PĞ¢FW‡EöVÖ&VFF–æw5öçÒçç¦W&÷2‚†çVÕ÷F÷FÅö6Æ76W2ÂS"’ÂGG—SÖçæfÆöC3"Ğ Ğ¢2"âˆë~XùniÈiX{¾XŠ¾y¨Nhøş‹ûih~iÊÀĞ¢fÆ–E÷FW‡G2Ò·6VÆbæ6Æ75öFW67&—F–öç5¶•Òf÷"’–âfÆ–Eö6Æ75ö–æF–6W5ĞĞ¢&–çB†b.iÈiX{¾XŠ¾ih~iÊÃ¢·fÆ–E÷FW‡G7Ò"Ğ Ğ¢22â{Énzih~iÊÀĞ¢–çWG2Ò&ö6W76÷"‡FW‡C×fÆ–E÷FW‡G2Â&WGW&å÷FVç6÷'3Ò'B"ÂFF–æsÕG'VR’çFò†FWf–6RĞ¢v—F‚F÷&6‚ææõöw&B‚“ Ğ¢fÆ–EöVÖ&VFF–æw2ÒÖöFVÂævWE÷FW‡EöfVGW&W2‚¢¦–çWG2Ğ¢fÆ–EöVÖ&VFF–æw5ö7RÒfÆ–EöVÖ&VFF–æw2æ7R‚’æçV×’‚Ğ¢f÷"’Â6Æ75ö–G‚–âVçVÖW&FR‡fÆ–Eö6Æ75ö–æF–6W2“ Ğ¢FW‡EöVÖ&VFF–æw5öç¶6Æ75ö–G…ÒÒfÆ–EöVÖ&VFF–æw5ö7U¶•ĞĞ Ğ¢2zîKùŞ‹é>X{®yºî[Ù^ZÙYÊ€Ğ¢÷2æÖ¶VF—'2‡6VÆbæ6Æ—öVÖ&VFF–æw5ö66†UöF—"ÂW†—7Eöö³ÕG'VRĞ Ğ¢2KùŞZÙK‹¢æç’ih~K»`Ğ¢6fU÷F‚Ò÷2çF‚æ¦ö–â‡6VÆbæ6Æ—öVÖ&VFF–æw5ö66†UöF—"Â&6Æ75ö6Æ—öVÖ&VFF–æw5ö÷VæV'F†Öæç’"Ğ¢çç6fR‡6fU÷F‚ÂFW‡EöVÖ&VFF–æw5öçĞ Ğ¢&–çB†b%6fVB4Ä•FW‡BVÖ&VFF–æw2Fò·6fU÷F‡ÒÂ6†S¢·FW‡EöVÖ&VFF–æw5öçç6†WÒ"Ğ¢ Ğ¢2š¨ÎŠøY(Â’iŠşY
nK‹®XZ‚ Ğ¢&–çB†b$–æFW‚ÖVã¢·FW‡EöVÖ&VFF–æw5öç³ÒæÖVâ‚—Ò"’2[©NK‹¢ã Ğ¢&–çB†b$–æFW‚’ÖVã¢·FW‡EöVÖ&VFF–æw5öç³•ÒæÖVâ‚—Ò"’2[©NK‹¢ã Ğ¢&–çB†b$–æFW‚‚„'V–ÆF–ær’ÖVã¢·FW‡EöVÖ&VFF–æw5öç³…ÒæÖVâ‚—Ò"’2[©NKˆŞK‹¢ã Ğ¢&WGW&âFW‡EöVÖ&VFF–æw5öç Ğ Ğ Ğ¢FVböÖ–&U÷&WÆ6U÷&ö×B‡6VÆbÂ&ö×B“ Ğ¢"" Ğ¢jhÚâ6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–òy¨Njh.xè~ûÈÎ[n‹é>XZ^y¨B&ö×Bi»şhÚ.K‹®z›®ZÙ~zÊnK‹.8 Ğ Ğ¢&w3 Ğ¢&ö×B‡7G"“¢XéşZx¾y¨B&ö×BZÙ~zÊnK‹.8 Ğ Ğ¢&WGW&ç3 Ğ¢7G#¢Xúşˆ;ŞŠ*¾i»şhÚ.Yîy¨B&ö×BZÙ~zÊnK‹.8 Ğ¢"" Ğ¢–b6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–òâãæB&æFöÒç&æFöÒ‚’Â6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–ó Ğ¢2&–çB†b%&WÆ6–ær&ö×C¢w·&ö×GÒrv—F‚V×G’7G&–ær‡×·6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–÷Ò’"’2Xúş˜ûÉ®yJK¨î‹>ŠùPĞ¢&WGW&â""2h‰nˆ^XúşKº^‹ùNY¹îKˆKŠ®Y»®Zé®y¨NXÚKØŞzÊnûÈÎZh"#Å4TÔåD”5ôôäÅ“â Ğ¢&WGW&â&ö×@Ğ¢ Ğ Ğ¢FVbvVæW&FUö6Æ—öVÖ&VFF–æw5ög&öÕöÆ&VÇ2‡6VÆbÂ6VÖçF–5öÆ&VÅöÖ“ Ğ¢"" Ğ¢jhÚîŠúŞK˜j~zÛîY»îY(Îš(NŠêzé~y¨N{¾XŠ´4Ä•[XÎXZRÎyIşh‰jøşKŠ®X8ş{JKØŞ{Úîy¨D4Ä•[XÎXZ^8 Ğ Ğ¢&w3 Ğ¢6VÖçF–5öÆ&VÅöÖ†çææF'&’÷"F÷&6‚åFVç6÷"“¢ Ğ¢ŠúŞK˜j~zÛîY»îûÈÎ[Ú.x«nK‹¢´‚ÂuÒh‰b³Â‚ÂuŞ8 Ğ¢X8ş{JXÎ[©NYÊ‚³Â•ÒˆÈ>Y»NXh^ûÈÎZû[©N{¾XŠ¾{J.[É^8 Ğ Ğ¢&WGW&ç3 Ğ¢F÷&6‚åFVç6÷#¢4Ä•[XÎXZ^[Ê˜xşûÈÎ[Ú.x«nK‹¢´‚ÂrÂS%ŞûÈÎYÊKˆî‹é>XZ^y»YÎy¨NŠëîZH~Kˆ®8 Ğ¢"" Ğ Ğ¢2âzîZé®Šêzé~ŠëîZHpĞ¢–b—6–ç7Fæ6R‡6VÖçF–5öÆ&VÅöÖÂF÷&6‚åFVç6÷"“ Ğ¢–çWEöFWf–6RÒ6VÖçF–5öÆ&VÅöÖæFWf–6PĞ¢VÇ6S Ğ¢2Zh.iéÎ‹é>XZ^iŠòçV×’ÂZI®{«şzˆ¾KÛşyJ„5PĞ¢–çWEöFWf–6RÒF÷&6‚æFWf–6R‚&7R"Ğ¢ Ğ¢2"âXª‹ÛŞš(NŠêzé~y¨N{¾XŠ´4Ä•[XÎXZPĞ¢–bæ÷B÷2çF‚æW†—7G2‡6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‚“ Ğ¢&—6Rf–ÆTæ÷Df÷VæDW'&÷"†b$4Ä•{¾XŠ¾[XÎXZ^ih~K»niÊ®h›îX‹¢·6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‡Ò"Ğ Ğ¢2Xª‹ÛÒ³ÂS%Òy¨FçV×i[{¸@Ğ¢6Æ75ö6Æ—öVÖ&VFF–æw5öçÒçæÆöB‡6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‚’26†S¢³ÂS%ĞĞ¢ Ğ¢2‹ÚÎhÚ.K‹§F÷&6‚åFVç6÷.[›nz{¾XªX‹hÈ~Zé®ŠëîZHpĞ¢2zîKùŞYÊX‰¾[»§FVç6÷.i{n[iKîX‹jÚ>zîy¨NŠëîZH~Kˆ®ûÈÎ˜şXXŞYî{ºŞz{¾Xª[È™H Ğ¢6Æ75ö6Æ—öVÖ&VFF–æw2ÒF÷&6‚æg&öÕöçV×’†6Æ75ö6Æ—öVÖ&VFF–æw5öç’çFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æfÆöC3"’ Ğ Ğ¢26†S¢³ÂS%ĞĞ Ğ¢22âš(NZHNyn‹é>XZ^y¨NŠúŞK˜j~zÛîY»àĞ¢÷&–v–æÅ÷6†RÒ6VÖçF–5öÆ&VÅöÖç6†R–b†6GG"‡6VÖçF–5öÆ&VÅöÖÂw6†Rr’VÇ6Rçæ'&’‡6VÖçF–5öÆ&VÅöÖ’ç6†PĞ¢ Ğ¢–b—6–ç7Fæ6R‡6VÖçF–5öÆ&VÅöÖÂF÷&6‚åFVç6÷"“ Ğ¢2zîKùŞYÊjÚ>zîy¨NŠëîZH~Kˆ Ğ¢6VÖçF–5öÆ&VÇ5÷FVç6÷"Ò6VÖçF–5öÆ&VÅöÖçFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æÆöærĞ¢VÇ6S Ğ¢2[fçV×‹ÚÎhÚ.K‹§FVç6÷.[›niKîX‹ŠëîZH~Kˆ Ğ¢6VÖçF–5öÆ&VÇ5÷FVç6÷"ÒF÷&6‚æg&öÕöçV×’‡6VÖçF–5öÆ&VÅöÖ’çFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æÆöærĞ¢2zîKùŞiŠò´‚ÂuÒ[Ú.x«`Ğ¢–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ææF–ÒÓÒ3 Ğ¢–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†U³ÒÓÒ Ğ¢6VÖçF–5öÆ&VÇ5÷FVç6÷"Ò6VÖçF–5öÆ&VÇ5÷FVç6÷"ç7VVW¦Rƒ’2³Â‚ÂuÒÓâ´‚ÂpĞ¢VÇ6S Ğ¢2Zh.iéÎiŠşZI®˜	®˜>ûÈÎXúşˆ;Ş™ÈŠhx›jè®ZHNynûÈÎ‹ù˜xÎX~ŠëîiŠşXÙ^˜	®˜>j~zÛàĞ¢&—6RfÇVTW'&÷"†b.KˆŞiJşhÈy¨NŠúŞK˜Y»î[Ú.x«c¢·6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†WÒÂiÉşiÉ²´‚ÂuÒh‰b³Â‚ÂuÒ"Ğ¢VÆ–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ææF–ÒÒ# Ğ¢&—6RfÇVTW'&÷"†b.KˆŞiJşhÈy¨NŠúŞK˜Y»î[Ú.x«c¢·6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†WÒÂiÉşiÉ²´‚ÂuÒh‰b³Â‚ÂuÒ"Ğ Ğ¢‚ÂrÒ6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†PĞ¢ Ğ¢2RâKÛşyJš¹{ª~{J.[É^yIşh‰´‚ÂrÂS%Òy¨N[XÎXZPĞ¢26VÖçF–5öÆ&VÇ5÷FVç6÷"iŠò´‚ÂuÒy¨N™[şi[NYè¾[Ê˜xşûÈÎXÎK‹®{¾XŠ¾{J.[ÉRƒÓ’Ğ¢26Æ75ö6Æ—öVÖ&VFF–æw2iŠò³ÂS%Òy¨N[Ê˜xğĞ¢ Ğ¢2[b´‚ÂuÒy¨Nj~zÛîY»î[^[›>K‹¢´‚¥uĞĞ¢fÆEöÆ&VÇ2Ò6VÖçF–5öÆ&VÇ5÷FVç6÷"çf–Wr‚Ó’26†S¢´‚¥uĞĞ¢2KÛşyJ[^[›>Yîy¨Nj~zÛî{J.[É^{¾XŠ¾[XÎXZ^ûÈÎ[é~X‹´‚¥rÂS%ĞĞ¢2F÷&6‚–æFW†–ærWFöÖF–6ÆÇ’†æFÆW2FWf–6RÆ6VÖVçB–b&÷F‚FVç6÷'2&RöâF†R6ÖRFWf–6PĞ¢fÆEöVÖ&VFF–æw2Ò6Æ75ö6Æ—öVÖ&VFF–æw5¶fÆEöÆ&VÇ5Ò26†S¢´‚¥rÂS%ĞĞ Ğ¢2[n[^[›>Yîy¨N[XÎXZ^˜xŞZY¹â´‚ÂrÂS%ĞĞ¢6Æ—öVÖ&VFF–æw5ó6BÒfÆEöVÖ&VFF–æw2çf–Wr„‚ÂrÂS"’26†S¢´‚ÂrÂS%ĞĞ¢ Ğ¢&WGW&â6Æ—öVÖ&VFF–æw5ó6@Ğ Ğ¢ Ğ Ğ Ğ¦FVb7&VFUö÷VæV'F†ÖöFF6WB†FFö6öæf–rÂG&–æ–æuö6öæf–sÔæöæR“ Ğ¢"" Ğ¢X‰¾[»¤÷VäV'F„Öi[hÚî™¸ny¨N[z^Xè.X{Şi[ Ğ¢ Ğ¢&w3 Ğ¢FFö6öæf–r†F–7B“¢i[hÚî˜XŞ{ÚàĞ¢G&–æ–æuö6öæf–r†F–7B“¢ŠêŞ{¸>˜XŞ{ÚàĞ¢ Ğ¢&WGW&ç3 Ğ¢÷VäV'F„Ö6öçG&öÄFF6WC¢i[hÚî™¸nZéîKè°Ğ¢"" Ğ¢FF6WBÒ÷VäV'F„Ö6öçG&öÄFF6WB†FFö6öæf–rÂG&–æ–æuö6öæf–rĞ¢FF6WBç&–çEöFF6WE÷7VÖÖ'’‚Ğ¢&WGW&âFF6W@Ğ Ğ Ğ¢2kX¾Šù^X{Şi[ Ğ¦FVbFW7Eö×VÇF•öföÆFW%öFF6WB†FFö6öæf–r“ Ğ¢"".kX¾Šù^ZI®ih~K»nZKi[hÚî™¸nXª‹ÛŞX©şˆ;Ò"" Ğ¢&–çB‚/	úz¢[ÈZx¾kX¾Šù^ZI®ih~K»nZKi[hÚî™¸bâââ"Ğ¢ Ğ¢G'“ Ğ¢FF6WBÒ÷VäV'F„Ö6öçG&öÄFF6WB†FFö6öæf–rĞ¢&–çB†b.)ÈRi[hÚî™¸nX‰¾[»®h‰X©şûÈÎXÈ^Y
²¶ÆVâ†FF6WB—ÒKŠ®j~iÊÂ"Ğ¢ Ğ¢2i‹îzK®ih~K»nZK{¹şŠêĞ¢FF6WBævWEöföÆFW%÷7FF—7F–72‚Ğ¢ Ğ¢2kX¾Šù^Xª‹ÛŞXzKŠ®j~iÊÀĞ¢&–çB‚%Æï	ùHÒkX¾Šù^j~iÊÎXª‹ÛÓ¢"Ğ¢f÷"’–â&ævR†Ö–âƒ2ÂÆVâ†FF6WB’’“ Ğ¢G'“ Ğ¢6×ÆRÒFF6WE¶•ĞĞ¢6×ÆUö–æfòÒFF6WBævWE÷6×ÆUö–æfò†’Ğ¢ Ğ¢&–çB†b%Æîj~iÊÂ¶—Ó¢"Ğ¢&–çB†b"”C¢·6×ÆUö–æfõ²v&6Uö–Bu×Ò"Ğ¢&–çB†b"ih~K»nZK“¢·6×ÆUö–æfõ²vföÆFW%öæÖRu×Ò"Ğ¢&–çB†b"Y»îX8şih~K»c¢·6×ÆUö–æfõ²v–ÖvUöf–ÆRu×Ò"Ğ¢&–çB†b"hêzih~K»c¢·6×ÆUö–æfõ²vÖ6µöf–ÆRu×Ò"Ğ¢&–çB†b"&ö×C¢·6×ÆU²w&ö×G2uÕ³£S×Òâââ"Ğ¢&–çB†b"Y»îX8ş[Ê˜xş[Ú.x«c¢·6×ÆU²v–ÖvW2uÒç6†WÒ"Ğ¢&–çB†b"hê~X‹nY»îX8ş[Ú.x«c¢·6×ÆU²v6öçG&öÅö–ÖvW2uÒç6†WÒ"Ğ¢&–çB†b"hêz[Ú.x«c¢·6×ÆU²vÖ6·2uÒç6†WÒ"Ğ¢&–çB†b"iŠşY
n‰™®h¹şi[hÚã¢·6×ÆUö–æfõ²v—5öGVÖ×’u×Ò"Ğ¢ Ğ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b.)ØÂXª‹ÛŞj~iÊÂ¶—ÒZK‹JS¢¶WÒ"Ğ¢ Ğ¢&–çB‚%Æî)ÈRi[hÚî™¸nkX¾Šù^ZèÎh‰"Ğ¢&WGW&âFF6W@Ğ¢ Ğ¢W†6WBW†6WF–öâ2S Ğ¢&–çB†b.)ØÂi[hÚî™¸nkX¾Šù^ZK‹JS¢¶WÒ"Ğ¢&WGW&âæöæPĞ¢ Ğ Ğ Ğ Ğ
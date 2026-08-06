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
from typing import List, Dict, Any,Optional, Union
from transformers import CLIPModel, CLIPProcessor
import torch.nn.functional as F
import time
class Flair_dataset(Dataset):
    """OpenEarthMapé¥æ„Ÿå›¾åƒControlNetæ•°æ®é›† - æ”¯æŒå¤šæ–‡ä»¶å¤¹ç»“æž„ï¼Œæ¯ä¸ªæ–‡ä»¶å¤¹å†…æœ‰imageså’Œmaskså­æ–‡ä»¶å¤¹"""
    def __init__(self, data_config, training_config=None):
        self.data_root = "/home/user/datasets/"
        self.clip_path = "/home/user/KnowChange/models/clip-vit-base-patch32"
        self.images_subdir = "aerial"
        self.masks_subdir = "labels"
        self.prompts_csv = data_config.get('prompts_csv', None)
        self.image_size = data_config.get('image_size', 1000)
        self.style = data_config.get('style', 'descriptive')
        self.color_rechange = data_config.get('color_rechange',False)
        self.use_precomputed_embeddings = data_config.get('use_precomputed_embeddings', True)
        self.classinfo = {
            0: {'name': 'background', 'color': [0, 0, 0], 'hex': '#000000'},  # èƒŒæ™¯ï¼Œä¿æŒä¸å˜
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
        self.class_descriptions = {
            0: 'background',           # èƒŒæ™¯
            1: 'building',             # å»ºç­‘ç‰©
            2: 'pervious surface',     # é€æ°´è¡¨é¢
            3: 'road',                 # é“è·¯
            4: 'bare soil',            # è£¸åœŸ
            5: 'water',                # æ°´ä½“
            6: 'coniferous trees',     # é’ˆå¶æ ‘
            7: 'deciduous trees',      # è½å¶æ ‘
            8: 'brushwood',            # çŒæœ¨ä¸›
            9: 'vineyard',             # è‘¡è„å›­
            10: 'grass',               # è‰åœ°
            11: 'agricultural vegetation',  # å†œä¸šæ¤è¢«
            12: 'plowed land',         # è€•åœ°
            13: 'swimming pool',       # æ¸¸æ³³æ± 
            14: 'snow',                # é›ª
            15: 'cut',                 # åˆ‡å‰²
            16: 'mixed',               # æ··åˆ
            17: 'lignous',             # æœ¨è´¨
            18: 'greenhouse',          # æ¸©å®¤
            19: 'other'                # å…¶ä»–
        }


        self.clip_embeddings_cache_dir = data_config.get('clip_embeddings_cache_dir', 
                                               "/home/user/datasets/")
        self.prompt_replacement_ratio = data_config.get('prompt_replacement_ratio', 0.0)
        self.CLASSES_NAME = np.array([
            'background',           # èƒŒæ™¯
            'building',             # å»ºç­‘ç‰©
            'pervious surface',     # é€æ°´è¡¨é¢
            'road',                 # é“è·¯
            'bare soil',            # è£¸åœŸ
            'water',                # æ°´ä½“
            'coniferous trees',     # é’ˆå¶æ ‘
            'deciduous trees',      # è½å¶æ ‘
            'brushwood',            # çŒæœ¨ä¸›
            'vineyard',             # è‘¡è„å›­
            'grass',                # è‰åœ°
            'agricultural vegetation',  # å†œä¸šæ¤è¢«
            'plowed land',          # è€•åœ°
            'swimming pool',        # æ¸¸æ³³æ± 
            'snow',                 # é›ª
            'cut',                  # åˆ‡å‰²
            'mixed',                # æ··åˆ
            'lignous',              # æœ¨è´¨
            'greenhouse',           # æ¸©å®¤
            'other'                 # å…¶ä»–
        ])

        self.class_prompts = {
            0: 'background or unclassified regions',
            1: 'building, house, structure, construction',
            2: 'pervious surface, permeable ground',
            3: 'road, street, pathway, pavement',
            4: 'bare soil, exposed earth, barren ground',
            5: 'water, river, lake, pond, stream',
            6: 'coniferous trees, evergreen forest',
            7: 'deciduous trees, leaf-shedding forest',
            8: 'brushwood, shrubbery, bushes',
            9: 'vineyard, grape plantation',
            10: 'grass, grassland, meadow',
            11: 'agricultural vegetation, farmland crops',
            12: 'plowed land, tilled soil',
            13: 'swimming pool, artificial water body',
            14: 'snow, snow-covered area',
            15: 'cut, cleared area',
            16: 'mixed, heterogeneous land use',
            17: 'lignous, woody vegetation',
            18: 'greenhouse, glasshouse',
            19: 'other, unspecified land cover'
        }
        self.clip_index_file_path =  "/home/user/datasets/class_clip_embeddings_flair.npy"
        self.pairing_mode = data_config.get('pairing_mode', 'filename')  # 'filename' æˆ– 'order'
        
        # å¦‚æžœæä¾›äº†CSVæ–‡ä»¶ï¼Œè¯»å–è‡ªå®šä¹‰prompts
        self.custom_prompts_dict = {}
        if self.prompts_csv and os.path.exists(self.prompts_csv):
            self._load_custom_prompts()
        
        # æ‰«ææ‰€æœ‰æ–‡ä»¶å¤¹å¹¶æŸ¥æ‰¾å›¾åƒå¯¹
        self.available_images = self._scan_all_folders()
        
        if len(self.available_images) == 0:
            print("è­¦å‘Š: æœªæ‰¾åˆ°åŒ¹é…çš„å›¾åƒå¯¹ï¼Œåˆ›å»ºè™šæ‹Ÿæ•°æ®é›†ç”¨äºŽæµ‹è¯•")
            self.available_images = self._create_dummy_dataset()
        
        print(f"Found {len(self.available_images)} valid image pairs across all folders")
        
        # è®¾ç½®å›¾åƒå˜æ¢
        self.transform = self._setup_transforms()
        
        # é¢„åˆ†æžæ‰€æœ‰MSKæ–‡ä»¶çš„ç±»åˆ«åˆ†å¸ƒï¼ˆå¯é€‰ï¼Œç”¨äºŽç»Ÿè®¡ï¼‰
        self.global_class_stats = self._analyze_global_class_distribution()
        
    def _scan_all_folders(self):
        """æ‰«ædatarootä¸‹çš„æ‰€æœ‰æ–‡ä»¶å¤¹ï¼ŒæŸ¥æ‰¾åŒ…å«imageså’Œmaskså­æ–‡ä»¶å¤¹çš„ç›®å½•ï¼Œå¹¶é€’å½’æŸ¥æ‰¾å…¶ä¸­çš„.tifæ–‡ä»¶è¿›è¡Œé…å¯¹"""
        allpairs = []
        
        if not os.path.exists(self.data_root):
            print(f"é”™è¯¯: æ•°æ®æ ¹ç›®å½•ä¸å­˜åœ¨: {self.data_root}")
            return []
        
        # èŽ·å–datarootä¸‹çš„æ‰€æœ‰å­ç›®å½•
        try:
            subdirs = [d for d in os.listdir(self.data_root) 
                    if os.path.isdir(os.path.join(self.data_root, d))]
            print(f"åœ¨ {self.data_root} ä¸­æ‰¾åˆ° {len(subdirs)} ä¸ªå­ç›®å½•")
        except Exception as e:
            print(f"è¯»å–æ ¹ç›®å½•æ—¶å‡ºé”™: {e}")
            return []
        
        # éåŽ†æ¯ä¸ªå­ç›®å½•
        for subdir in subdirs:
            subdirpath = os.path.join(self.data_root, subdir)
            imagespath = os.path.join(subdirpath, self.images_subdir)
            maskspath = os.path.join(subdirpath, self.masks_subdir)
            
            if not (os.path.exists(imagespath) and os.path.exists(maskspath)):
                print(f"è·³è¿‡ {subdir}: ç¼ºå°‘ {self.images_subdir} æˆ– {self.masks_subdir} å­æ–‡ä»¶å¤¹")
                continue
            
            print(f"\nå¤„ç†æ–‡ä»¶å¤¹: {subdir}")
            print(f"  Imagesè·¯å¾„: {imagespath}")
            print(f"  Masksè·¯å¾„: {maskspath}")
            
            # é€’å½’æŸ¥æ‰¾æ‰€æœ‰.tifæ–‡ä»¶
            image_files = self.findtiffilesrecursive(imagespath)
            mask_files = self.findtiffilesrecursive(maskspath)
            
            print(f"  æ‰¾åˆ° {len(image_files)} ä¸ªå›¾åƒæ–‡ä»¶å’Œ {len(mask_files)} ä¸ªæŽ©ç æ–‡ä»¶")
            
            # æ ¹æ®æ–‡ä»¶åä¸­çš„æ•°å­—éƒ¨åˆ†è¿›è¡Œé…å¯¹
            folderpairs = self.findpairsbynumber(image_files, mask_files)
            
            allpairs.extend(folderpairs)
            print(f"  åœ¨ {subdir} ä¸­æ‰¾åˆ° {len(folderpairs)} ä¸ªå›¾åƒå¯¹")

        return allpairs

    def findtiffilesrecursive(self, rootdir):
        """é€’å½’æŸ¥æ‰¾ç›®å½•åŠå…¶å­ç›®å½•ä¸­çš„æ‰€æœ‰.tifæ–‡ä»¶"""
        tiffiles = []
        for root, _, files in os.walk(rootdir):
            for file in files:
                if file.lower().endswith('.tif') or file.lower().endswith('.tiff'):
                    tiffiles.append(os.path.join(root, file))
        return tiffiles

    def findpairsbynumber(self, image_files, mask_files):
        """æ ¹æ®æ–‡ä»¶åä¸­çš„æ•°å­—éƒ¨åˆ†é…å¯¹å›¾åƒå’ŒæŽ©ç æ–‡ä»¶"""
        pairs = []
        
        # åˆ›å»ºæŽ©ç å­—å…¸ï¼Œé”®ä¸ºæ–‡ä»¶åä¸­çš„æ•°å­—éƒ¨åˆ†ï¼Œå€¼ä¸ºå®Œæ•´è·¯å¾„
        mask_dict = {}
        for mask_path in mask_files:
            filename = os.path.basename(mask_path)
            # æå–æ–‡ä»¶åä¸­çš„æ•°å­—éƒ¨åˆ†
            number = self.extractnumber(filename)
            if number is not None:
                mask_dict[number] = mask_path
        
        # ä¸ºæ¯ä¸ªå›¾åƒæ–‡ä»¶æŸ¥æ‰¾å¯¹åº”çš„æŽ©ç 
        for i, image_path in enumerate(image_files):
            filename = os.path.basename(image_path)
            # æå–æ–‡ä»¶åä¸­çš„æ•°å­—éƒ¨åˆ†
            number = self.extractnumber(filename)
            if number is not None and number in mask_dict:
                foldername = os.path.basename(os.path.dirname(image_path))
                baseid = f"{foldername}pair{number.zfill(6)}"
                pairs.append({
                'base_id': baseid,
                'folder_name': foldername,
                'image_file': os.path.basename(image_path),
                'mask_file': os.path.basename(mask_dict[number]),
                'images_path': os.path.dirname(image_path),
                'masks_path': os.path.dirname(mask_dict[number]),
                'is_dummy': False,
                'pairindex': i
                })
            else:
                print(f"è­¦å‘Š: æ‰¾ä¸åˆ°å›¾åƒ {filename} å¯¹åº”çš„æŽ©ç æ–‡ä»¶")
        return pairs

    def extractnumber(self, filename):
        """ä»Žæ–‡ä»¶åä¸­æå–æ•°å­—éƒ¨åˆ†"""
        import re
        # ä½¿ç”¨æ­£åˆ™è¡¨è¾¾å¼åŒ¹é…ä¸‹åˆ’çº¿åŽçš„æ•°å­—éƒ¨åˆ†
        match = re.search(r'_(\d+)', filename)
        if match:
            return match.group(1)
        return None


    
    def _create_dummy_dataset(self):
        """åˆ›å»ºè™šæ‹Ÿæ•°æ®é›†ç”¨äºŽæµ‹è¯•"""
        dummy_pairs = []
        for i in range(10):
            dummy_pairs.append({
                'base_id': f"dummy_{i:06d}",
                'folder_name': 'dummy_folder',
                'image_file': None,
                'mask_file': None,
                'images_path': None,
                'masks_path': None,
                'is_dummy': True
            })
        return dummy_pairs
    
    def _analyze_global_class_distribution(self):
        """åˆ†æžå…¨å±€ç±»åˆ«åˆ†å¸ƒï¼ˆå¯é€‰ï¼‰"""
        print("åˆ†æžå…¨å±€ç±»åˆ«åˆ†å¸ƒ...")
        global_stats = {i: 0 for i in range(1,10)}
        
        # åªåˆ†æžå‰å‡ ä¸ªæ–‡ä»¶ä»¥èŠ‚çœæ—¶é—´
        sample_size = min(10, len(self.available_images))
        
        for i, pair in enumerate(self.available_images[:sample_size]):
            if pair.get('is_dummy', False):
                continue
                
            try:
                mask_path = os.path.join(pair['masks_path'], pair['mask_file'])
                msk_array = self._load_msk_as_array(mask_path)
                
                if msk_array is not None:
                    unique, counts = np.unique(msk_array, return_counts=True)
                    for cls, count in zip(unique, counts):
                        if cls in global_stats:
                            global_stats[cls] += count
            except Exception as e:
                print(f"åˆ†æžæ–‡ä»¶ {pair['mask_file']} æ—¶å‡ºé”™: {e}")
                continue
        
        print("å…¨å±€ç±»åˆ«åˆ†å¸ƒåˆ†æžå®Œæˆ")
        return global_stats
    
    def _load_msk_as_array(self, msk_path):
        """åŠ è½½MSKæ–‡ä»¶ä¸ºnumpyæ•°ç»„"""
        try:
            if msk_path.lower().endswith(('.tif', '.tiff')):
                with Image.open(msk_path) as img:
                    msk_array = np.array(img)
                    if len(msk_array.shape) == 3:
                        msk_array = msk_array[:, :, 0]  # å–ç¬¬ä¸€ä¸ªé€šé“
            else:
                img = Image.open(msk_path)
                msk_array = np.array(img)
                if len(msk_array.shape) == 3:
                    msk_array = msk_array[:, :, 0]
            return msk_array
        except Exception as e:
            print(f"åŠ è½½MSKæ–‡ä»¶å¤±è´¥ {msk_path}: {e}")
            return None
    
    def analyze_msk_classes(self, msk_array):
        """åˆ†æžMSKå›¾åƒä¸­çš„ç±»åˆ«ä¿¡æ¯"""
        unique_classes = np.unique(msk_array)
        class_counts = Counter(msk_array.flatten())
        total_pixels = msk_array.size
        
        class_analysis = {
            'unique_classes': unique_classes.tolist(),
            'class_counts': dict(class_counts),
            'class_percentages': {},
            'dominant_classes': [],
            'present_class_names': []
        }
        
        # è®¡ç®—ç™¾åˆ†æ¯”å’Œæ”¶é›†ç±»åˆ«åç§°
        for cls i×ŽwêÚ$z{-®éÜj×÷6—F–öç2Ð¢6Æ75÷—†VÅö6÷VçG5¶6Æ75ö–Eö–çEÒÒ—†VÅö6÷Vç@Ð Ð¢–b—†VÅö6÷VçBâ Ð¢–b6Æ75ö–Eö–çB–â6VÆbæ6Æ75öVÖ&VFF–æw5ö66†S Ð¢6Æ75öVÖ&VFF–ærÒ6VÆbæ6Æ75öVÖ&VFF–æw5ö66†U¶6Æ75ö–Eö–çEÐÐ¢VÇ6S Ð¢6Æ75öVÖ&VFF–ærÒ6VÆbåö6ö×WFU÷6–ævÆUö6Æ75öVÖ&VFF–ær†6Æ75ö–Eö–çBÂFWf–6RÐ¢6VÆbæ6Æ75öVÖ&VFF–æw5ö66†U¶6Æ75ö–Eö–çEÒÒ6Æ75öVÖ&VFF–æpÐ Ð¢6Æ75÷÷6—F–öç5÷F÷&6‚ÒF÷&6‚æg&öÕöçV×’†6Æ75÷÷6—F–öç2’çFò†FWf–6RÐ¢6Æ—öVÖ&VFF–æw5¶6Æ75÷÷6—F–öç5÷F÷&6…ÒÒ6Æ75öVÖ&VFF–æpÐ Ð¢6Æ75öæÖRÒ6VÆbæ6Æ75ö–æfòævWB†6Æ75ö–Eö–çBÂ·Ò’ævWB‚væÖRrÂuVæ¶æ÷vârÐ¢&–çB†b"{¾XŠ²¶6Æ75ö–Eö–çGÒ‡¶6Æ75öæÖWÒ“¢·—†VÅö6÷VçGÒX8þ{J"Ð Ð¢&–çB†b.yIþh‰y¨D4Ä•[XÎXZ^[Ê˜xþ[Ú.x«c¢¶6Æ—öVÖ&VFF–æw2ç6†WÒ"Ð¢&–çB†b.[XÎXZ^Y	˜xþˆÈ>Y»C¢·¶6Æ—öVÖ&VFF–æw2æÖ–â‚“¢ãFgÒÂ¶6Æ—öVÖ&VFF–æw2æÖ‚‚“¢ãFgÕÒ"Ð Ð¢&WGW&â6Æ—öVÖ&VFF–æw2Â6Æ75÷—†VÅö6÷VçG0Ð¢ Ð Ð¢FVb÷&V6ö×WFUö6Æ75öVÖ&VFF–æw2‡6VÆbÂFWf–6SÒv7Rr“ Ð¢"" Ð¢š(NŠêzé~h˜iÈž{¾XŠ¾y¨D4Ä•ih~iÊÎ[XÎXZPÐ¢ Ð¢&w3 Ð¢FWf–6S¢Šêzé~ŠëîZHpÐ¢ Ð¢&WGW&ç3 Ð¢F–7C¢{¾XŠ´”NX‹4Ä•[XÎXZ^y¨NiŠ[@Ð¢"" Ð¢&–çB‚.š(NŠêzé~h˜iÈž{¾XŠ¾y¨D4Ä•[XÎXZRâââ"Ð¢6Æ75öVÖ&VFF–æw2Ò·ÐÐ¢f÷"6Æ75ö–BÂ6Æ75ö–æfò–â6VÆbæ6Æ75ö–æfòæ—FV×2‚“ Ð¢6Æ75öæÖRÒ6Æ75ö–æfõ²væÖRuÐÐ¢FW‡E÷f&–çG2Ò°Ð¢6Æ75öæÖRæÆ÷vW"‚’ÀÐ¢ÐÐ¢VÖ&VFF–æw2ÒµÐÐ¢v—F‚F÷&6‚ææõöw&B‚“ Ð¢f÷"FW‡B–âFW‡E÷f&–çG3 Ð¢G'“ Ð¢–çWG2Ò6VÆbæ6Æ—÷&ö6W76÷"‡FW‡CÕ·FW‡EÒÂ&WGW&å÷FVç6÷'3Ò'B"ÂFF–æsÕG'VRÂG'Væ6F–öãÕG'VRÐ¢–çWG2Ò¶³¢bçFò†FWf–6R’f÷"²Âb–â–çWG2æ—FV×2‚—ÐÐ¢FW‡EöfVGW&W2Ò6VÆbæ6Æ—öÖöFVÂævWE÷FW‡EöfVGW&W2‚¢¦–çWG2Ð¢FW‡EöfVGW&W2Òbææ÷&ÖÆ—¦R‡FW‡EöfVGW&W2ÂÓ"ÂF–ÓÓ’2Ã.[Ù.KˆXÉ`Ð¢VÖ&VFF–æw2æVæB‡FW‡EöfVGW&W2ç7VVW¦Rƒ’’2³S%ÐÐ¢W†6WBW†6WF–öâ2S Ð¢&–çB†b.Šêzé~{¾XŠ²¶6Æ75ö–GÒy¨Nih~iÊÂw·FW‡GÒr[XÎXZ^i{nX{®™I“¢¶WÒ"Ð¢6öçF–çVPÐ¢ Ð¢–bVÖ&VFF–æw3 Ð¢6Æ75öVÖ&VFF–æw5¶6Æ75ö–EÒÒVÖ&VFF–æw5³ÐÐ¢&–çB†b"{¾XŠ²¶6Æ75ö–GÒ‡¶6Æ75öæÖWÒ“¢[XÎXZ^Šêzé~h‰X©ò"Ð¢VÇ6S Ð¢6Æ75öVÖ&VFF–æw5¶6Æ75ö–EÒÒF÷&6‚ç¦W&÷2ƒS"ÂFWf–6SÖFWf–6RÐ¢&–çB†b"{¾XŠ²¶6Æ75ö–GÒ‡¶6Æ75öæÖWÒ“¢KÛþyJŽ™»nY	˜xþûÈŽŠêzé~ZK‹J^ûÈ’"Ð¢ Ð¢&–çB†b.š(NŠêzé~ZèÎh‰ûÈÎX[¶ÆVâ†6Æ75öVÖ&VFF–æw2—ÒKŠ®{¾XŠ¾[XÎXZR"Ð¢&WGW&â6Æ75öVÖ&VFF–æw0Ð¢FVbÆöE÷&V6ö×WFVEö6Æ—öVÖ&VFF–æw2‡6VÆbÂ6VÖçF–5÷F‚“ Ð¢"".jžhÚîŠúÞK˜žY»î‹zþ[èNXª‹ÛÞš(NŠêzé~y¨D4Ä•[XÎXZR"" Ð¢2ˆë~XùnŠúÞK˜žY»îih~K»nYÐÐ¢6VÖçF–5öf–ÆVæÖRÒ÷2çF‚æ&6VæÖR‡6VÖçF–5÷F‚Ð¢2&–çB‡6VÖçF–5öf–ÆVæÖRÐ¢2ièN˜
Zûž[©Ny¨Fç®ih~K»nYÐÐ¢ç¥öf–ÆVæÖRÒ6VÖçF–5öf–ÆVæÖRç&WÆ6R‚rçF–brÂræç¢r’ç&WÆ6R‚rçF–fbrÂræç¢rÐ¢ Ð¢2ièN˜
ç®ih~K»ny¨NZèÎi[N‹zþ[è@Ð¢ç¥÷F‚Ò÷2çF‚æ¦ö–â‡6VÆbæ6Æ—öVÖ&VFF–æw5ö66†UöF—"Âç¥öf–ÆVæÖRÐ¢2&–çB†b.[	ÞŠù^Xª‹ÛÞš(NŠêzé~y¨D4Ä•[XÎXZS¢¶ç¥÷F‡Ò"Ð¢2j8iú^ih~K»niŠþY
nZÙŽYÊ€Ð¢–bæ÷B÷2çF‚æW†—7G2†ç¥÷F‚“ Ð¢&–çB†b.ŠÚnY£¢iÊ®h›îX‹š(NŠêzé~y¨D4Ä•[XÎXZ^ih~K»c¢¶ç¥÷F‡Ò"Ð¢&WGW&âæöæPÐ¢ Ð¢2Xª‹ÛÖç®ih~K»`Ð¢FFÒçæÆöB†ç¥÷F‚Ð¢&WGW&â°Ð¢v6Æ—öVÖ&VFF–æw2s¢F÷&6‚æg&öÕöçV×’†FF²v6Æ—öVÖ&VFF–æw2uÒÐ¢ÐÐ¢ Ð¢FVb6ÆV%ö6Æ—öÖVÖ÷'’‡6VÆb“ Ð¢"" Ð¢kˆ^yd4Ä•jŠYè¾XÚyJŽy¨Ni‹îZÙŽY(ÎXh^ZÙ€Ð¢"" Ð¢&–çB‚/	ú{’[ÈZx¾kˆ^yd4Ä•jŠYè¾i‹îZÙ‚âââ"Ð¢ Ð¢2kˆ^yd4Ä•jŠYè°Ð¢–b†6GG"‡6VÆbÂv6Æ—öÖöFVÂr“ Ð¢G'“ Ð¢2[njŠYè¾z{¾X‹5PÐ¢6VÆbæ6Æ—öÖöFVÂæ7R‚Ð¢2XŠ™šNjŠYè¾[É^yJ€Ð¢FVÂ6VÆbæ6Æ—öÖöFVÀÐ¢&–çB‚")ÈR4Ä•jŠYè¾[{.kˆ^yb"Ð¢W†6WBW†6WF–öâ2S Ð¢&–çB†b")ªûˆòkˆ^yd4Ä•jŠYè¾i{nX{®™I“¢¶WÒ"Ð¢ Ð¢2kˆ^yd4Ä•ZHNynYš€Ð¢–b†6GG"‡6VÆbÂv6Æ—÷&ö6W76÷"r“ Ð¢G'“ Ð¢FVÂ6VÆbæ6Æ—÷&ö6W76÷ Ð¢&–çB‚")ÈR4Ä•ZHNynYšŽ[{.kˆ^yb"Ð¢W†6WBW†6WF–öâ2S Ð¢&–çB†b")ªûˆòkˆ^yd4Ä•ZHNynYšŽi{nX{®™I“¢¶WÒ"Ð¢ Ð¢2kˆ^yn{¾XŠ¾[XÎXZ^{É>ZÙ€Ð¢–b†6GG"‡6VÆbÂv6Æ75öVÖ&VFF–æw5ö66†Rr“ Ð¢G'“ Ð¢2[n{É>ZÙŽKŠÞy¨GFVç6÷.z{¾X‹5^[›nXŠ™š@Ð¢f÷"6Æ75ö–BÂVÖ&VFF–ær–â6VÆbæ6Æ75öVÖ&VFF–æw5ö66†Ræ—FV×2‚“ Ð¢–b—6–ç7Fæ6R†VÖ&VFF–ærÂF÷&6‚åFVç6÷"“ Ð¢VÖ&VFF–æræ7R‚Ð¢FVÂ6VÆbæ6Æ75öVÖ&VFF–æw5ö66†PÐ¢&–çB‚")ÈR{¾XŠ¾[XÎXZ^{É>ZÙŽ[{.kˆ^yb"Ð¢W†6WBW†6WF–öâ2S Ð¢&–çB†b")ªûˆòkˆ^yn{¾XŠ¾[XÎXZ^{É>ZÙŽi{nX{®™I“¢¶WÒ"Ð¢ Ð¢2[Ë®X‹nYè>YËîY¹îiK`Ð¢–×÷'Bv0Ð¢v2æ6öÆÆV7B‚Ð¢ Ð¢2kˆ^yd5TD{É>ZÙŽûÈŽZh.iéÎiÈ”5TDûÈÐ¢–bF÷&6‚æ7VFæ—5öf–Æ&ÆR‚“ Ð¢F÷&6‚æ7VFæV×G•ö66†R‚Ð¢&–çB‚")ÈR5TD{É>ZÙŽ[{.kˆ^yb"Ð¢ Ð¢&–çB‚/	øè’4Ä•jŠYè¾i‹îZÙŽkˆ^ynZèÎh‰ûÈ"Ð¢FVbvWDÖ6¶VDö&¦V7G2‡6VÆbÆÆ&VÇ2ÆÖ6²“ Ð¢g&WÒçæ&–æ6÷VçB‚†Æ&VÇ5³Ò¢Ö6²æ7G—R†–çB’’æfÆGFVâ‚’ÂÖ–æÆVæwFƒÓ’òÖ6²ç7VÒ‚Ð¢g&W³ÒÒ Ð¢6Æ76W2Ò6VÆbä4Ä54U5ôäÔU²†çææå÷FõöçVÒ†g&W“ã•ÐÐ¢&WGW&â"æB"æ¦ö–â†6Æ76W2Ð¢FVböVæ6öFUö6Æ75öFW67&—F–öç5÷v—F…ö6Æ—‡6VÆb“ Ð¢"" Ð¢KÛþyJ‚4Ä•Zûž{¾XŠ¾høþ‹û‹ù¾ŠÎ{ÉnzûÈÎ[›nKùÞZÙŽK‹¢æç’ih~K»n8 Ð¢[bv&6¶w&÷VæBrŽ{J.[ÉR’Y(Âv÷F†W"rŽ{J.[ÉR’’i‹î[ÈþŠëî{ÚîK‹®XZ‚Y	˜xþ8 Ð¢KˆÞ‹ù¾ŠÎ[Ù.KˆXÉnûÈÎKùÞhÈXéþZx²4Ä•‹é>X{®8 Ð¢‹é>X{®[Ú.x«c¢†çVÕö6Æ76W2ÂS"Ð¢"" Ð¢2Xª‹ÛÒ4Ä•jŠYè¾Y(ÎZHNynYš€Ð¢ÖöFVÂÒ4Ä•ÖöFVÂæg&öÕ÷&WG&–æVB‡6VÆbæ6Æ—÷F‚Ð¢&ö6W76÷"Ò4Ä•&ö6W76÷"æg&öÕ÷&WG&–æVB‡6VÆbæ6Æ—÷F‚Ð¢FWf–6RÒ&7VF"–bF÷&6‚æ7VFæ—5öf–Æ&ÆR‚’VÇ6R&7R Ð¢ÖöFVÂÒÖöFVÂçFò†FWf–6RÐ¢ÖöFVÂæWfÂ‚Ð Ð¢2Zé®K˜ž™ÈŠh{ÚîK‹¢Y	˜xþy¨N{¾XŠ¾{J.[ÉPÐ¢¦W&õö÷WEö–æF–6W2Ò³Â•Ò Ð Ð¢2âXxnZH~{Énz{¹>iéÎZëžYšŽûÈÎX‰ÞZx¾XÉnXZ‚yúž™‹R³#ÂS%ÐÐ¢çVÕö6Æ76W2ÒÆVâ‡6VÆbæ6Æ75öFW67&—F–öç2Ð¢f–æÅöVÖ&VFF–æw5öçÒçç¦W&÷2‚†çVÕö6Æ76W2ÂS"’ÂGG—SÖçæfÆöC3"Ð Ð¢2"âˆë~Xùn™ÈŠh{Énzy¨NiÈžiXŽ{¾XŠ¾{J.[É^ûÈŽhé.™šNˆ8ÎišòY(ÂX[nK¹bžûÈÐ¢fÆ–Eö–æF–6W2Ò¶’f÷"’–â&ævR†çVÕö6Æ76W2’–b’æ÷B–â¦W&õö÷WEö–æF–6W5ÐÐ¢fÆ–E÷FW‡G2Ò·6VÆbæ6Æ75öFW67&—F–öç5¶•Òf÷"’–âfÆ–Eö–æF–6W5ÐÐ Ð¢–bfÆ–E÷FW‡G3 Ð¢&–çB†b$Væ6öF–ærdÄ•"fÆ–B6Æ76W3¢·fÆ–E÷FW‡G7Ò"Ð¢22â{Énzih~iÊÀÐ¢–çWG2Ò&ö6W76÷"‡FW‡C×fÆ–E÷FW‡G2Â&WGW&å÷FVç6÷'3Ò'B"ÂFF–æsÕG'VR’çFò†FWf–6RÐ¢v—F‚F÷&6‚ææõöw&B‚“ Ð¢2y»Nhê^ˆë~XùnXéþZx¾x›ž[èûÈÎKˆÞ‹ù¾ŠÎ[Ù.KˆXÉ`Ð¢fÆ–EöVÖ&VFF–æw2ÒÖöFVÂævWE÷FW‡EöfVGW&W2‚¢¦–çWG2’26†S¢³‚ÂS%ÐÐ¢ Ð¢2Bâ[n{ÉnzYîy¨Nx›ž[èZ¾Y¹îZûž[©NKØÞ{ÚîûÈÃY(Â’{J.[É^ZHNKùÞhÈK‹¢ Ð¢fÆ–EöVÖ&VFF–æw5öçÒfÆ–EöVÖ&VFF–æw2æ7R‚’æçV×’‚Ð¢f÷"–G‚Â÷&–v–æÅö–G‚–âVçVÖW&FR‡fÆ–Eö–æF–6W2“ Ð¢f–æÅöVÖ&VFF–æw5öç¶÷&–v–æÅö–G…ÒÒfÆ–EöVÖ&VFF–æw5öç¶–G…ÐÐ Ð¢2h™>XÛzîŠêNKúhðÐ¢f÷"¥ö–G‚–â¦W&õö÷WEö–æF–6W3 Ð¢6Æ75öæÖRÒ6VÆbæ6Æ76–æfõ·¥ö–G…Õ²væÖRuÐÐ¢&–çB†b$6Æ72w¶6Æ75öæÖWÒr†–æFW‚·¥ö–G‡Ò’6WBFò¤U$òfV7F÷"â"Ð Ð¢2zîKùÞ‹é>X{®yºî[Ù^ZÙŽYÊ€Ð¢÷2æÖ¶VF—'2‡6VÆbæ6Æ—öVÖ&VFF–æw5ö66†UöF—"ÂW†—7Eöö³ÕG'VRÐ Ð¢2RâKùÞZÙŽK‹¢æç’ih~K»`Ð¢6fU÷F‚Ò÷2çF‚æ¦ö–â‡6VÆbæ6Æ—öVÖ&VFF–æw5ö66†UöF—"Â&6Æ75ö6Æ—öVÖ&VFF–æw5öfÆ—"æç’"Ð¢çç6fR‡6fU÷F‚Âf–æÅöVÖ&VFF–æw5öçÐ Ð¢&–çB†b%6fVB4Ä•FW‡BVÖ&VFF–æw2Fò·6fU÷F‡ÒÂ6†S¢¶f–æÅöVÖ&VFF–æw5öçç6†WÒ"Ð¢&WGW&âf–æÅöVÖ&VFF–æw5öç Ð¢FVböÖ–&U÷&WÆ6U÷&ö×B‡6VÆbÂ&ö×B“ Ð¢"" Ð¢jžhÚâ6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–òy¨Njh.xè~ûÈÎ[n‹é>XZ^y¨B&ö×Bi»þhÚ.K‹®z›®ZÙ~zÊnK‹.8 Ð Ð¢&w3 Ð¢&ö×B‡7G"“¢XéþZx¾y¨B&ö×BZÙ~zÊnK‹.8 Ð Ð¢&WGW&ç3 Ð¢7G#¢Xúþˆ;ÞŠ*¾i»þhÚ.Yîy¨B&ö×BZÙ~zÊnK‹.8 Ð¢"" Ð¢–b6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–òâãæB&æFöÒç&æFöÒ‚’Â6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–ó Ð¢2&–çB†b%&WÆ6–ær&ö×C¢w·&ö×GÒrv—F‚V×G’7G&–ær‡×·6VÆbç&ö×E÷&WÆ6VÖVçE÷&F–÷Ò’"’2Xúþ˜žûÉ®yJŽK¨î‹>ŠùPÐ¢&WGW&â""2h‰nˆ^XúþKº^‹ùNY¹îKˆKŠ®Y»®Zé®y¨NXÚKØÞzÊnûÈÎZh"#Å4TÔåD”5ôôäÅ“â Ð¢&WGW&â&ö×@Ð¢ Ð Ð¢FVbvVæW&FUö6Æ—öVÖ&VFF–æw5ög&öÕöÆ&VÇ2‡6VÆbÂ6VÖçF–5öÆ&VÅöÖ“ Ð¢"" Ð¢jžhÚîŠúÞK˜žj~zÛîY»îY(Îš(NŠêzé~y¨N{¾XŠ´4Ä•[XÎXZRÎyIþh‰jøþKŠ®X8þ{JKØÞ{Úîy¨D4Ä•[XÎXZ^8 Ð Ð¢&w3 Ð¢6VÖçF–5öÆ&VÅöÖ†çææF'&’÷"F÷&6‚åFVç6÷"“¢ Ð¢ŠúÞK˜žj~zÛîY»îûÈÎ[Ú.x«nK‹¢´‚ÂuÒh‰b³Â‚ÂuÞ8 Ð¢X8þ{JXÎ[©NYÊ‚³Â•ÒˆÈ>Y»NXh^ûÈÎZûž[©N{¾XŠ¾{J.[É^8 Ð Ð¢&WGW&ç3 Ð¢F÷&6‚åFVç6÷#¢4Ä•[XÎXZ^[Ê˜xþûÈÎ[Ú.x«nK‹¢´‚ÂrÂS%ÞûÈÎYÊŽKˆî‹é>XZ^y»ŽYÎy¨NŠëîZH~Kˆ®8 Ð¢"" Ð Ð¢2âzîZé®Šêzé~ŠëîZHpÐ¢–b—6–ç7Fæ6R‡6VÖçF–5öÆ&VÅöÖÂF÷&6‚åFVç6÷"“ Ð¢–çWEöFWf–6RÒ6VÖçF–5öÆ&VÅöÖæFWf–6PÐ¢VÇ6S Ð¢2Zh.iéÎ‹é>XZ^iŠòçV×’ÂZI®{«þzˆ¾KÛþyJ„5PÐ¢–çWEöFWf–6RÒF÷&6‚æFWf–6R‚&7R"Ð¢ Ð¢2"âXª‹ÛÞš(NŠêzé~y¨N{¾XŠ´4Ä•[XÎXZPÐ¢–bæ÷B÷2çF‚æW†—7G2‡6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‚“ Ð¢&—6Rf–ÆTæ÷Df÷VæDW'&÷"†b$4Ä•{¾XŠ¾[XÎXZ^ih~K»niÊ®h›îX‹¢·6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‡Ò"Ð Ð¢2Xª‹ÛÒ³ÂS%Òy¨FçV×ži[{¸@Ð¢6Æ75ö6Æ—öVÖ&VFF–æw5öçÒçæÆöB‡6VÆbæ6Æ—ö–æFW…öf–ÆU÷F‚’26†S¢³ÂS%ÐÐ¢ Ð¢2‹ÚÎhÚ.K‹§F÷&6‚åFVç6÷.[›nz{¾XªŽX‹hÈ~Zé®ŠëîZHpÐ¢2zîKùÞYÊŽX‰¾[»§FVç6÷.i{n[iKîX‹jÚ>zîy¨NŠëîZH~Kˆ®ûÈÎ˜þXXÞYî{ºÞz{¾XªŽ[È™H Ð¢6Æ75ö6Æ—öVÖ&VFF–æw2ÒF÷&6‚æg&öÕöçV×’†6Æ75ö6Æ—öVÖ&VFF–æw5öç’çFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æfÆöC3"’ Ð Ð¢26†S¢³ÂS%ÐÐ Ð¢22âš(NZHNyn‹é>XZ^y¨NŠúÞK˜žj~zÛîY»àÐ¢÷&–v–æÅ÷6†RÒ6VÖçF–5öÆ&VÅöÖç6†R–b†6GG"‡6VÖçF–5öÆ&VÅöÖÂw6†Rr’VÇ6Rçæ'&’‡6VÖçF–5öÆ&VÅöÖ’ç6†PÐ¢ Ð¢–b—6–ç7Fæ6R‡6VÖçF–5öÆ&VÅöÖÂF÷&6‚åFVç6÷"“ Ð¢2zîKùÞYÊŽjÚ>zîy¨NŠëîZH~Kˆ Ð¢6VÖçF–5öÆ&VÇ5÷FVç6÷"Ò6VÖçF–5öÆ&VÅöÖçFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æÆöærÐ¢VÇ6S Ð¢2[fçV×ž‹ÚÎhÚ.K‹§FVç6÷.[›niKîX‹ŠëîZH~Kˆ Ð¢6VÖçF–5öÆ&VÇ5÷FVç6÷"ÒF÷&6‚æg&öÕöçV×’‡6VÖçF–5öÆ&VÅöÖ’çFò†FWf–6SÖ–çWEöFWf–6RÂGG—S×F÷&6‚æÆöærÐ¢2zîKùÞiŠò´‚ÂuÒ[Ú.x«`Ð¢–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ææF–ÒÓÒ3 Ð¢–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†U³ÒÓÒ Ð¢6VÖçF–5öÆ&VÇ5÷FVç6÷"Ò6VÖçF–5öÆ&VÇ5÷FVç6÷"ç7VVW¦Rƒ’2³Â‚ÂuÒÓâ´‚ÂpÐ¢VÇ6S Ð¢2Zh.iéÎiŠþZI®˜	®˜>ûÈÎXúþˆ;Þ™ÈŠhx›žjè®ZHNynûÈÎ‹ùž˜xÎX~ŠëîiŠþXÙ^˜	®˜>j~zÛàÐ¢&—6RfÇVTW'&÷"†b.KˆÞiJþhÈy¨NŠúÞK˜žY»î[Ú.x«c¢·6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†WÒÂiÉþiÉ²´‚ÂuÒh‰b³Â‚ÂuÒ"Ð¢VÆ–b6VÖçF–5öÆ&VÇ5÷FVç6÷"ææF–ÒÒ# Ð¢&—6RfÇVTW'&÷"†b.KˆÞiJþhÈy¨NŠúÞK˜žY»î[Ú.x«c¢·6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†WÒÂiÉþiÉ²´‚ÂuÒh‰b³Â‚ÂuÒ"Ð Ð¢‚ÂrÒ6VÖçF–5öÆ&VÇ5÷FVç6÷"ç6†PÐ¢ Ð¢2RâKÛþyJŽš¹Ž{ª~{J.[É^yIþh‰´‚ÂrÂS%Òy¨N[XÎXZPÐ¢26VÖçF–5öÆ&VÇ5÷FVç6÷"iŠò´‚ÂuÒy¨N™[þi[NYè¾[Ê˜xþûÈÎXÎK‹®{¾XŠ¾{J.[ÉRƒÓ’Ð¢26Æ75ö6Æ—öVÖ&VFF–æw2iŠò³ÂS%Òy¨N[Ê˜xðÐ¢ Ð¢2[b´‚ÂuÒy¨Nj~zÛîY»î[^[›>K‹¢´‚¥uÐÐ¢fÆEöÆ&VÇ2Ò6VÖçF–5öÆ&VÇ5÷FVç6÷"çf–Wr‚Ó’26†S¢´‚¥uÐÐ¢2KÛþyJŽ[^[›>Yîy¨Nj~zÛî{J.[É^{¾XŠ¾[XÎXZ^ûÈÎ[é~X‹´‚¥rÂS%ÐÐ¢2F÷&6‚–æFW†–ærWFöÖF–6ÆÇ’†æFÆW2FWf–6RÆ6VÖVçB–b&÷F‚FVç6÷'2&RöâF†R6ÖRFWf–6PÐ¢fÆEöVÖ&VFF–æw2Ò6Æ75ö6Æ—öVÖ&VFF–æw5¶fÆEöÆ&VÇ5Ò26†S¢´‚¥rÂS%ÐÐ Ð¢2[n[^[›>Yîy¨N[XÎXZ^˜xÞZY¹â´‚ÂrÂS%ÐÐ¢6Æ—öVÖ&VFF–æw5ó6BÒfÆEöVÖ&VFF–æw2çf–Wr„‚ÂrÂS"’26†S¢´‚ÂrÂS%ÐÐ¢ Ð¢&WGW&â6Æ—öVÖ&VFF–æw5ó6@Ð Ð Ð¦FVb7&VFUö÷VæV'F†ÖöFF6WB†FFö6öæf–rÂG&–æ–æuö6öæf–sÔæöæR“ Ð¢"" Ð¢X‰¾[»¤÷VäV'F„Öi[hÚî™¸ny¨N[z^Xè.X{Þi[ Ð¢ Ð¢&w3 Ð¢FFö6öæf–r†F–7B“¢i[hÚî˜XÞ{ÚàÐ¢G&–æ–æuö6öæf–r†F–7B“¢ŠêÞ{¸>˜XÞ{ÚàÐ¢ Ð¢&WGW&ç3 Ð¢÷VäV'F„Ö6öçG&öÄFF6WC¢i[hÚî™¸nZéîKè°Ð¢"" Ð¢FF6WBÒ÷VäV'F„Ö6öçG&öÄFF6WB†FFö6öæf–rÂG&–æ–æuö6öæf–rÐ¢FF6WBç&–çEöFF6WE÷7VÖÖ'’‚Ð¢&WGW&âFF6W@Ð Ð Ð¢2kX¾Šù^X{Þi[ Ð¦FVbFW7Eö×VÇF•öföÆFW%öFF6WB†FFö6öæf–r“ Ð¢"".kX¾Šù^ZI®ih~K»nZKži[hÚî™¸nXª‹ÛÞX©þˆ;Ò"" Ð¢&–çB‚/	úz¢[ÈZx¾kX¾Šù^ZI®ih~K»nZKži[hÚî™¸bâââ"Ð¢ Ð¢G'“ Ð¢FF6WBÒ÷VäV'F„Ö6öçG&öÄFF6WB†FFö6öæf–rÐ¢&–çB†b.)ÈRi[hÚî™¸nX‰¾[»®h‰X©þûÈÎXÈ^Y
²¶ÆVâ†FF6WB—ÒKŠ®j~iÊÂ"Ð¢ Ð¢2i‹îzK®ih~K»nZKž{¹þŠêÐ¢FF6WBævWEöföÆFW%÷7FF—7F–72‚Ð¢ Ð¢2kX¾Šù^Xª‹ÛÞXzKŠ®j~iÊÀÐ¢&–çB‚%Æï	ùHÒkX¾Šù^j~iÊÎXª‹ÛÓ¢"Ð¢f÷"’–â&ævR†Ö–âƒ2ÂÆVâ†FF6WB’’“ Ð¢G'“ Ð¢6×ÆRÒFF6WE¶•ÐÐ¢6×ÆUö–æfòÒFF6WBævWE÷6×ÆUö–æfò†’Ð¢ Ð¢&–çB†b%Æîj~iÊÂ¶—Ó¢"Ð¢&–çB†b"”C¢·6×ÆUö–æfõ²v&6Uö–Bu×Ò"Ð¢&–çB†b"ih~K»nZK“¢·6×ÆUö–æfõ²vföÆFW%öæÖRu×Ò"Ð¢&–çB†b"Y»îX8þih~K»c¢·6×ÆUö–æfõ²v–ÖvUöf–ÆRu×Ò"Ð¢&–çB†b"hêžzih~K»c¢·6×ÆUö–æfõ²vÖ6µöf–ÆRu×Ò"Ð¢&–çB†b"&ö×C¢·6×ÆU²w&ö×G2uÕ³£S×Òâââ"Ð¢&–çB†b"Y»îX8þ[Ê˜xþ[Ú.x«c¢·6×ÆU²v–ÖvW2uÒç6†WÒ"Ð¢&–çB†b"hê~X‹nY»îX8þ[Ú.x«c¢·6×ÆU²v6öçG&öÅö–ÖvW2uÒç6†WÒ"Ð¢&–çB†b"hêžz[Ú.x«c¢·6×ÆU²vÖ6·2uÒç6†WÒ"Ð¢&–çB†b"iŠþY
n‰™®h¹þi[hÚã¢·6×ÆUö–æfõ²v—5öGVÖ×’u×Ò"Ð¢ Ð¢W†6WBW†6WF–öâ2S Ð¢&–çB†b.)ØÂXª‹ÛÞj~iÊÂ¶—ÒZK‹JS¢¶WÒ"Ð¢ Ð¢&–çB‚%Æî)ÈRi[hÚî™¸nkX¾Šù^ZèÎh‰"Ð¢&WGW&âFF6W@Ð¢ Ð¢W†6WBW†6WF–öâ2S Ð¢&–çB†b.)ØÂi[hÚî™¸nkX¾Šù^ZK‹JS¢¶WÒ"Ð¢&WGW&âæöæPÐ¢ Ð Ð Ð Ð
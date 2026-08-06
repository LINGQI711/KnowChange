import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Union, List, Optional, Dict, Any, Callable, Tuple
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tqdm import tqdm
try:
    from .MaskgetPipeline import MaskgetPipeline
    from .ScoreGetpipeline import ScoreGetPipeline
except:
    from models import MaskgetPipeline
    from models import ScoreGetPipeline
from scripts import process_single_image_geographic_targeted,generate_dynamic_replacement_specs,convert_openearthmap_to_flair_semantic,process_single_image_custom_pipeline,save_results,create_experiment_results_report,save_classification_legend,class_names_openearthmap,extract_class_mask_numpy,replace_area_by_mask,create_multiple_targeted_semantic_masks
from transformers import CLIPTextModel, CLIPTokenizer
from scripts import create_random_square_mask_and_replace
from scripts import visualize_changes_on_generated_image
from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler,StableDiffusionControlNetPipeline
from diffusers.image_processor import VaeImageProcessor
from diffusers.utils.torch_utils import randn_tensor
from diffusers import ControlTextNetModel,CLIPTextControlNetConditioningEmbedding
import rasterio.mask
from utils import flair 
import rasterio
import glob
from transformers import CLIPModel, CLIPProcessor
from data import OpenEarthMapControlDataset,Flair_dataset,Vaihingen_dataset
from scripts import prepare_pipeline_inputs
from pathlib import Path
from config import load_config
from utils import openearthmap
from data import OpenEarthMapControlDataset
import cv2
import matplotlib.pyplot as plt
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
vaihingen_colors = {
    0: '#ffffff',  # ImSurf     - ç™½è‰²
    1: '#0000ff',  # Building   - è“è‰²
    2: '#00ffff',  # LowVeg     - é’è‰²
    3: '#00ff00',  # Tree       - ç»¿è‰²
    4: '#ffcc00',  # Car        - æ©™é»„è‰²
    5: '#ff0000'   # Clutter    - çº¢è‰²
}
def round_to_multiple_of_8(value):
    return round(value / 8) * 8


class CustomDualEncoderInpaintPipeline:
    """
    ðŸŽ¨ åŸºäºŽControlTextNetModelçš„åŒç¼–ç å™¨å›¾åƒä¿®å¤Pipeline

    æž¶æž„ï¼š
    - ðŸŽ¨ é£Žæ ¼ç¼–ç å™¨ï¼šHySCDG_Inpainting -> encoder_hidden_states
    - ðŸ“‚ ç±»åˆ«ç¼–ç å™¨ï¼šCLIPTextControlNetConditioningEmbedding -> spatial_features
    - ðŸ”§ è‡ªå®šä¹‰ControlNetï¼šControlTextNetModel
    """
    
    def __init__(
        self,
        # ðŸŽ¨ æ ¸å¿ƒç»„ä»¶
        vae: AutoencoderKL,
        unet: UNet2DConditionModel,
        scheduler: DDIMScheduler,
        
        # ðŸŽ¨ é£Žæ ¼ç¼–ç å™¨ (HySCDG_Inpainting)
        style_text_encoder: CLIPTextModel,
        style_tokenizer: CLIPTokenizer,
        
        # ðŸ“‚ ç±»åˆ«ç¼–ç å™¨ (CLIPTextControlNetConditioningEmbedding)
        category_encoder: CLIPTextControlNetConditioningEmbedding,
        
        # ðŸ”§ è‡ªå®šä¹‰ControlNet
        controlnet: ControlTextNetModel,
        
        # âš™ï¸ é…ç½®
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        maskgetpipeline: MaskgetPipeline = None,
        class_info = None
    ):
        """åˆå§‹åŒ–Pipeline"""
        
        self.device = device
        self.torch_dtype = torch_dtype
        self.maskgetPipeline = maskgetpipeline
        # ðŸŽ¨ æ³¨å†Œæ ¸å¿ƒç»„ä»¶
        self.vae = vae.to(device, dtype=torch_dtype)
        self.unet = unet.to(device, dtype=torch_dtype)
        self.scheduler = scheduler
        self.clip_path = "/home/user/KnowChange/models/clip-vit-base-patch32"
        # ðŸŽ¨ æ³¨å†Œé£Žæ ¼ç¼–ç å™¨
        self.style_text_encoder = style_text_encoder.to(device, dtype=torch_dtype)
        self.style_tokenizer = style_tokenizer
        self.category_encoder = category_encoder.to(device, dtype=torch_dtype)
        self.controlnet = controlnet.to(device, dtype=torch_dtype)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.mask_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor,
            do_normalize=False,
            do_binarize=True,
            do_convert_grayscale=True
        )
        model = CLIPModel.from_pretrained(self.clip_path)
        processor = CLIPProcessor.from_pretrained(self.clip_path)
        model = model.to(self.device)
        self.clip_model = model
        self.clip_processor = processor
        self.class_info_openearthmap = {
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
        self.class_info_vaihingen = {
            0: {'name': 'impermeable surface',     'color': [255, 255, 255], 'hex': '#FFFFFF'},  # ç™½è‰²
            1: {'name': 'building',   'color': [0, 0, 255],     'hex': '#0000FF'},  # è“è‰²
            2: {'name': 'low vegetation, grass, shrub, lawn',     'color': [0, 255, 255],   'hex': '#00FFFF'},  # é’è‰²
            3: {'name': 'tree',       'color': [0, 255, 0],     'hex': '#00FF00'},  # ç»¿è‰²
            4: {'name': 'car, vehicle, automobile, parking',        'color': [255, 204, 0],   'hex': '#FFCC00'},  # æ©™é»„
            5: {'name': 'clutter',    'color': [255, 0, 0],     'hex': '#FF0000'}   # çº¢è‰²
        }
        self.class_info = class_info
        print("âœ… åŸºäºŽControlTextNetModelçš„åŒç¼–ç å™¨Pipelineåˆå§‹åŒ–å®Œæˆ")

    def encode_style_prompt(
        self,
        style_prompts: Union[str, List[str]],
        negative_style_prompts: Optional[Union[str, List[str]]] = None,
        do_classifier_free_guidance: bool = False,
    ) -> torch.Tensor:
        """ðŸŽ¨ ç¼–ç é£Žæ ¼æç¤º -> encoder_hidden_states"""
        
        # å¤„ç†æ‰¹æ¬¡å¤§å°
        if isinstance(style_prompts, str):
            batch_size = 1
            style_prompts = [style_prompts]
        else:
            batch_size = len(style_prompts)
        
        # ðŸŽ¨ ç¼–ç æ­£é¢é£Žæ ¼æç¤º
        style_tokens = self.style_tokenizer(
            style_prompts,
            padding="max_length",
            max_length=77,  # æ ‡å‡†CLIPé•¿åº¦
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            encoder_hidden_states = self.style_text_encoder(
                style_tokens.input_ids
            ).last_hidden_state  
        if do_classifier_free_guidance:
            if negative_style_prompts is None:
                negative_style_prompts = [""] * batch_size
            elif isinstance(negative_style_prompts, str):
                negative_style_prompts = [negative_style_prompts]
            
            neg_style_tokens = self.style_tokenizer(
                negative_style_prompts,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                negative_encoder_hidden_states = self.style_text_encoder(
                    neg_style_tokens.input_ids
                ).last_hidden_state
            
            encoder_hidden_states = torch.cat([
                negative_encoder_hidden_states, 
                encoder_hidden_states
            ])
        
        return encoder_hidden_states

    def encode_category_features(
        self,
        category_features: Union[torch.Tensor, np.ndarray, str],
        do_classifier_free_guidance: bool = False,
    ) -> torch.Tensor:
        """ðŸ“‚ ç¼–ç ç±»åˆ«ç‰¹å¾ -> spatial_features
        
        Args:
            category_features: å¯ä»¥æ˜¯:
                - torch.Tensor: [H, W, 512] æˆ– [B, H, W, 512]
                - np.ndarray: [H, W, 512] æˆ– [B, H, W, 512]
                - str: .npz æ–‡ä»¶è·¯å¾„
        """
        # ðŸ”§ å¤„ç†ä¸åŒè¾“å…¥ç±»åž‹
        if isinstance(category_features, str):
            # ä»Ž .npz æ–‡ä»¶åŠ è½½
            print(f"ðŸ“‚ ä»Ž .npz æ–‡ä»¶åŠ è½½ç±»åˆ«ç‰¹å¾: {category_features}")
            category_features = self.category_encoder.load_from_npz(category_features)
        elif isinstance(category_features, np.ndarray):
            # numpy æ•°ç»„è½¬æ¢ä¸º tensor
            category_features = torch.from_numpy(category_features).float()
        elif isinstance(category_features, torch.Tensor):
            # å·²ç»æ˜¯ tensorï¼Œç›´æŽ¥ä½¿ç”¨
            pass
        else:
            raise TypeError(f"ä¸æ”¯æŒçš„ç±»åˆ«ç‰¹å¾ç±»åž‹: {type(category_features)}")

        category_features = category_features.to(device=self.device, dtype=self.torch_dtype)
        return category_features
    

    def prepare_image_latents(
            self,
            image: Union[Image.Image, torch.Tensor, List],
            height: int,
            width: int,
            generator: Optional[torch.Generator] = None,
        ) -> torch.Tensor:
        
        print(f"ðŸ” è¾“å…¥å›¾åƒç±»åž‹: {type(image)}")
        
        # ðŸ”§ å¤„ç†åˆ—è¡¨è¾“å…¥
        if isinstance(image, list):
            print(f"   å›¾åƒæ˜¯åˆ—è¡¨ï¼Œé•¿åº¦: {len(image)}")
            if len(image) > 0:
                image = image[0]
                print(f"   å–ç¬¬ä¸€ä¸ªå›¾åƒå…ƒç´ ç±»åž‹: {type(image)}")
            else:
                raise ValueError("å›¾åƒåˆ—è¡¨ä¸ºç©º")
        
        if isinstance(image, Image.Image):
            # ðŸ”§ å…³é”®ä¿®å¤ï¼šç¡®ä¿å›¾åƒé¢„å¤„ç†æ­£ç¡®
            print(f"   PILå›¾åƒå°ºå¯¸: {image.size}, æ¨¡å¼: {image.mode}")
            processed_image = self.image_processor.preprocess(
                image, 
                height=height, 
                width=width,
                resize_mode='default'
            )
            if isinstance(processed_image, list):
                image = processed_image[0]
            else:
                image = processed_image   
            print(f"   é¢„å¤„ç†åŽå›¾åƒç±»åž‹: {type(image)}")
            print(f"   é¢„å¤„ç†åŽå›¾åƒå½¢çŠ¶: {image.shape}")
            print(f"   é¢„å¤„ç†åŽæ•°å€¼èŒƒå›´: [{image.min():.4f}, {image.max():.4f}]")

            # ðŸ”§ ç¡®ä¿å›¾åƒåœ¨æ­£ç¡®çš„èŒƒå›´å†… [-1, 1]
            if image.max() > 1.1 or image.min() < -1.1:
                print("âš ï¸ å›¾åƒèŒƒå›´å¼‚å¸¸ï¼Œè¿›è¡Œä¿®æ­£...")
                if image.max() > 1.0:
                    # å¦‚æžœåœ¨[0,1]èŒƒå›´ï¼Œè½¬æ¢åˆ°[-1,1]
                    if image.min() >= 0:
                        image = image * 2.0 - 1.0
                    else:
                        # å¦‚æžœè¶…å‡ºèŒƒå›´ï¼Œè¿›è¡Œclip
                        image = torch.clamp(image, -1.0, 1.0)
                print(f"   ä¿®æ­£åŽæ•°å€¼èŒƒå›´: [{image.min():.4f}, {image.max():.4f}]")        
        elif isinstance(image, torch.Tensor):
            print(f"   å›¾åƒå¼ é‡å½¢çŠ¶: {image.shape}")
            print(f"   åŽŸå§‹æ•°å€¼èŒƒå›´: [{image.min():.4f}, {image.max():.4f}]")
            
            if image.dim() == 3:
                image = image.unsqueeze(0)
                print(f"   å›¾åƒæ‰©å±•åŽå½¢çŠ¶: {image.shape}")
            if image.max() > 1.1 or image.min() < -1.1:
                print("âš ï¸ å¼ é‡èŒƒå›´å¼‚å¸¸ï¼Œè¿›è¡Œä¿®æ­£...")
                if image.max() <= 1.0 and image.min() >= 0.0:
                    # [0,1] -> [-1,1]
                    image = image * 2.0 - 1.0
                else:
                    # ç›´æŽ¥clipåˆ°[-1,1]
                    image = torch.clamp(image, -1.0, 1.0)
                print(f"   ä¿®æ­£åŽæ•°å€¼èŒƒå›´: [{image.min():.4f}, {image.max():.4f}]")
            
            image = image.to(device=self.device, dtype=self.torch_dtype)
        else:
            raise TypeError(f"å›¾åƒç±»åž‹ä¸æ”¯æŒ: {type(image)}")

        # ðŸ”§ VAEç¼–ç  - å…³é”®ä¿®å¤
        with torch.no_grad():
            print("ðŸ”„ VAEç¼–ç ä¸­...")
            print(f"   ç¼–ç å‰å›¾åƒèŒƒå›´: [{image.min():.4f}, {image.max():.4f}]")
            
            encoder_output = self.vae.encode(image)
            image_latents = self.retrieve_latents(
                encoder_output, 
                generator=generator, 
                sample_mode="sample"  # ðŸ”§ ä½¿ç”¨sampleè€Œä¸æ˜¯modeå‡å°‘ç¡®å®šæ€§
            )
            
            # ðŸ”§ å…³é”®ä¿®å¤ï¼šæ­£ç¡®åº”ç”¨scaling factor
            scaling_factor = getattr(self.vae.config, 'scaling_factor', 0.18215)
            image_latents = image_latents * scaling_factor  # æ³¨æ„è¿™é‡Œæ˜¯ä¹˜æ³•ï¼Œä¸æ˜¯é™¤æ³•
            
            print(f"   ç¼–ç åŽlatentså½¢çŠ¶: {image_latents.shape}")
            print(f"   ç¼–ç åŽlatentsèŒƒå›´: [{image_latents.min():.4f}, {image_latents.max():.4f}]")
            print(f"   ä½¿ç”¨çš„scaling_factor: {scaling_factor}")
        
        return image_latents


    def prepare_mask_latents(
        self,
        mask: Union[torch.Tensor, List, np.ndarray],  # æ·»åŠ numpyæ•°ç»„æ”¯æŒ
        image: Union[torch.Tensor, List, np.ndarray],  # æ·»åŠ numpyæ•°ç»„æ”¯æŒ
        height: int,
        width: int,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """ðŸŽ­ å‡†å¤‡é®ç½©æ½œåœ¨å˜é‡ - å¤„ç†é¢„å¤„ç†è¿‡çš„å¼ é‡ã€åˆ—è¡¨æˆ–numpyæ•°ç»„"""
        
        print(f"ðŸ” ç›®æ ‡ç”Ÿæˆå°ºå¯¸: {height}x{width}")
        print(f"ðŸ” è¾“å…¥maskç±»åž‹: {type(mask)}")
        print(f"ðŸ” è¾“å…¥imageç±»åž‹: {type(image)}")
        
        # ðŸ”§ å¤„ç†åˆ—è¡¨è¾“å…¥
        if isinstance(mask, list):
            print(f"   maskæ˜¯åˆ—è¡¨ï¼Œé•¿åº¦: {len(mask)}")
            if len(mask) > 0:
                mask = mask[0]  # å–ç¬¬ä¸€ä¸ªå…ƒç´ 
                print(f"   å–maskåˆ—è¡¨ç¬¬ä¸€ä¸ªå…ƒç´ ï¼Œç±»åž‹: {type(mask)}")
            else:
       ÛO{öÚ$z{-®éÜj×B"ÂFF–æsÕG'VRÂG'Væ6F–öãÕG'VRÐ¢–çWG2Ò¶³¢bçFò†FWf–6R’f÷"²Âb–â–çWG2æ—FV×2‚—ÐÐ¢FW‡EöfVGW&W2Ò6VÆbæ6Æ—öÖöFVÂævWE÷FW‡EöfVGW&W2‚¢¦–çWG2Ð¢FW‡EöfVGW&W2Òbææ÷&ÖÆ—¦R‡FW‡EöfVGW&W2ÂÓ"ÂF–ÓÓÐ¢ÇWE¶6Æ75ö–EÒÒFW‡EöfVGW&W2ç7VVW¦RƒÐ¢&WGW&âÇW@Ð Ð¢2âK‹®k©i[hÚî™¸nY(Îyºîj~i[hÚî™¸nˆë~Xùn[XÎXZ^iú^h›îŠ€Ð¢6÷W&6UöVÖ&VFF–æuöÇWBÒvWEö6Æ75öVÖ&VFF–æw5öÇWB‡6÷W&6UöFF6WBÐ¢F&vWEöVÖ&VFF–æuöÇWBÒvWEö6Æ75öVÖ&VFF–æw5öÇWB‡F&vWEöFF6WBÐ¢&–çB‡6÷W&6UöVÖ&VFF–æuöÇWBç6†RÐ¢&–çB†b%Væ—VRfÇVW2–âÖ6µ÷FVç6÷#¢·F÷&6‚çVæ—VR†Ö6µ÷FVç6÷"—Ò"Ð¢2"âyIþh‰Yû®z[XÎXZ^Y»àÐ¢2šinXXŽûÈÎjžhÚîXéþZx¾ŠúÞK˜žY»îY(Îk©i[hÚî™¸ny¨DÅUNûÈÎX‰¾[»®ZèÎi[Ny¨N[XÎXZ^x›ž[èY»àÐ¢f–æÅöVÖ&VFF–æuöÖÒ6÷W&6UöVÖ&VFF–æuöÇWE¶÷&–v–æÅö–G5ÐÐ¢&–çB†f–æÅöVÖ&VFF–æuöÖç6†RÐ¢2hùXùnX{®YÊŽhêžzXË®YùþXh^ûÈÎ™ÈŠhŠ*¾i»þhÚ.h‰y¨Nik{¾XŠ´”@Ð¢&WÆ6VÖVçEö–G5ö–åöÖ6²Ò&WÆ6VEö–G5¶Ö6µ÷FVç6÷%ÐÐ¢çVÕöVÆVÖVçG5÷Fõ÷&WÆ6RÒÖ6µ÷FVç6÷"ç7VÒ‚’æ—FVÒ‚Ð¢&–çB†b#âçVÖ&W"öb—†VÇ2Fò&WÆ6R…G'VRfÇVW2–âÖ6²“¢¶çVÕöVÆVÖVçG5÷Fõ÷&WÆ6WÒ"Ð¢&–çB†b#"â6†Röb6VÆV7FVB&WÆ6VÖVçB”G3¢·&WÆ6VÖVçEö–G5ö–åöÖ6²ç6†WÒ"Ð¢2KÛþyJŽyºîj~i[hÚî™¸ny¨DÅUNûÈÎiú^h›î‹ùžK©¾ik{¾XŠ´”NZûž[©Ny¨N[XÎXZ^Y	˜xðÐ¢&WÆ6VÖVçEöVÖ&VFF–æw2ÒF&vWEöVÖ&VFF–æuöÇWE·&WÆ6VÖVçEö–G5ö–åöÖ6µÐÐ Ð¢2[nŠêzé~X{®y¨Nik[XÎXZ^Y	˜xþûÈÎy»Nhê^‹X¾XÎX‹iÈ{¸Žx›ž[èY»îKŠÞŠ*¾hêžzj~Šëy¨NKØÞ{ÚàÐ¢f–æÅöVÖ&VFF–æuöÖ¶Ö6µ÷FVç6÷%ÒÒ&WÆ6VÖVçEöVÖ&VFF–æw0Ð¢&–çB‚.˜xÞièN{¹>iÙò"Ð¢&WGW&âf–æÅöVÖ&VFF–æuöÖ Ð Ð¢FVb6öçfW'E÷Fõö6öÆ÷%ö'•ö6Æ75ö–æfò‡6VÆbÆ'%ó&C¢çææF'&’Â6Æ75ö–æfó¢F–7B’ÓâçææF'&“ Ð¢"" Ð¢[c$Nj~zÛîi[{¸NjžhÚîhùKé¾y¨B6Æ75ö–æfòZÙ~X[Ž‹ÚÎhÚ.K‹£4B$t.[Úžˆ›.i[{¸N8 Ð¢ Ð¢&w3 Ð¢'%ó&C¢$Nj~zÛîi[{¸B„‚ÂržûÈÎX[nXÎKº>ŠŽ{¾XŠ¾{J.[É^8 Ð¢6Æ75ö–æfó¢{¾XŠ¾KúhþZÙ~X[Ž8 Ð¢{¹>ièNK‹£¢¶6Æ75ö–C¢²v6öÆ÷"s¢µ"ÂrÂ%×ÒÂââçÐÐ¢ Ð¢&WGW&ç3 Ð¢4B$t.i[{¸B„‚ÂrÂ2žûÈÎi[hÚî{¾Yè¾K‹¢ççV–çCŽ8 Ð¢"" Ð¢2X‰ÞZx¾XÉnKˆKŠ®XZŽ›¹y¨C4Ni[{¸NyJŽK¨îZÙŽiKî[Úžˆ›.Y»îX8ðÐ¢'%ó6BÒçç¦W&÷2‚†'%ó&Bç6†U³ÒÂ'%ó&Bç6†U³ÒÂ2’ÂGG—SÖççV–çC‚Ð¢ Ð¢2˜ÞXèn{¾XŠ¾KúhþZÙ~X[ŽûÈÎK‹®jøþKŠ®{¾XŠ¾Kˆ®ˆ› Ð¢f÷"6Æ75ö–æFW‚Â–æfò–â6Æ75ö–æfòæ—FV×2‚“ Ð¢2j8iúRv6öÆ÷"r™JîiŠþY
nZÙŽYÊ€Ð¢–bv6öÆ÷"r–â–æfó Ð¢2h›îX‹h˜iÈžzØžK¨î[Ù>X˜Þ{¾XŠ¾{J.[É^y¨NX8þ{JKØÞ{ÚàÐ¢Ö6²Ò'%ó&BÓÒ6Æ75ö–æFW€Ð¢2[n‹ùžK©¾KØÞ{Úîy¨NX8þ{Jiù>Kˆ®Zûž[©Ny¨Nš)Îˆ› Ð¢'%ó6E¶Ö6µÒÒ–æfõ²v6öÆ÷"uÐÐ¢ Ð¢&WGW&â'%ó6@Ð¢FVbvVæW&FUöÆVvVæEög&öÕö6öÖ&–æVEö–æfò‡6VÆbÆ6Æ75ö–æfòÂ÷WGWEöF—"Âf–ÆVæÖSÔæöæRÂ6öÇVÖç3Ó"“ Ð¢"" Ð¢hê^iKnKˆKŠ®XÈ^Y
¾h˜iÈž{¾XŠ¾Kúhþy¨NZÙ~X[ŽûÈÎˆz®XªŽhùXùnYÞz{Y(Îš)Îˆ›.ûÈÎ[›nyIþh‰Y»îKè¾8 Ð Ð¢‹ùžiŠþKˆKŠ®Zû’6fUö6Æ76–f–6F–öåöÆVvVæBy¨NXÈ^Š8^X{Þi[ûÈÎzèXÉnK¨n‹>yJŽ‹ø~zˆ¾8 Ð Ð¢Xø.i[ Ð¢Ò6Æ75ö–æfò†F–7B“¢KˆKŠ®ZÙ~X[ŽûÈÎ™JîiŠþ{¾XŠ´”NûÈÎXÎiŠþXÈ^Y
²væÖR~Y(Âv†W‚~™Jîy¨NXúnKˆKŠ®ZÙ~X[Ž8 Ð¢Ò÷WGWEöF—"‡7G"“¢KùÞZÙŽY»îKè¾Y»îx˜~y¨Nih~K»nZKž‹zþ[èN8 Ð¢Òf–ÆVæÖR‡7G"Â÷F–öæÂ“¢Y»îx˜~y¨Nih~K»nYÞ8.›¹ŽŠêNK‹¤æöæ^ûÈÎ[nˆz®XªŽyIþh‰8 Ð¢Ò6öÇVÖç2†–çB“¢Y»îKè¾i‹îzK®y¨NX‰~i[8 Ð¢"" Ð¢&–çB‚.jÚ>YÊŽK¸î{¸NYŽKúhþKŠÞhùXùb6Æ75öæÖW2Y(ÂÇWEö6öÆ÷'2âââ"Ð¢2KÛþyJŽZÙ~X[ŽhêŽZûÎ[Èþ[ú¾˜	þ8KÉŽ™¸^YËK¸â6Æ75ö–æfòKŠÞhùXùnh˜™Èi[hÚàÐ¢6Æ75öæÖW2Ò¶³¢e²væÖRuÒf÷"²Âb–â6Æ75ö–æfòæ—FV×2‚—ÐÐ¢ÇWEö6öÆ÷'2Ò¶³¢e²v†W‚uÒf÷"²Âb–â6Æ75ö–æfòæ—FV×2‚—ÐÐ¢&–çB‚.hùXùnZèÎh‰ûÈÎ‹>yJ‚6fUö6Æ76–f–6F–öåöÆVvVæBX{Þi[âââ"Ð¢6fUö6Æ76–f–6F–öåöÆVvVæB€Ð¢6Æ75öæÖW3Ö6Æ75öæÖW2ÀÐ¢ÇWEö6öÆ÷'3ÖÇWEö6öÆ÷'2ÀÐ¢÷WGWEöF—#Ö÷WGWEöF—"ÀÐ¢f–ÆVæÖSÖf–ÆVæÖRÀÐ¢6öÇVÖç3Ö6öÇVÖç0Ð¢Ð Ð¦FVbvWEö6Æ—öfVGW&W5÷F‚†×6µ÷Fƒ¢7G"Â6Æ—öfVGW&W5öF—#¢7G"’Óâ7G# Ð¢"" Ð¢jžhÚî˜î{Úžih~K»n‹zþ[èNˆë~XùnZûž[©Ny¨D4Ä•x›ž[èih~K»n‹zþ[è@Ð¢ Ð¢&w3 Ð¢×6µ÷Fƒ¢˜î{Úžih~K»n‹zþ[èNûÈÎZh""÷F‚÷FòöÖ6·2ö–ÖvUóçF–b Ð¢6Æ—öfVGW&W5öF—#¢4Ä•x›ž[èih~K»nyºî[Ù^ûÈÎZh""ö†öÖR÷W6W"öFF6WG2ö6Æ—öVÖ&VFF–æw5ö66†R Ð¢ Ð¢&WGW&ç3 Ð¢6Æ—öfVGW&W5÷Fƒ¢4Ä•x›ž[èih~K»n‹zþ[èNûÈÎZh""ö†öÖR÷W6W"öFF6WG2ö6Æ—öVÖ&VFF–æw5ö66†Rö–ÖvUóæç¢ Ð¢"" Ð¢2ˆë~Xùn˜î{Úžih~K»ny¨NYû®iÊÎYÞz{ûÈŽKˆÞY
¾hšž[^YÞûÈÐ¢×6µö&6VæÖRÒ÷2çF‚ç7Æ—FW‡B†÷2çF‚æ&6VæÖR†×6µ÷F‚’•³ÐÐ¢ Ð¢2ièN[»¤4Ä•x›ž[èih~K»n‹zþ[è@Ð¢6Æ—öfVGW&W5÷F‚Ò÷2çF‚æ¦ö–â†6Æ—öfVGW&W5öF—"Âb'¶×6µö&6VæÖWÒæç¢"Ð¢ Ð¢&WGW&â6Æ—öfVGW&W5÷F€Ð Ð¦ÇWEö6öÆ÷'5ö÷VæV'F†ÖÒ°Ð¢¢r3ƒrÂ2&&VÆæBÒk{{ª.ˆ› Ð¢#¢r3dc#BrÂ2&ævVÆæBÒ{»þˆ› Ð¢3¢r3“C“C“BrÂ2FWfVÆ÷VG76RÒxˆ› Ð¢C¢r4dddddbrÂ2&öBÒy›Þˆ› Ð¢S¢r3##c#brÂ2G&VRÒk{{»þˆ› Ð¢c¢r3CTdbrÂ2vFW"Ò‰9Þˆ› Ð¢s¢r3D$#SC’rÂ2w&–7VÇGW&VÆæBÒkX^{»þˆ› Ð¢ƒ¢r4DScrrÂ2'V–ÆF–ærÒ{ª.ˆ› Ð¢“¢r3r2Væ¶æ÷vâÒ›¹ˆ› Ð§ÐÐ Ð¢2	úz¢KÛþyJŽzK®Kè°Ð¦–bõöæÖUõòÓÒ%õöÖ–åõò# Ð¢&–çB‚/	úz¢kX¾Šù^Yû®K¨ä6öçG&öÅFW‡DæWDÖöFVÎy¨NXøÎ{ÉnzYš…—VÆ–æRâââ"Ð¢”ÔuôD•"Ò"ö†öÖR÷W6W"öFF6WG2ô÷VäV'F„Ö÷G&–âÓbÖöbÓö–ÖvW2 Ð¢Õ4µôD•"Ò"ö†öÖR÷W6W"öFF6WG2ô÷VäV'F„Ö÷G&–âÓbÖöbÓöÖ6·2 Ð¢2”ÔuôD•"Ò"ö†öÖR÷W6W"öFF6WG2õf–†–ævVâ÷G&–âö–ÖvW5ó#B Ð¢2Õ4µôD•"Ò"ö†öÖR÷W6W"öFF6WG2õf–†–ævVâ÷G&–âöÖ6·5ó#B Ð¢2”ÔuôD•"Ò"ö†öÖR÷W6W"öFF6WG2ô÷VäV'F„Ö÷G&–âÓbÖöbÓö–ÖvW2 Ð¢2Õ4µôD•"Ò"ö†öÖR÷W6W"öFF6WG2ô÷VäV'F„Ö÷G&–âÓbÖöbÓöÖ6·2 Ð¢4Ä•ôdTEU$U5ôD•"Ò"ö†öÖR÷W6W"öFF6WG2ö6Æ—öVÖ&VFF–æw5ö66†R"2	ùJr4Ä•x›ž[èyºî[ÙPÐ¢–Öuöf–ÆW5öÆ—7BÒ6÷'FVB†vÆö"ævÆö"†÷2çF‚æ¦ö–â„”ÔuôD•"Â"¢çF–b"’’Ð¢×6µöf–ÆW5öÆ—7BÒ6÷'FVB†vÆö"ævÆö"†÷2çF‚æ¦ö–â„Õ4µôD•"Â"¢çF–b"’’²vÆö"ævÆö"†÷2çF‚æ¦ö–â„Õ4µôD•"Â"¢çær"’’Ð¢6Æ—öf–ÆW5öÆ—7BÒ6÷'FVB†vÆö"ævÆö"†÷2çF‚æ¦ö–â„4Ä•ôdTEU$U5ôD•"Â"¢æç¢"’’Ð¢wV–Fæ6U÷66ÆRÒrãPÐ¢6öçG&öÆæWEö6öæF—F–öæ–æu÷66ÆRÒã€Ð¢G&–åõ7FWÒ3 Ð¢7G–ÆUöÖöFVÅ÷F‚Ò"ö†öÖR÷W6W"öFF6WG2öÆö6Âô‡•44Duô–ç–çF–ær Ð¢6FVv÷'•öÖöFVÅ÷F‚Ò"ö†öÖR÷W6W"ô¶æ÷t6†ævRöÖöFVÇ2ö6Æ—×f—BÖ&6R×F6ƒ3" Ð¢24ôåE$ôÄäUEõD‚Ò"ö†öÖR÷W6W"öFF6WG2öÆö6Âô‡•44Duô6öçG&öÄæWB Ð¢6öçG&öÅFW‡DæWEõD‚Ò"ö†öÖR÷W6W"ô¶æ÷t6†ævRö6†V6·ö–çG5÷W6VgVÂö6†V6·ö–çBÖgVÆÂf–æR×GVæ–ær×7FWÓSCÔ6öçG&öÇFW‡FæWB×F†—&Eö6öçG&öÇFW‡FæWEõf–†–ævVâ Ð¢VæWE÷F‚Ò"ö†öÖR÷W6W"ô¶æ÷t6†ævRö6†V6·ö–çG5÷W6VgVÂö6†V6·ö–çBÖgVÆÂf–æR×GVæ–ær×7FWÓSCÔ6öçG&öÇFW‡FæWB×F†—&E÷VæWEõf–†–ævVâ Ð¢ÔôDTÅõD‚Ò"ö†öÖR÷W6W"öFF6WG2öÆö6Âô‡•44Duô–ç–çF–ær Ð¢2ÔôDTÅõD‚Ò"ö†öÖR÷W6W"öÖöFVÇ2÷7F&ÆRÖF–fgW6–öâÓ"Ö–ç–çF–ær Ð¢4dUôD•"Ò"ö†öÖR÷W6W"ô¶æ÷t6†ævRövVæW&F–öå÷FW‡Eö6öçG&öÆæWEôöæÇ–VÖ&VFF–ær Ð¢4dUôD•"Ò4dUôD•"²7G"†wV–Fæ6U÷66ÆR’²uòr·7G"†6öçG&öÆæWEö6öæF—F–öæ–æu÷66ÆR’²t6÷c"pÐ¢6÷W&6UöFF6WE÷G—RÒv÷VæV'F†ÖpÐ¢F&vWEöFF6WE÷G—RÒv÷VæV'F†ÖpÐ¢ÇWEö6öÆ÷"ÒæöæPÐ¢–b6÷W&6UöFF6WE÷G—RÓÒwf–†–ævVâs Ð¢ÇWEö6öÆ÷"Òf–†–ævVåö6öÆ÷'0Ð¢VÆ–b6÷W&6UöFF6WE÷G—RÓÒv÷VæV'F†Ös Ð¢ÇWEö6öÆ÷"ÒÇWEö6öÆ÷'5ö÷VæV'F†Ö Ð¢ Ð¢FWf–6RÒ&7VF"–bF÷&6‚æ7VFæ—5öf–Æ&ÆR‚’VÇ6R&7R Ð¢åTÕõ&ö6W75ô–ÖvRÒ Ð¢6öÆ÷%ö6†ævRÒfÇ6R Ð¢FFö6öæf–rÒ°Ð¢vFF÷&ö÷Bs¢"ö†öÖR÷W6W"öFF6WG2ô÷VäV'F„Ö"ÀÐ¢w&ö×G5ö77bs¢""ÀÐ¢v–ÖvU÷6—¦Rs¢S"ÀÐ¢w—&–æuöÖöFRs¢&÷&FW""ÀÐ¢w7G–ÆRs¢&æGW&Â"ÀÐ¢v6öÆ÷%÷&V6†ævRs¢fÇ6PÐ¢ÐÐ¢FF6WBÒæöæPÐ¢66÷&VvWE—VÆ–æRÒ66÷&TvWE—VÆ–æR†FF6WC×6÷W&6UöFF6WE÷G—RÐ¢–b6÷W&6UöFF6WE÷G—RÓÒv÷VæV'F†Ös Ð¢FF6WBÒ÷VäV'F„Ö6öçG&öÄFF6WB†FFö6öæf–rÐ¢VÆ–b6÷W&6UöFF6WE÷G—RÓÒvfÆ—"s Ð¢FF6WBÒfÆ—%öFF6WB†FFö6öæf–rÐ¢VÆ–b6÷W&6UöFF6WE÷G—RÓÒwf–†–ævVâs Ð¢FF6WBÒf–†–ævVåöFF6WB†FFö6öæf–rÐ¢&–çB‚.KÛþyJ…f–†–ævVîi[hÚî™¸b"Ð¢–b†ÆVâ†–Öuöf–ÆW5öÆ—7B“äåTÕõ&ö6W75ô–ÖvR“ Ð¢6÷VçDf–ÆW3ÔåTÕõ&ö6W75ô–ÖvPÐ¢VÇ6S Ð¢6÷VçDf–ÆW3ÖÆVâ†–Öuöf–ÆW5öÆ—7BÐ¢f÷"’–â&ævR„6÷VçDf–ÆW2“ Ð¢–Öuöf–ÆRÒ–Öuöf–ÆW5öÆ—7E¶•ÐÐ¢×6µöf–ÆRÒ×6µöf–ÆW5öÆ—7E¶•ÐÐ¢×6µ÷&7FW"Ò&7FW&–òæ÷Vâ†×6µöf–ÆW5öÆ—7E¶•ÒÐ¢6VÖçF–5öÖÒ×6µ÷&7FW"ç&VB‚’æ7G—R†ççV–çC‚Ð¢–b6÷W&6UöFF6WE÷G—RÓÒv÷VæV'F†Ös Ð¢–b6öÆ÷%ö6†ævS Ð¢6VÖçF–5öfÆ—"ÂòÒ6öçfW'Eö÷VæV'F†Ö÷FõöfÆ—%÷6VÖçF–2‡6VÖçF–5öÖÐ¢6VÖçF–5öf÷%÷7V72Ò6VÖçF–5öfÆ— Ð¢VÇ6S Ð¢6VÖçF–5öf÷%÷7V72Ò6VÖçF–5öÖ Ð¢VÇ6S Ð¢6VÖçF–5öf÷%÷7V72Ò6VÖçF–5öÖ Ð¢&WÆ6VÖVçE÷7V72ÒvVæW&FUöG–æÖ–5÷&WÆ6VÖVçE÷7V72€Ð¢6VÖçF–5öÖ×6VÖçF–5öf÷%÷7V72ÀÐ¢çVÕ÷&WÆ6VÖVçG3Öçç&æFöÒç&æF–çBƒ"Âb’Â2jøþ[ÊY»ã"ÓNKŠ®i»þhÚ.K»¾XªÐ¢&WÆ6VÖVçE÷&F–õ÷&ævSÒƒãBÃã’Ð¢Ð¢—VÆ–æRÒ7W7FöÔGVÄVæ6öFW$–ç–çE—VÆ–æRæg&öÕ÷&WG&–æVEö7W7FöÒ€Ð¢7G–ÆUöÖöFVÅ÷Fƒ×7G–ÆUöÖöFVÅ÷F‚ÀÐ¢VæWE÷Fƒ×VæWE÷F‚ÀÐ¢fU÷FƒÖ÷2çF‚æ¦ö–â„ÔôDTÅõD‚Â'fR"’ÀÐ¢66†VGVÆW%÷FƒÖ÷2çF‚æ¦ö–â„ÔôDTÅõD‚Â'66†VGVÆW""’ÀÐ¢6öæF—F–öæ–æuö6†ææVÇ3Ó3#ÀÐ¢FWf–6SÒ&7VF"ÀÐ¢F÷&6…öGG—S×F÷&6‚æfÆöC3"ÀÐ¢6öçG&öÇFW‡FæWE÷FƒÒ6öçG&öÅFW‡DæWEõD‚ÀÐ¢Ö6¶vWG—VÆ–æSÔÖ6¶vWE—VÆ–æR†FF6WBÒF&vWEöFF6WE÷G—R’ÀÐ¢Ð¢&W7VÇBÒ—VÆ–æRç&ö6W75÷6–ævÆUö–ÖvUö7W7FöÕ÷—VÆ–æR€Ð¢–Öu÷FƒÖ–Öuöf–ÆRÀÐ¢×6µ÷FƒÖ×6µöf–ÆRÀÐ¢6fUöF—#Õ4dUôD•"ÀÐ¢&ö×E÷FW‡BÒ""ÀÐ¢6FVv÷'•÷&ö×BÒ$ÆRÆ&æææB6æG’"ÀÐ¢&WÆ6VÖVçE÷7V73×&WÆ6VÖVçE÷7V72ÀÐ¢4å÷G—SÒ$7W7FöÒÔ6öçG&öÄæWB"ÀÐ¢FF6WBÒFF6WBÀÐ¢6÷W&6UöFF6WE÷G—S×6÷W&6UöFF6WE÷G—RÀÐ¢F&vWEöFF6WE÷G—S×F&vWEöFF6WE÷G—PÐ¢Ð¢6öçG&öÅö–ÖvU÷&WÆ6RÒ&W7VÇE²vÖöF–f–VE÷6VÖçF–2uÐÐ¢6öçG&öÅö–ÖvUö÷&–v–æÂÒ&W7VÇE²v÷&–v–æÅ÷6VÖçF–2uÐÐ¢Ö6²Ò&W7VÇE²vÖ6²uÐÐ¢2W‡G&7EöÖ6²ÒW‡G&7Eö6Æ75öÖ6µöçV×’†6öçG&öÅö–ÖvU÷&WÆ6RÃ‚Ã#ÃBÐ¢26öçG&öÅö–ÖvU÷&WÆ6RÒ&WÆ6Uö&Vö'•öÖ6²†6öçG&öÅö–ÖvU÷&WÆ6RÂW‡G&7EöÖ6²ÂRÐ¢6Æ—öVÖ&VFF–æw2ÒFF6WBævVæW&FUö6Æ—öVÖ&VFF–æw5ög&öÕöÆ&VÇ2†6öçG&öÅö–ÖvU÷&WÆ6RÐ¢26Æ—öVÖ&VFF–æw2Ò—VÆ–æRæ6Æ—öVÖ&VFF–æuög&öÕö6†ævUöfVGW&R†6öçG&öÅö–ÖvUö÷&–v–æÂÆ6öçG&öÅö–ÖvU÷&WÆ6RÂwf–†–ævVârÂwf–†–ævVârÆÖ6²Ð¢FF6WBæ6ÆV%ö6Æ—öÖVÖ÷'’‚Ð¢&–çB‚&gVÆÅ÷&ö×NK‹¢"·&W7VÇE²&gVÆÅ÷&ö×B%ÒÐ¢–ÖvW2Ò—VÆ–æR€Ð¢7G–ÆU÷&ö×G3Õ·&W7VÇE²&gVÆÅ÷&ö×B%ÕÒÀÐ¢6FVv÷'•÷FW‡G3Õ·&W7VÇE²v6FVv÷'•÷&ö×BuÕÒÀÐ¢–ÖvSÕ·&W7VÇE²v–ç7Fæ6Uö–ÖvU÷FVç6÷"uÕÒÀÐ¢æVvF—fU÷7G–ÆU÷&ö×G3Õ²"%ÒÀÐ¢çVÕö–æfW&Væ6U÷7FW3×&W7VÇE²v–æfW&Væ6U÷7FW2uÒÀÐ¢wV–Fæ6U÷66ÆRÒwV–Fæ6U÷66ÆRÀÐ¢6öçG&öÆæWEö6öæF—F–öæ–æu÷66ÆSÒ6öçG&öÆæWEö6öæF—F–öæ–æu÷66ÆRÀÐ¢&WGW&åöF–7CÔfÇ6RÀÐ¢÷WGWE÷G—SÒvçrÀÐ¢6Æ—öVÖ&VFF–æw3Ö6Æ—öVÖ&VFF–æw2ÀÐ¢Ö6²Ò&W7VÇE²vÖ6²uÒÀÐ¢ÖöFRÒ&–ç–çF–ær Ð¢Ð¢f—'7Eö–ÖvRÒæöæPÐ¢vVæW&FVEö–ÖvRÒæöæPÐ¢–b—6–ç7Fæ6R†–ÖvW2ÂGWÆR“ Ð¢2˜	®[‹ŽzÊÎKˆKŠ®XX>{JiŠþY»îX8þi[{¸@Ð¢vVæW&FVEö–ÖvRÒ–ÖvW5³ÐÐ¢&–çB†b.yIþh‰Y»îX8þ[Ú.x«c¢¶vVæW&FVEö–ÖvRç6†WÒ"Ð¢&–çB†b.yIþh‰Y»îX8þi[hÚî{¾Yè³¢¶vVæW&FVEö–ÖvRæGG—WÒ"Ð¢–bÆVâ†vVæW&FVEö–ÖvRç6†R’ÓÒC Ð¢2XùnzÊÎKˆ[ÊY»îX8ðÐ¢f—'7Eö–ÖvRÒvVæW&FVEö–ÖvU³ÐÐ¢&–çB†b.zÊÎKˆ[ÊY»îX8þ[Ú.x«c¢¶f—'7Eö–ÖvRç6†WÒ"Ð¢VÇ6S Ð¢f—'7Eö–ÖvRÒvVæW&FVEö–ÖvPÐ Ð¢2ikžk9S.ûÉ®Zh.iéÎiŠþy»Nhê^y¨FçV×ži[{¸@Ð¢VÆ–b—6–ç7Fæ6R†–ÖvW2ÂçææF'&’“ Ð¢vVæW&FVEö–ÖvRÒ–ÖvW0Ð¢&–çB†b.yIþh‰Y»îX8þ[Ú.x«c¢¶vVæW&FVEö–ÖvRç6†WÒ"Ð¢ Ð¢–bÆVâ†vVæW&FVEö–ÖvRç6†R’ÓÒC Ð¢f—'7Eö–ÖvRÒvVæW&FVEö–ÖvU³ÐÐ¢VÇ6S Ð¢f—'7Eö–ÖvRÒvVæW&FVEö–ÖvPÐ Ð¢2ikžk9S>ûÉ®Zh.iéÎiŠþX‰~Š€Ð¢VÆ–b—6–ç7Fæ6R†–ÖvW2ÂÆ—7B“ Ð¢vVæW&FVEö–ÖvRÒ–ÖvW5³Ò2XùnzÊÎKˆ[ÊY»îX8ðÐ¢&–çB‡G—R†vVæW&FVEö–ÖvR’Ð¢&–çB†b.yIþh‰Y»îX8þ[Ú.x«c¢¶vVæW&FVEö–ÖvRç6†WÒ"Ð¢f—'7Eö–ÖvRÒvVæW&FVEö–ÖvPÐ¢&W7VÇE²vvVæW&FVEö–ÖvRuÒÒf—'7Eö–ÖvPÐ¢æÇ—6U÷&W7VÇG2Ò66÷&VvWE—VÆ–æRææÇ—¦Uö–ÖvU÷66÷&UöÖ6²€Ð¢÷&–v–æÅö–ÖvS×&W7VÇE²v÷&–v–æÅö–ÖvRuÒÀÐ¢ÖöF–f–VEö–ÖvS×&W7VÇE²vvVæW&FVEö–ÖvRuÒÀÐ¢Ö6³×&W7VÇE²vÖ6²uÒÀÐ¢÷&–v–æÅ÷6VÖçF–3×&W7VÇE²v÷&–v–æÅ÷6VÖçF–2uÒÀÐ¢ÖöF–f–VE÷6VÖçF–3×&W7VÇE²vÖöF–f–VE÷6VÖçF–2uÐÐ¢Ð¢f—7VÆ—¦VEö–ÖvUöçÒ66÷&VvWE—VÆ–æRçf—7VÆ—¦U÷66÷&W2€Ð¢ÖöF–f–VEö–ÖvS×&W7VÇE²vvVæW&FVEö–ÖvRuÒÀÐ¢Ö6³×&W7VÇE²vÖ6²uÒÀÐ¢ÖöF–f–VE÷6VÖçF–3×&W7VÇE²vÖöF–f–VE÷6VÖçF–2uÒÀÐ¢æÇ—6—5÷&W7VÇG3ÖæÇ—6U÷&W7VÇG0Ð¢’ Ð¢f—7VÆ—¦VEö–ÖvU÷–ÂÒ–ÖvRæg&öÖ'&’‡f—7VÆ—¦VEö–ÖvUöçÐ¢f–ÆUöæÖRÒb'·&W7VÇE²v–ÖvUö–Bu×Õ÷f—7VÆ—¦VE÷66÷&W2çær Ð¢÷WGWE÷F‚Ò÷2çF‚æ¦ö–â…4dUôD•"Âf–ÆUöæÖRÐ¢f—7VÆ—¦VEö–ÖvU÷–Âç6fR†÷WGWE÷F‚Ð¢&–çB†b.y»ŽKËÎ[ªnXúþŠxnXÉnKùÞZÙŽˆ{7¶÷WGWE÷F‡Ò"Ð¢6fVE÷F‡2Ò6fU÷&W7VÇG2€Ð¢&W7VÇC×&W7VÇBÀÐ¢6fUöF—#Õ4dUôD•"Â2KÚ™ÈŠhZé®K˜ž‹ùžKŠ®KùÞZÙŽyºî[ÙPÐ¢6fU÷6VÖçF–5ö6ö×&—6öãÕG'VRÀÐ¢ÇWEö6öÆ÷'3ÖÇWEö6öÆ÷"ÀÐ¢6†÷u÷7FG3ÕG'VPÐ¢Ð¢–ÖvUö–BÒ&W7VÇE²v–ÖvUö–BuÐÐ¢vVæW&FVE÷F–e÷F‚Ò÷2çF‚æ¦ö–â…4dUôD•"Âb'¶–ÖvUö–GÕövVæW&FVEögVÆÂçF–b"Ð¢f—7VÆ—¦Uö6†ævW5ööåövVæW&FVEö–ÖvR€Ð¢&W7VÇC×&W7VÇBÀÐ¢vVæW&FVE÷F–e÷FƒÖvVæW&FVE÷F–e÷F‚Â2KÊXZ^yIþh‰y¨BçF–bih~K»n‹zþ[è@Ð¢6fUöF—#Õ4dUôD•"ÀÐ¢föçE÷FƒÒ"÷W7"÷6†&RöföçG2÷G'VWG—RöFV¦gRôFV¦gU6ç2çGFb"2Xúþ˜žûÉ®KÚy¨NZÙ~KÙ>‹zþ[è@Ð¢Ð¢W‡W&–ÖVçE÷&W÷'E÷F‚Ò7&VFUöW‡W&–ÖVçE÷&W7VÇG5÷&W÷'B€Ð¢6fUöF—#Õ4dUôD•"ÀÐ¢÷WGWEöf–ÆVæÖSÒ&W‡W&–ÖVçE÷&W7VÇG2æÖB Ð¢Ð¢&–çB‚#Ò"£cÐ¢&–çB‚/	øè’h˜iÈžZHNynZèÎh‰ûÈ"Ð¢&–çB†b/	ù8²{¹þKˆhª^Y£¢¶W‡W&–ÖVçE÷&W÷'E÷F‡Ò"Ð¢&–çB†b/	ù8h˜iÈžih~K»nKùÞZÙŽYÊƒ¢µ4dUôD•'Ò"Ð¢&–çB‚#Ò"£cÐ¢6fUö6Æ76–f–6F–öåöÆVvVæB†6Æ75öæÖW3Ö6Æ75öæÖW5ö÷VæV'F†ÖÆÇWEö6öÆ÷'3ÖÇWEö6öÆ÷'5ö÷VæV'F†ÖÆ÷WGWEöF—#Õ4dUôD•"’ Ð¢&–çB‚.KùÞZÙŽZèÎh‰¢"Â6fVE÷F‡2
# t2l_inference.py
import torch
from diffusers import FluxFillPipeline
from diffusers.utils import load_image
import os
from safetensors.torch import load_file
from diffusers import FluxTransformer2DModel
from PIL import Image
from typing import Dict, Tuple, Any, Optional, List,Union
import numpy as np
import random
from scipy import ndimage
import time
from utils import SemanticMapProcessor
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from scipy import fftpack
from scipy.ndimage import gaussian_filter
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import cdist
from scipy.ndimage import sobel, generic_gradient_magnitude
from scipy.spatial.distance import cdist
import cv2
def get_class_name(class_info, class_id):
    """
    ç»Ÿä¸€èŽ·å–ç±»åˆ«åç§°çš„è¾…åŠ©å‡½æ•°
    å¤„ç†ä¸¤ç§æ ¼å¼ï¼š
    1. ç®€å•å­—ç¬¦ä¸²: {0: "background", 1: "building"}
    2. å­—å…¸æ ¼å¼: {0: {'name': 'background', 'color': [0,0,0]}}
    """
    class_data = class_info.get(class_id)
    
    if class_data is None:
        return f"Unknown_{class_id}"
    
    # å¦‚æžœæ˜¯å­—å…¸æ ¼å¼ï¼ˆSkySAï¼‰ï¼Œæå– 'name' å­—æ®µ
    if isinstance(class_data, dict):
        return class_data.get('name', f"Unknown_{class_id}")
    
    # å¦‚æžœæ˜¯å­—ç¬¦ä¸²æ ¼å¼ï¼ˆå…¶ä»–æ•°æ®é›†ï¼‰ï¼Œç›´æŽ¥è¿”å›ž
    if isinstance(class_data, str):
        return class_data
    
    return f"Unknown_{class_id}"
def load_pipeline_with_lora(base_model_path: str, lora_checkpoint_path: str, device: str = 'cuda'):
    """
    åŠ è½½åŸºç¡€ FLUX pipeline å¹¶åŠ¨æ€åº”ç”¨ LoRA æƒé‡ï¼ŒåŒæ—¶æ‰“å° LoRA å‚æ•°é‡ã€‚
    """
    print(f"ðŸ”„ æ­£åœ¨åŠ è½½åŸºç¡€ FLUX pipeline...")
    pipe = FluxFillPipeline.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )

    # ==========================================
    # ðŸ”¥ æ–°å¢žï¼šè®¡ç®— LoRA å‚æ•°é‡
    # ==========================================
    try:
        # 1. ç¡®å®šå®žé™…çš„æ–‡ä»¶è·¯å¾„ (å¤„ç†ä¼ å…¥çš„æ˜¯ç›®å½•è¿˜æ˜¯æ–‡ä»¶çš„æƒ…å†µ)
        lora_file_path = lora_checkpoint_path
        if os.path.isdir(lora_checkpoint_path):
            # å¦‚æžœæ˜¯ç›®å½•ï¼Œå°è¯•å¯»æ‰¾æ ‡å‡†çš„ safetensors æ–‡ä»¶
            potential_file = os.path.join(lora_checkpoint_path, "pytorch_lora_weights.safetensors")
            if os.path.exists(potential_file):
                lora_file_path = potential_file
            else:
                # å°è¯•æ‰¾ bin æ–‡ä»¶
                potential_bin = os.path.join(lora_checkpoint_path, "pytorch_lora_weights.bin")
                if os.path.exists(potential_bin):
                    lora_file_path = potential_bin

        # 2. è¯»å–æƒé‡å¹¶è®¡ç®—
        if os.path.isfile(lora_file_path):
            if lora_file_path.endswith(".safetensors"):
                state_dict = load_file(lora_file_path)
            else:
                state_dict = torch.load(lora_file_path, map_location="cpu")
            
            # è®¡ç®—å‚æ•°æ€»æ•° (numel èŽ·å–å…ƒç´ ä¸ªæ•°)
            lora_params_count = sum(p.numel() for p in state_dict.values())
            
            # æ‰“å°ç»“æžœ
            print(f"ðŸ“Š [LoRA ç»Ÿè®¡] å‚æ•°æ•°é‡: {lora_params_count:,}")
            print(f"ðŸ“Š [LoRA ç»Ÿè®¡] å‚æ•°é‡ (M): {lora_params_count / 1e6:.2f} M")
            print(f"ðŸ“Š [LoRA ç»Ÿè®¡] å‚æ•°é‡ (B): {lora_params_count / 1e9:.4f} B")
        else:
            print(f"âš ï¸ æ— æ³•å®šä½ LoRA æ–‡ä»¶ä»¥è®¡ç®—å‚æ•°é‡: {lora_file_path}")

    except Exception as e:
        print(f"âš ï¸ è®¡ç®— LoRA å‚æ•°é‡æ—¶å‡ºé”™ (ä¸å½±å“æ¨¡åž‹åŠ è½½): {e}")
    # ==========================================

    print(f"ðŸ”„ æ­£åœ¨ä»Ž '{lora_checkpoint_path}' åŠ¨æ€åŠ è½½ LoRA æƒé‡...")
    pipe.load_lora_weights(lora_checkpoint_path)
    
    print(f"ðŸ”„ æ­£åœ¨å°†æ¨¡åž‹ç§»åŠ¨åˆ° {device} è®¾å¤‡...")
    pipe.to(device)

    print(f"âœ… æˆåŠŸåŠ è½½å¹¶åº”ç”¨ LoRA æƒé‡ (Device: {device})ï¼")
    return pipe, "dynamic_lora_loading"


def verify_model_loaded(pipe, load_method):
    """éªŒè¯æ¨¡åž‹åŠ è½½çŠ¶æ€"""
    print(f"\nðŸ” éªŒè¯æ¨¡åž‹åŠ è½½çŠ¶æ€ (æ–¹æ³•: {load_method}):")
    print("="*50)
    
    transformer = pipe.transformer
    
    total_params = sum(p.numel() for p in transformer.parameters())
    trainable_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    
    print(f"ðŸ“Š æ¨¡åž‹ä¿¡æ¯:")
    print(f"  æ€»å‚æ•°: {total_params:,}")
    print(f"  å¯è®­ç»ƒå‚æ•°: {trainable_params:,}")
    print(f"  è®¾å¤‡: {next(transformer.parameters()).device}")
    print(f"  æ•°æ®ç±»åž‹: {next(transformer.parameters()).dtype}")
    
    if hasattr(transformer, 'config'):
        config = transformer.config
        print(f"  æ¨¡åž‹ç±»åž‹: {config.__class__.__name__}")
        if hasattr(config, 'num_layers'):
            print(f"  å±‚æ•°: {config.num_layers}")
        if hasattr(config, 'hidden_size'):
            print(f"  éšè—å±‚å¤§å°: {config.hidden_size}")
    
    print(f"âœ… æ¨¡åž‹éªŒè¯å®Œæˆ")


def generate_image_with_finetuned_model(
    pipe, 
    image_path, 
    mask_path, 
    prompt, 
    prompt_2, 
    save_path, 
    original_size,
    seed=None,
    guidance_scale=40.0,
    num_inference_steps=50,
    strength=0.8
):
    """ä½¿ç”¨å¾®è°ƒæ¨¡åž‹ç”Ÿæˆå›¾åƒ - ä¿æŒåŽŸå§‹å°ºå¯¸ï¼Œæ”¯æŒå¤šæ ·æ€§æŽ§åˆ¶"""
    print("\nðŸ–¼ï¸  å¼€å§‹å›¾åƒç”Ÿæˆ...")
    print("="*60)
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"åŽŸå›¾ä¸å­˜åœ¨: {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"æŽ©ç ä¸å­˜åœ¨: {mask_path}")
    
    print("ðŸ“‚ åŠ è½½è¾“å…¥å›¾åƒå’ŒæŽ©ç ...")
    image = load_image(image_path)
    mask = load_image(mask_path)
    
    print(f"  åŽŸå›¾å°ºå¯¸: {image.size}")
    print(f"  æŽ©ç å°ºå¯¸: {mask.size}")
    print(f"  ç›®æ ‡è¾“å‡ºå°ºå¯¸: {original_size}")
    print(f"  æç¤ºè¯: {prompt}")
    print(f"  è¯¦ç»†æç¤ºè¯: {prompt_2}")
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
        print(f"  ä½¿ç”¨éšæœºç§å­: {seed}")
    else:
        print(f"  ä½¿ç”¨å›ºå®šç§å­: {seed}")
    
    generation_params = {
        "prompt": prompt,
        "prompt_2": prompt_2,
        "image": image,
        "mask_image": mask,
        "height": original_size[1],
        "width": original_size[0],
        "guidance_scale": guidance_scale,
        "num_inference_steps": num_inference_steps,
        "max_sequence_length": 512,
        "generator": torch.Generator(device="cuda").manual_seed(seed),
        "strength": strength
    }
    
    print("ðŸŽ¨ ç”Ÿæˆå‚æ•°:")
    print(f"  å°ºå¯¸: {generation_params['height']}x{generation_params['width']}")
    print(f"  å¼•å¯¼å°ºåº¦: {generation_params['guidance_scale']}")
    print(f"  æŽ¨ç†æ­¥æ•°: {generation_params['num_inference_steps']}")
    print(f"  ä¿®æ”¹å¼ºåº¦: {generation_params['strength']}")
    print(f"  éšæœºç§å­: {seed}")
    
    print("ðŸ”„ å¼€å§‹ç”Ÿæˆ...")
    with torch.no_grad():
        result = pipe(**generation_params)
    
    output_image = result.images[0]
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    output_image.save(save_path)
    
    print(f"âœ… å›¾åƒç”Ÿæˆå®Œæˆï¼")
    print(f"  ä¿å­˜è·¯å¾„: {save_path}")
    print(f"  è¾“å‡ºå°ºå¯¸: {output_image.size}")
    
    return output_image


def generate_class_mask(semantic_map: np.ndarray, mask_ratio_range=(0.1, 0.5)):
    """æŒ‰ç±»åˆ«ç”Ÿæˆé®ç½©ï¼šéšæœºé€‰æ‹©å¤šä¸ªç±»åˆ«è¿›è¡Œé®ç½©ï¼ˆæŽ¨ç†æ—¶éœ€è¦é®ç½©æ›´å¤šï¼‰"""
    h, w = semantic_map.shape
    
    # èŽ·å–æ‰€æœ‰ç±»åˆ«ï¼ˆæŽ’é™¤èƒŒæ™¯0ï¼‰
    unique_classes = np.unique(semantic_map)
    unique_classes = unique_classes[unique_classes != 0]
    
    if len(unique_classes) == 0:
        return np.zeros((h, w), dtype=bool), []
    
    # æŽ¨ç†æ—¶é®ç½©æ›´å¤šç±»åˆ« - åŸºäºŽç›®æ ‡é®ç½©æ¯”ä¾‹è®¡ç®—éœ€è¦çš„ç±»åˆ«æ•°
    target_ratio = np.random.uniform(*mask_ratio_range)
    
    # è®¡ç®—æ¯ä¸ªç±»åˆ«çš„å æ¯”
    class_ratios = {}
    total_pixels = h * w
    for class_id in unique_classes:
        class_pixels = np.sum(semantic_map == class_id)
        class_ratios[class_id] = class_pixels / total_pixels
    
    # æŒ‰ç±»åˆ«å¤§å°æŽ’åºï¼Œä¼˜å…ˆé€‰æ‹©å¤§ç±»åˆ«
    sorted_classes = sorted(unique_classes, key=lambda x: class_ratios[x], reverse=True)
    
    # è´ªå¿ƒé€‰æ‹©ç±»åˆ«ç›´åˆ°è¾¾åˆ°ç›®æ ‡é®ç½©æ¯”ä¾‹
    selected_classes = []
    current_ratio = 0.0
    
    for class_id in sorted_classes:
        if current_ratio >= target_ratio:
            break
        selected_classes.append(class_id)
        current_ratio += class_ratios[class_id]
    
    # ç¡®ä¿è‡³å°‘é€‰æ‹©2ä¸ªç±»åˆ«ï¼ˆå¦‚æžœæœ‰çš„è¯ï¼‰
    if len(selected_classes) < 2 and len(unique_classes) >= 2:
        remaining_classes = [c for c in unique_classes if c not in selected_classes]
        if remaining_classes:
            selected_classes.append(np.random.choice(remaining_classes))
    
    # ç”Ÿæˆé®ç½©
    mask = np.zeros((h, w), dtype=bool)
    for class_id in selected_classes:
        mask |= (semantic_map == class_id)
    
    return mask, selected_classes


def generate_square_mask(semantic_map: np.ndarray, mask_ratio_range=(0.2, 0.6)):
    """
    ç”Ÿæˆå¤šä¸ªè¾ƒå¤§çš„éšæœºæ­£æ–¹å½¢é®ç½©
    ä¿®æ”¹è¦æ±‚ï¼šè‡ªåŠ¨é€‰æ‹© 8-12 ä¸ªè¾ƒå¤§çš„æ­£æ–¹å½¢åŒºåŸŸ
    """
    h, w = semantic_map.shape
    mask = np.zeros((h, w), dtype=bool)
    
    # 1. è®¾ç½®æ•°é‡èŒƒå›´ï¼š8 åˆ° 12 ä¸ª (randint å³ä¾§æ˜¯å¼€åŒºé—´ï¼Œæ‰€ä»¥å†™13)
    num_squares = np.random.randint(0, 13)
    
    # 2. å®šä¹‰"è¾ƒå¤§"çš„å°ºå¯¸èŒƒå›´
    # é€»è¾‘ï¼šè¾¹é•¿ä¸ºå›¾åƒæœ€å°è¾¹çš„ 1/8 åˆ° 1/4
    # å¯¹äºŽ 512x512 çš„å›¾ï¼Œè¾¹é•¿çº¦åœ¨ 64 åˆ° 128 åƒç´ ä¹‹é—´ï¼Œè¿™å±žäºŽ"è¾ƒå¤§"çš„èŒƒå›´
    min_dim = min(h, w)
    min_side = int(min_dim / 8)  # çº¦ 12.5%
    max_side = int(min_dim / 4)  # çº¦ 25%
    
    # å¢žåŠ ä¸€ä¸ªç»å¯¹æœ€å°å€¼çš„ä¿æŠ¤ï¼Œé˜²æ­¢å›¾åƒå¤ªå°æ—¶æ­£æ–¹å½¢è¿‡å°
    min_side = max(32, min_side)
    max_side = max(min_side + 10, max_side)
    
    # print(f"ðŸ”² ç”Ÿæˆæ­£æ–¹å½¢é®ç½©: æ•°é‡={num_squares}, è¾¹é•¿èŒƒå›´=[{min_side}, {max_side}]")
    
    for _ in range(num_squares):
        # éšæœºè¾¹é•¿
        side_length = np.random.randint(min_side, max_side)
        
        # éšæœºä½ç½®
        max_y = max(0, h - side_length)
        max_x = max(0, w - side_length)
        
        y1 = np.random.randint(0, max_y + 1) if max_y > 0 else 0
        x1 = np.random.randint(0, max_x + 1) if max_x > 0 else 0
        y2 = min(y1 + side_length, h)
        x2 = min(x1 + side_length, w)
        
        mask[y1:y2, x1:x2] = True
        
    return mask, []



def generate_rectangle_mask(semantic_map: np.ndarray, mask_ratio_range=(0.1, 0.5)):
    """ç”Ÿæˆå¤šä¸ªéšæœºçŸ©å½¢é®ç½©"""
    h, w = semantic_map.shape
    mask = np.zeros((h, w), dtype=bool)
    
    target_ratio = np.random.uniform(*mask_ratio_range)
    target_pixels = int(h * w * target_ratio)
    
    # ç”Ÿæˆå¤šä¸ªçŸ©å½¢
    num_rectangles = np.random.randint(0, 3)  # 2-3ä¸ªçŸ©å½¢
    pixels_per_rect = target_pixels // num_rectangles
    
    for _ in range(num_rectangles):
        # éšæœºå®½é«˜æ¯”
        aspect_ratio = np.random.uniform(0.5, 2.0)
        
        # è®¡ç®—çŸ©å½¢å°ºå¯¸
        rect_h = int(np.sqrt(pixels_per_rect / aspect_ratio))
        rect_w = int(rect_h * aspect_ratio)
        rect_h = max(1, min(rect_h, h))
        rect_w = max(1, min(rect_w, w))
        
        # éšæœºé€‰æ‹©ä½ç½®
        max_y = max(0, h - rect_h)
        max_x = max(0, w - rect_w)
        
        y1 = np.random.randint(0, max_y + 1) if max_y > 0 else 0
        x1 = np.random.randint(0, max_x + 1) if max_x > 0 else 0
        y2 = min(y1 + rect_h, h)
        x2 = min(x1 + rect_w, w)
        
        mask[y1:y2, x1:x2] = True
    
    return mask, []


def generate_connected_component_mask(semantic_map: np.ndarray, mask_ratio_range=(0.1, 0.5)):
    """
    åŸºäºŽè¿žé€šåŸŸç”Ÿæˆé®ç½©ï¼šé€‰æ‹©å°‘é‡è¿žé€šåŸŸè¿›è¡Œé®ç½©ï¼ˆæŽ¨ç†æ—¶é€‚åº¦æŒ‘æˆ˜ï¼‰
    """
    h, w = semantic_map.shape
    
    # èŽ·å–æ‰€æœ‰ç±»åˆ«ï¼ˆæŽ’é™¤èƒŒæ™¯0ï¼‰
    unique_classes = np.unique(semantic_map)
    unique_classes = unique_classes[unique_classes != 0]
    
    if len(unique_classes) == 0:
        return np.zeros((h, w), dtype=bool), []
    
    # åˆ†æžæ¯ä¸ªç±»åˆ«çš„è¿žé€šåŸŸ
    all_components = []  # (class_id, component_id, component_mask, component_size)
    
    for class_id in unique_classes:
        class_mask = (semantic_map == class_id)
        labeled_array, num_components = ndimage.label(class_mask)
        
        for comp_id in range(1, num_components + 1):
            comp_mask = (labeled_array == comp_id)
            comp_size = np.sum(comp_mask)
            all_components.append((class_id, comp_id, comp_mask, comp_size))
    
    if not all_components:
        return np.zeros((h, w), dtype=bool), []
    
    # æŒ‰è¿žé€šåŸŸå¤§å°æŽ’åºï¼Œä¼˜å…ˆé€‰æ‹©ä¸­ç­‰å¤§å°çš„è¿žé€šåŸŸ
    all_components.sort(key=lambda x: x[3])  # æŒ‰å¤§å°æŽ’åº
    
    # é€‰æ‹©å°‘é‡è¿žé€šåŸŸ
    target_ratio = np.random.uniform(*mask_ratio_range)
    target_pixels = int(h * w * target_ratio)
    
    selected_components = []
    current_pixels = 0
    selected_classes = set()
    
    # ä»Žä¸åŒå¤§å°çš„è¿žé€šåŸŸä¸­é€‰æ‹©
    num_components = len(all_components)
    indices_to_try = list(range(num_components))
    np.random.shuffle(indices_to_try)
    
    # é™åˆ¶è¿žé€šåŸŸæ•°é‡ï¼šæœ€å¤š3ä¸ª
    max_components = min(3, num_components)
    
    for idx in indices_to_try:
        if current_pixels >= target_pixels or len(selected_components) >= max_components:
            break
            
        class_id, comp_id, comp_mask, comp_size = all_components[idx]
        class_count = sum(1 for c, _, _, _ in selected_components if c == class_id)
        if class_count >= 1:  # æ¯ä¸ªç±»åˆ«æœ€å¤šé€‰1ä¸ªè¿žé€šåŸŸ
            continue
            
        selected_components.append((class_id, comp_id, comp_mask, comp_size))
        current_pixels += comp_size
        selected_classes.add(class_id)
    
    # ç¡®ä¿è‡³å°‘é€‰æ‹©1ä¸ªè¿žé€šåŸŸ
    if len(selected_components) == 0 and len(all_components) >= 1:
        idx = np.random.choice(len(all_components))
        class_id, comp_id, comp_mask, comp_size = all_components[idx]
        selected_components.append((class_id, comp_id, comp_mask, comp_size))
        selected_classes.add(class_id)
    
    # ç”Ÿæˆæœ€ç»ˆé®ç½©
    mask = np.zeros((h, w), dtype=bool)
    for _, _, comp_mask, _ in selected_components:
        maskß¾´æÚ$z{-®éÜj×÷&–v–æÅ÷6VÖçF–3×6VÖçF–5öÖÀÐ¢vVæW&FVE÷6VÖçF–3ÖFV6öFVE÷6VÖçF–5öÖÀÐ¢Ö–åö6†ævU÷6—¦SÓRÀÐ¢Ç•öÖ÷'†öÆöw“ÕG'VPÐ¢Ð¢ Ð¢&–çB‚%Æï	øè’hêŽynZèÎh‰ûÈ"Ð¢ Ð¢&WGW&â°Ð¢vÖ6²s¢Ö6µö'&’ÀÐ¢vFV6öFVE÷6VÖçF–5öÖs¢FV6öFVE÷6VÖçF–5öÖÀÐ¢vvVæW&FVEö–ÖvRs¢÷WGWEö–ÖvRÀÐ¢v6öÆ÷%öÖ–ærs¢6öÆ÷%öÖ–ærÀÐ¢vvÆö&Åö6Æ75ö–æfòs¢vÆö&Åö6Æ75ö–æfòÀÐ¢wF&vWEö6Æ75ö–æfòs¢F&vWEö6Æ75ö–æfòÀÐ¢v÷&–v–æÅ÷6—¦Rs¢÷&–v–æÅ÷6—¦RÀÐ¢v÷&–v–æÅ÷6VÖçF–5öÖs¢&ö6W76VEöFF²v÷&–v–æÅ÷6VÖçF–5öÖuÒÀÐ¢v6öÆ÷&VE÷6VÖçF–5öÖs¢6öÆ÷&VEöÖÀÐ¢v6†ævUöÖ6²s¢æWuö6†ævUöÖ6°Ð¢ÐÐ Ð Ð Ð¦FVbvVæW&FUö–ÖvU÷v—F…öf–æWGVæVEöÖöFVÅöæõ÷6fR€Ð¢—RÀÐ¢6öÆ÷&VEö–ÖvS¢–ÖvRä–ÖvRÀÐ¢Ö6µö–ÖvS¢–ÖvRä–ÖvRÀÐ¢&ö×C¢7G"ÀÐ¢&ö×Eó#¢7G"ÀÐ¢÷&–v–æÅ÷6—¦S¢GWÆU¶–çBÂ–çEÒÀÐ¢6VVC¢÷F–öæÅ¶–çEÒÒæöæRÀÐ¢wV–Fæ6U÷66ÆS¢fÆöBÒ3ãÀÐ¢çVÕö–æfW&Væ6U÷7FW3¢–çBÒsRÀÐ¢7G&VæwFƒ¢fÆöBÒã Ð¢’Óâ–ÖvRä–ÖvS Ð¢"" Ð¢KÛþyJŽ[êî‹>jŠYè¾yIþh‰Y»îX8þûÈŽizKùÞZÙŽx˜ŽiÊÎûÈÐ¢ Ð¢&w3 Ð¢—S¢Xª‹ÛÞy¨G—VÆ–æPÐ¢6öÆ÷&VEö–ÖvS¢[Úžˆ›.ŠúÞK˜žY»îûÈ…”Â–Öv^Zûž‹ûÈÐ¢Ö6µö–ÖvS¢˜î{ÚžY»îX8þûÈ…”Â–Öv^Zûž‹ûÈÐ¢&ö×C¢K‹¾hùzK®ŠøÐÐ¢&ö×Eó#¢Šún{¸nhùzK®ŠøÐÐ¢÷&–v–æÅ÷6—¦S¢XéþZx¾[®Zû‚‡v–GF‚Â†V–v‡BÐ¢6VVC¢™¨þiË®zxÞZÙ Ð¢wV–Fæ6U÷66ÆS¢[É^ZûÎjùNKè°Ð¢çVÕö–æfW&Væ6U÷7FW3¢hêŽynjÚ^i[ Ð¢7G&VæwFƒ¢[Ë®[ª`Ð¢ Ð¢&WGW&ç3 Ð¢yIþh‰y¨E”Â–Öv^Zûž‹Ð¢"" Ð¢2Šëî{Úî™¨þiË®zxÞZÙ Ð¢–b6VVB—2æ÷BæöæS Ð¢vVæW&F÷"ÒF÷&6‚ävVæW&F÷"†FWf–6SÒ&7VF"’æÖçVÅ÷6VVB‡6VVBÐ¢&–çB†b/	øë"KÛþyJŽ™¨þiË®zxÞZÙ¢·6VVGÒ"Ð¢VÇ6S Ð¢vVæW&F÷"ÒæöæPÐ¢&–çB‚/	øë"KÛþyJŽ™¨þiË®zxÞZÙ"Ð¢ Ð¢2yIþh‰Y»îX8ðÐ¢&–çB†b.)©žûˆòyIþh‰Xø.i[¢"Ð¢&–çB†b"ÒwV–Fæ6U÷66ÆS¢¶wV–Fæ6U÷66ÆWÒ"Ð¢&–çB†b"ÒçVÕö–æfW&Væ6U÷7FW3¢¶çVÕö–æfW&Væ6U÷7FW7Ò"Ð¢&–çB†b"Ò7G&VæwFƒ¢·7G&VæwF‡Ò"Ð¢ Ð¢÷WGWBÒ—R€Ð¢&ö×C×&ö×BÀÐ¢&ö×Eó#×&ö×Eó"ÀÐ¢–ÖvSÖ6öÆ÷&VEö–ÖvRÀÐ¢Ö6µö–ÖvSÖÖ6µö–ÖvRÀÐ¢†V–v‡CÖ÷&–v–æÅ÷6—¦U³ÒÀÐ¢v–GFƒÖ÷&–v–æÅ÷6—¦U³ÒÀÐ¢wV–Fæ6U÷66ÆSÖwV–Fæ6U÷66ÆRÀÐ¢çVÕö–æfW&Væ6U÷7FW3ÖçVÕö–æfW&Væ6U÷7FW2ÀÐ¢vVæW&F÷#ÖvVæW&F÷"ÀÐ¢7G&VæwFƒ×7G&VæwF€Ð¢’æ–ÖvW5³ÐÐ¢ Ð¢&–çB‚.)ÈRY»îX8þyIþh‰ZèÎh‰"Ð¢ Ð¢&WGW&â÷WGW@Ð¢2ÓÓÓÓÓÓÓÓÓÓÓÒ‹è^XªžXúþŠxnXÉnX{Þi[ÓÓÓÓÓÓÓÓÓÓÓÐÐ¦FVb7&VFUö6öÆ÷%öÆVvVæB†6öÆ÷%öÖ–æs¢F–7E¶–çBÂGWÆU¶–çBÂ–çBÂ–çEÕÒÂ Ð¢vÆö&Åö6Æ75ö–æfó¢F–7E¶–çBÂ7G%ÒÀÐ¢6fU÷Fƒ¢7G"ÀÐ¢F—FÆS¢7G"Ò%6VÖçF–2Ö6öÆ÷"ÆVvVæB"“ Ð¢"".X‰¾[»®š)Îˆ›.Y»îKè²"" Ð¢–×÷'BÖGÆ÷FÆ–"ç—Æ÷B2Ç@Ð¢–×÷'BÖGÆ÷FÆ–"çF6†W22×F6†W0Ð¢ Ð¢&–çB†b%Æï	øê‚yIþh‰š)Îˆ›.Y»îKè²âââ"Ð¢ Ð¢6÷'FVEö6Æ76W2Ò6÷'FVB†6öÆ÷%öÖ–æræ¶W—2‚’Ð¢ Ð¢f–rÂ‚ÒÇBç7V'Æ÷G2†f–w6—¦SÒƒÂÖ‚ƒbÂÆVâ‡6÷'FVEö6Æ76W2’¢ãB’’Ð¢‚ç6WE÷F—FÆR‡F—FÆRÂföçG6—¦SÓbÂföçGvV–v‡CÒv&öÆBrÂCÓ#Ð¢‚æ†—2‚vöfbrÐ¢ Ð¢ÆVvVæEöVÆVÖVçG2ÒµÐÐ¢ÆVvVæEöÆ&VÇ2ÒµÐÐ¢ Ð¢f÷"6Æ75ö–B–â6÷'FVEö6Æ76W3 Ð¢6öÆ÷"Ò6öÆ÷%öÖ–æu¶6Æ75ö–EÐÐ¢6Æ75öæÖRÒvÆö&Åö6Æ75ö–æfòævWB†6Æ75ö–BÂb%Væ¶æ÷vå÷¶6Æ75ö–GÒ"Ð¢ Ð¢æ÷&ÖÆ—¦VEö6öÆ÷"ÒGWÆR†2ò#SRãf÷"2–â6öÆ÷"Ð¢F6‚Ò×F6†W2åF6‚†6öÆ÷#Öæ÷&ÖÆ—¦VEö6öÆ÷"ÂÆ&VÃÖ6Æ75öæÖRÐ¢ÆVvVæEöVÆVÖVçG2æVæB‡F6‚Ð¢ Ð¢Æ&VÂÒb$”B¶6Æ75ö–C£&GÓ¢¶6Æ75öæÖS£#7ÒÒ$t'¶6öÆ÷'Ò Ð¢ÆVvVæEöÆ&VÇ2æVæB†Æ&VÂÐ¢ Ð¢ÆVvVæBÒ‚æÆVvVæB€Ð¢ÆVvVæEöVÆVÖVçG2ÀÐ¢ÆVvVæEöÆ&VÇ2ÀÐ¢Æö3Òv6VçFW"rÀÐ¢föçG6—¦SÓÀÐ¢g&ÖVöãÕG'VRÀÐ¢fæ7–&÷ƒÕG'VRÀÐ¢6†F÷sÕG'VRÀÐ¢æ6öÃÓÀÐ¢6öÇVÖç76–æsÓÀÐ¢†æFÆVÆVæwFƒÓ"ÀÐ¢†æFÆV†V–v‡CÓãPÐ¢Ð¢ Ð¢g&ÖRÒÆVvVæBævWEög&ÖR‚Ð¢g&ÖRç6WEöf6V6öÆ÷"‚wv†—FRrÐ¢g&ÖRç6WEöVFvV6öÆ÷"‚vw&’rÐ¢g&ÖRç6WEöÆ–æWv–GF‚ƒãRÐ¢ Ð¢ÇBçF–v‡EöÆ–÷WB‚Ð¢ÇBç6fVf–r‡6fU÷F‚ÂG“ÓSÂ&&÷…ö–æ6†W3ÒwF–v‡BrÂf6V6öÆ÷#Òwv†—FRrÐ¢ÇBæ6Æ÷6R‚Ð¢ Ð¢&–çB†b")É2Y»îKè¾[{.KùÞZÙƒ¢·6fU÷F‡Ò"Ð Ð Ð¦FVb6fU÷6VÖçF–5öÖ‡6VÖçF–5öÖ¢çææF'&’Â6fU÷Fƒ¢7G"ÂvÆö&Åö6Æ75ö–æfó¢F–7E¶–çBÂ7G%Ò“ Ð¢"".KùÞZÙŽx[ªnŠúÞK˜žY»î[›nyIþh‰{¹þŠêKúhò"" Ð¢&–çB†b%Æï	ù+âKùÞZÙŽx[ªnŠúÞK˜žY»ââââ"Ð¢ Ð¢6VÖçF–5ö–ÖvRÒ–ÖvRæg&öÖ'&’‡6VÖçF–5öÖæ7G—R†ççV–çC‚’Ð¢6VÖçF–5ö–ÖvRç6fR‡6fU÷F‚Ð¢&–çB†b")É2[{.KùÞZÙŽX‹¢·6fU÷F‡Ò"Ð¢ Ð¢Væ—VUö6Æ76W2ÒççVæ—VR‡6VÖçF–5öÖÐ¢&–çB†b%Æï	ù8¢ŠúÞK˜žY»î{¹þŠê¢"Ð¢&–çB†b"Òh¾X8þ{Ji[¢·6VÖçF–5öÖç6—¦S¢ÇÒ"Ð¢&–çB†b"Ò{¾XŠ¾i[˜xó¢¶ÆVâ‡Væ—VUö6Æ76W2—Ò"Ð¢&–çB†b%Æâ{¾XŠ¾Xˆn[ˆ3¢"Ð¢ Ð¢f÷"6Æ75ö–B–â6÷'FVB‡Væ—VUö6Æ76W2“ Ð¢6Æ75öæÖRÒvÆö&Åö6Æ75ö–æfòævWB†6Æ75ö–BÂb%Væ¶æ÷vå÷¶6Æ75ö–GÒ"Ð¢—†VÅö6÷VçBÒçç7VÒ‡6VÖçF–5öÖÓÒ6Æ75ö–BÐ¢W&6VçFvRÒ—†VÅö6÷VçBò6VÖçF–5öÖç6—¦R¢ Ð¢&–çB†b"Ò{¾XŠ²¶6Æ75ö–C£&GÒ‡¶6Æ75öæÖS£#7Ò“¢·—†VÅö6÷VçC£‚ÇÒX8þ{J‡·W&6VçFvS£Rã&gÒR’"Ð Ð Ð¦FVbf—7VÆ—¦Uö6ö×&—6öâ†÷&–v–æÅö6öÆ÷&VC¢–ÖvRä–ÖvRÂ Ð¢vVæW&FVEö6öÆ÷&VC¢–ÖvRä–ÖvRÀÐ¢FV6öFVE÷6VÖçF–3¢çææF'&’ÀÐ¢6öÆ÷%öÖ–æs¢F–7E¶–çBÂGWÆU¶–çBÂ–çBÂ–çEÕÒÀÐ¢6fU÷Fƒ¢7G"ÀÐ¢÷&–v–æÅ÷6—¦S¢GWÆRÒæöæR“ Ð¢"".XúþŠxnXÉnZûžjùB"" Ð¢&–çB‚%Æï	øê‚yIþh‰ZûžjùNXúþŠxnXÉbâââ"Ð¢ Ð¢–b÷&–v–æÅ÷6—¦R—2æ÷BæöæS Ð¢–bvVæW&FVEö6öÆ÷&VBç6—¦RÒ÷&–v–æÅ÷6—¦S Ð¢vVæW&FVEö6öÆ÷&VBÒvVæW&FVEö6öÆ÷&VBç&W6—¦R†÷&–v–æÅ÷6—¦RÂ–ÖvRäÄä5¤õ2Ð¢ Ð¢–b÷&–v–æÅö6öÆ÷&VBç6—¦RÒ÷&–v–æÅ÷6—¦S Ð¢÷&–v–æÅö6öÆ÷&VBÒ÷&–v–æÅö6öÆ÷&VBç&W6—¦R†÷&–v–æÅ÷6—¦RÂ–ÖvRääT$U5BÐ¢ Ð¢†V–v‡BÂv–GF‚ÒFV6öFVE÷6VÖçF–2ç6†PÐ¢&V6öÆ÷&VBÒçç¦W&÷2‚††V–v‡BÂv–GF‚Â2’ÂGG—SÖççV–çC‚Ð¢ Ð¢f÷"6Æ75ö–BÂ6öÆ÷"–â6öÆ÷%öÖ–æræ—FV×2‚“ Ð¢Ö6²ÒFV6öFVE÷6VÖçF–2ÓÒ6Æ75ö–@Ð¢&V6öÆ÷&VE¶Ö6µÒÒ6öÆ÷ Ð¢ Ð¢f–u÷v–GF‚Ò÷&–v–æÅö6öÆ÷&VBçv–GF‚¢0Ð¢f–uö†V–v‡BÒ÷&–v–æÅö6öÆ÷&VBæ†V–v‡@Ð¢ Ð¢6ö×&—6öâÒ–ÖvRææWr‚u$t"rÂ†f–u÷v–GF‚Âf–uö†V–v‡B’Ð¢6ö×&—6öâç7FR†÷&–v–æÅö6öÆ÷&VBÂƒÂ’Ð¢6ö×&—6öâç7FR†vVæW&FVEö6öÆ÷&VBÂ†÷&–v–æÅö6öÆ÷&VBçv–GF‚Â’Ð¢6ö×&—6öâç7FR„–ÖvRæg&öÖ'&’‡&V6öÆ÷&VB’Â†÷&–v–æÅö6öÆ÷&VBçv–GF‚¢"Â’Ð¢ Ð¢6ö×&—6öâç6fR‡6fU÷F‚Ð¢&–çB†b")É2ZûžjùNY»î[{.KùÞZÙƒ¢·6fU÷F‡Ò"Ð Ð¦FVbvVæW&FUö6†ævUöÖ6µög&öÕ÷6VÖçF–5öF–fb€Ð¢÷&–v–æÅ÷6VÖçF–3¢çææF'&’ÀÐ¢vVæW&FVE÷6VÖçF–3¢çææF'&’ÀÐ¢Ö–åö6†ævU÷6—¦S¢–çBÒÀÐ¢Ç•öÖ÷'†öÆöw“¢&ööÂÒG'VPÐ¢’ÓâçææF'&“ Ð¢"" Ð¢jùN‹è>XéþZx¾ŠúÞK˜žY»îY(ÎyIþh‰y¨NŠúÞK˜žY»îûÈÎyIþh‰XùŽXÉfÖ6°Ð¢ Ð¢&w3 Ð¢÷&–v–æÅ÷6VÖçF–3¢XéþZx¾ŠúÞK˜žY»â„‚ÂrÐ¢vVæW&FVE÷6VÖçF–3¢yIþh‰y¨NŠúÞK˜žY»â„‚Âr’ Ð¢Ö–åö6†ævU÷6—¦S¢iÈ[þXùŽXÉnXË®YùþZJ~[þûÈŽX8þ{Ji[ûÈžûÈÎ[þK¨îjÚNZJ~[þy¨NXùŽXÉnXË®YùþKÉ®Š*¾‹ø~kº@Ð¢Ç•öÖ÷'†öÆöw“¢iŠþY
n[©NyJŽ[Ú.hZÚni8ÞKÙÎkˆ^ynYš®Z; Ð¢ Ð¢&WGW&ç3 Ð¢6†ævUöÖ6³¢XùŽXÉnXË®YùöÖ6²†&ööÂ'&’žûÈÅG'V^ŠŽzK®XùyIþXùŽXÉny¨NX8þ{J Ð¢"" Ð¢&–çB‚%Æï	ùHÒjùN‹è>ŠúÞK˜žY»îyIþh‰XùŽXÉfÖ6²âââ"Ð¢ Ð¢2zîKùÞKŠNKŠ®ŠúÞK˜žY»î[®ZûŽKˆˆ{@Ð¢–b÷&–v–æÅ÷6VÖçF–2ç6†RÒvVæW&FVE÷6VÖçF–2ç6†S Ð¢&–çB†b.)ªûˆò‹>i[N[®Zûƒ¢¶vVæW&FVE÷6VÖçF–2ç6†WÒÓâ¶÷&–v–æÅ÷6VÖçF–2ç6†WÒ"Ð¢g&öÒ”Â–×÷'B–ÖvPÐ¢vVæW&FVE÷–ÂÒ–ÖvRæg&öÖ'&’†vVæW&FVE÷6VÖçF–2æ7G—R†ççV–çC‚’Ð¢vVæW&FVE÷–ÂÒvVæW&FVE÷–Âç&W6—¦R€Ð¢†÷&–v–æÅ÷6VÖçF–2ç6†U³ÒÂ÷&–v–æÅ÷6VÖçF–2ç6†U³Ò’Â Ð¢–ÖvRääT$U5@Ð¢Ð¢vVæW&FVE÷6VÖçF–2Òçæ'&’†vVæW&FVE÷–ÂÐ¢ Ð¢2yIþh‰Yû®zXùŽXÉfÖ6¾ûÉ®X8þ{JXÎKˆÞYÎy¨NYËikÐ¢6†ævUöÖ6²Ò†÷&–v–æÅ÷6VÖçF–2ÒvVæW&FVE÷6VÖçF–2Ð¢ Ð¢F÷FÅ÷—†VÇ2Ò÷&–v–æÅ÷6VÖçF–2ç6—¦PÐ¢6†ævU÷—†VÇ2Òçç7VÒ†6†ævUöÖ6²Ð¢6†ævU÷&F–òÒ6†ævU÷—†VÇ2òF÷FÅ÷—†VÇ0Ð¢ Ð¢&–çB†b"j8kX¾X‹XùŽXÉnX8þ{J¢¶6†ævU÷—†VÇ3¢ÇÒ‡¶6†ævU÷&F–ó¢ã"WÒ’"Ð¢ Ð¢22Xúþ˜žûÉ®kˆ^yn[þy¨NYš®Z;XË®YùðÐ¢2–bÇ•öÖ÷'†öÆöw’æBÖ–åö6†ævU÷6—¦Râ Ð¢2g&öÒ66—’–×÷'BæF–ÖvPÐ¢ Ð¢22z{¾™šN[þy¨N‹ùî˜	®YùðÐ¢2Æ&VÆVEö'&’ÂçVÕö6ö×öæVçG2ÒæF–ÖvRæÆ&VÂ†6†ævUöÖ6²Ð¢2&VÖ÷fVEö6ö×öæVçG2Ò Ð¢ Ð¢2f÷"6ö×öæVçEö–B–â&ævRƒÂçVÕö6ö×öæVçG2²“ Ð¢26ö×öæVçEöÖ6²Ò†Æ&VÆVEö'&’ÓÒ6ö×öæVçEö–BÐ¢26ö×öæVçE÷6—¦RÒçç7VÒ†6ö×öæVçEöÖ6²Ð¢ Ð¢2–b6ö×öæVçE÷6—¦RÂÖ–åö6†ævU÷6—¦S Ð¢26†ævUöÖ6µ¶6ö×öæVçEöÖ6µÒÒfÇ6PÐ¢2&VÖ÷fVEö6ö×öæVçG2³ÒÐ¢ Ð¢2–b&VÖ÷fVEö6ö×öæVçG2â Ð¢26ÆVæVE÷—†VÇ2Òçç7VÒ†6†ævUöÖ6²Ð¢2&–çB†b"kˆ^ynYîXùŽXÉnX8þ{J¢¶6ÆVæVE÷—†VÇ3¢ÇÒŽz{¾™šNK¨g·&VÖ÷fVEö6ö×öæVçG7ÞKŠ®[þXË®Yùò’"Ð¢ Ð¢&–çB‚.)ÈRXùŽXÉfÖ6¾yIþh‰ZèÎh‰"Ð¢&WGW&â6†ævUöÖ6°Ð¢2ÓÓÓÓÓÓÓÓÓÓÓÒKùÞyYžXéþiÈžy¨FÖ–îX{Þi[Ké¾YÞKºNŠÎKÛþyJ‚ÓÓÓÓÓÓÓÓÓÓÓÐÐ¦FVbÖ–â€Ð¢–ÖvU÷Fƒ¢÷F–öæÅ·7G%ÒÒæöæRÀÐ¢Ö6µ÷Fƒ¢÷F–öæÅ·7G%ÒÒæöæRÀÐ¢FF6WEöæÖS¢7G"Òv÷VæV'F†ÖrÀÐ¢F&vWEö6Æ75öæÖW3¢Æ—7E·7G%ÒÒæöæRÂ2KúîiKžûÉ®iJþhÈZI®KŠ®yºîj~{¾XŠ°Ð¢6fU÷Fƒ¢÷F–öæÅ·7G%ÒÒæöæRÀÐ¢6VVC¢÷F–öæÅ¶–çEÒÒæöæRÀÐ¢wV–Fæ6U÷66ÆS¢fÆöBÒ3ãÀÐ¢çVÕö–æfW&Væ6U÷7FW3¢–çBÒSÀÐ¢7G&VæwFƒ¢fÆöBÒãÀÐ¢“ Ð¢"" Ð¢YÞKºNŠÎXZ^Xú>X{Þi[ûÈÎiJþhÈZIn˜:ŽXø.i[‹é>XZPÐ¢ Ð¢KÛþyJŽzK®Kè³ Ð¢2XÙ^KŠ®{¾XŠ°Ð¢Ö–â‡F&vWEö6Æ75öæÖW3Õ²&'V–ÆF–æw2%ÒÐ¢ Ð¢2ZI®KŠ®{¾XŠ°Ð¢Ö–â‡F&vWEö6Æ75öæÖW3Õ²&'V–ÆF–æw2"Â'&öG2"Â&w&76ÆæB%ÒÐ¢"" Ð¢2›¹ŽŠêN˜XÞ{ÚàÐ¢–b–ÖvU÷F‚—2æöæS Ð¢–ÖvU÷F‚Ò"ö†öÖR÷W6W"öFF6WG2ô÷VäV'F„Ö÷G&–âÓÖöbÓöÖ6·2ó5öÖ6µö6†Våó2çF–b Ð¢ Ð¢–b6fU÷F‚—2æöæS Ð¢6fU÷F‚Ò"ö†öÖR÷W6W"ô¶æ÷t6†ævRõC$ÅôÖöFVÂöfÇW‚Öf–ÆÂÖf–æWGVæVB×&W7VÇBçær Ð¢ Ð¢–bF&vWEö6Æ75öæÖW2—2æöæS Ð¢F&vWEö6Æ75öæÖW2Ò²&'V–ÆF–æw2%ÐÐ¢ Ð¢&6UöÖöFVÅ÷F‚Ò"ö†öÖR÷W6W"òæ66†RöÖöFVÇ66÷Rö‡V"öÖöFVÇ2ô’ÔÖöFVÅ66÷RôdÅU‚ãÔf–ÆÂÖFWb Ð¢6†V6·ö–çEöF—"Ò"ö†öÖR÷W6W"ô¶æ÷t6†ævRõC$ÅôÖöFVÂö6†V6·ö–çBö6†V6·ö–çBÓƒ Ð¢ Ð¢G'“ Ð¢2‹>yJŽjŽ[ø>hêŽynX{Þi[ Ð¢&W7VÇBÒ'Vå÷C&Åö–æfW&Væ6R€Ð¢–ÖvU÷FƒÖ–ÖvU÷F‚ÀÐ¢Ö6³ÖÖ6µ÷F‚ÀÐ¢FF6WEöæÖSÖFF6WEöæÖRÀÐ¢F&vWEö6Æ75öæÖW3×F&vWEö6Æ75öæÖW2Â2KúîiKžûÉ®KÊXZ^ZI®KŠ®yºîj~{¾XŠ°Ð¢&6UöÖöFVÅ÷FƒÖ&6UöÖöFVÅ÷F‚ÀÐ¢6†V6·ö–çEöF—#Ö6†V6·ö–çEöF—"ÀÐ¢6fUö–çFW&ÖVF–FSÕG'VRÀÐ¢6VVC×6VVBÀÐ¢wV–Fæ6U÷66ÆSÖwV–Fæ6U÷66ÆRÀÐ¢çVÕö–æfW&Væ6U÷7FW3ÖçVÕö–æfW&Væ6U÷7FW2ÀÐ¢7G&VæwFƒ×7G&VæwF‚ÀÐ¢Ð¢ Ð¢2KùÞZÙŽZèÎi[N{¹>iéÀÐ¢Ö6²Ò&W7VÇE²vÖ6²uÐÐ¢FV6öFVE÷6VÖçF–5öÖÒ&W7VÇE²vFV6öFVE÷6VÖçF–5öÖuÐÐ¢÷WGWEö–ÖvRÒ&W7VÇE²vvVæW&FVEö–ÖvRuÐÐ¢6öÆ÷%öÖ–ærÒ&W7VÇE²v6öÆ÷%öÖ–æruÐÐ¢vÆö&Åö6Æ75ö–æfòÒ&W7VÇE²vvÆö&Åö6Æ75ö–æfòuÐÐ¢F&vWEö6Æ75ö–æfòÒ&W7VÇE²wF&vWEö6Æ75ö–æfòuÒ2KúîiKžûÉ®ˆë~Xùnh˜iÈžyºîj~{¾XŠ¾KúhðÐ¢÷&–v–æÅ÷6—¦RÒ&W7VÇE²v÷&–v–æÅ÷6—¦RuÐÐ¢6VÖçF–5öÖÒ&W7VÇE²v÷&–v–æÅ÷6VÖçF–5öÖuÐÐ¢6öÆ÷&VEöÖÒ&W7VÇE²v6öÆ÷&VE÷6VÖçF–5öÖuÐÐ¢÷WGWEö–ÖvRç6fR‡6fU÷F‚Ð¢ Ð¢2KùÞZÙŽX[nK¹n{¹>iéÀÐ¢ÆVvVæE÷6fU÷F‚Ò6fU÷F‚ç&WÆ6R‚rçærrÂuö6öÆ÷%öÆVvVæBçærrÐ¢7&VFUö6öÆ÷%öÆVvVæB†6öÆ÷%öÖ–ærÂvÆö&Åö6Æ75ö–æfòÂÆVvVæE÷6fU÷F‚Ð¢ Ð¢FV6öFVE÷6fU÷F‚Ò6fU÷F‚ç&WÆ6R‚rçærrÂuöFV6öFVE÷6VÖçF–2çærrÐ¢6fU÷6VÖçF–5öÖ†FV6öFVE÷6VÖçF–5öÖÂFV6öFVE÷6fU÷F‚ÂvÆö&Åö6Æ75ö–æfòÐ¢ Ð¢6ö×&—6öå÷6fU÷F‚Ò6fU÷F‚ç&WÆ6R‚rçærrÂuö6ö×&—6öâçærrÐ¢6öÆ÷&VEö–ÖvRÒ–ÖvRæg&öÖ'&’†6öÆ÷&VEöÖæ7G—R†ççV–çC‚’Ð¢f—7VÆ—¦Uö6ö×&—6öâ€Ð¢6öÆ÷&VEö–ÖvRÂ Ð¢÷WGWEö–ÖvRÂ Ð¢FV6öFVE÷6VÖçF–5öÖÀÐ¢6öÆ÷%öÖ–ærÀÐ¢6ö×&—6öå÷6fU÷F‚ÀÐ¢÷&–v–æÅ÷6—¦SÖ÷&–v–æÅ÷6—¦PÐ¢Ð¢ Ð¢2XˆniéÖ6¾XË®Yùþy¨NXùŽXÉbÒiJþhÈZI®KŠ®yºîj~{¾XŠ°Ð¢&–çB‚%Æï	ù8¢XˆniéÖ6¾XË®Yùþy¨N{¾XŠ¾XùŽXÉc¢"Ð¢÷&–v–æÅöÖ6¶VEö6Æ76W2ÒççVæ—VR‡6VÖçF–5öÖ¶Ö6µÒÐ¢FV6öFVEöÖ6¶VEö6Æ76W2ÒççVæ—VR†FV6öFVE÷6VÖçF–5öÖ¶Ö6µÒÐ¢ Ð¢&–çB†b"XéþZx¶Ö6¾XË®Yùþ{¾XŠ³¢µ¶vÆö&Åö6Æ75ö–æfòævWB†2ÂbuVæ¶æ÷vå÷¶7Òr’f÷"2–â÷&–v–æÅöÖ6¶VEö6Æ76W2–b2Ò×Ò"Ð¢&–çB†b"yIþh‰YæÖ6¾XË®Yùþ{¾XŠ³¢µ¶vÆö&Åö6Æ75ö–æfòævWB†2ÂbuVæ¶æ÷vå÷¶7Òr’f÷"2–âFV6öFVEöÖ6¶VEö6Æ76W2–b2Ò×Ò"Ð¢ Ð¢2j8iú^jøþKŠ®yºîj~{¾XŠ°Ð¢&–çB†b%Æï	øêòyºîj~{¾XŠ¾j8kX¾{¹>iéÃ¢"Ð¢f÷"F&vWEöæÖRÂ–æfò–âF&vWEö6Æ75ö–æfòæ—FV×2‚“ Ð¢F&vWEö–BÒ–æfõ²v–BuÐÐ¢–bF&vWEö–B–âFV6öFVEöÖ6¶VEö6Æ76W3 Ð¢F&vWE÷—†VÇ2Òçç7VÒ†FV6öFVE÷6VÖçF–5öÖ¶Ö6µÒÓÒF&vWEö–BÐ¢F&vWE÷&F–òÒF&vWE÷—†VÇ2òçç7VÒ†Ö6²Ð¢&–çB†b")ÈRw·F&vWEöæÖWÒr„”C¢·F&vWEö–GÒ’h‰X©þk{¾Xª"Ð¢&–çB†b"YÊ†Ö6¾XË®YùþXÚjùC¢·F&vWE÷&F–ó¢ã"WÒ‡·F&vWE÷—†VÇ7ÒX8þ{J’"Ð¢VÇ6S Ð¢&–çB†b")ªûˆòw·F&vWEöæÖWÒr„”C¢·F&vWEö–GÒ’iÊ®YÊ†Ö6¾XË®Yùþj8kX¾X‹"Ð¢ Ð¢&–çB‚%Æï	øè’hêŽynZèÎh‰ûÈ"Ð¢&–çB†b%Æï	ù8yIþh‰y¨Nih~K»c¢"Ð¢&–çB†b"âyIþh‰y¨N[Úžˆ›.Y»îX8ó¢·6fU÷F‡Ò"Ð¢&–çB†b""âXøÞ{Énzy¨Nx[ªnŠúÞK˜žY»ã¢¶FV6öFVE÷6fU÷F‡Ò"Ð¢&–çB†b"2âZûžjùNXúþŠxnXÉc¢¶6ö×&—6öå÷6fU÷F‡Ò"Ð¢&–çB†b"Bâš)Îˆ›.Y»îKè³¢¶ÆVvVæE÷6fU÷F‡Ò"Ð¢ Ð¢W†6WBW†6WF–öâ2S Ð¢&–çB†b.)ØÂhêŽyn‹ø~zˆ¾KŠÞX{®xë™IžŠúó¢¶WÒ"Ð¢–×÷'BG&6V&6°Ð¢G&6V&6²ç&–çEöW†2‚Ð Ð Ð¦–bõöæÖUõòÓÒ%õöÖ–åõò# Ð¢2iJþhÈYÞKºNŠÎXø.i[ Ð¢–×÷'B7—0Ð¢ Ð¢2zK®Kè¾yJŽk9S Ð¢2—F†öâ67&—Bç’–ÖvRçF–bÖ6²çær÷VæV'F†Ö&'V–ÆF–æw2Ç&öG2Æw&76ÆæB"÷WGWBçæpÐ¢ Ð¢–bÆVâ‡7—2æ&wb’â Ð¢F&vWEö6Æ76W2Ò7—2æ&we³EÒç7Æ—B‚rÂr’–bÆVâ‡7—2æ&wb’âBVÇ6R²&w&76ÆæB%ÐÐ¢ Ð¢Ö–â€Ð¢–ÖvU÷Fƒ×7—2æ&we³Ò–bÆVâ‡7—2æ&wb’âVÇ6RæöæRÀÐ¢Ö6µ÷Fƒ×7—2æ&we³%Ò–bÆVâ‡7—2æ&wb’â"VÇ6RæöæRÀÐ¢FF6WEöæÖS×7—2æ&we³5Ò–bÆVâ‡7—2æ&wb’â2VÇ6Rv÷VæV'F†ÖrÀÐ¢F&vWEö6Æ75öæÖW3×F&vWEö6Æ76W2ÀÐ¢6fU÷Fƒ×7—2æ&we³UÒ–bÆVâ‡7—2æ&wb’âRVÇ6RæöæPÐ¢Ð¢VÇ6S Ð¢2›¹ŽŠêNzK®Kè¾ûÉ®k{¾XªZI®KŠ®{¾XŠ°Ð¢Ö–â‡F&vWEö6Æ75öæÖW3Õ²&'V–ÆF–æw2"Â'&öG2%ÒÐ
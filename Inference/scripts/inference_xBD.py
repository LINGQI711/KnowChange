import torch
import numpy as np
from PIL import Image
import os
import glob
import json
import random
from torchvision import transforms
from scipy.ndimage import label

# Keep original imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import save_dataset_sample, convert_pipeline_class_info_to_t2l_format

def get_xbd_class_info():
    return {
        0: {'name': 'background', 'color': [0, 0, 0], 'hex': '#000000'},
        1: {'name': 'minor damage building', 'color': [154, 205, 50], 'hex': '#9ACD32'}, 
        2: {'name': 'major damage building', 'color': [255, 140, 0], 'hex': '#FF8C00'},  
        3: {'name': 'destroyed building', 'color': [255, 0, 0], 'hex': '#FF0000'},       
        4: {'name': 'unclassified building', 'color': [200, 200, 200], 'hex': '#C8C8C8'} 
    }

def generate_random_rect_mask(image_shape, min_ratio=0.1, max_ratio=0.3):
    """
    生成 Flux 专用的随机矩形遮罩 (10% - 30% 为白色，需要生成布局)
    """
    h, w = image_shape[:2]
    total_area = h * w
    mask = np.zeros((h, w), dtype=np.uint8)
    
    while True:
        rh = random.randint(int(h * 0.2), int(h * 0.8))
        rw = random.randint(int(w * 0.2), int(w * 0.8))
        area = rh * rw
        ratio = area / total_area
        if min_ratio <= ratio <= max_ratio:
            break
            
    top = random.randint(0, h - rh)
    left = random.randint(0, w - rw)
    
    mask[top:top+rh, left:left+rw] = 255
    return mask

def generate_mostly_repaint_mask(image_shape, keep_min=0.1, keep_max=0.3):
    """
    生成 Diffusion 专用的掩码：
    大部分区域为白色 (255, 重绘)，只随机保留一小块黑色区域 (0, 原图)。
    """
    h, w = image_shape[:2]
    # 1. 初始化全白 (全部重绘)
    mask = np.ones((h, w), dtype=np.uint8) * 255 
    
    total_area = h * w
    
    # 2. 随机生成一个矩形区域作为“保留区”(黑色)
    while True:
        rh = random.randint(int(h * 0.2), int(h * 0.8))
        rw = random.randint(int(w * 0.2), int(w * 0.8))
        area = rh * rw
        ratio = area / total_area
        # 控制保留区域的大小
        if keep_min <= ratio <= keep_max:
            break

    top = random.randint(0, h - rh)
    left = random.randint(0, w - rw)

    # 将该区域挖空 (设为0，保留原图)
    mask[top:top+rh, left:left+rw] = 0
    return mask

def apply_disaster_simulation(original_semantic, flux_semantic, flux_mask):
    """
    组合语义图 (基于连通域)
    """
    final_map = original_semantic.copy()
    
    # 1. 应用 Flux 生成的区域
    flux_region = (flux_mask == 255)
    final_map[flux_region] = flux_semantic[flux_region]
    
    # 2. 处理区域外的 Label 1 (基于连通域整体变化)
    outside_region = (flux_mask == 0)
    building_pixels = (original_semantic == 1) & outside_region
    
    if np.sum(building_pixels) == 0:
        return final_map

    labeled_array, num_features = label(building_pixels)
    
    if num_features > 0:
        instance_probs = np.random.rand(num_features + 1)
        new_class_lut = np.ones(num_features + 1, dtype=original_semantic.dtype)
        
        # 灾害比例逻辑
        mask_2 = (instance_probs < 0.4)
        mask_3 = (instance_probs >= 0.4) & (instance_probs < 0.7)
        mask_4 = (instance_probs >= 0.7) & (instance_probs < 0.8)
        
        new_class_lut[mask_2] = 2
        new_class_lut[mask_3] = 3
        new_class_lut[mask_4] = 4
        
        mapped_classes = new_class_lut[labeled_array]
        final_map[building_pixels] = mapped_classes[building_pixels]
        
    return final_map

if __name__ == "__main__":
    # 1. Configuration
    IMG_FILES = [
        "/home/user/datasets/xBD/data_Change3D_Format_512/train/t1/guatemala-volcano_00000000_disaster_0.png"
    ]
    MSK_FILES = [
        "/home/user/datasets/xBD/data_Change3D_Format_512/train/label1/guatemala-volcano_00000000_disaster_0.png"
    ]
    
    T2L_BASE_MODEL_PATH = "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev"
    T2L_CHECKPOINT_DIR = "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000"
    MODEL_PATH = "/home/user/datasets/local/HySCDG_Inpainting"
    CONTROLTEXTNET_PATH = "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet"
    UNET_PATH = "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet"
    MASK_TEST_SAVE_DIR = "/home/user/Gen/Test_xBD_PseudoChange"
    
    os.makedirs(MASK_TEST_SAVE_DIR, exist_ok=True)
    
    # 2. Init Models
    print("🚀 Initializing Models...")
    Flux_pipeline, _ = load_pipeline_with_lora(T2L_BASE_MODEL_PATH, T2L_CHECKPOINT_DIR)
    
    Diffusion_pipeline = CustomDualEncoderInpaintPipeline.from_pretrained_custom(
        style_model_path=MODEL_PATH,
        unet_path=UNET_PATH,
        vae_path=os.path.join(MODEL_PATH, "vae"),
        scheduler_path=os.path.join(MODEL_PATH, "scheduler"),
        conditioning_channels=320,
        torch_dtype=torch.float32,
        controltextnet_path=CONTROLTEXTNET_PATH,
    )

    # 3. Processing
    for i, img_path in enumerate(IMG_FILES): 
        msk_path = MSK_FILES[i]
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        
        print(f"\n{'='*60}")
        print(f"🖼️ Processing: {filename}")
        
        # Load Data
        pil_image = Image.open(img_path).convert("RGB")
        original_img_np = np.array(pil_image)
        original_mask_pil = Image.open(msk_path)
        original_mask_np = np.array(original_mask_pil) 
        
        current_class_info = get_xbd_class_info()
        current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
        
        # =======================================================
        # 4. Flux Preparation
        # =======================================================
        flux_mask_np = generate_random_rect_mask(original_img_np.shape, min_ratio=0.05, max_ratio=0.15)
        
        disaster_name = filename.split('_')[0] 
        flux_prompt = f"A remote sensing image after the {disaster_name} disaster"
        
        available_classes = ['major damage building', 'destroyed building', 'unclassified building']
        selected_target_class = random.choice(available_classes)
        
        print(f"📝 Flux Prompt: {flux_prompt}")
        print(f"🎯 Flux Target Class: {selected_target_class}")

        # =======================================================
        # 5. Flux Inference
        # =======================================================
        print("🚀 Flux Generating Layout...")
        t2l_result = run_t2l_inference_no_save(
            semantic_image_path=msk_path, 
            mask=flux_mask_np,              
            dataset_name='xBD',
            target_class_names=[selected_target_class], 
            pipe=Flux_pipeline,
            class_info=current_class_info_single,
            top_k=1,
        )
        t2l_semantic = t2l_result['decoded_semantic_map']
        
        # =======================================================
        # 6. Semantic Map Modification
        # =======================================================
        print("🔄 Applying Disaster Simulation to Semantics...")
        final_semantic_map = apply_disaster_simulation(
            original_semantic=original_mask_np,
            flux_semantic=t2l_semantic,
            flux_mask=flux_mask_np
        )
        
        # =======================================================
        # 7. Diffusion Generation & Mask Saving
        # =======================================================
        print("🎨 Preparing Diffusion Mask...")
        Diffusion_pipeline.class_info = current_class_info
        Diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

        # A. 生成基础掩码：大部分重绘，保留小部分
        base_repaint_mask = generate_mostly_repaint_mask(original_img_np.shape, keep_min=0.1, keep_max=0.3)
        
        # B. 找出语义改变区域
        semantic_change_mask = (original_mask_np != final_semantic_map)
        
        # C. 融合掩码：基础重绘 + 强制重绘语义变化区
        diff_mask = base_repaint_mask.copy()
        diff_mask[semantic_change_mask] = 255 
        
        # --- 💾 单独保存 Diffusion 遮罩 ---
        mask_save_path = os.path.join(MASK_TEST_SAVE_DIR, f"{base_name}_diff_mask.png")
        Image.fromarray(diff_mask).save(mask_save_path)
        print(f"💾 Saved Diffusion Mask to: {mask_save_path}")
        # -----------------------------------

        # 转换为 Tensor
        combined_masks_tensor = torch.from_numpy(diff_mask).float() / 255.0
        combined_masks_tensor = combined_masks_tensor.unsqueeze(0).unsqueeze(0).to(Diffusion_pipeline.device)

        # Embedding
        clip_embeddings_lut = Diffusion_pipeline._precompute_class_embeddings(device=Diffusion_pipeline.device)
        clip_embeddings = Diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut, semantic_label_map=final_semantic_map
        )
        
        tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0)
        
        print("🎨 Running Diffusion Inference...")
        images = Diffusion_pipeline(
            style_prompts=[flux_prompt],
            category_texts=[''],
            image=tensor_image, 
            negative_style_prompts=["low quality, blur"],
            num_inference_steps=30, 
            guidance_scale=10.0,
            controlnet_conditioning_scale=2.0, 
            return_dict=False,
            output_type='np', 
            clip_embeddings=clip_embeddings, 
            mask=combined_masks_tensor, 
            mode="inpainting"
        )
        
        # =======================================================
        # 8. Save Final Result
        # =======================================================
        log_data = {
            "image_name": filename,
            "flux_target": selected_target_class,
            "flux_prompt": flux_prompt,
            "diffusion_mask_repaint_ratio": np.sum(diff_mask>0) / diff_mask.size,
            "note": "Pseudo-change enabled"
        }
        
        save_dataset_sample(
            save_dir=MASK_TEST_SAVE_DIR,
            base_name=base_name,
            original_img_path=img_path,
            generated_img_np=images,
            original_semantic=original_mask_np,
            t2l_semantic=t2l_semantic,
            final_semantic=final_semantic_map,
            combined_masks=combined_masks_tensor,
            class_info=current_class_info,
            log_data=log_data,
            mask_transition=None,
            mask_style=None
        )

    print("\n🎉 All Tasks Completed!")

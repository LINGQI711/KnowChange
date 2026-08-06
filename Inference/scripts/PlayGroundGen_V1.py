import torch
import numpy as np
from PIL import Image
import os
import glob
import json
import random
from torchvision import transforms

# Keep original imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import save_dataset_sample, dataset_type_get, convert_pipeline_class_info_to_t2l_format
from vlm import VLMAgent 

if __name__ == "__main__":
    # 1. Path Configuration
    DATA_ROOT = "/home/user/datasets/dataset_release"
    IMG_DIR = "/home/user/KnowChange/Lab/Lab1/data/image"
    ANN_DIR = "/home/user/KnowChange/Lab/Lab1/data/label"
    T2L_BASE_MODEL_PATH = "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev"
    T2L_CHECKPOINT_DIR = "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000"
    MODEL_PATH = "/home/user/datasets/local/HySCDG_Inpainting"
    CONTROLTEXTNET_PATH = "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet"
    UNET_PATH = "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet"
    MASK_TEST_SAVE_DIR = "/home/user/Gen/Test"
    
    img_files_list = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")) + glob.glob(os.path.join(IMG_DIR, "*.png")) + glob.glob(os.path.join(IMG_DIR, "*.tif")))
    msk_files_list = sorted(glob.glob(os.path.join(ANN_DIR, "*.tif")) + glob.glob(os.path.join(ANN_DIR, "*.png")))
    
    # 2. Model Initialization
    print("🚀 Initializing Models...")
    agent = VLMAgent(provider="qwen", model="qwen3-vl-flash")
    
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

    # ==============================================================================
    # CONFIG: Start Index and Batch Size
    # ==============================================================================
    START_IDX = 7001
    BATCH_SIZE = 10
    END_IDX = START_IDX + BATCH_SIZE
    
    # Ensure we don't go out of bounds
    END_IDX = min(END_IDX, len(img_files_list))
    
    print(f"🔄 Starting Batch Processing: {BATCH_SIZE} images (Index {START_IDX} to {END_IDX-1})")

    # 3. Processing Loop
    # Slicing the list to process 10 images sequentially
    for i, img_path in enumerate(img_files_list[START_IDX : END_IDX]): 
        
        # Calculate the actual global index to match image and mask correctly
        current_global_index = START_IDX + i
        msk_path = msk_files_list[current_global_index] 
        
        print(f"\n{'='*60}")
        print(f"🖼️ Processing ({i+1}/{BATCH_SIZE}): {os.path.basename(img_path)}")
        print(f"🎭 Using Mask: {os.path.basename(msk_path)}")
        
        # Load Data
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        
        # Load Image (Used for VLM & Diffusion)
        pil_image = Image.open(img_path).convert("RGB")
        original_img_np = np.array(pil_image)
        
        # Load Mask (Gray Scale 0,1,2...)
        original_mask_pil = Image.open(msk_path)
        original_mask_np = np.array(original_mask_pil) 
        
        # Get Class Info
        current_dataset = dataset_type_get(img_path)
        current_class_info = get_class_info_for_dataset(current_dataset)
        # Format for Flux/Pipeline (Name only or Name->ID map)
        current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

        
        # print("🧠 VLM Analyzing...")
        # ==============================================================================
        # MODIFICATION START: Removed VLM Analysis, Hardcoded Class and Manual Mask
        # ==============================================================================
        
        # 1. Hardcode Target Class
        target_classes = ["playground"]
        print(f"🔧 Manual Override: Target Categories set to {target_classes}")

        # 2. Generate Manual Mask (Approx 0.2 - 0.3 of image area)
        H, W = original_img_np.shape[:2]
        mask_array = np.zeros((H, W), dtype=np.uint8)
        
        # We want area ratio ~ 0.25 (0.5 * 0.5)
        # Calculate dimensions for a random box
        box_w = int(W * 0.8)
        box_h = int(H * 0.8)
        
        # Random top-left corner
        # Ensure box fits within image
        x_start = random.randint(0, max(0, W - box_w))
        y_start = random.randint(0, max(0, H - box_h))
        
        # Set mask region to 255 (White)
        mask_array[y_start:y_start+box_h, x_start:x_start+box_w] = 255
        
        print(f"🔧 Manual Override: Generated mask with area ratio approx {((box_w*box_h)/(H*W)):.2f}")
        
        # ==============================================================================
        # MODIFICATION END
        # ==============================================================================
        
        print("📋 VLM Planning Transitions...")
        transition_plan = agent.suggest_comprehensive_transition_plan(
            image_input=original_img_np,
            mask_input=original_mask_np,    
            class_info=current_class_info,  
            instruction=None,  
            constraints="", 
            dataset_name=current_dataset
        )
        print(f"📋 Transition Plan: {transition_plan}")
        
        print("🖌️ VLM Planning Mask...")
        mask_plan = agent.suggest_balanced_mask_plan(
            image_input=original_img_np,
            mask_input=original_mask_np,    # Added mask input here too
            class_info=current_class_info,  # Added class info here too
            dataset_name=current_dataset,
            restricted_classes=["building"] 
        )
        if "playground" in target_classes:
            print("🔧 Injecting 'playground' class into class_info for Flux...")
            # 1. Determine a new ID (max existing ID + 1)
            new_id = max(current_class_info.keys()) + 1
            
            # 2. Add to current_class_info
            # Using magenta color #FF00FF to match SECOND dataset style
            current_class_info[new_id] = {
                'name': 'playground', 
                'color': [255, 0, 255], 
                'hex': '#FF00FF'
            }
            
            # 3. Re-generate the single format for T2L/Flux
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
            print(f"   -> Added 'playground' with ID {new_id}")
        # =======================================================
        # 5. Flux Layout Generation (T2L)
        # =======================================================
        print("🚀 Flux Generating Layout...")
        t2l_result = run_t2l_inference_no_save(
            semantic_image_path=msk_path, # Or use original_mask_np directly if supported
            mask=mask_array,              # Uses our manually generated mask
            dataset_name=current_dataset,
            target_class_names=target_classes, # Uses our hardcoded class
            pipe=Flux_pipeline,
            class_info=current_class_info_single,
            top_k=1
        )
        
        print(f"📝 Flux Color Prompt: {t2l_result.get('color_prompt', 'N/A')}")
        
        t2l_mask = t2l_result['mask']
        t2l_semantic = t2l_result['decoded_semantic_map']
        
        # =======================================================
        # 6. Refinement & Generation (MaskGet + Diffusion)
        # =======================================================
        print("🎨 Final Generation...")
        Diffusion_pipeline.class_info = current_class_info
        Diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

        modified_semantic, combined_masks, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer(
            self=Diffusion_pipeline,
            input_semantic=t2l_semantic,
            input_mask=t2l_mask,
            class_info=current_class_info_single,
            transition_plan=transition_plan,
            mask_plan=mask_plan,
            min_area=300
        )

        # Embedding & Inference
        clip_embeddings_lut = Diffusion_pipeline._precompute_class_embeddings(device=Diffusion_pipeline.device)
        clip_embeddings = Diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut, semantic_label_map=modified_semantic
        )
        
        tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0)
        
        images = Diffusion_pipeline(
            style_prompts=[''], category_texts=[''],
            image=tensor_image, negative_style_prompts=[" "],
            num_inference_steps=30, guidance_scale=10.0,
            controlnet_conditioning_scale=2.0, return_dict=False,
            output_type='np', clip_embeddings=clip_embeddings, mask=combined_masks, mode="inpainting"
        )
        
        # =======================================================
        # 7. Logging
        # =======================================================
        log_data = {
            "image_name": filename,
            "dataset": current_dataset,
            "vlm_target_classes": target_classes,
            "vlm_transition_plan": transition_plan,
            "vlm_mask_plan": mask_plan,
            "flux_prompt_used": t2l_result.get('color_prompt', ''),
            "actual_actions": action_infos,
        }
        
        save_dataset_sample(
            save_dir=MASK_TEST_SAVE_DIR,
            base_name=base_name,
            original_img_path=img_path,
            generated_img_np=images,
            original_semantic=original_mask_np,
            t2l_semantic=t2l_semantic,
            final_semantic=modified_semantic,
            combined_masks=combined_masks,
            class_info=current_class_info,
            log_data=log_data,
            mask_transition= mask_transition_3d,
            mask_style=mask_style_3d
        )

    print("\n🎉 All 10 Images Processed Successfully!")
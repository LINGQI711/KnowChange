import torch
import numpy as np
from PIL import Image
import os
import glob
import json
from torchvision import transforms

# Keep original imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import save_dataset_sample, dataset_type_get, convert_pipeline_class_info_to_t2l_format
from vlm import VLMAgent 

if __name__ == "__main__":
    # =======================================================
    # 1. Path Configuration (Modified for SECOND Dataset)
    # =======================================================

    
    # SECOND 通常结构: train/im1, train/label1
    IMG_DIR = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND/train/t1"
    ANN_DIR = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND/train/label1"
    
    T2L_BASE_MODEL_PATH = "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev"
    T2L_CHECKPOINT_DIR = "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000"
    MODEL_PATH = "/home/user/datasets/local/HySCDG_Inpainting"
    CONTROLTEXTNET_PATH = "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet"
    UNET_PATH = "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet"
    
    # 输出目录
    MASK_TEST_SAVE_DIR = "/home/user/Gen/Test_SECOND"
    os.makedirs(MASK_TEST_SAVE_DIR, exist_ok=True)
    
    # 加载文件列表
    img_files_list = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    msk_files_list = sorted(glob.glob(os.path.join(ANN_DIR, "*.png")))
    
    # 简单的对齐检查 (确保文件名一致)
    img_dict = {os.path.basename(p): p for p in img_files_list}
    valid_pairs = []
    for msk_p in msk_files_list:
        name = os.path.basename(msk_p)
        if name in img_dict:
            valid_pairs.append((img_dict[name], msk_p))
            
    print(f"📊 Found {len(valid_pairs)} valid image-mask pairs in SECOND dataset.")

    # =======================================================
    # 2. Model Initialization
    # =======================================================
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

    # =======================================================
    # 3. Processing Loop
    # =======================================================
    # 这里为了测试取前 5 张，正式跑可以去掉切片 [:5]
    for i, (img_path, msk_path) in enumerate(valid_pairs[:5]): 
        
        print(f"\n{'='*60}")
        print(f"🖼️ Processing ({i+1}): {os.path.basename(img_path)}")
        
        # Load Data
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        
        # Load Image
        pil_image = Image.open(img_path).convert("RGB")
        original_img_np = np.array(pil_image)
        
        # Load Mask (SECOND labels are usually 0-5)
        original_mask_pil = Image.open(msk_path)
        original_mask_np = np.array(original_mask_pil) 
        
        # Get Class Info
        # 🔥 显式指定数据集名称，确保加载 SECOND 的类别定义 (Tree, Low Veg, Building, etc.)
        current_dataset = 'SECOND' 
        current_class_info = get_class_info_for_dataset(current_dataset)
        current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
        
        # =======================================================
        # 4. VLM Tasks
        # =======================================================
        print("🧠 VLM Analyzing...")
        target_classes, boxes, mask_array = agent.analyze_natural(
            image_input=original_img_np,    
            mask_input=original_mask_np,    
            class_info=current_class_info,  
            dataset_name=current_dataset
        )
        print(f"🤖 VLM Suggested Categories: {target_classes}")
        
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
            mask_input=original_mask_np,    
            class_info=current_class_info,  
            dataset_name=current_dataset,
            # SECOND 数据集中，通常我们限制 'building'(4) 或 'tree'(1) 的生成
            restricted_classes=["building"] 
        )

        # =======================================================
        # 5. Flux Layout Generation (T2L)
        # =======================================================
        print("🚀 Flux Generating Layout...")
        t2l_result = run_t2l_inference_no_save(
            semantic_image_path=msk_path, 
            mask=mask_array,
            dataset_name=current_dataset,
            target_class_names=target_classes,
            pipe=Flux_pipeline,
            class_info=current_class_info_single,
            top_k=3 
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

    print("\n🎉 All Tasks Completed!")

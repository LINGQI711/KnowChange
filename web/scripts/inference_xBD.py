import torch
import numpy as np
from PIL import Image
from typing import Union, Dict
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rasterio
import matplotlib.pyplot as plt
import glob
import json
from models import CustomDualEncoderInpaintPipeline
from models import MaskgetPipeline
from utils import create_ppt_from_images
import cv2
from utils import (
        save_results,
        visualize_changes_on_generated_image
)
from transformers import CLIPTextModel, CLIPTokenizer
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import json
from matplotlib.colors import to_hex
from utils import convert_semantic_map_to_combined, build_extended_class_info,dataset_type_get
from models import run_t2l_inference
from utils import load_jsonl_map,save_experiment_results,save_dataset_sample
from utils import build_class_info_for_image,save_visualization_pair,convert_pipeline_class_info_to_t2l_format,random_drop_classes
from vlm import VLMAgent 
from models import load_pipeline_with_lora
from models import run_t2l_inference_no_save
from models import get_class_info_for_dataset
import torch
import torchvision.transforms as transforms

if __name__ == "__main__":
    DATA_ROOT = "/home/qiyaoyi/qyy/qyy/dataset/qyy_dataset/dataset_release"
    IMG_DIR = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/data/image"
    ANN_DIR = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/data/label"
    JSONL_PATH = os.path.join(DATA_ROOT, "skysa_dataset.jsonl")
    MODEL_PATH = "/home/qiyaoyi/qyy/qyy/dataset/qyy_dataset/local/HySCDG_Inpainting"
    CONTROLTEXTNET_PATH = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/checkpoints_01_05/checkpoint-full fine-tuning-step-42000-Controltextnet-third_controltextnet"
    UNET_PATH = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/checkpoints_01_05/checkpoint-full fine-tuning-step-42000-Controltextnet-third_unet"
    T2L_BASE_MODEL_PATH = "/home/qiyaoyi/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev"
    T2L_CHECKPOINT_DIR = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/T2L_Model/checkpoint_10_29/checkpoint-270000"
    MASK_TEST_SAVE_DIR = "/home/qiyaoyi/qyy/qyy/Gen/Test"
    
    img_files_list = sorted(
        glob.glob(os.path.join(IMG_DIR, "*.jpg")) + 
        glob.glob(os.path.join(IMG_DIR, "*.png")) + 
        glob.glob(os.path.join(IMG_DIR, "*.tif"))
    )
    msk_files_list = sorted(
        glob.glob(os.path.join(ANN_DIR, "*.tif")) + 
        glob.glob(os.path.join(ANN_DIR, "*.png"))
    )
    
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

    for i, img_path in enumerate(img_files_list[0:10]):
        msk_path = msk_files_list[i]
        print(f"\n{'='*60}")
        print(f"🖼️ 正在处理 ({i+1}/{len(img_files_list)}): {os.path.basename(img_path)}")
        original_mask_pil = Image.open(msk_path)
        original_mask_np = np.array(original_mask_pil)
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        
        # 1. 准备数据信息
        current_dataset = dataset_type_get(img_path)
        current_class_info = get_class_info_for_dataset(current_dataset)
        current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
        
        # 2. VLM 分析
        target_classes, boxes, mask_array = agent.analyze(
            image_input=img_path,
            dataset_name=current_dataset
        )
        print(f"🤖 VLM 建议类别: {target_classes}")
        transition_plan=[]
        # transition_plan = agent.suggest_transition_plan(
        #     image_input=img_path,
        #     instruction=None,  
        #     constraints="", 
        #     dataset_name=current_dataset
        # ) 
        print(f"📋 替换计划: {transition_plan}")
        mask_plan=[]
        # mask_plan = agent.suggest_mask_generation_plan(
        #     image_input=img_path,
        #     dataset_name=current_dataset,
        #     restricted_classes=["building", "road"] 
        # )
        print(f"🖌️ 遮罩计划: {mask_plan}")

        # 3. T2L 布局生成 (Flux)
        t2l_result = run_t2l_inference_no_save(
            semantic_image_path=msk_path,
            mask=mask_array,
            dataset_name=current_dataset,
            target_class_names=target_classes,
            pipe=Flux_pipeline,
            class_info=current_class_info_single
        )
        instruction = "Simulate a 7.0 magnitude earthquake with heavy destruction."
        damage_plan, updated_class_info = agent.suggest_disaster_damage_plan(
            image_input=img_path,
            existing_class_info=current_class_info,
            instruction=instruction
        )
        updated_class_info_single = convert_pipeline_class_info_to_t2l_format(updated_class_info)
        t2l_mask = t2l_result['mask']
        t2l_semantic = t2l_result['decoded_semantic_map']
        
        # 4. 类别替换与遮罩生成 (VLM Guided)
        Diffusion_pipeline.class_info = updated_class_info
        Diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=updated_class_info)

        modified_semantic, combined_masks, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_disaster_guided_style_transfer(
                self=Diffusion_pipeline,
                input_semantic=t2l_semantic,      # 基于 Flux 的语义图修改
                input_mask=t2l_mask,              # 包含 Flux 的 mask
                class_info=updated_class_info_single, # 使用 name:id 格式
                transition_plan=transition_plan,  # 常规变换 (可空)
                mask_plan=mask_plan,              # 背景重绘计划
                damage_plan=damage_plan,          # 🆕 传入刚刚生成的损伤计划
                min_area=300
            )
        modified_semantic, dropped_ids = random_drop_classes(
            modified_semantic, 
            updated_class_info, 
            drop_rate=0.0, 
            background_id=0 # 请根据你的数据集确认背景 ID 是否为 0
        )
        # 5. 生成控制条件 Embeddings
        clip_embeddings_lut = Diffusion_pipeline._precompute_class_embeddings(device=Diffusion_pipeline.device)
        clip_embeddings = Diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut, semantic_label_map=modified_semantic
        )
        
        # 6. 加载图像并推理 (Diffusion)
        pil_image = Image.open(img_path).convert("RGB")
        tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0) # [1, 3, H, W]
        
        images = Diffusion_pipeline(
            style_prompts=['A remote sensing image after volcano disaster"'], category_texts=[''],
            image=tensor_image, negative_style_prompts=[" "],
            num_inference_steps=30, guidance_scale=10.0,
            controlnet_conditioning_scale=2.0, return_dict=False,
            output_type='np', clip_embeddings=clip_embeddings, mask=combined_masks, mode="inpainting"
        )
        
        # 7. 🔥 保存所有结果与日志 🔥
        
        # 构建日志数据
        log_data = {
            "image_name": filename,
            "dataset": current_dataset,
            "vlm_target_classes": target_classes,
            "vlm_transition_plan": transition_plan,
            "vlm_mask_plan": mask_plan,
            "actual_actions": action_infos, # 记录实际替换了多少个区域，面积多少等
        }
        
        save_dataset_sample(
            save_dir=MASK_TEST_SAVE_DIR,
            base_name=base_name,
            original_img_path=img_path,
            generated_img_np=images,
            original_semantic=original_mask_np,  # 1. 原始 Mask 文件
            t2l_semantic=t2l_semantic,           # 2. Flux 生成的 Mask
            final_semantic=modified_semantic,    # 3. VLM 修改后的最终 Mask
            combined_masks=combined_masks,
            class_info=updated_class_info,
            log_data=log_data,
            mask_transition = mask_transition_3d,
            mask_style = mask_style_3d
        )

    print("\n🎉 所有测试任务完成！")
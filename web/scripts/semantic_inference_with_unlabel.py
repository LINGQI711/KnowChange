import torch
import numpy as np
from PIL import Image
from typing import Union, Dict, List, Any, Optional
import os
import sys
import glob
import json
import random
from pathlib import Path
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

# 添加项目根目录到环境变量
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Custom Modules
from models import (
    CustomDualEncoderInpaintPipeline,
    MaskgetPipeline,
    load_pipeline_with_lora,
    run_t2l_inference_no_save,
    get_class_info_for_dataset
)
from utils import (
    save_results,
    visualize_changes_on_generated_image,
    convert_semantic_map_to_combined,
    build_extended_class_info,
    dataset_type_get,
    load_jsonl_map,
    save_experiment_results,
    save_dataset_sample,
    build_class_info_for_image,
    save_visualization_pair,
    convert_pipeline_class_info_to_t2l_format,
    random_drop_classes
)
from vlm import VLMAgent 

def load_models(config):
    """
    集中加载所有需要的模型
    """
    print("🚀 Loading Models...")
    
    # 1. Load VLM Agent
    agent = VLMAgent(provider=config['vlm_provider'], model=config['vlm_model'])
    print("✅ VLM Agent Loaded.")

    # 2. Load Flux Pipeline (T2L)
    Flux_pipeline, _ = load_pipeline_with_lora(config['t2l_base_model'], config['t2l_lora_path'])
    print("✅ Flux Pipeline Loaded.")

    # 3. Load Diffusion Pipeline (CustomDualEncoder)
    Diffusion_pipeline = CustomDualEncoderInpaintPipeline.from_pretrained_custom(
        style_model_path=config['style_model_path'],
        unet_path=config['unet_path'],
        vae_path=os.path.join(config['style_model_path'], "vae"),
        scheduler_path=os.path.join(config['style_model_path'], "scheduler"),
        conditioning_channels=320,
        torch_dtype=torch.float32,
        controltextnet_path=config['controltextnet_path'],
    )
    print("✅ Diffusion Pipeline Loaded.")
    
    return agent, Flux_pipeline, Diffusion_pipeline

def process_single_image(img_path, msk_path, dataset_name, save_dir, agent, Flux_pipeline, Diffusion_pipeline):
    """
    处理单张图片的核心逻辑
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image file not found: {img_path}")
    if not os.path.exists(msk_path):
        raise FileNotFoundError(f"Mask file not found: {msk_path}")

    filename = os.path.basename(img_path)
    base_name = os.path.splitext(filename)[0]
    
    print(f"\n{'='*60}")
    print(f"🖼️ 正在处理: {filename}")
    print(f"📂 数据集: {dataset_name}")
    
    # 读取原始掩码
    original_mask_pil = Image.open(msk_path)
    original_mask_np = np.array(original_mask_pil)

    # 1. 准备数据信息
    # 强制使用传入的 dataset_name (xbd)
    current_dataset = dataset_name 
    current_class_info = get_class_info_for_dataset(current_dataset)
    current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
    # 2. VLM 分析
    print("🔍 Running VLM Analysis...")
    target_classes, boxes, mask_array = agent.analyze(
        image_input=img_path,
        dataset_name=current_dataset
    )
    print(f"🤖 VLM 建议类别: {target_classes}")
    
    transition_plan = agent.suggest_transition_plan(
        image_input=img_path,
        instruction=None,  
        constraints="", 
        dataset_name=current_dataset
    ) 
    print(f"📋 替换计划: {transition_plan}")
    
    mask_plan = agent.suggest_mask_generation_plan(
        image_input=img_path,
        dataset_name=current_dataset,
        restricted_classes=["building", "road"] 
    )
    print(f"🖌️ 遮罩计划: {mask_plan}")

    # 3. T2L 布局生成 (Flux)
    print("🎨 Running Flux (T2L) Inference...")
    t2l_result = run_t2l_inference_no_save(
        semantic_image_path=msk_path,
        mask=mask_array,
        dataset_name=current_dataset,
        target_class_names=target_classes,
        pipe=Flux_pipeline,
        class_info=current_class_info_single
    )
    
    t2l_mask = t2l_result['mask']
    t2l_semantic = t2l_result['decoded_semantic_map']
    
    # 4. 类别替换与遮罩生成 (VLM Guided)
    print("🔄 Running Style Transfer & Mask Generation...")
    Diffusion_pipeline.class_info = current_class_info
    Diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

    modified_semantic, combined_masks, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer(
        self=Diffusion_pipeline,
        input_semantic=t2l_semantic,
        input_mask=t2l_mask,
        class_info=current_class_info_single, # 这里使用 name:id 的字典
        transition_plan=transition_plan,
        mask_plan=mask_plan,
        min_area=300
    )
    
    # Random Drop logic
    modified_semantic, dropped_ids = random_drop_classes(
        modified_semantic, 
        current_class_info, 
        drop_rate=0.0, 
        background_id=0 
    )

    # 5. 生成控制条件 Embeddings
    clip_embeddings_lut = Diffusion_pipeline._precompute_class_embeddings(device=Diffusion_pipeline.device)
    clip_embeddings = Diffusion_pipeline.generate_clip_embeddings_from_labels_out(
        class_clip_embeddings_np=clip_embeddings_lut, semantic_label_map=modified_semantic
    )
    
    # 6. 加载图像并推理 (Diffusion)
    print("🖌️ Running Diffusion Inpainting...")
    pil_image = Image.open(img_path).convert("RGB")
    tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0) # [1, 3, H, W]
    
    images = Diffusion_pipeline(
        style_prompts=[''], category_texts=[''],
        image=tensor_image, negative_style_prompts=[" "],
        num_inference_steps=30, guidance_scale=10.0,
        controlnet_conditioning_scale=2.0, return_dict=False,
        output_type='np', clip_embeddings=clip_embeddings, mask=combined_masks, mode="inpainting"
    )
    
    # 7. 保存结果
    print(f"💾 Saving results to {save_dir}...")
    log_data = {
        "image_name": filename,
        "dataset": current_dataset,
        "vlm_target_classes": target_classes,
        "vlm_transition_plan": transition_plan,
        "vlm_mask_plan": mask_plan,
        "actual_actions": action_infos,
    }
    
    save_dataset_sample(
        save_dir=save_dir,
        base_name=base_name,
        original_img_path=img_path,
        generated_img_np=images,
        original_semantic=original_mask_np,
        t2l_semantic=t2l_semantic,
        final_semantic=modified_semantic,
        combined_masks=combined_masks,
        class_info=current_class_info,
        log_data=log_data
    )
    print(f"✅ Finished: {filename}")

if __name__ == "__main__":
    # ================= 配置区域 =================
    
    # 输入文件路径配置
    TARGET_IMG_PATH = "/home/share/rs_datasets/xBD/img1/guatemala-volcano_00000000_pre_disaster_r0_c1.png"
    TARGET_MASK_PATH = "/home/share/rs_datasets/xBD/slabel1/guatemala-volcano_00000000_pre_disaster_r0_c1.png"
    DATASET_NAME = "xBD" 
    
    # 输出目录配置
    SAVE_DIR = "/home/qiyaoyi/qyy/qyy/Gen/Test_xBD"
    
    # 模型路径配置
    MODEL_CONFIG = {
        "style_model_path": "/home/qiyaoyi/qyy/qyy/dataset/qyy_dataset/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/checkpoints_01_05/checkpoint-full fine-tuning-step-18000-Controltextnet-third_controltextnet",
        "unet_path": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/checkpoints_01_05/checkpoint-full fine-tuning-step-18000-Controltextnet-third_unet",
        "t2l_base_model": "/home/qiyaoyi/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_lora_path": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/T2L_Model/checkpoint_10_29/checkpoint-270000",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash"
    }
    
    # 随机种子 (可选)
    SEED = 42
    
    # ==========================================

    # 1. 设置随机种子
    if SEED is not None:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

    # 2. 确保输出目录存在
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 3. 加载模型
    agent, Flux_pipeline, Diffusion_pipeline = load_models(MODEL_CONFIG)

    # 4. 执行处理
    try:
        process_single_image(
            img_path=TARGET_IMG_PATH, 
            msk_path=TARGET_MASK_PATH,
            dataset_name=DATASET_NAME,
            save_dir=SAVE_DIR, 
            agent=agent, 
            Flux_pipeline=Flux_pipeline, 
            Diffusion_pipeline=Diffusion_pipeline
        )
        print("\n🎉 任务执行成功！")
    except Exception as e:
        print(f"\n❌ 任务执行失败: {e}")
        import traceback
        traceback.print_exc()
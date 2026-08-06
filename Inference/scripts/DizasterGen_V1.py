import os
import sys
import glob
import json
import torch
import numpy as np
import cv2
import random
import shutil
import time
import multiprocessing
from multiprocessing import Process, Queue
from PIL import Image
from torchvision import transforms
from scipy.ndimage import label

# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import save_dataset_sample, convert_pipeline_class_info_to_t2l_format

# ==========================================
# 1. 核心逻辑函数
# ==========================================

def get_xbd_class_info():
    return {
        0: {'name': 'background', 'color': [0, 0, 0], 'hex': '#000000'},
        1: {'name': 'minor damage building', 'color': [154, 205, 50], 'hex': '#9ACD32'}, 
        2: {'name': 'major damage building', 'color': [255, 140, 0], 'hex': '#FF8C00'},  
        3: {'name': 'destroyed building', 'color': [255, 0, 0], 'hex': '#FF0000'},       
        4: {'name': 'unclassified building', 'color': [200, 200, 200], 'hex': '#C8C8C8'} 
    }

def generate_random_rect_mask(image_shape, min_ratio=0.1, max_ratio=0.3):
    """Flux 专用：生成 10%-30% 的随机矩形区域 (255)"""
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
    """Diffusion 专用：大部分重绘(255)，随机保留一小块(0)"""
    h, w = image_shape[:2]
    mask = np.ones((h, w), dtype=np.uint8) * 255 
    total_area = h * w
    
    while True:
        rh = random.randint(int(h * 0.2), int(h * 0.8))
        rw = random.randint(int(w * 0.2), int(w * 0.8))
        area = rh * rw
        ratio = area / total_area
        if keep_min <= ratio <= keep_max:
            break

    top = random.randint(0, h - rh)
    left = random.randint(0, w - rw)
    mask[top:top+rh, left:left+rw] = 0 # 挖空，保留原图
    return mask

def apply_disaster_simulation(original_semantic, flux_semantic, flux_mask):
    """基于连通域的灾害模拟 (增加了保留未受损建筑的比例)"""
    final_map = original_semantic.copy()
    
    # 1. Flux 区域 (强制应用 Flux 生成的结果)
    flux_region = (flux_mask == 255)
    final_map[flux_region] = flux_semantic[flux_region]
    
    # 2. 区域外 Label 1 随机变化
    outside_region = (flux_mask == 0)
    building_pixels = (original_semantic == 1) & outside_region
    
    if np.sum(building_pixels) == 0:
        return final_map

    labeled_array, num_features = label(building_pixels)
    
    if num_features > 0:
        # 生成随机概率 [0.0, 1.0]
        instance_probs = np.random.rand(num_features + 1)
        
        new_class_lut = np.ones(num_features + 1, dtype=original_semantic.dtype)
        
        # --- 概率分布调整 ---
        # 0.00 - 0.50 : 保持 Label 1 (50% 概率不发生变化)
        # 0.50 - 0.75 : 变为 Label 2 (Major Damage, 25%)
        # 0.75 - 0.90 : 变为 Label 3 (Destroyed, 15%)
        # 0.90 - 1.00 : 变为 Label 4 (Unclassified, 10%)
        
        mask_2 = (instance_probs >= 0.30) & (instance_probs < 0.65)
        mask_3 = (instance_probs >= 0.65) & (instance_probs < 0.90)
        mask_4 = (instance_probs >= 0.90)
        
        new_class_lut[mask_2] = 2
        new_class_lut[mask_3] = 3
        new_class_lut[mask_4] = 4
        
        mapped_classes = new_class_lut[labeled_array]
        final_map[building_pixels] = mapped_classes[building_pixels]
        
    return final_map


# ==========================================
# 2. Worker 进程逻辑
# ==========================================

def gpu_worker_process(gpu_id, config, task_queue, save_dir):
    """
    每个 Worker 负责：加载模型 -> 循环取任务 -> 处理 -> 保存
    """
    print(f"🔧 [Worker-{gpu_id}] 正在初始化 (PID: {os.getpid()})...")
    
    device = torch.device(f"cuda:{gpu_id}")
    
    try:
        # 1. 加载 Flux
        Flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device=device
        )
        
        # 2. 加载 Diffusion
        Diffusion_pipeline = CustomDualEncoderInpaintPipeline.from_pretrained_custom(
            style_model_path=config["model_path"],
            unet_path=config["unet_path"],
            vae_path=os.path.join(config["model_path"], "vae"),
            scheduler_path=os.path.join(config["model_path"], "scheduler"),
            conditioning_channels=320,
            torch_dtype=torch.float32,
            controltextnet_path=config["controltextnet_path"],
            device=device
        )
        
        print(f"✅ [Worker-{gpu_id}] 模型加载完毕，准备处理任务。")
        
        while True:
            try:
                task = task_queue.get(timeout=5) 
            except Exception:
                print(f"👋 [Worker-{gpu_id}] 队列为空，任务结束。")
                break
            
            img_path, msk_path = task
            filename = os.path.basename(img_path)
            base_name = os.path.splitext(filename)[0]
            
            final_save_path = os.path.join(save_dir, "img2", f"{base_name}.png")
            if os.path.exists(final_save_path):
                print(f"⏭️ [Worker-{gpu_id}] 跳过已存在: {filename}")
                continue

            print(f"🚀 [Worker-{gpu_id}] 处理: {filename}")
            
            try:
                # --- 数据加载 ---
                pil_image = Image.open(img_path).convert("RGB")
                original_img_np = np.array(pil_image)
                original_mask_pil = Image.open(msk_path)
                original_mask_np = np.array(original_mask_pil)
                
                current_class_info = get_xbd_class_info()
                current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
                
                # --- A. Flux 步骤 ---
                flux_mask_np = generate_random_rect_mask(original_img_np.shape, min_ratio=0.02, max_ratio=0.1)
                
                disaster_name = filename.split('_')[0]
                flux_prompt = f"A remote sensing image after the {disaster_name} disaster"
                
                available_classes = ['major damage building', 'destroyed building', 'unclassified building']
                selected_target_class = random.choice(available_classes)
                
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
                
                # --- B. 语义模拟 ---
                final_semantic_map = apply_disaster_simulation(
                    original_semantic=original_mask_np,
                    flux_semantic=t2l_semantic,
                    flux_mask=flux_mask_np
                )
                
                # --- C. Diffusion 准备 ---
                Diffusion_pipeline.class_info = current_class_info
                Diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)
                
                # C.1 生成基础遮罩 (大部分重绘，制造环境光)
                base_repaint_mask = generate_mostly_repaint_mask(original_img_np.shape, keep_min=0.2, keep_max=0.4)
                
                # C.2 逻辑融合遮罩
                # 1. 找出未变化的建筑物 (原图是1 且 新图也是1) -> 必须保护 (设为0)
                unchanged_buildings = (original_mask_np == 1) & (final_semantic_map == 1)
                
                # 2. 找出语义变化的区域 (Flux区域 + 随机损坏区域) -> 必须重绘 (设为255)
                semantic_change_mask = (original_mask_np != final_semantic_map)
                
                diff_mask = base_repaint_mask.copy()
                
                # 优先级：重绘 > 保护 > 基础背景
                # 先把未变化的建筑物“挖”出来，保护住
                diff_mask[unchanged_buildings] = 0
                
                # 再把变化的区域填回去，强制重绘
                diff_mask[semantic_change_mask] = 255 
                
                # C.3 保存遮罩
                mask_save_path = os.path.join(save_dir, f"{base_name}_diff_mask.png")
                Image.fromarray(diff_mask).save(mask_save_path)
                
                # C.4 Tensor 转换
                combined_masks_tensor = torch.from_numpy(diff_mask).float() / 255.0
                combined_masks_tensor = combined_masks_tensor.unsqueeze(0).unsqueeze(0).to(device)
                
                # C.5 Embedding
                clip_embeddings_lut = Diffusion_pipeline._precompute_class_embeddings(device=device)
                clip_embeddings = Diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                    class_clip_embeddings_np=clip_embeddings_lut, semantic_label_map=final_semantic_map
                )
                
                tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0)
                
                # --- D. Diffusion 推理 ---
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
                
                # --- E. 保存结果 ---
                log_data = {
                    "image_name": filename,
                    "flux_target": selected_target_class,
                    "flux_prompt": flux_prompt,
                    "diffusion_mask_repaint_ratio": np.sum(diff_mask>0) / diff_mask.size,
                    "note": "Protected unchanged buildings"
                }
                
                save_dataset_sample(
                    save_dir=save_dir,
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
                
            except Exception as e:
                print(f"❌ [Worker-{gpu_id}] 处理出错 {filename}: {e}")
                import traceback
                traceback.print_exc()
                
    except Exception as e:
        print(f"💀 [Worker-{gpu_id}] 初始化失败或崩溃: {e}")

# ==========================================
# 3. 主程序
# ==========================================

if __name__ == "__main__":
    # --- 配置区域 ---
    CONFIG = {
        "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
    }
    
    # 输入路径
    IMG_DIR = "/home/user/datasets/xBD/data_Change3D_Format_512/train/t1"
    MSK_DIR = "/home/user/datasets/xBD/data_Change3D_Format_512/train/label1"
    
    # 输出路径
    SAVE_DIR = "/home/user/Gen/Test_xBD_MultiProcess"
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 🔥 显卡分配策略: {GPU_ID: Worker数量}
    GPU_ALLOCATION = {
        5:2
    }
    
    # 设置启动方式 (CUDA 必须)
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    # 1. 扫描文件
    print("📂 正在扫描文件...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    msk_files = sorted(glob.glob(os.path.join(MSK_DIR, "*.png")))
    
    valid_pairs = []
    msk_dict = {os.path.basename(p): p for p in msk_files}
    
    for img_p in img_files:
        name = os.path.basename(img_p)
        if name in msk_dict:
            valid_pairs.append((img_p, msk_dict[name]))
            
    print(f"📊 找到 {len(valid_pairs)} 对有效图像。")
    
    # 2. 填充队列
    task_queue = Queue()
    for pair in valid_pairs:
        task_queue.put(pair)
        
    # 3. 启动 Worker
    processes = []
    print(f"🚀 启动 {sum(GPU_ALLOCATION.values())} 个 Worker 进程...")
    
    for gpu_id, num_workers in GPU_ALLOCATION.items():
        for _ in range(num_workers):
            p = Process(target=gpu_worker_process, args=(gpu_id, CONFIG, task_queue, SAVE_DIR))
            p.start()
            processes.append(p)
            time.sleep(5)
            
    # 4. 等待结束
    for p in processes:
        p.join()
        
    print("\n🎉 所有多进程任务已完成！")

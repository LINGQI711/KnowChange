import os
import sys
import glob
import json
import torch
import numpy as np
import cv2
import random
import shutil
import torchvision.transforms as transforms
from PIL import Image
from typing import Union, Dict, List, Optional, Tuple
import multiprocessing
from multiprocessing import Process, Queue, Pool
import time

# Add path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, get_class_info_for_dataset
from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get, save_dataset_sample
from vlm import VLMAgent 

# ==========================================
# Phase 1: VLM Processor (保持不变)
# ==========================================

def create_organic_playground_mask(img_shape, box, expand_ratio=0.1):
    """
    生成一个模拟人工标注的矩形遮罩：
    1. 基础形状：纯矩形（去掉椭圆）。
    2. 模拟痕迹：通过闭运算（先膨胀后腐蚀）把直角变圆，再通过高斯模糊让边缘不那么生硬。
    """
    H, W = img_shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)
    
    x, y, w, h = box
    
    # -------------------------------------------------
    # 1. 绘制基础矩形
    # -------------------------------------------------
    cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    
    # -------------------------------------------------
    # 2. 形态学操作 (模拟粗笔触 & 人工痕迹)
    # -------------------------------------------------
    
    # 使用椭圆核（Ellipse Kernel）来做形态学操作，这样可以把矩形的直角磨圆
    # 随机核大小，模拟不同粗细的笔触
    k_size = random.choice([15, 19, 23]) 
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    
    # 【核心步骤】闭运算 (Closing) = 先膨胀后腐蚀
    # 作用：填补细小空隙，同时因为核是圆形的，会把矩形的四个尖角变得圆润
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # 如果觉得还不够圆润，可以再单独膨胀一点点，或者腐蚀一点点来调整大小
    # 这里我们做一个轻微的随机扰动
    if random.random() > 0.5:
        mask = cv2.dilate(mask, kernel, iterations=1)
        mask = cv2.erode(mask, kernel, iterations=1)

    # 3. 高斯模糊 + 二值化 (消除锯齿，让边缘看起来像墨水晕开后的圆滑感)
    mask = cv2.GaussianBlur(mask, (11, 11), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return mask

class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🤖 [Phase 1] Initializing VLM Agent (Device: {self.device})...")
        self.agent = VLMAgent(
            provider=config.get("vlm_provider", "qwen"), 
            model=config.get("vlm_model", "qwen3-vl-flash")
        )

    def process(self, img_path: str, msk_path: str, temp_save_dir: str):
        try:
            filename = os.path.basename(img_path)
            base_name = os.path.splitext(filename)[0]
            json_save_path = os.path.join(temp_save_dir, f"{base_name}.json")
            
            if os.path.exists(json_save_path):
                return

            pil_image = Image.open(img_path).convert("RGB")
            img_np = np.array(pil_image)
            pil_mask = Image.open(msk_path)
            mask_np = np.array(pil_mask)
            
            current_dataset = dataset_type_get(img_path)
            current_class_info = get_class_info_for_dataset(current_dataset)
            vlm_box, vlm_mask_array = self.agent.suggest_playground_region(
                image_input=img_np,
                mask_input=mask_np,
                class_info=current_class_info
            )
            transition_plan = self.agent.suggest_comprehensive_transition_plan(
                image_input=img_np,
                mask_input=mask_np,    
                class_info=current_class_info,  
                instruction=None,  
                constraints="", 
                dataset_name=current_dataset
            )

            data_to_save = {
                "dataset": current_dataset,
                "playground_box": vlm_box,
                "transition_plan": transition_plan,
                "original_img_path": img_path,
                "original_msk_path": msk_path,
                "vlm_mask_array_shape": vlm_mask_array.shape 
            }

            with open(json_save_path, 'w') as f:
                json.dump(data_to_save, f, indent=4)
            
            print(f"✅ [VLM] Planned: {filename} -> Box: {vlm_box}")

        except Exception as e:
            print(f"❌ [VLM] Failed {filename}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Phase 2: Image Generator (保持不变)
# ==========================================
class ImageGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 [Phase 2] Initializing Generator (Device: {self.device})...")
        
        self.diffusion_pipeline = CustomDualEncoderInpaintPipeline.from_pretrained_custom(
            style_model_path=config["model_path"],
            unet_path=config["unet_path"],
            vae_path=os.path.join(config["model_path"], "vae"),
            scheduler_path=os.path.join(config["model_path"], "scheduler"),
            conditioning_channels=320,
            torch_dtype=torch.float32,
            controltextnet_path=config["controltextnet_path"],
            device=self.device
        )
        print("✅ Model Loaded!")

    def process(self, temp_dir: str, base_name: str, save_dir: str):
        try:
            json_path = os.path.join(temp_dir, f"{base_name}.json")
            if not os.path.exists(json_path):
                return

            with open(json_path, 'r') as f:
                vlm_data = json.load(f)

            img_path = vlm_data["original_img_path"]
            msk_path = vlm_data["original_msk_path"]
            p_box = vlm_data["playground_box"]
            transition_plan = vlm_data["transition_plan"]
            current_dataset = vlm_data["dataset"]
            filename = os.path.basename(img_path)

            current_class_info = get_class_info_for_dataset(current_dataset)
            keys_int = [int(k) for k in current_class_info.keys()]
            playground_id = max(keys_int) + 1
            
            current_class_info[playground_id] = {
                'name': 'playground', 
                'color': [255, 0, 255], 
                'hex': '#FF00FF'
            }
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            orig_msk = np.array(Image.open(msk_path))
            modified_msk = orig_msk.copy()
            x, y, bw, bh = p_box

            # =======================================================
            # 🔥 修改：使用圆角矩形 (模拟人工痕迹)
            # =======================================================

            # 1. 生成自然的 Playground 形状 (0/255 二值图)
            organic_shape_mask = create_organic_playground_mask(orig_msk.shape, p_box)

            # 2. 应用到 Semantic Mask (modified_msk)
            # 只有在 mask 为白色 (255) 的地方，才修改 ID
            modified_msk[organic_shape_mask == 255] = playground_id

            # 3. 生成 Inpaint Mask (inpaint_mask_np)
            inpaint_mask_np = organic_shape_mask.copy()
            
            # -------------------------------------------------
            # 维度修正
            # -------------------------------------------------
            modified_msk = np.expand_dims(modified_msk, axis=0)      
            inpaint_mask_np = np.expand_dims(inpaint_mask_np, axis=0) 

            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            final_semantic, combined_masks_np, mask_trans, mask_style, action_infos = self.diffusion_pipeline.maskgetpipeline.generate_vlm_guided_style_transfer_V3(
                input_semantic=modified_msk, 
                input_mask=inpaint_mask_np,
                class_info=current_class_info_single,
                transition_plan=transition_plan,
                mask_plan=[], 
                min_area=100
            )
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut, 
                semantic_label_map=final_semantic
            )
            pil_image = Image.open(img_path).convert("RGB")
            
            w, h = final_semantic.shape[-1], final_semantic.shape[-2]
            if pil_image.size != (w, h):
                pil_image = pil_image.resize((w, h), Image.LANCZOS)

            tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0).to(self.device)

            images = self.diffusion_pipeline(
                style_prompts=[''], category_texts=[''],
                image=tensor_image,        
                mask=combined_masks_np,       
                negative_style_prompts=[" "],
                num_inference_steps=30, 
                guidance_scale=7.5,
                controlnet_conditioning_scale=2.0,
                clip_embeddings=clip_embeddings, 
                mode="inpainting",
                output_type='np'
            )

            log_data = {
                "image_name": filename,
                "dataset": current_dataset,
                "playground_box": p_box,
                "vlm_transition_plan": transition_plan,
                "actions": action_infos,
            }

            save_dataset_sample(
                save_dir=save_dir,
                base_name=base_name,
                original_img_path=img_path,
                generated_img_np=images,
                original_semantic=orig_msk,
                t2l_semantic=modified_msk, 
                final_semantic=final_semantic,
                combined_masks=combined_masks_np,
                class_info=current_class_info,
                log_data=log_data,
                mask_transition=mask_trans, 
                mask_style=mask_style
            )
            
            print(f"✅ [Gen] Done: {filename}")

        except Exception as e:
            print(f"❌ [Gen] Failed {base_name}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Worker Functions
# ==========================================

def vlm_worker_process(gpu_id, config, task_queue, temp_dir):
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    try:
        processor = VLMProcessor(local_config)
        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception:
                break
            img_path, msk_path = task
            processor.process(img_path, msk_path, temp_dir)
    except Exception as e:
        print(f"❌ VLM Worker {gpu_id} Crash: {e}")

def gen_worker_process(gpu_id, config, task_queue, temp_dir, save_dir):
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    try:
        generator = ImageGenerator(local_config)
        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception:
                break
            base_name = task 
            generator.process(temp_dir, base_name, save_dir)
    except Exception as e:
        print(f"❌ Gen Worker {gpu_id} Crash: {e}")


if __name__ == "__main__":
    # ---------------- Configuration ----------------
    BASE_CONFIG = {
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash"
    }

    IMG_DIR = "/home/user/Gen/Openearthmap/image"
    ANN_DIR = "/home/user/Gen/Openearthmap/label"
    SAVE_DIR = "/home/user/Gen/dataset_Gen_Playground_V5_Random" 
    
    TEMP_DIR = "/home/user/Gen/Temp_Playground_V5"
    os.makedirs(TEMP_DIR, exist_ok=True)
    
    # 显卡分配
    VLM_GPU_MAP = {0:2} 
    GEN_GPU_MAP = {6:2,7:2} 

    # 目标生成数量
    MAX_DATASET_SIZE = 1000

    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 1. 扫描文件
    print("📂 Scanning files...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.tif")) + glob.glob(os.path.join(IMG_DIR, "*.png")))
    msk_files = sorted(glob.glob(os.path.join(ANN_DIR, "*.tif")) + glob.glob(os.path.join(ANN_DIR, "*.png")))
    assert len(img_files) == len(msk_files), "Mismatch!"
    all_pairs = list(zip(img_files, msk_files))

    # ========================================================
    # 🔥 随机选择
    # ========================================================
    print(f"\n{'='*20} Random Selection {'='*20}")
    print(f"Total files available: {len(all_pairs)}")
    
    random.shuffle(all_pairs)
    valid_tasks = all_pairs[:MAX_DATASET_SIZE]
    
    print(f"✅ Selected {len(valid_tasks)} random images for processing.")

    # ========================================================
    # Phase 1: VLM
    # ========================================================
    print(f"\n{'='*20} Phase 1: VLM {'='*20}")
    vlm_queue = Queue()
    vlm_tasks_count = 0
    
    for img_p, msk_p in valid_tasks:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        if not os.path.exists(os.path.join(TEMP_DIR, f"{base_name}.json")):
            vlm_queue.put((img_p, msk_p))
            vlm_tasks_count += 1
    
    print(f"📊 Pending VLM Tasks: {vlm_tasks_count}")
    if vlm_tasks_count > 0:
        vlm_procs = []
        for gpu_id, num_workers in VLM_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=vlm_worker_process, args=(gpu_id, BASE_CONFIG, vlm_queue, TEMP_DIR))
                p.start()
                vlm_procs.append(p)
                time.sleep(1)
        for p in vlm_procs: p.join()

    # ========================================================
    # Phase 2: Generation
    # ========================================================
    print(f"\n{'='*20} Phase 2: Generation {'='*20}")
    gen_queue = Queue()
    gen_tasks_count = 0
    for img_p, msk_p in valid_tasks:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        if not os.path.exists(os.path.join(SAVE_DIR, "img2", base_name + ".png")):
            if os.path.exists(os.path.join(TEMP_DIR, f"{base_name}.json")):
                gen_queue.put(base_name)
                gen_tasks_count += 1
    
    print(f"📊 Pending Gen Tasks: {gen_tasks_count}")
    if gen_tasks_count > 0:
        gen_procs = []
        for gpu_id, num_workers in GEN_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=gen_worker_process, args=(gpu_id, BASE_CONFIG, gen_queue, TEMP_DIR, SAVE_DIR))
                p.start()
                gen_procs.append(p)
                time.sleep(2)
        for p in gen_procs: p.join()
    
    print("🎉 All done!")

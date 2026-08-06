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
from typing import Union, Dict, List, Optional
import multiprocessing
from multiprocessing import Process, Queue
import time

# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, get_class_info_for_dataset
from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get, save_dataset_sample
from vlm import VLMAgent 

# ==========================================
# Phase 1: VLM 处理类 (保持不变)
# ==========================================
class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🤖 [VLM] 初始化 VLM Agent (Device: {self.device})...")
        self.agent = VLMAgent(
            provider=config.get("vlm_provider", "qwen"), 
            model=config.get("vlm_model", "qwen3-vl-flash")
        )

    def process(self, img_path: str, msk_path: str, temp_save_dir: str, instruction: str = None):
        try:
            filename = os.path.basename(img_path)
            base_name = os.path.splitext(filename)[0]
            
            # 定义保存路径
            json_save_path = os.path.join(temp_save_dir, f"{base_name}.json")
            mask_save_path = os.path.join(temp_save_dir, f"{base_name}_vlm_mask.png")
            
            # 断点续传检查：如果文件已存在，直接返回 True 表示成功/已跳过
            if os.path.exists(json_save_path) and os.path.exists(mask_save_path):
                return True

            print(f"🧠 [VLM] 正在分析: {filename}")

            pil_image = Image.open(img_path).convert("RGB")
            original_img_np = np.array(pil_image)
            
            # 1. 数据准备
            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)
            
            current_dataset = dataset_type_get(img_path)
            current_class_info = get_class_info_for_dataset(current_dataset)
            
            target_classes = [] 
            boxes = []
            mask_array = np.zeros_like(original_mask_np) 

            # 3. VLM 规划 (Transition Plan)
            transition_plan = self.agent.suggest_random_transition_plan_V3(
                image_input=original_img_np,
                mask_input=original_mask_np,    
                class_info=current_class_info,  
                instruction=None,  
                constraints="", 
                dataset_name=current_dataset
            )

            # 4. VLM 规划 (Mask Plan)
            mask_plan = self.agent.suggest_balanced_mask_plan(
                image_input=original_img_np,
                mask_input=original_mask_np,    
                class_info=current_class_info,  
                dataset_name=current_dataset,
                restricted_classes=["building"] 
            )

            # 5. 保存结果
            cv2.imwrite(mask_save_path, mask_array)

            data_to_save = {
                "dataset": current_dataset,
                "target_classes": target_classes, 
                "boxes": boxes,                   
                "transition_plan": transition_plan,
                "mask_plan": mask_plan,
                "original_img_path": img_path,
                "original_msk_path": msk_path
            }

            with open(json_save_path, 'w') as f:
                json.dump(data_to_save, f, indent=4)
            
            print(f"✅ [VLM] 分析完成: {filename}")
            return True

        except Exception as e:
            print(f"❌ [VLM] 处理失败 {filename}: {e}")
            import traceback
            traceback.print_exc()
            return False

# ==========================================
# Phase 2: 图像生成类 (保持不变)
# ==========================================
class ImageGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 [Gen] 初始化 Generator (Device: {self.device})...")
        print("🖌️ Loading Diffusion Inpainting Model...")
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
        print("✅ 生成模型加载完成！")

    def process(self, temp_dir: str, base_name: str, save_dir: str):
        try:
            # 1. 读取 Phase 1 的结果
            json_path = os.path.join(temp_dir, f"{base_name}.json")
            mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")
            
            if not os.path.exists(json_path):
                print(f"⚠️ 找不到 VLM 预处理结果: {base_name}, 跳过。")
                return

            with open(json_path, 'r') as f:
                vlm_data = json.load(f)

            # 恢复数据
            img_path = vlm_data["original_img_path"]
            msk_path = vlm_data["original_msk_path"]
            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data["target_classes"]
            transition_plan = vlm_data["transition_plan"]
            mask_plan = vlm_data["mask_plan"]

            # 读取 VLM 生成的 Mask
            vlm_generated_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            filename = os.path.basename(img_path)
            print(f"🎨 [Gen] 正在生成: {filename}")

            # 2. 准备 Class Info
            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)

            t2l_mask = vlm_generated_mask  
            t2l_semantic = original_mask_np 

            # 4. VLM Guided 语义修改与遮罩合并
            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer_V3(
                self=self.diffusion_pipeline,
                input_semantic=t2l_semantic, 
                input_mask=t2l_mask,         
                class_info=current_class_info_single,
                transition_plan=transition_plan,
                mask_plan=mask_plan,
                min_area=100
            )

            # 5. 生成 Diffusion 条件
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut, 
                semantic_label_map=modified_semantic
            )

            # 遮罩处理
            final_mask_tensor = None
            if final_mask_3d is not None:
                if isinstance(final_mask_3d, list):
                    final_mask_3d = np.array(final_mask_3d)
                
                final_mask_tensor = torch.from_numpy(final_mask_3d).to(self.device)
                
                if final_mask_tensor.ndim == 2:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0).unsqueeze(0)
                elif final_mask_tensor.ndim == 3:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0)

            # 6. 最终生成
            pil_image = Image.open(img_path).convert("RGB")
            w, h = modified_semantic.shape[-1], modified_semantic.shape[-2]
            if pil_image.size != (w, h):
                pil_image = pil_image.resize((w, h), Image.LANCZOS)

            tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0).to(self.device)

            images = self.diffusion_pipeline(
                style_prompts=[''], category_texts=[''],
                image=tensor_image, negative_style_prompts=[" "],
                num_inference_steps=30, guidance_scale=10.0,
                controlnet_conditioning_scale=2.0, return_dict=False,
                output_type='np', 
                clip_embeddings=clip_embeddings, 
                mask=final_mask_tensor, 
                mode="inpainting"
            )

            # 7. 保存结果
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
                t2l_semantic=None, 
                final_semantic=modified_semantic,
                combined_masks=final_mask_3d,  
                class_info=current_class_info,
                log_data=log_data,
                mask_transition=mask_transition_3d, 
                mask_style=mask_style_3d
            )
            
            print(f"✅ [Gen] 生成完成: {filename}")

        except Exception as e:
            print(f"❌ [Gen] 处理失败 {base_name}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# [修改点] Unified Worker: 统一处理进程
# ==========================================

def unified_worker_process(gpu_id, config, task_queue, temp_dir, save_dir):
    """
    统一工作进程：
    1. 先加载生成模型 (ImageGenerator) -> 占用显存
    2. 再加载 VLM (VLMProcessor)
    3. 循环处理任务：VLM -> Gen 
    """
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    
    print(f"⚙️ [Worker-{gpu_id}] 启动统一工作进程...")

    try:
        # ⚠️ 关键修改：先加载最重的生成模型
        print(f"⚙️ [Worker-{gpu_id}] Step 1: 加载生成模型...")
        generator = ImageGenerator(local_config)
        
        # 然后加载 VLM (如果显存允许)
        print(f"⚙️ [Worker-{gpu_id}] Step 2: 加载 VLM 模型...")
        vlm_processor = VLMProcessor(local_config)
        
        print(f"✅ [Worker-{gpu_id}] 所有模型加载完毕，开始监听队列...")

        while True:
            try:
                # 获取任务 (img_path, msk_path)
                task = task_queue.get(timeout=5)
            except Exception:
                # 队列为空，退出
                print(f"👋 [Worker-{gpu_id}] 队列为空，退出。")
                break
            
            img_path, msk_path = task
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            
            # 1. 运行 VLM
            # process 返回 True 表示成功或已存在，False 表示失败
            success = vlm_processor.process(img_path, msk_path, temp_dir)
            
            # 2. 如果 VLM 成功 (或读取到了缓存)，立即运行生成
            if success:
                # 检查是否已经生成过最终图片，避免重复生成
                expected_output = os.path.join(save_dir, "img2", base_name + ".png")
                if not os.path.exists(expected_output):
                    generator.process(temp_dir, base_name, save_dir)
                else:
                    print(f"⏭️ [Worker-{gpu_id}] 最终图片已存在，跳过生成: {base_name}")
            else:
                print(f"⚠️ [Worker-{gpu_id}] VLM 步骤失败，跳过生成: {base_name}")

    except Exception as e:
        print(f"❌ Unified Worker {gpu_id} Crash: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # ---------------- 配置区域 ----------------
    BASE_CONFIG = {
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash"
    }

    IMG_DIR = "/home/user/Gen/Flair/image"
    ANN_DIR = "/home/user/Gen/Flair/label"
    SAVE_DIR = "/home/user/Gen/dataset_Gen_nofakechange_noFlux_Flair"
    
    # 临时文件夹
    TEMP_DIR = "/home/user/Gen/Gen_nofakechange_noFlux_V1"
    os.makedirs(TEMP_DIR, exist_ok=True)

    # ⚠️ [修改点] 统一 GPU 映射
    # 因为现在一个进程同时跑 VLM 和 Gen，所以只需要定义每个 GPU 跑几个这样的统一进程
    # 建议：如果显存紧张，每个 GPU 设为 1
    WORKER_GPU_MAP = {4:3,5: 3}  
    

    MAX_DATASET_SIZE = 20000

    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 1. 扫描文件
    print("📂 扫描文件...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.tif")) + glob.glob(os.path.join(IMG_DIR, "*.png")))
    msk_files = sorted(glob.glob(os.path.join(ANN_DIR, "*.tif")) + glob.glob(os.path.join(ANN_DIR, "*.png")))
    assert len(img_files) == len(msk_files), "图片和标签数量不一致！"
    all_pairs = list(zip(img_files, msk_files))

    # 随机抽取
    if len(all_pairs) > MAX_DATASET_SIZE:
        print(f"✂️ 检测到文件总数 ({len(all_pairs)}) 超过上限 {MAX_DATASET_SIZE}")
        random.seed(42) 
        random.shuffle(all_pairs)
        all_pairs = all_pairs[:MAX_DATASET_SIZE]
        print(f"✅ 已随机抽取，当前任务数: {len(all_pairs)}")

    # ========================================================
    # 统一流水线执行
    # ========================================================
    print(f"\n{'='*20} 开始统一流水线 (Load Gen -> Load VLM -> Process) {'='*20}")
    
    task_queue = Queue()
    tasks_count = 0
    
    # 填充队列
    for img_p, msk_p in all_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        expected_output = os.path.join(SAVE_DIR, "img2", base_name + ".png")
        
        # 只有当最终结果不存在时才加入队列
        if not os.path.exists(expected_output):
            task_queue.put((img_p, msk_p))
            tasks_count += 1
            
    print(f"📊 待处理任务总数: {tasks_count}")

    if tasks_count > 0:
        procs = []
        for gpu_id, num_workers in WORKER_GPU_MAP.items():
            for _ in range(num_workers):
                # 启动统一 Worker
                p = Process(target=unified_worker_process, args=(gpu_id, BASE_CONFIG, task_queue, TEMP_DIR, SAVE_DIR))
                p.start()
                procs.append(p)
                # 稍微错开启动时间，避免同时加载模型导致 IO 拥堵
                time.sleep(10) 
        
        for p in procs:
            p.join()
        print("✅ 所有任务全部完成。")
    else:
        print("🎉 所有任务已存在，无需处理。")

import os
import sys
import glob
import json
import torch
import numpy as np
import cv2
import time
import multiprocessing
from multiprocessing import Process, Queue
from PIL import Image
from torchvision import transforms
from typing import Dict, List

# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import convert_pipeline_class_info_to_t2l_format, save_dataset_sample
from vlm import VLMAgent 

# ==========================================
# Phase 1: VLM 处理类 (只负责分析和规划)
# ==========================================
class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🤖 [Phase 1] 初始化 VLM Agent (GPU: {gpu_id})...")
        
        # 初始化 VLM Agent
        self.agent = VLMAgent(
            provider=config.get("vlm_provider", "qwen"), 
            model=config.get("vlm_model", "qwen3-vl-flash")
        )

    def process(self, img_path: str, msk_path: str, temp_save_dir: str):
        try:
            filename = os.path.basename(img_path)
            base_name = os.path.splitext(filename)[0]
            
            # 定义保存路径
            json_save_path = os.path.join(temp_save_dir, f"{base_name}.json")
            mask_save_path = os.path.join(temp_save_dir, f"{base_name}_vlm_mask.png")
            
            # 断点续传
            if os.path.exists(json_save_path) and os.path.exists(mask_save_path):
                return

            print(f"🧠 [VLM] 正在分析: {filename}")

            # 1. 数据准备
            pil_image = Image.open(img_path).convert("RGB")
            original_img_np = np.array(pil_image)
            
            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)
            
            current_dataset = 'SECOND'
            current_class_info = get_class_info_for_dataset(current_dataset)
            
            # 2. VLM 分析
            target_classes, boxes, mask_array = self.agent.analyze_natural(
                image_input=original_img_np,    
                mask_input=original_mask_np,    
                class_info=current_class_info,  
                dataset_name=current_dataset
            )

            # 3. VLM 规划
            transition_plan = self.agent.suggest_comprehensive_transition_plan(
                image_input=original_img_np,
                mask_input=original_mask_np,    
                class_info=current_class_info,  
                instruction=None,  
                constraints="", 
                dataset_name=current_dataset
            )

            mask_plan = self.agent.suggest_balanced_mask_plan(
                image_input=original_img_np,
                mask_input=original_mask_np,    
                class_info=current_class_info,  
                dataset_name=current_dataset,
                restricted_classes=["building"] 
            )

            # 4. 保存结果
            if mask_array is not None:
                cv2.imwrite(mask_save_path, mask_array)
            else:
                cv2.imwrite(mask_save_path, np.zeros_like(original_mask_np))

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
            
            print(f"✅ [VLM] 完成: {filename}")

        except Exception as e:
            print(f"❌ [VLM] 处理失败 {filename}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Phase 2: 图像生成类 (加载 VLM 结果 + Label2 修正)
# ==========================================
class ImageGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        self.lab2_dir = config.get("lab2_dir")
        
        print(f"🚀 [Phase 2] 初始化 Generator (GPU: {gpu_id})...")

        # 1. 加载 Flux
        print("🎨 Loading Flux...")
        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device = self.device
        )

        # 2. 加载 Diffusion Inpainting
        print("🖌️ Loading Diffusion...")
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
        print(f"✅ [Phase 2] 模型加载完成 (GPU: {gpu_id})")

    def process(self, temp_dir: str, base_name: str, save_dir: str):
        try:
            # 1. 读取 Phase 1 的结果
            json_path = os.path.join(temp_dir, f"{base_name}.json")
            mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")
            
            if not os.path.exists(json_path):
                print(f"⚠️ 找不到 VLM 数据: {base_name}, 跳过。")
                return

            with open(json_path, 'r') as f:
                vlm_data = json.load(f)

            img_path = vlm_data["original_img_path"]
            msk_path = vlm_data["original_msk_path"]
            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data["target_classes"]
            transition_plan = vlm_data["transition_plan"]
            mask_plan = vlm_data["mask_plan"]

            vlm_generated_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            filename = os.path.basename(img_path)
            print(f"🎨 [Gen] 生成中: {filename}")

            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)

            # 3. T2L 布局生成 (Flux)
            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=msk_path,
                mask=vlm_generated_mask, 
                dataset_name=current_dataset,
                target_class_names=target_classes,
                pipe=self.flux_pipeline,
                class_info=current_class_info_single,
                top_k=2
            )
            
            flux_semantic = t2l_result['decoded_semantic_map']
            flux_mask = t2l_result['mask'] # Flux 实际使用的 Mask (0 or 255)

            # --- 保存 Flux 原始语义图 ---
            flux_save_dir = os.path.join(save_dir, "flux_semantic")
            os.makedirs(flux_save_dir, exist_ok=True) 
            cv2.imwrite(os.path.join(flux_save_dir, filename), flux_semantic)

            # ============================================================
            # 🔥 核心修正：基于 Flux + Label2 修正 (忽略 Class 0)
            # ============================================================
            
            # A. 加载 Label2
            label2_path = os.path.join(self.lab2_dir, filename)
            
            if not os.path.exists(label2_path):
                print(f"⚠️ 警告: 找不到 Label2 {label2_path}，完全使用 Flux")
                merged_semantic = flux_semantic
                merged_mask = flux_mask
            else:
                label2_pil = Image.open(label2_path)
                label2_np = np.array(label2_pil)

                # B. 尺寸对齐 (以 Flux 输出为准)
                h, w = flux_semantic.shape
                if label2_np.shape != (h, w):
                    label2_np = cv2.resize(label2_np, (w, h), interpolation=cv2.INTER_NEAREST)

                # -------------------------------------------------
                # 🔥 新逻辑实现
                # -------------------------------------------------
                
                # 1. 以 Flux 为底板
                merged_semantic = flux_semantic.copy()
                merged_mask = flux_mask.copy()

                # 2. 找出差异区域
                is_diff = (flux_semantic != label2_np)

                # 3. 过滤掉涉及 Class 0 的区域
                # 规则：只考虑 Flux 和 Label2 都不为 0 的区域
                # (即：如果 Flux=0 或 Label2=0，我们认为这是背景/无效区域，忽略差异，保留 Flux 原值)
                is_both_nonzero = (flux_semantic != 0) & (label2_np != 0)

                # 4. 确定最终需要修正的区域 (Diff AND Both_NonZero)
                regions_to_fix = is_diff & is_both_nonzero

                # 5. 执行修正：将这些区域的 Flux 语义改为 Label2
                merged_semantic[regions_to_fix] = label2_np[regions_to_fix]

                # 6. 更新 Mask：修正区域也需要重绘
                merged_mask[regions_to_fix] = 255

            # ============================================================
            # 结束核心修正
            # ============================================================

            # 4. VLM Guided 语义修改与遮罩合并
            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            # 🔥 传入融合后的语义图和 Mask
            modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer_V4(
                self=self.diffusion_pipeline,
                input_semantic=merged_semantic, 
                input_mask=merged_mask,         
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
                
                final_mask_tensor = torch.from_numpy(final_mask_3d).float()
                if final_mask_tensor.max() > 1.0:
                    final_mask_tensor = final_mask_tensor / 255.0
                    
                final_mask_tensor = final_mask_tensor.to(self.device)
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
                "mask_correction": "Flux_Base_Corrected_by_Label2_NonZero"
            }

            save_dataset_sample(
                save_dir=save_dir,
                base_name=base_name,
                original_img_path=img_path,
                generated_img_np=images,
                original_semantic=original_mask_np,
                t2l_semantic=flux_semantic,
                final_semantic=modified_semantic, # 保存最终融合的语义
                combined_masks=final_mask_3d,
                class_info=current_class_info,
                log_data=log_data,
                mask_transition=mask_transition_3d, 
                mask_style=mask_style_3d
            )
            
            print(f"✅ [Gen] 完成: {filename}")

        except Exception as e:
            print(f"❌ [Gen] 处理失败 {base_name}: {e}")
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
    # ---------------- 配置区域 ----------------
    
    # SECOND 数据集路径
    DATA_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND/train"
    IMG_DIR = os.path.join(DATA_ROOT, "t1")
    ANN_DIR = os.path.join(DATA_ROOT, "label1")
    LAB2_DIR = os.path.join(DATA_ROOT, "label2") 

    SAVE_DIR = "/home/user/Gen/data_Gen_BasedSecond_Flux"
    TEMP_DIR = "/home/user/Gen/Temp_SECOND_VLM"
    
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 🔥 提前创建 flux_semantic 目录
    os.makedirs(os.path.join(SAVE_DIR, "flux_semantic"), exist_ok=True)

    BASE_CONFIG = {
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
        "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash",
        "lab2_dir": LAB2_DIR
    }

    VLM_GPU_MAP = {
        7: 2,
        4: 2,
        3: 2
    } 
    
    GEN_GPU_MAP = {
        6:3,
        7:3
    } 

    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    print("📂 扫描文件...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    msk_files = sorted(glob.glob(os.path.join(ANN_DIR, "*.png")))
    
    img_dict = {os.path.basename(p): p for p in img_files}
    valid_pairs = []
    for msk_p in msk_files:
        name = os.path.basename(msk_p)
        if name in img_dict:
            valid_pairs.append((img_dict[name], msk_p))
            
    print(f"📊 找到 {len(valid_pairs)} 对有效图像。")

    # PHASE 1
    print(f"\n{'='*20} 开始 Phase 1: VLM 分析与规划 {'='*20}")
    vlm_queue = Queue()
    vlm_tasks_count = 0
    for img_p, msk_p in valid_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        json_path = os.path.join(TEMP_DIR, f"{base_name}.json")
        if not os.path.exists(json_path):
            vlm_queue.put((img_p, msk_p))
            vlm_tasks_count += 1
            
    print(f"📊 [Phase 1] 待处理 VLM 任务数: {vlm_tasks_count}")

    if vlm_tasks_count > 0:
        vlm_procs = []
        for gpu_id, num_workers in VLM_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=vlm_worker_process, args=(gpu_id, BASE_CONFIG, vlm_queue, TEMP_DIR))
                p.start()
                vlm_procs.append(p)
                time.sleep(1)
        for p in vlm_procs:
            p.join()
        print("✅ Phase 1: VLM 分析全部完成。")
    else:
        print("✅ Phase 1: 所有 VLM 任务已存在，跳过。")

    # PHASE 2
    print(f"\n{'='*20} 开始 Phase 2: 图像生成 {'='*20}")
    gen_queue = Queue()
    gen_tasks_count = 0
    for img_p, msk_p in valid_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        expected_output = os.path.join(SAVE_DIR, "img2", base_name + ".png")
        if not os.path.exists(expected_output):
            if os.path.exists(os.path.join(TEMP_DIR, f"{base_name}.json")):
                gen_queue.put(base_name)
                gen_tasks_count += 1
    
    print(f"📊 [Phase 2] 待处理生成任务数: {gen_tasks_count}")

    if gen_tasks_count > 0:
        gen_procs = []
        for gpu_id, num_workers in GEN_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=gen_worker_process, args=(gpu_id, BASE_CONFIG, gen_queue, TEMP_DIR, SAVE_DIR))
                p.start()
                gen_procs.append(p)
                time.sleep(10)
        for p in gen_procs:
            p.join()
        print("✅ Phase 2: 图像生成全部完成。")
    else:
        print("🎉 所有任务均已完成！")

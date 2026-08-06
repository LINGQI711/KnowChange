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
# Phase 1: VLM 处理类 (基于 T2 分析)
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

    def process(self, t1_img_path: str, t2_img_path: str, t2_msk_path: str, temp_save_dir: str):
        """
        基于 T2 时刻的图像和标签进行分析
        """
        try:
            filename = os.path.basename(t2_img_path)
            base_name = os.path.splitext(filename)[0]
            
            # 定义保存路径
            json_save_path = os.path.join(temp_save_dir, f"{base_name}.json")
            mask_save_path = os.path.join(temp_save_dir, f"{base_name}_vlm_mask.png")
            
            # 断点续传
            if os.path.exists(json_save_path) and os.path.exists(mask_save_path):
                return

            print(f"🧠 [VLM] 正在分析 T2: {filename}")

            # 1. 数据准备 - 使用 T2 时刻的数据
            pil_image = Image.open(t2_img_path).convert("RGB")
            original_img_np = np.array(pil_image)
            
            original_mask_pil = Image.open(t2_msk_path)
            original_mask_np = np.array(original_mask_pil)
            
            current_dataset = 'SECOND'
            current_class_info = get_class_info_for_dataset(current_dataset)
            
            # 2. VLM 分析 T2 图像
            target_classes, boxes, mask_array = self.agent.analyze_natural_SECOND(
                image_input=original_img_np,    
                mask_input=original_mask_np,    
                class_info=current_class_info,  
                dataset_name=current_dataset
            )

            # 3. VLM 规划变化
            transition_plan = self.agent.suggest_comprehensive_transition_plan_Second(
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
                "t1_img_path": t1_img_path,  # 保存 T1 路径用于后续
                "t2_img_path": t2_img_path,  # T2 作为生成基础
                "t2_msk_path": t2_msk_path,  # T2 标签
                "t1_msk_path": os.path.join(self.config["t1_lab_dir"], filename)  # 新增：保存T1标签路径
            }

            with open(json_save_path, 'w') as f:
                json.dump(data_to_save, f, indent=4)
            
            print(f"✅ [VLM] 完成: {filename}")

        except Exception as e:
            print(f"❌ [VLM] 处理失败 {filename}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Phase 2: 图像生成类 (基于 T2 生成 T2')
# ==========================================
class ImageGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        self.t1_lab_dir = config.get("t1_lab_dir")
        self.t1_img_dir = config.get("t1_img_dir")  # 🔥 新增：T1 图像目录
        
        print(f"🚀 [Phase 2] 初始化 Generator (GPU: {gpu_id})...")

        print("🎨 Loading Flux...")
        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device = self.device
        )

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
            json_path = os.path.join(temp_dir, f"{base_name}.json")
            mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")
            
            if not os.path.exists(json_path):
                print(f"⚠️ 找不到 VLM 数据: {base_name}, 跳过。")
                return

            with open(json_path, 'r') as f:
                vlm_data = json.load(f)

            t1_img_path = vlm_data["t1_img_path"]
            t2_img_path = vlm_data["t2_img_path"]
            t2_msk_path = vlm_data["t2_msk_path"]
            t1_msk_path = vlm_data.get("t1_msk_path", os.path.join(self.t1_lab_dir, f"{base_name}.png"))  # T1标签路径
            
            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data["target_classes"]
            transition_plan = vlm_data["transition_plan"]
            mask_plan = vlm_data["mask_plan"]

            vlm_generated_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            filename = os.path.basename(t2_img_path)
            print(f"🎨 [Gen] 基于 T2 生成 T2': {filename}")

            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            # 加载 T1 和 T2 语义图
            t2_mask_pil = Image.open(t2_msk_path)
            t2_mask_np = np.array(t2_mask_pil)
            
            # 加载 T1 语义图
            if os.path.exists(t1_msk_path):
                t1_mask_pil = Image.open(t1_msk_path)
                t1_mask_np = np.array(t1_mask_pil)
            else:
                print(f"⚠️ 警告: 找不到 T1 标签 {t1_msk_path}，使用空矩阵")
                t1_mask_np = np.zeros_like(t2_mask_np)

            # T2L 布局生成
            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=t2_msk_path,
                mask=vlm_generated_mask, 
                dataset_name=current_dataset,
                target_class_names=target_classes,
                pipe=self.flux_pipeline,
                class_info=current_class_info_single,
                top_k=2
            )
            
            flux_semantic = t2l_result['decoded_semantic_map']
            flux_mask = t2l_result['mask']

            # 🔥 核心修复：基于 T1-T2 变化 + Flux-T2 差异 生成遮罩
            h, w = flux_semantic.shape
            
            # 统一所有语义图尺寸
            if t2_mask_np.shape != (h, w):
                t2_mask_np = cv2.resize(t2_mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
            if t1_mask_np.shape != (h, w):
                t1_mask_np = cv2.resize(t1_mask_np, (w, h), interpolation=cv2.INTER_NEAREST)

            merged_semantic = flux_semantic.copy()
            merged_mask = flux_mask.copy()

            # 1. 计算 T1 和 T2 的真实变化区域 (核心：这部分必须重新生成)
            t1_t2_diff = (t1_mask_np != t2_mask_np)
            # 排除全0区域（背景），只关注有效语义区域的变化
            t1_t2_valid_diff = t1_t2_diff & (t1_mask_np != 0) & (t2_mask_np != 0)

            # 2. 计算 Flux 和 T2 的差异区域 (原有逻辑)
            flux_t2_diff = (flux_semantic != t2_mask_np)
            flux_t2_valid_diff = flux_t2_diff & (flux_semantic != 0) & (t2_mask_np != 0)

            # 3. 合并所有需要重新生成的区域：T1-T2变化区域 + Flux-T2差异区域
            regions_to_regenerate = t1_t2_valid_diff | flux_t2_valid_diff

            # 4. 语义图修正：变化区域使用T2的语义（保持真实变化基础）
            merged_semantic[regions_to_regenerate] = t2_mask_np[regions_to_regenerate]
            
            # 5. 遮罩修正：所有变化区域标记为255（需要重新生成）
            merged_mask[regions_to_regenerate] = 255

            # 额外保障：确保VLM生成的mask区域也被包含
            if vlm_generated_mask is not None and vlm_generated_mask.shape == (h, w):
                vlm_mask_regions = (vlm_generated_mask > 0)
                merged_mask[vlm_mask_regions] = 255

            print(f"📊 [Mask Stats] T1-T2变化区域: {np.sum(t1_t2_valid_diff)} 像素")
            print(f"📊 [Mask Stats] Flux-T2差异区域: {np.sum(flux_t2_valid_diff)} 像素")
            print(f"📊 [Mask Stats] 总再生区域: {np.sum(regions_to_regenerate)} 像素")

            # VLM Guided 语义修改
            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer_V3(
                self=self.diffusion_pipeline,
                input_semantic=merged_semantic, 
                input_mask=merged_mask,         
                class_info=current_class_info_single,
                transition_plan=transition_plan,
                mask_plan=mask_plan,
                min_area=100
            )

            # 生成 Diffusion 条件
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut, 
                semantic_label_map=modified_semantic
            )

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

            # 最终生成 (基于 T2 图像)
            pil_image = Image.open(t2_img_path).convert("RGB")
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

            # 🔥 加载 T1 标签（最终保存用）
            t1_label_path = os.path.join(self.t1_lab_dir, filename)
            if not os.path.exists(t1_label_path):
                print(f"⚠️ 警告: 找不到 T1 标签 {t1_label_path}")
                t1_label_np = np.zeros_like(t2_mask_np)
            else:
                t1_label_pil = Image.open(t1_label_path)
                t1_label_np = np.array(t1_label_pil)
                if t1_label_np.shape != (h, w):
                    t1_label_np = cv2.resize(t1_label_np, (w, h), interpolation=cv2.INTER_NEAREST)

            # 🔥 构造日志数据（新增遮罩统计）
            log_data = {
                "image_name": filename,
                "dataset": current_dataset,
                "vlm_target_classes": target_classes,
                "generation_mode": "T2_to_T2_prime",
                "mask_correction": "T1-T2_Change + Flux-T2_Diff (All Change Regions = 255)",
                "transition_plan": transition_plan,
                "mask_plan": mask_plan,
                "mask_stats": {
                    "t1_t2_change_pixels": int(np.sum(t1_t2_valid_diff)),
                    "flux_t2_diff_pixels": int(np.sum(flux_t2_valid_diff)),
                    "total_regenerate_pixels": int(np.sum(regions_to_regenerate))
                }
            }

            # 🔥 使用现有的 save_dataset_sample 函数
            save_dataset_sample(
                save_dir=save_dir,
                base_name=base_name,
                original_img_path=t1_img_path,      # T1 原始图像
                generated_img_np=images,            # 生成的 T2'
                original_semantic=t1_label_np,      # T1 标签
                t2l_semantic=flux_semantic,         # Flux 生成的语义图
                final_semantic=modified_semantic,   # 最终修正的语义图 (T2' 标签)
                combined_masks=final_mask_3d,       # 联合掩码
                class_info=current_class_info,
                log_data=log_data,
                mask_transition=mask_transition_3d,
                mask_style=mask_style_3d,
                flux_semantic=flux_semantic         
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
            t1_img_path, t2_img_path, t2_msk_path = task
            processor.process(t1_img_path, t2_img_path, t2_msk_path, temp_dir)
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
    T1_IMG_DIR = os.path.join(DATA_ROOT, "t1")
    T2_IMG_DIR = os.path.join(DATA_ROOT, "t2")
    T1_LAB_DIR = os.path.join(DATA_ROOT, "label1")
    T2_LAB_DIR = os.path.join(DATA_ROOT, "label2")

    SAVE_DIR = "/home/user/Gen/data_Gen_BasedSecond_T2_to_T2prime_V2"
    TEMP_DIR = "/home/user/Gen/Temp_SECOND_T2_VLM_V2"
    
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
        "t1_lab_dir": T1_LAB_DIR,  # 🔥 传入 T1 标签目录
        "t1_img_dir": T1_IMG_DIR   # 🔥 传入 T1 图像目录
    }

    VLM_GPU_MAP = {
        7: 2,
        6: 2,
        5: 2,
        4: 2,
        3:2
    } 
    
    GEN_GPU_MAP = {
        4: 2,
    } 

    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    print("📂 扫描文件...")
    t1_img_files = sorted(glob.glob(os.path.join(T1_IMG_DIR, "*.png")))
    t2_img_files = sorted(glob.glob(os.path.join(T2_IMG_DIR, "*.png")))
    t2_lab_files = sorted(glob.glob(os.path.join(T2_LAB_DIR, "*.png")))
    
    t1_dict = {os.path.basename(p): p for p in t1_img_files}
    t2_dict = {os.path.basename(p): p for p in t2_img_files}
    
    valid_triplets = []
    for t2_lab_p in t2_lab_files:
        name = os.path.basename(t2_lab_p)
        if name in t1_dict and name in t2_dict:
            valid_triplets.append((t1_dict[name], t2_dict[name], t2_lab_p))
            
    print(f"📊 找到 {len(valid_triplets)} 组有效图像对。")

    # PHASE 1
    print(f"\n{'='*20} 开始 Phase 1: VLM 分析 T2 {'='*20}")
    vlm_queue = Queue()
    vlm_tasks_count = 0
    for t1_img_p, t2_img_p, t2_lab_p in valid_triplets:
        base_name = os.path.splitext(os.path.basename(t2_img_p))[0]
        json_path = os.path.join(TEMP_DIR, f"{base_name}.json")
        if not os.path.exists(json_path):
            vlm_queue.put((t1_img_p, t2_img_p, t2_lab_p))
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
        print("✅ Phase 1: 所有 VLM 任务已存在,跳过。")

    # PHASE 2
    print(f"\n{'='*20} 开始 Phase 2: 基于 T2 生成 T2' {'='*20}")
    gen_queue = Queue()
    gen_tasks_count = 0
    for t1_img_p, t2_img_p, t2_lab_p in valid_triplets:
        base_name = os.path.splitext(os.path.basename(t2_img_p))[0]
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
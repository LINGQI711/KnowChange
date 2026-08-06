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

# 添加路径 (保持你原有的设置)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get, save_dataset_sample,random_drop_classes
from vlm import VLMAgent 
from vlm import VLMAgent_V2
# ==========================================
# Phase 1: VLM 处理类 (只负责分析和规划)
# ==========================================
class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        # 如果是本地模型，需要指定设备；如果是 API 调用，GPU 设置可能不重要
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🤖 [Phase 1] 初始化 VLM Agent (Device: {self.device})...")
        
        self.agent = VLMAgent_V2(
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

            # 断点续传检查
            if os.path.exists(json_save_path) and os.path.exists(mask_save_path):
                print(f"⏭️ [VLM] 跳过已处理: {filename}")
                return

            print(f"🧠 [VLM] 正在分析: {filename}")

            # 1. 数据准备
            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)
            
            current_dataset = dataset_type_get(img_path)
            current_class_info = get_class_info_for_dataset(current_dataset)
            
            # 检测现有类别
            unique_ids = np.unique(original_mask_np)
            existing_class_names = []
            for uid in unique_ids:
                if uid == 0 or uid == 255: continue 
                if uid in current_class_info:
                    info = current_class_info[uid]
                    name = info['name'] if isinstance(info, dict) else info
                    existing_class_names.append(name)

            # 2. VLM 分析 (Target Classes & Layout)
            target_classes, boxes, mask_array = self.agent.analyze(
                image_input=img_path,
                dataset_name=current_dataset,
                class_info=current_class_info,
                mask_input=original_mask_np,
                base_name=base_name  # <--- 新增
            )

            # 3. VLM 规划 (Transition Plan)
            transition_plan = self.agent.suggest_transition_plan(
                image_input=img_path,
                existing_classes=existing_class_names,
                instruction=instruction,
                class_info=current_class_info,
                mask_input=original_mask_np,
                dataset_name=current_dataset,
                base_name=base_name  # <--- 新增
            )

            # 4. VLM 规划 (Mask Plan)
            mask_plan = self.agent.suggest_mask_generation_plan(
                image_input=img_path,
                class_info=current_class_info,
                existing_classes=existing_class_names,
                dataset_name=current_dataset,
                restricted_classes=["building", "road"],
                mask_input=original_mask_np,
                base_name=base_name  # <--- 新增
            )

            # 5. 保存结果
            # 保存 VLM 生成的 mask (如果有)
            if mask_array is not None:
                cv2.imwrite(mask_save_path, mask_array)
            else:
                # 如果没有生成 mask，保存一个全黑的占位，或者逻辑上处理 None
                cv2.imwrite(mask_save_path, np.zeros_like(original_mask_np))

            # 保存元数据
            data_to_save = {
                "dataset": current_dataset,
                "existing_class_names": existing_class_names,
                "target_classes": target_classes,
                "boxes": boxes, # 假设 boxes 是可序列化的列表
                "transition_plan": transition_plan,
                "mask_plan": mask_plan,
                "original_img_path": img_path,
                "original_msk_path": msk_path
            }

            with open(json_save_path, 'w') as f:
                json.dump(data_to_save, f, indent=4)
            
            print(f"✅ [VLM] 分析完成并保存: {filename}")

        except Exception as e:
            print(f"❌ [VLM] 处理失败 {filename}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Phase 2: 图像生成类 (只负责加载 VLM 结果并生成)
# ==========================================
class ImageGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 [Phase 2] 初始化 Generator (Device: {self.device})...")

        # 加载 Flux
        print("🎨 Loading Flux T2L Model...")
        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device = self.device
        )

        # 加载 Diffusion Inpainting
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
            msk_path = vlm_data["original_msk_path"] # 原始 label
            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data["target_classes"]
            transition_plan = vlm_data["transition_plan"]
            mask_plan = vlm_data["mask_plan"]
            existing_class_names = vlm_data["existing_class_names"]

            # 读取 VLM 生成的 Mask (Layout Mask)
            vlm_generated_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            filename = os.path.basename(img_path)
            print(f"🎨 [Gen] 正在生成: {filename}")

            # 2. 准备 Class Info
            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)

            # 3. T2L 布局生成 (Flux)
            # 注意：这里的 mask 参数传入的是 VLM Phase 1 生成并保存的 mask
            print("  -> Running Flux T2L...")
            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=msk_path,
                mask=vlm_generated_mask, 
                dataset_name=current_dataset,
                target_class_names=target_classes,
                pipe=self.flux_pipeline,
                class_info=current_class_info_single
            )
            t2l_mask = t2l_result['mask']
            t2l_semantic = t2l_result['decoded_semantic_map']

            # 4. VLM Guided 语义修改与遮罩合并
            print("  -> Generating VLM Guided Style Transfer...")
            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer_V2(
                self=self.diffusion_pipeline,
                input_semantic=t2l_semantic,
                input_mask=t2l_mask,
                class_info=current_class_info_single,
                transition_plan=transition_plan,
                mask_plan=mask_plan,
                min_area=100,
                # 🔥 注意：这里已经按照你之前的要求移除了 mask_expansion 参数，使用新版函数逻辑
                # mask_expansion=5 
            )

            # 5. 生成 Diffusion 条件
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut, 
                semantic_label_map=modified_semantic
            )

            # 遮罩处理 (处理 list 或 numpy)
            final_mask_tensor = None
            if final_mask_3d is not None:
                # 确保是 Numpy 数组
                if isinstance(final_mask_3d, list):
                    final_mask_3d = np.array(final_mask_3d)
                    
                final_mask_tensor = torch.from_numpy(final_mask_3d).to(self.device)
                
                # 维度检查与调整 (确保是 B, C, H, W -> 1, 1, H, W)
                if final_mask_tensor.ndim == 2:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0).unsqueeze(0)
                elif final_mask_tensor.ndim == 3:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0)

            # 6. 最终生成 (Diffusion Inference)
            print("  -> Running Diffusion Inference...")
            pil_image = Image.open(img_path).convert("RGB")
            
            # 尺寸对齐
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
                "detected_classes": existing_class_names,
                "vlm_target_classes": target_classes,
                "vlm_transition_plan": transition_plan,
                "vlm_mask_plan": mask_plan,
                "actual_actions": action_infos,
            }

            # 这里的 combined_masks 是 list，save_dataset_sample 如果只接受 numpy，需要调整
            # 假设 save_dataset_sample 已经适配了新的返回值 (list of masks)
            save_dataset_sample(
                save_dir=save_dir,
                base_name=base_name,
                original_img_path=img_path,
                generated_img_np=images,
                original_semantic=original_mask_np,
                t2l_semantic=t2l_semantic,
                final_semantic=modified_semantic,
                combined_masks=final_mask_3d,  # 总 mask
                class_info=current_class_info,
                log_data=log_data,
                # 🔥 传入独立 mask
                mask_transition=mask_transition_3d, 
                mask_style=mask_style_3d
            )
            
            print(f"✅ [Gen] 生成完成: {filename}")

        except Exception as e:
            print(f"❌ [Gen] 处理失败 {base_name}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Worker Functions
# ==========================================

def vlm_worker_process(gpu_id, config, task_queue, temp_dir):
    """ Phase 1 Worker """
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
    """ Phase 2 Worker """
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    try:
        generator = ImageGenerator(local_config)
        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception:
                break
            # 任务只包含 base_name 即可，因为路径在 json 里
            base_name = task 
            generator.process(temp_dir, base_name, save_dir)
    except Exception as e:
        print(f"❌ Gen Worker {gpu_id} Crash: {e}")


if __name__ == "__main__":
    # ---------------- 配置区域 ----------------
    BASE_CONFIG = {
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_useful/L2I_model/checkpoint-full fine-tuning-step-72800-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_useful/L2I_model/checkpoint-full fine-tuning-step-72800-Controltextnet-third_unet",
        "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash"
    }

    IMG_DIR = "/home/user/Gen/Openearthmap/image"
    ANN_DIR = "/home/user/Gen/Openearthmap/label"
    SAVE_DIR = "/home/user/Gen/dataset_Genop_V2"
    
    # 🔥 临时文件夹，存放 VLM 的 json 和 mask
    TEMP_DIR = "/home/user/Gen/Gen_op_test_V2"
    os.makedirs(TEMP_DIR, exist_ok=True)

    # 显卡策略
    # 可以给 VLM 和 Gen 设置不同的并发数，因为显存占用不同
    VLM_GPU_MAP = {5:1} 
    GEN_GPU_MAP = {5:2} # 图像生成显存大，建议减少并发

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

    # ========================================================
    # PHASE 1: VLM Batch Processing
    # ========================================================
    print(f"\n{'='*20} 开始 Phase 1: VLM 分析与规划 {'='*20}")
    
    vlm_queue = Queue()
    vlm_tasks_count = 0
    
    for img_p, msk_p in all_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        json_path = os.path.join(TEMP_DIR, f"{base_name}.json")
        # 如果 json 不存在，则加入任务队列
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
        
        # 等待 Phase 1 完成
        for p in vlm_procs:
            p.join()
        print("✅ Phase 1: VLM 分析全部完成。")
    else:
        print("✅ Phase 1: 所有 VLM 任务已存在，跳过。")


    # ========================================================
    # PHASE 2: Image Generation
    # ========================================================
    print(f"\n{'='*20} 开始 Phase 2: 图像生成 {'='*20}")
    
    gen_queue = Queue()
    gen_tasks_count = 0

    for img_p, msk_p in all_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        # 检查最终结果是否存在
        expected_output = os.path.join(SAVE_DIR, "img2", base_name + ".png")
        if not os.path.exists(expected_output):
            # 只有当 Phase 1 的临时文件存在时，才能进行生成
            if os.path.exists(os.path.join(TEMP_DIR, f"{base_name}.json")):
                gen_queue.put(base_name)
                gen_tasks_count += 1
            else:
                print(f"⚠️ [Phase 2] 缺失 VLM 数据: {base_name}，无法生成。")
    
    print(f"📊 [Phase 2] 待处理生成任务数: {gen_tasks_count}")

    if gen_tasks_count > 0:
        gen_procs = []
        for gpu_id, num_workers in GEN_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=gen_worker_process, args=(gpu_id, BASE_CONFIG, gen_queue, TEMP_DIR, SAVE_DIR))
                p.start()
                gen_procs.append(p)
                time.sleep(2)
        
        for p in gen_procs:
            p.join()
        print("✅ Phase 2: 图像生成全部完成。")
    else:
        print("🎉 所有任务均已完成！")
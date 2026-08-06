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
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get, save_dataset_sample
from vlm import VLMAgent 
import multiprocessing
from multiprocessing import Process, Queue
import time
class AutoInpaintingGenerator:
    def __init__(self, config: Dict):
        """
        初始化生成器，加载所有必要的模型
        Args:
            config (Dict): 包含模型路径的配置字典
        """
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 初始化 AutoInpaintingGenerator (Device: {self.device})...")

        # 1. 初始化 VLM Agent
        print("🤖 Loading VLM Agent...")
        self.agent = VLMAgent(
            provider=config.get("vlm_provider", "qwen"), 
            model=config.get("vlm_model", "qwen3-vl-flash")
        )

        # 2. 加载 Flux (T2L) 模型
        print("🎨 Loading Flux T2L Model...")
        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device = self.device
        )

        # 3. 加载 Diffusion Inpainting 模型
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
        
        print("✅ 所有模型加载完成！\n")

    def generate(self, img_path: str, msk_path: str, save_dir: str, instruction: str = None):
        """
        执行完整的生成流程：分析 -> 规划 -> 布局 -> 生成 -> 保存
        """
        try:
            filename = os.path.basename(img_path)
            base_name = os.path.splitext(filename)[0]
            print(f"\n{'='*60}")
            print(f"🖼️ 正在处理: {filename}")

            # 0. 数据准备
            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)
            
            # 自动获取数据集类型和类别信息
            current_dataset = dataset_type_get(img_path)
            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            # Python 端检测图中已有类别 (用于辅助 VLM)
            unique_ids = np.unique(original_mask_np)
            existing_class_names = []
            for uid in unique_ids:
                if uid == 0 or uid == 255: continue 
                if uid in current_class_info:
                    info = current_class_info[uid]
                    name = info['name'] if isinstance(info, dict) else info
                    existing_class_names.append(name)
            
            print(f"🔍 检测到现有类别: {existing_class_names}")

            # 1. VLM 分析 (Target Classes)
            target_classes, boxes, mask_array = self.agent.analyze(
                image_input=img_path,
                dataset_name=current_dataset
            )
            print(f"🤖 VLM 建议新增类别: {target_classes}")

            # 2. VLM 规划 (Transition Plan)
            transition_plan = self.agent.suggest_transition_plan(
                image_input=img_path,
                existing_classes=existing_class_names,
                instruction=instruction,
                dataset_name=current_dataset
            )
            print(f"📋 替换计划: {transition_plan}")

            # 3. VLM 规划 (Mask Plan)
            mask_plan = self.agent.suggest_mask_generation_plan(
                image_input=img_path,
                existing_classes=existing_class_names,
                dataset_name=current_dataset,
                restricted_classes=["building", "road"]
            )
            print(f"🖌️ 遮罩计划: {mask_plan}")

            # 4. T2L 布局生成 (Flux)
            print("🚀 Running T2L Inference...")
            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=msk_path,
                mask=mask_array,
                dataset_name=current_dataset,
                target_class_names=target_classes,
                pipe=self.flux_pipeline,
                class_info=current_class_info_single
            )
            t2l_mask = t2l_result['mask']
            t2l_semantic = t2l_result['decoded_semantic_map']

            # 5. VLM Guided 语义修改与遮罩合并
            print("🎨 Generating VLM Guided Style Transfer...")
            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            modified_semantic, combined_masks, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer(
                self=self.diffusion_pipeline,
                input_semantic=t2l_semantic,
                input_mask=t2l_mask,
                class_info=current_class_info_single,
                transition_plan=transition_plan,
                mask_plan=mask_plan,
                min_area=300,
                mask_expansion=5 # 启用膨胀
            )

            # 6. 生成 Diffusion 条件
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut, 
                semantic_label_map=modified_semantic
            )

            # 🔥 遮罩处理 (确保是 Tensor 且合并)
            if combined_masks is not None:
                # 已经是 (1, 1, H, W) 的 numpy 数组 (由上一步返回)
                final_mask_tensor = torch.from_numpy(combined_masks).to(self.device)
                
                # 简单的类型检查
                if final_mask_tensor.ndim == 3:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0)
            else:
                raise ValueError("Mask generation failed (combined_masks is None)")

            # 7. 最终生成 (Diffusion Inference)
            print("🌊 Running Diffusion Inference...")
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

            # 8. 保存结果
            log_data = {
                "image_name": filename,
                "dataset": current_dataset,
                "detected_classes": existing_class_names,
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
                combined_masks=combined_masks, # 传入 numpy 数组
                class_info=current_class_info,
                log_data=log_data
            )
            
            return True

        except Exception as e:
            print(f"❌ 处理图片 {filename} 失败: {e}")
            import traceback
            traceback.print_exc()
            return False

def worker_process(gpu_id, config, task_queue, save_dir):
    """
    工作进程：初始化自己的 Generator 实例，并不断从队列取任务处理
    """
    # 1. 设置当前进程的 GPU (重要！确保 CUDA 可见性或 device 设置正确)
    # 虽然 AutoInpaintingGenerator 内部有处理，但在进程级别设置 CUDA_VISIBLE_DEVICES 也是一种隔离方法
    # 这里我们依赖 AutoInpaintingGenerator 内部的 device=torch.device(f"cuda:{gpu_id}") 逻辑
    
    # 修改 Config 中的 GPU ID
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    
    try:
        print(f"🔧 Worker 启动: GPU {gpu_id} | PID: {os.getpid()}")
        
        # 2. 初始化模型 (每个进程独立加载一份模型到显存)
        # 注意：如果单卡多进程，显存必须足够大！
        generator = AutoInpaintingGenerator(local_config)
        
        # 3. 循环处理任务
        while True:
            try:
                # 非阻塞获取，或者设置超时
                task = task_queue.get(timeout=3) 
            except Exception:
                # 队列空了，退出
                print(f"🏁 Worker (GPU {gpu_id}) 任务完成，正在退出...")
                break
            
            img_path, msk_path = task
            
            # 执行生成
            generator.generate(
                img_path=img_path,
                msk_path=msk_path,
                save_dir=save_dir
            )
            
    except Exception as e:
        print(f"❌ Worker (GPU {gpu_id}) 发生严重错误: {e}")
        import traceback
        traceback.print_exc()
if __name__ == "__main__":
    # ---------------- 配置区域 ----------------
    # 1. 基础模型配置
    BASE_CONFIG = {
        "model_path": "/home/qiyaoyi/qyy/qyy/dataset/qyy_dataset/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/checkpoints_useful/L2I_model/checkpoint-full fine-tuning-step-72800-Controltextnet-third_controltextnet",
        "unet_path": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/checkpoints_useful/L2I_model/checkpoint-full fine-tuning-step-72800-Controltextnet-third_unet",
        "t2l_base_model": "/home/qiyaoyi/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/T2L_Model/checkpoint_10_29/checkpoint-270000",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash"
    }

    # 2. 路径设置
    IMG_DIR = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/data/image"
    ANN_DIR = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/data/label"
    SAVE_DIR = "/home/qiyaoyi/qyy/qyy/Gen/dataset_GenV3"

    # 3. 并行策略配置
    GPU_WORKER_MAP = {
        1:2,
        3:2,
        6:2,

    }
    
    # 1. 准备多进程启动方式
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 2. 获取文件列表
    print("📂 扫描文件...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.tif")) + glob.glob(os.path.join(IMG_DIR, "*.png")))
    msk_files = sorted(glob.glob(os.path.join(ANN_DIR, "*.tif")) + glob.glob(os.path.join(ANN_DIR, "*.png")))
    
    assert len(img_files) == len(msk_files), "图片和标签数量不一致！"
    
    all_tasks = list(zip(img_files, msk_files))
    
    # ================= 核心修改：检查子文件夹 img2 =================
    print(f"🔍 正在检查已生成的文件 (检查目录: {os.path.join(SAVE_DIR, 'img2')})...")
    tasks_to_run = []
    skipped_count = 0

    for img_path, msk_path in all_tasks:
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        
        # 你的 save_dataset_sample 函数会将生成的 T2 图保存在 img2 子目录下
        # 并且文件名后缀统一为 .png
        expected_output_path = os.path.join(SAVE_DIR, "img2", base_name + ".png")
        
        # 或者如果你想检查 log 是否存在也可以：
        # expected_output_path = os.path.join(SAVE_DIR, "log", base_name + ".json")

        if os.path.exists(expected_output_path):
            skipped_count += 1
        else:
            tasks_to_run.append((img_path, msk_path))

    print(f"⏭️  检测到已存在: {skipped_count} 个")
    print(f"📚 实际需处理: {len(tasks_to_run)} 个任务")
    # =========================================================

    if len(tasks_to_run) == 0:
        print("🎉 所有任务均已完成，无需处理！")
        sys.exit(0)

    task_queue = Queue()
    for task in tasks_to_run:
        task_queue.put(task)

    # 5. 启动 Worker 进程
    processes = []
    print(f"🚀 启动并行处理 | 策略: {GPU_WORKER_MAP}")
    
    for gpu_id, num_workers in GPU_WORKER_MAP.items():
        for _ in range(num_workers):
            p = Process(
                target=worker_process, 
                args=(gpu_id, BASE_CONFIG, task_queue, SAVE_DIR)
            )
            p.start()
            processes.append(p)
            time.sleep(2) 

    # 6. 等待所有进程结束
    for p in processes:
        p.join()

    print("\n🎉 所有并行任务处理完成！")

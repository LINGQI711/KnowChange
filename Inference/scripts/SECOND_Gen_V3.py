import os
import sys
import glob
import torch
import numpy as np
import cv2
import time
import multiprocessing
from multiprocessing import Process, Queue
from PIL import Image
from torchvision import transforms
from typing import Dict

# 添加路径 (保持原样)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, get_class_info_for_dataset
from utils import save_dataset_sample

# ==========================================
# Direct Inference Worker (直接推理类)
# ==========================================
class DirectInferenceWorker:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 [Worker] 初始化 Generator (GPU: {gpu_id})...")

        # 只加载 Diffusion Inpainting 模型，不需要 Flux 和 VLM
        print("🖌️ Loading Diffusion Model...")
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
        
        # 预计算 Class Embeddings (用于将 label2 转换为特征向量)
        # 强制指定 SECOND 数据集
        self.current_dataset = 'SECOND'
        self.class_info = get_class_info_for_dataset(self.current_dataset)
        self.diffusion_pipeline.class_info = self.class_info
        
        # 预计算查找表
        self.clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
        
        print(f"✅ [Worker] 模型加载完成 (GPU: {gpu_id})")

    def process(self, task_data, save_dir):
        try:
            # 解包任务数据
            base_name, img_path, l1_path, l2_path = task_data
            filename = os.path.basename(img_path)
            
            print(f"🎨 [Gen] 处理中: {filename}")

            # 1. 读取数据
            pil_image = Image.open(img_path).convert("RGB")
            
            # 读取 Label2 作为目标语义图
            label2_pil = Image.open(l2_path)
            label2_np = np.array(label2_pil)
            
            # 读取 Label1 (仅用于保存对比，推理不一定需要)
            label1_pil = Image.open(l1_path)
            label1_np = np.array(label1_pil)

            # 2. 尺寸对齐 (以 Label2 为准，防止尺寸不匹配报错)
            w, h = label2_pil.size
            if pil_image.size != (w, h):
                pil_image = pil_image.resize((w, h), Image.LANCZOS)
            
            # 3. 核心逻辑：生成 Mask 和 Embedding
            # 规则：Label2 中非 0 的区域即为需要 Inpainting 的区域
            # 如果 label2 是单通道 (H, W)，直接判断 > 0
            if label2_np.ndim == 3:
                # 如果是 RGB mask，转灰度或取最大值
                mask_condition = np.any(label2_np > 0, axis=-1)
            else:
                mask_condition = (label2_np > 0)
            
            # 制作 Inpainting Mask (0:保留原图, 255:重绘)
            inpainting_mask_np = np.zeros_like(mask_condition, dtype=np.uint8)
            inpainting_mask_np[mask_condition] = 255
            
            # 转换为 Tensor (B, 1, H, W)
            final_mask_tensor = torch.from_numpy(inpainting_mask_np).float() / 255.0
            final_mask_tensor = final_mask_tensor.to(self.device)
            if final_mask_tensor.ndim == 2:
                final_mask_tensor = final_mask_tensor.unsqueeze(0).unsqueeze(0)
            
            # 4. 生成语义条件 (CLIP Embeddings)
            # 使用 label2 作为目标语义布局
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=self.clip_embeddings_lut, 
                semantic_label_map=label2_np
            )

            # 5. 图像转 Tensor
            tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0).to(self.device)

            # 6. 执行生成
            # style_prompts 和 category_texts 留空，完全依赖 clip_embeddings 和 mask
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
            # 构造 log_data 方便 debug
            log_data = {
                "image_name": filename,
                "dataset": self.current_dataset,
                "mode": "Direct Label2 Inference"
            }

            # 调用原有的保存函数
            # 注意：这里传入 label2_np 作为 final_semantic，传入 inpainting_mask_np 作为 combined_masks
            save_dataset_sample(
                save_dir=save_dir,
                base_name=base_name,
                original_img_path=img_path,
                generated_img_np=images,
                original_semantic=label1_np,   # 旧语义
                t2l_semantic=None,             # 无 Flux 结果
                final_semantic=label2_np,      # 新语义 (Label2)
                combined_masks=inpainting_mask_np, # 实际使用的 Mask
                class_info=self.class_info,
                log_data=log_data,
                mask_transition=None, 
                mask_style=None
            )
            
            print(f"✅ [Gen] 完成: {filename}")

        except Exception as e:
            print(f"❌ [Gen] 处理失败 {task_data[0]}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Worker Process Wrapper
# ==========================================
def worker_process(gpu_id, config, task_queue, save_dir):
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    try:
        worker = DirectInferenceWorker(local_config)
        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception:
                break
            worker.process(task, save_dir)
    except Exception as e:
        print(f"❌ Worker {gpu_id} Crash: {e}")

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    # ---------------- 配置区域 ----------------
    BASE_CONFIG = {
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
        # 移除了 t2l (Flux) 和 vlm 相关配置
    }

    # SECOND 数据集路径
    DATA_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND/train"
    IMG_DIR = os.path.join(DATA_ROOT, "t1")      # 前时相图
    LAB1_DIR = os.path.join(DATA_ROOT, "label1") # 前时相 Label
    LAB2_DIR = os.path.join(DATA_ROOT, "label2") # 后时相 Label (作为 Target)
    
    # 输出路径
    SAVE_DIR = "/home/user/Gen/data_Gen_BasedSecond"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 显卡策略 (只剩下生成任务，可以多卡并行)
    GPU_MAP = {
        1: 2,
        # 2: 1, 
        # 3: 1
    } 

    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 1. 扫描文件并匹配
    print("📂 扫描文件 (t1, label1, label2)...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    
    # 构建文件名索引
    valid_tasks = []
    
    for img_p in img_files:
        filename = os.path.basename(img_p)
        base_name = os.path.splitext(filename)[0]
        
        l1_p = os.path.join(LAB1_DIR, filename)
        l2_p = os.path.join(LAB2_DIR, filename)
        
        # 确保 label1 和 label2 都存在
        if os.path.exists(l1_p) and os.path.exists(l2_p):
            # 检查是否已处理过
            if not os.path.exists(os.path.join(SAVE_DIR, "img2", filename)):
                valid_tasks.append((base_name, img_p, l1_p, l2_p))
            
    print(f"📊 找到 {len(valid_tasks)} 组有效任务待处理。")

    # 2. 启动多进程处理
    if len(valid_tasks) > 0:
        task_queue = Queue()
        for task in valid_tasks:
            task_queue.put(task)

        procs = []
        for gpu_id, num_workers in GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=worker_process, args=(gpu_id, BASE_CONFIG, task_queue, SAVE_DIR))
                p.start()
                procs.append(p)
                time.sleep(10) # 错开启动，避免同时加载模型导致系统卡顿
        
        for p in procs:
            p.join()
        print("✅ 所有生成任务全部完成。")
    else:
        print("🎉 没有需要处理的任务。")

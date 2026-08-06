import os
import sys
import glob
import torch
import numpy as np
import cv2
import random
import time
import argparse
from multiprocessing import Process
from PIL import Image
import torchvision.transforms as transforms

# ==========================================
# 1. 环境与路径设置
# ==========================================
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
    from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get
except ImportError:
    print("⚠️ Warning: Modules not found. Ensure you are in the project root.")

# ==========================================
# 2. 配置区域 (保持原路径)
# ==========================================
BASE_CONFIG = {
    "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
    "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
    "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
    "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
    "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
}

IMG_DIR = "/home/user/Gen/Openearthmap/image"
ANN_DIR = "/home/user/Gen/Openearthmap/label"

# 设置最大推理次数
MAX_ITERATIONS = 100000 

def benchmark_worker(gpu_id, worker_idx, config, file_pairs):
    """
    执行真实推理的工作进程
    """
    device = torch.device(f"cuda:{gpu_id}")
    prefix = f"[GPU {gpu_id}-W{worker_idx}]"
    
    print(f"{prefix} Initializing Validation Pipeline on {device}...")

    try:
        # A. 加载模型
        print(f"{prefix} Loading Flux Backbone...")
        flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device=device
        )

        print(f"{prefix} Loading Diffusion Modules...")
        diffusion_pipeline = CustomDualEncoderInpaintPipeline.from_pretrained_custom(
            style_model_path=config["model_path"],
            unet_path=config["unet_path"],
            vae_path=os.path.join(config["model_path"], "vae"),
            scheduler_path=os.path.join(config["model_path"], "scheduler"),
            conditioning_channels=320,
            torch_dtype=torch.float32,
            controltextnet_path=config["controltextnet_path"],
            device=device
        )
        
        # 预计算 Embeddings
        dummy_dataset_name = "Openearthmap"
        current_class_info = get_class_info_for_dataset(dummy_dataset_name)
        current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
        
        diffusion_pipeline.class_info = current_class_info
        diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)
        clip_embeddings_lut = diffusion_pipeline._precompute_class_embeddings(device=device)

        print(f"{prefix} Models loaded. Starting Inference Loop...")

        # B. 推理循环
        count = 0
        while count < MAX_ITERATIONS:
            count += 1
            start_time = time.time()
            
            img_path, msk_path = random.choice(file_pairs)
            filename = os.path.basename(img_path)
            
            try:
                current_dataset = dataset_type_get(img_path)
                all_classes = list(current_class_info.keys())
                target_classes = random.sample(all_classes, k=random.randint(1, 2))
                transition_plan = {k: random.choice(all_classes) for k in target_classes}

                original_mask_pil = Image.open(msk_path)
                original_mask_np = np.array(original_mask_pil)
                
                if len(original_mask_np.shape) == 3:
                    vlm_generated_mask = cv2.cvtColor(original_mask_np, cv2.COLOR_RGB2GRAY)
                else:
                    vlm_generated_mask = original_mask_np.copy()
                
                # 3. 运行 Flux T2L
                t2l_result = run_t2l_inference_no_save(
                    semantic_image_path=msk_path,
                    mask=vlm_generated_mask, 
                    dataset_name=current_dataset,
                    target_class_names=target_classes,
                    pipe=flux_pipeline,
                    class_info=current_class_info_single
                )
                
                # 4. 运行 MaskGet 逻辑
                modified_semantic, final_mask_3d, _, _, _ = MaskgetPipeline.generate_vlm_guided_style_transfer_V3(
                    self=diffusion_pipeline,
                    input_semantic=t2l_result['decoded_semantic_map'],
                    input_mask=t2l_result['mask'],
                    class_info=current_class_info_single,
                    transition_plan=transition_plan,
                    mask_plan={},
                    min_area=100
                )

                # 5. 运行 Diffusion 生成
                clip_embeddings = diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                    class_clip_embeddings_np=clip_embeddings_lut, 
                    semantic_label_map=modified_semantic
                )

                final_mask_tensor = None
                if final_mask_3d is not None:
                    final_mask_tensor = torch.from_numpy(np.array(final_mask_3d)).to(device)
                    if final_mask_tensor.ndim == 2: 
                        final_mask_tensor = final_mask_tensor.unsqueeze(0).unsqueeze(0)
                    elif final_mask_tensor.ndim == 3: 
                        final_mask_tensor = final_mask_tensor.unsqueeze(0)

                pil_image = Image.open(img_path).convert("RGB")
                w, h = modified_semantic.shape[-1], modified_semantic.shape[-2]
                if pil_image.size != (w, h):
                    pil_image = pil_image.resize((w, h), Image.LANCZOS)

                tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0).to(device)

                # 核心推理：30步
                _ = diffusion_pipeline(
                    style_prompts=[''], category_texts=[''],
                    image=tensor_image, negative_style_prompts=[" "],
                    num_inference_steps=30, 
                    guidance_scale=10.0,
                    controlnet_conditioning_scale=2.0, 
                    return_dict=False,
                    output_type='np', 
                    clip_embeddings=clip_embeddings, 
                    mask=final_mask_tensor, 
                    mode="inpainting"
                )

                duration = time.time() - start_time
                print(f"{prefix} ✅ Validated {filename} | Iter: {count} | Latency: {duration:.2f}s")

            except Exception as e:
                print(f"{prefix} ⚠️ Warning on {filename}: {str(e)}")
                continue

        print(f"{prefix} ✨ Benchmark completed.")

    except Exception as e:
        print(f"{prefix} ❌ Critical Error: {e}")
        while True:
            time.sleep(60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Large Scale Model Throughput Benchmark")
    parser.add_argument("--gpus", type=str, default="0", help="Target GPUs, e.g. 0,1,2")
    parser.add_argument("--workers_per_gpu", type=int, default=1, help="Number of workers per GPU")
    args = parser.parse_args()

    gpu_list = [int(x) for x in args.gpus.split(',')]
    
    print("📂 Scanning dataset for validation...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.tif")) + glob.glob(os.path.join(IMG_DIR, "*.png")))
    msk_files = sorted(glob.glob(os.path.join(ANN_DIR, "*.tif")) + glob.glob(os.path.join(ANN_DIR, "*.png")))
    
    if len(img_files) == 0:
        print("❌ Error: No validation data found!")
        sys.exit(1)
        
    all_pairs = list(zip(img_files, msk_files))
    print(f"📊 Dataset size: {len(all_pairs)} samples.")
    print(f"🚀 Starting Benchmark on GPUs: {gpu_list} | Workers per GPU: {args.workers_per_gpu}")

    processes = []
    for gpu_id in gpu_list:
        for w_idx in range(args.workers_per_gpu):
            p = Process(target=benchmark_worker, args=(gpu_id, w_idx, BASE_CONFIG, all_pairs))
            p.start()
            processes.append(p)
            time.sleep(10) # 错峰启动

    for p in processes:
        p.join()
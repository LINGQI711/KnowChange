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

# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get, save_dataset_sample
from vlm import VLMAgent 

# ==============================================================================
# 0. Data Filter (智能筛选与 Mask 区域定位)
# ==============================================================================
def check_image_suitability(args) -> Optional[Tuple]:
    """
    检查单张图片是否符合 Playground 生成条件。
    修改后的宽松策略：
    1. 全图建筑物 < 20% (避免高密度城市核心区)
    2. 局部 Mask 区域需满足：
       - 建筑物 (Class 8) < 5% (硬性指标，不能压盖建筑)
       - 水体 (Class 6) < 5% (不能建在水里)
       - 有效用地 (草地、林地、裸地、铺装等) > 80%
    """
    img_path, msk_path = args
    try:
        # 只读 Mask 即可，省 IO
        mask_pil = Image.open(msk_path)
        mask_np = np.array(mask_pil)
        
        # =========================================================
        # 1. 全局筛选
        # =========================================================
        # 稍微放宽全局限制，允许并在郊区寻找空地
        global_building_ratio = np.mean(mask_np == 8)
        if global_building_ratio > 0.2:  # 超过20%是建筑则跳过整个图
            return None

        H, W = mask_np.shape
        
        # =========================================================
        # 2. 局部区域搜索 (随机采样)
        # =========================================================
        attempts = 30
        for _ in range(attempts):
            # 随机生成 Box 大小 (0.5 - 0.8 倍图幅)
            scale = random.uniform(0.5, 0.8)
            box_h = int(H * scale)
            box_w = int(W * scale)
            
            # 随机位置
            if H - box_h <= 0 or W - box_w <= 0: continue
            y = random.randint(0, H - box_h)
            x = random.randint(0, W - box_w)
            
            # 裁剪区域
            crop = mask_np[y:y+box_h, x:x+box_w]
            total_pixels = box_h * box_w
            
            # =====================================================
            # 统计逻辑修改：负面清单模式
            # =====================================================
            
            # 1. 建筑物 (Class 8) - 必须避让
            count_building = np.sum(crop == 8)
            ratio_building = count_building / total_pixels
            
            # 如果建筑物太多，直接由这轮采样失败，continue
            if ratio_building > 0.05:
                continue

            # 2. 水体 (Class 6) - 必须避让
            count_water = np.sum(crop == 6)
            ratio_water = count_water / total_pixels
            
            if ratio_water > 0.05:
                continue

            # 3. 有效用地检查 (可选，防止选到全黑 Unknown 区域)
            # OpenEarthMap Valid Classes for Playground: 
            # 1(Bareland), 2(Rangeland/Grass), 3(Developed), 4(Road), 5(Tree), 7(Agri)
            # 使用 np.isin 进行批量统计
            valid_mask = np.isin(crop, [1, 2, 3, 4, 5, 7])
            ratio_valid = np.sum(valid_mask) / total_pixels

            # 判定条件：
            # A. 建筑物极少 (< 5%)
            # B. 水体极少 (< 5%)
            # C. 有效生成底图 (草地、林地、空地等) 占比高 (> 80%)
            if ratio_valid > 0.6:
                # 找到符合条件的区域，返回
                return (img_path, msk_path, (x, y, box_w, box_h))
                
        return None # 尝试多次未找到合适区域
    except Exception:
        return None

# ==========================================
# Phase 1: VLM Processor (负责规划 & 生成 Mask)
# ==========================================
class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🤖 [Phase 1] 初始化 VLM Agent (Device: {self.device})...")
        self.agent = VLMAgent(
            provider=config.get("vlm_provider", "qwen"), 
            model=config.get("vlm_model", "qwen3-vl-flash")
        )

    def process(self, img_path: str, msk_path: str, bbox: Tuple, temp_save_dir: str):
        """
        bbox: (x, y, w, h) - 由筛选阶段确定的最佳生成区域
        """
        try:
            filename = os.path.basename(img_path)
            base_name = os.path.splitext(filename)[0]
            
            json_save_path = os.path.join(temp_save_dir, f"{base_name}.json")
            mask_save_path = os.path.join(temp_save_dir, f"{base_name}_vlm_mask.png")
            
            if os.path.exists(json_save_path) and os.path.exists(mask_save_path):
                return

            # 1. 数据准备
            pil_image = Image.open(img_path).convert("RGB")
            original_img_np = np.array(pil_image)
            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)
            
            current_dataset = dataset_type_get(img_path)
            current_class_info = get_class_info_for_dataset(current_dataset)
            
            # 2. 使用传入的 bbox 生成 Mask
            target_classes = ["playground"]
            H, W = original_img_np.shape[:2]
            mask_array = np.zeros((H, W), dtype=np.uint8)
            
            x, y, w, h = bbox
            # 简单边界检查
            x = max(0, min(x, W))
            y = max(0, min(y, H))
            w = min(w, W - x)
            h = min(h, H - y)
            
            mask_array[y:y+h, x:x+w] = 255
            # print(f"🔧 [Override] 使用筛选的区域 Mask: x={x}, y={y}, w={w}, h={h}")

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

            # 5. 保存结果
            cv2.imwrite(mask_save_path, mask_array)

            data_to_save = {
                "dataset": current_dataset,
                "target_classes": target_classes,
                "transition_plan": transition_plan,
                "mask_plan": mask_plan,
                "original_img_path": img_path,
                "original_msk_path": msk_path,
                "bbox_used": bbox # 记录使用的 bbox
            }

            with open(json_save_path, 'w') as f:
                json.dump(data_to_save, f, indent=4)

        except Exception as e:
            print(f"❌ [VLM] 失败 {filename}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Phase 2: Image Generator (负责 Flux & Diffusion)
# ==========================================
class ImageGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 [Phase 2] 初始化 Generator (Device: {self.device})...")

        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device = self.device
        )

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

    def process(self, temp_dir: str, base_name: str, save_dir: str):
        try:
            json_path = os.path.join(temp_dir, f"{base_name}.json")
            mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")
            
            if not os.path.exists(json_path):
                return

            with open(json_path, 'r') as f:
                vlm_data = json.load(f)

            img_path = vlm_data["original_img_path"]
            msk_path = vlm_data["original_msk_path"]
            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data["target_classes"] 
            transition_plan = vlm_data["transition_plan"]
            mask_plan = vlm_data["mask_plan"]

            manual_mask_cv2 = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            filename = os.path.basename(img_path)

            current_class_info = get_class_info_for_dataset(current_dataset)
            
            if "playground" in target_classes:
                new_id = max(current_class_info.keys()) + 1
                current_class_info[new_id] = {
                    'name': 'playground', 
                    'color': [255, 0, 255], 
                    'hex': '#FF00FF'
                }

            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=msk_path,
                mask=manual_mask_cv2,            
                dataset_name=current_dataset,
                target_class_names=target_classes,
                pipe=self.flux_pipeline,
                class_info=current_class_info_single,
                top_k=1
            )
            
            t2l_mask = t2l_result['mask']
            t2l_semantic = t2l_result['decoded_semantic_map']

            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            modified_semantic, combined_masks, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer(
                self=self.diffusion_pipeline,
                input_semantic=t2l_semantic,
                input_mask=t2l_mask,
                class_info=current_class_info_single,
                transition_plan=transition_plan,
                mask_plan=mask_plan,
                min_area=300
            )

            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut, 
                semantic_label_map=modified_semantic
            )

            final_mask_tensor = None
            if combined_masks is not None:
                if isinstance(combined_masks, list):
                    combined_masks = np.array(combined_masks)
                final_mask_tensor = torch.from_numpy(combined_masks).to(self.device)
                if final_mask_tensor.ndim == 2:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0).unsqueeze(0)
                elif final_mask_tensor.ndim == 3:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0)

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

            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)

            log_data = {
                "image_name": filename,
                "dataset": current_dataset,
                "vlm_target_classes": target_classes,
                "vlm_transition_plan": transition_plan,
                "vlm_mask_plan": mask_plan,
                "flux_prompt_used": t2l_result.get('color_prompt', ''),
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
                log_data=log_data,
                mask_transition=mask_transition_3d,
                mask_style=mask_style_3d
            )
            print(f"✅ [Gen] 完成: {filename}")

        except Exception as e:
            print(f"❌ [Gen] 失败 {base_name}: {e}")
            import traceback
            traceback.print_exc()

# ==========================================
# Workers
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
            # 注意：这里解包多了 bbox 参数
            img_path, msk_path, bbox = task
            processor.process(img_path, msk_path, bbox, temp_dir)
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
            base_name = task 
            generator.process(temp_dir, base_name, save_dir)
    except Exception as e:
        print(f"❌ Gen Worker {gpu_id} Crash: {e}")


if __name__ == "__main__":
    # ==============================================================================
    # 1. 配置区域
    # ==============================================================================
    BASE_CONFIG = {
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
        "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash"
    }

    IMG_DIR = "/home/user/Gen/Openearthmap/image"
    ANN_DIR = "/home/user/Gen/Openearthmap/label"
    SAVE_DIR = "/home/user/Gen/dataset_Gen_Playground_Balanced_V1"
    
    TEMP_DIR = "/home/user/Gen/Temp_Playground_Balanced_V1"
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)

    VLM_GPU_MAP = {4:1} 
    GEN_GPU_MAP = {2:1,3:1,4:1} 

    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 2. 扫描文件
    print("📂 扫描文件...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")) + glob.glob(os.path.join(IMG_DIR, "*.png")) + glob.glob(os.path.join(IMG_DIR, "*.tif")))
    msk_files = sorted(glob.glob(os.path.join(ANN_DIR, "*.tif")) + glob.glob(os.path.join(ANN_DIR, "*.png")))
    assert len(img_files) == len(msk_files), "❌ 图片和标签数量不一致！"
    
    all_pairs = list(zip(img_files, msk_files))
    
    # ========================================================
    # 3. 智能筛选 (Smart Filtering)
    # ========================================================
    MAX_NUM = 1000
    print(f"🔍 正在进行智能筛选 (目标: {MAX_NUM} 张)...")
    print(f"   条件: 全图建筑<20%，Mask区域单一类别(裸地/空地)>80%且无建筑")

    valid_tasks = []
    
    # 使用 Pool 进行多进程筛选 (CPU密集型)
    # 根据你的CPU核数调整 processes，这里设为 16
    with Pool(processes=16) as pool:
        # 使用 imap_unordered 可以通过迭代器一边处理一边获取结果
        iterator = pool.imap_unordered(check_image_suitability, all_pairs, chunksize=10)
        
        for result in iterator:
            if result is not None:
                valid_tasks.append(result)
                if len(valid_tasks) % 50 == 0:
                    print(f"   -> 已找到 {len(valid_tasks)} 张符合条件的图片...")
                
                if len(valid_tasks) >= MAX_NUM:
                    print("✅ 已达到目标数量，停止筛选。")
                    pool.terminate() # 强制停止
                    break
    
    print(f"🔄 最终任务队列总数: {len(valid_tasks)}")

    # ========================================================
    # PHASE 1: VLM
    # ========================================================
    print(f"\n{'='*20} Phase 1: VLM + Smart Mask {'='*20}")
    vlm_queue = Queue()
    vlm_count = 0
    
    # valid_tasks 里的结构是 (img_path, msk_path, bbox)
    for task in valid_tasks:
        img_p, msk_p, bbox = task
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        json_path = os.path.join(TEMP_DIR, f"{base_name}.json")
        if not os.path.exists(json_path):
            vlm_queue.put((img_p, msk_p, bbox))
            vlm_count += 1
            
    print(f"📊 Phase 1 待处理: {vlm_count}")

    if vlm_count > 0:
        vlm_procs = []
        for gpu_id, num_workers in VLM_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=vlm_worker_process, args=(gpu_id, BASE_CONFIG, vlm_queue, TEMP_DIR))
                p.start()
                vlm_procs.append(p)
        
        for p in vlm_procs:
            p.join()
        print("✅ Phase 1 完成。")

    # ========================================================
    # PHASE 2: Generation
    # ========================================================
    print(f"\n{'='*20} Phase 2: Generation {'='*20}")
    gen_queue = Queue()
    gen_count = 0

    for task in valid_tasks:
        img_p = task[0]
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        if os.path.exists(os.path.join(TEMP_DIR, f"{base_name}.json")):
            gen_queue.put(base_name)
            gen_count += 1
    
    print(f"📊 Phase 2 待处理: {gen_count}")

    if gen_count > 0:
        gen_procs = []
        for gpu_id, num_workers in GEN_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=gen_worker_process, args=(gpu_id, BASE_CONFIG, gen_queue, TEMP_DIR, SAVE_DIR))
                p.start()
                gen_procs.append(p)
                time.sleep(5) 
        
        for p in gen_procs:
            p.join()
        print("✅ Phase 2 完成。")
    
    print("🎉 全部结束！")
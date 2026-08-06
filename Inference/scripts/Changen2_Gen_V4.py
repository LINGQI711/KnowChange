import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from diffusers import AutoencoderKL, DDIMScheduler
import json
import cv2
from typing import Union, Dict, List, Optional, Any
import torchvision.transforms as transforms
import torch.multiprocessing as mp
from tqdm import tqdm
import math
import time
import traceback

# ========================================================================== #
#  ⚙️ 配置区域 (Configuration)
# ========================================================================== #

GEN_GPU_MAP = {
    0: 2,
    3: 2,
    6: 2,
    2:1,
    5:1,
    4:2
}

BASE_CONFIG = {
    "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
    "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
    "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
    "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
    "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
    "rsdit_weight_path": "/home/user/KnowChange/retrain_generation/Changen2/changen2_weights/Changen2_RSDiT-B-2-OEM-256/0500000.pt",
    "vlm_provider": "qwen",
    "vlm_model": "qwen3-vl-flash",
}

OEM_IMAGE_DIR = "/home/user/datasets/Changen2-S9-10K/A"
OEM_MASK_DIR = "/home/user/datasets/Changen2-S9-10K/semantic_A"
BASE_OUTPUT_DIR = "/home/user/Gen/data_Gen_Changen2_Hybrid"
TEMP_DIR_ROOT = "/home/user/Gen/data_Gen_Changen2_Hybrid_temp"

# ========================================================================== #
#  Imports & Path Setup
# ========================================================================== #
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from models import (
        CustomDualEncoderInpaintPipeline, 
        MaskgetPipeline, 
        get_class_info_for_dataset,
        run_t2l_inference_no_save,
        load_pipeline_with_lora
    )
    from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get, save_dataset_sample
    from vlm import VLMAgent_V2 
except ImportError:
    print("⚠️ Warning: Could not import custom models/utils. Ensure sys.path is correct.")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TORCHANGE_ROOT = os.path.join(SCRIPT_DIR, "pytorch-change-models")
if TORCHANGE_ROOT not in sys.path:
    sys.path.insert(0, TORCHANGE_ROOT)

from torchange.models.changen2.rsdit import RSDiT_models, RSDiT

NUM_OEM_CLASSES = 9

# ========================================================================== #
#  Helper Functions
# ========================================================================== #

def convert_to_json_serializable(obj: Any) -> Any:
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    else:
        return str(obj)

def _round_up(value: int, divisor: int) -> int:
    return int(np.ceil(value / divisor) * divisor)

def preprocess_image_pil(img_pil: Image.Image, target_h: int, target_w: int) -> torch.Tensor:
    img = img_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

def resize_mask_np(mask_np: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    pil = Image.fromarray(mask_np.astype(np.uint8))
    pil = pil.resize((target_w, target_h), Image.Resampling.NEAREST)
    return np.array(pil, dtype=np.int64)

def mask_np_to_tensor(mask_np: np.ndarray, label_channels: int, device: str = "cuda") -> torch.Tensor:
    if label_channels == 1:
        t = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    else:
        t = torch.from_numpy(mask_np).long()
        t = F.one_hot(t, num_classes=label_channels).permute(2, 0, 1).unsqueeze(0).float()
    return t.to(device)

def postprocess_image(tensor: torch.Tensor) -> Image.Image:
    tensor = (tensor / 2 + 0.5).clamp(0, 1)
    arr = tensor.cpu().permute(0, 2, 3, 1).numpy()[0]
    return Image.fromarray((arr * 255).astype(np.uint8))

def normalize_mask(mask):
    if mask is None: return None
    if isinstance(mask, (list, tuple)): mask = np.array(mask)
    while mask.ndim > 2:
        if mask.shape[0] == 1: mask = mask[0]
        else: mask = mask[0]
    return mask

def save_semantic_mask_as_png(semantic_np: np.ndarray, save_path: str):
    Image.fromarray(semantic_np.astype(np.uint8)).save(save_path)

OEM_PALETTE = [
    0, 0, 0, 128, 0, 0, 0, 255, 0, 128, 128, 128, 255, 255, 0,
    0, 128, 0, 0, 0, 255, 255, 165, 0, 255, 0, 0
] + [0, 0, 0] * (256 - 9)

def save_rgb_mask(mask_np, save_path):
    img = Image.fromarray(mask_np.astype(np.uint8), mode='P')
    img.putpalette(OEM_PALETTE)
    img = img.convert("RGB")
    img.save(save_path)

def save_gray_mask(mask_np, save_path):
    img = Image.fromarray(mask_np.astype(np.uint8), mode='L')
    img.save(save_path)

def get_target_filename(img_path: str) -> str:
    """
    统一文件名生成逻辑，确保主进程和子进程一致。
    处理 .tif -> .png 以及 .tif.png 等情况。
    """
    base_name = os.path.basename(img_path)
    pure_name = os.path.splitext(base_name)[0]
    if pure_name.lower().endswith('.tif'): 
        pure_name = os.path.splitext(pure_name)[0]
    return f"{pure_name}.png"

# ========================================================================== #
#  Classes (VLMProcessor & HybridGenerator)
# ========================================================================== #

class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        self.agent = VLMAgent_V2(
            provider=config.get("vlm_provider", "qwen"), 
            model=config.get("vlm_model", "qwen3-vl-flash")
        )

class HybridGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")

        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device=self.device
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
        
        vae_path = os.path.join(config["model_path"], "vae")
        self.vae = AutoencoderKL.from_pretrained(vae_path).to(self.device)
        self.vae.eval()

        self.scheduler = DDIMScheduler(
            beta_start=0.0001, beta_end=0.02, beta_schedule="linear",
            num_train_timesteps=1000, prediction_type="epsilon", clip_sample=False,
        )

        self.rsdit_model, self.label_channels = self._create_rsdit_from_weights(
            config['rsdit_weight_path'], self.device
        )

    def _create_rsdit_from_weights(self, weight_path: str, device: str) -> tuple:
        state_dict = torch.load(weight_path, map_location=device)
        if isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]
        y_w = state_dict.get("y_embedder.convs.0.weight")
        label_channels = int(y_w.shape[1]) if y_w is not None else 1
        t_w = state_dict.get("t_embedder.mlp.0.weight")
        hidden_size = int(t_w.shape[0]) if t_w is not None else 768
        variant_map = {384: "RSDiT-S/2", 768: "RSDiT-B/2", 1024: "RSDiT-L/2", 1152: "RSDiT-XL/2"}
        model_key = variant_map.get(hidden_size, "RSDiT-B/2")
        model: RSDiT = RSDiT_models[model_key](label_channels=label_channels)
        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()
        return model, label_channels

# ========================================================================== #
#  Core Pipeline Logic
# ========================================================================== #

def generate_hybrid_change_data_with_t2l(
    image_t_path: str,
    mask_t_path: str,
    hybrid_generator: HybridGenerator,
    vlm_agent: VLMAgent_V2,
    lambda_guidance: float = 0.5,
    num_inference_steps: int = 50,
    processing_size: int | None = None,
    temp_dir: str = None,
):
    device = hybrid_generator.device
    
    orig_img_pil = Image.open(image_t_path).convert("RGB")
    orig_w, orig_h = orig_img_pil.size
    orig_img_np = np.array(orig_img_pil)
    orig_mask_pil = Image.open(mask_t_path).convert("L")
    S0_original = np.array(orig_mask_pil, dtype=np.int64)
    base_name = os.path.splitext(os.path.basename(image_t_path))[0]

    if processing_size is None:
        proc_h, proc_w = _round_up(orig_h, 16), _round_up(orig_w, 16)
    else:
        proc_h = proc_w = _round_up(processing_size, 16)

    current_dataset = 'openearthmap'
    current_class_info = get_class_info_for_dataset(current_dataset)
    current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

    target_classes, boxes, vlm_layout_mask = vlm_agent.analyze(
        image_input=orig_img_np, mask_input=S0_original, class_info=current_class_info,
        dataset_name=current_dataset, base_name=base_name
    )

    if vlm_layout_mask is None or (isinstance(vlm_layout_mask, np.ndarray) and vlm_layout_mask.sum() == 0):
        vlm_layout_mask = np.zeros_like(S0_original, dtype=np.uint8)
    else:
        vlm_layout_mask = (vlm_layout_mask > 0).astype(np.uint8) * 255

    transition_plan = vlm_agent.suggest_transition_plan(
        image_input=orig_img_np, mask_input=S0_original, class_info=current_class_info,
        instruction=None, constraints="", dataset_name=current_dataset, base_name=base_name
    )

    mask_plan = vlm_agent.suggest_mask_generation_plan(
        image_input=orig_img_np, mask_input=S0_original, class_info=current_class_info,
        base_name=base_name, dataset_name=current_dataset, restricted_classes=["building"]
    )

    if not target_classes:
        if transition_plan and isinstance(transition_plan, list):
            for item in transition_plan:
                if isinstance(item, dict) and "target_class" in item:
                    target_class = item["target_class"]
                    if target_class and target_class not in target_classes:
                        target_classes.append(target_class)
    if not target_classes:
        target_classes = [d["name"] for i, d in current_class_info.items() if i not in [0, 9]]

    os.makedirs(temp_dir, exist_ok=True)
    temp_semantic0_path = os.path.join(temp_dir, f"{base_name}_semantic0.png")
    save_semantic_mask_as_png(S0_original, temp_semantic0_path)

    t2l_result = run_t2l_inference_no_save(
        semantic_image_path=temp_semantic0_path,
        mask=vlm_layout_mask,
        dataset_name=current_dataset,
        target_class_names=target_classes,
        pipe=hybrid_generator.flux_pipeline,
        class_info=current_class_info_single
    )
    t2l_mask = t2l_result['mask']
    t2l_semantic = t2l_result['decoded_semantic_map']

    hybrid_generator.diffusion_pipeline.class_info = current_class_info
    hybrid_generator.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

    modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = \
        MaskgetPipeline.generate_vlm_guided_style_transfer_V2(
            self=hybrid_generator.diffusion_pipeline,
            input_semantic=t2l_semantic,
            input_mask=t2l_mask,
            class_info=current_class_info_single,
            transition_plan=transition_plan,
            mask_plan=mask_plan,
            min_area=100
        )

    S3_final = normalize_mask(modified_semantic).astype(np.int64)
    if final_mask_3d is not None:
        if isinstance(final_mask_3d, list): final_mask_3d = np.array(final_mask_3d)
        mask_final = normalize_mask(final_mask_3d)
        mask_final = (mask_final > 0).astype(np.uint8)
    else:
        mask_final = (S0_original != S3_final).astype(np.uint8)

    mask3_vlm = normalize_mask(mask_transition_3d).astype(np.uint8) if mask_transition_3d is not None else np.zeros_like(mask_final)
    mask2_t2l = (t2l_mask > 0).astype(np.uint8)

    hybrid_generator.scheduler.set_timesteps(num_inference_steps)
    I_t = preprocess_image_pil(orig_img_pil, proc_h, proc_w).to(device)
    S3_proc = resize_mask_np(S3_final, proc_h, proc_w)
    y_cond = mask_np_to_tensor(S3_proc, hybrid_generator.label_channels, device)
    mask_final_proc = resize_mask_np(mask_final.astype(np.int64), proc_h, proc_w).astype(np.float32)
    C_proc = torch.from_numpy(mask_final_proc).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        latent_dist = hybrid_generator.vae.encode(I_t).latent_dist
        x_t_0 = latent_dist.sample() * hybrid_generator.vae.config.scaling_factor

    C_latent = F.interpolate(C_proc, size=x_t_0.shape[-2:], mode="nearest")
    x_t_plus_1_i = torch.randn_like(x_t_0)
    guidance_steps = int(lambda_guidance * num_inference_steps)
    noise_fixed = torch.randn_like(x_t_0)

    for step_idx, t_step in enumerate(hybrid_generator.scheduler.timesteps):
        x_t_noisy = hybrid_generator.scheduler.add_noise(x_t_0, noise_fixed, t_step)
        if step_idx < guidance_steps:
            guide_w = lambda_guidance * (1.0 - step_idx / max(guidance_steps, 1))
            changed_part = (1 - guide_w) * x_t_plus_1_i + guide_w * x_t_noisy
            x_t_plus_1_i = C_latent * changed_part + (1 - C_latent) * x_t_noisy
        else:
            x_t_plus_1_i = C_latent * x_t_plus_1_i + (1 - C_latent) * x_t_noisy

        with torch.no_grad():
            t_tensor = t_step.unsqueeze(0).to(device)
            model_output = hybrid_generator.rsdit_model(x_t_plus_1_i, t_tensor, y_cond)

        noise_pred = model_output[:, :x_t_plus_1_i.shape[1]] if model_output.shape[1] > x_t_plus_1_i.shape[1] else model_output
        x_t_plus_1_i = hybrid_generator.scheduler.step(noise_pred, t_step, x_t_plus_1_i).prev_sample

    with torch.no_grad():
        x_decoded = x_t_plus_1_i / hybrid_generator.vae.config.scaling_factor
        I_t_plus_1 = hybrid_generator.vae.decode(x_decoded).sample

    gen_img_pil = postprocess_image(I_t_plus_1)
    if (proc_h, proc_w) != (orig_h, orig_w):
        gen_img_pil = gen_img_pil.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

    vlm_info = {
        "transition_plan": convert_to_json_serializable(transition_plan),
        "mask_plan": convert_to_json_serializable(mask_plan),
        "action_infos": convert_to_json_serializable(action_infos),
        "target_classes": target_classes,
        "boxes": convert_to_json_serializable(boxes) if boxes else [],
        "masks": {
            "vlm_layout_mask": vlm_layout_mask,
            "mask2_t2l": mask2_t2l,
            "mask3_vlm": mask3_vlm,
            "mask_final": mask_final
        },
        "change_stats": {
            "vlm_layout_pixels": int((vlm_layout_mask > 0).sum()),
            "mask2_t2l_pixels": int(mask2_t2l.sum()),
            "mask3_vlm_pixels": int(mask3_vlm.sum()),
            "mask_final_pixels": int(mask_final.sum()),
            "total_pixels": int(S0_original.size),
            "change_percentage": float(mask_final.sum() / S0_original.size * 100)
        },
        "intermediate_semantics": {
            "S0_original": S0_original,
            "S2_t2l": t2l_semantic,
            "S3_final": S3_final
        }
    }

    return gen_img_pil, S3_final, mask_final, t2l_semantic, vlm_info

# ========================================================================== #
#  Worker Process
# ========================================================================== #

def worker_process(logical_gpu_id, physical_gpu_id, task_list, output_dirs, progress_queue):
    """
    工作进程: 负责加载模型并处理分配的任务列表
    """
    try:
        # 1. 绑定逻辑 GPU
        device_str = f"cuda:{logical_gpu_id}"
        torch.cuda.set_device(device_str)
        
        # 2. 更新 Config 中的 GPU ID
        process_config = BASE_CONFIG.copy()
        process_config["gpu_id"] = logical_gpu_id

        # 3. 初始化模型 (每个进程独立加载)
        vlm_processor = VLMProcessor(process_config)
        hybrid_gen = HybridGenerator(process_config)

        # 4. 创建进程独立的临时目录
        proc_temp_dir = os.path.join(TEMP_DIR_ROOT, f"gpu_{physical_gpu_id}_proc_{os.getpid()}")
        os.makedirs(proc_temp_dir, exist_ok=True)

        print(f"[GPU {physical_gpu_id}] 模型加载完毕，开始处理 {len(task_list)} 个任务")

        # 5. 循环处理
        for img_path, mask_path in task_list:
            try:
                base_name = os.path.basename(img_path)
                pure_name = os.path.splitext(base_name)[0]
                # 使用统一函数获取文件名
                target_filename = get_target_filename(img_path)
                
                # 双重检查：防止多进程写入冲突
                if os.path.exists(os.path.join(output_dirs["t2"], target_filename)):
                    progress_queue.put(1)
                    continue

                # 执行生成
                output_img, final_semantic, final_mask, t2l_semantic, vlm_info = \
                    generate_hybrid_change_data_with_t2l(
                        image_t_path=img_path,
                        mask_t_path=mask_path,
                        hybrid_generator=hybrid_gen,
                        vlm_agent=vlm_processor.agent,
                        lambda_guidance=0.5,
                        processing_size=None,
                        temp_dir=proc_temp_dir
                    )

                # 保存结果
                orig_img = Image.open(img_path).convert("RGB")
                orig_img.save(os.path.join(output_dirs["t1"], target_filename))
                output_img.save(os.path.join(output_dirs["t2"], target_filename))
                
                orig_mask_np = np.array(Image.open(mask_path).convert("L"))
                save_gray_mask(orig_mask_np, os.path.join(output_dirs["label1"], target_filename))
                save_rgb_mask(orig_mask_np, os.path.join(output_dirs["label1_rgb"], target_filename))
                
                save_gray_mask(final_semantic, os.path.join(output_dirs["label2"], target_filename))
                save_rgb_mask(final_semantic, os.path.join(output_dirs["label2_rgb"], target_filename))
                
                if "intermediate_semantics" in vlm_info:
                    S2_t2l = vlm_info["intermediate_semantics"]["S2_t2l"]
                    save_gray_mask(S2_t2l, os.path.join(output_dirs["label2_t2l"], target_filename))
                    save_rgb_mask(S2_t2l, os.path.join(output_dirs["label2_t2l_rgb"], target_filename))

                change_mask_img = Image.fromarray((final_mask * 255).astype(np.uint8), mode='L')
                change_mask_img.save(os.path.join(output_dirs["change"], target_filename))

                if "masks" in vlm_info:
                    vlm_layout = vlm_info["masks"]["vlm_layout_mask"]
                    Image.fromarray(vlm_layout.astype(np.uint8)).save(os.path.join(output_dirs["mask_vlm_layout"], target_filename))
                    mask2 = vlm_info["masks"]["mask2_t2l"]
                    Image.fromarray((mask2 * 255).astype(np.uint8)).save(os.path.join(output_dirs["mask2_t2l"], target_filename))
                    mask3 = vlm_info["masks"]["mask3_vlm"]
                    Image.fromarray((mask3 * 255).astype(np.uint8)).save(os.path.join(output_dirs["mask3_vlm"], target_filename))

                log_data = {
                    "image_name": target_filename,
                    "target_classes": vlm_info.get("target_classes", []),
                    "boxes": vlm_info.get("boxes", []),
                    "transition_plan": vlm_info.get("transition_plan", {}),
                    "mask_plan": vlm_info.get("mask_plan", {}),
                    "action_infos": vlm_info.get("action_infos", []),
                    "change_stats": vlm_info.get("change_stats", {})
                }
                log_path = os.path.join(output_dirs["logs"], f"{pure_name}.json")
                with open(log_path, 'w', encoding='utf-8') as f:
                    json.dump(log_data, f, indent=4, ensure_ascii=False)

                progress_queue.put(1)

            except Exception as e:
                print(f"\n[GPU {physical_gpu_id}] Error processing {img_path}: {e}")
                progress_queue.put(0)

    except Exception as e:
        print(f"[GPU {physical_gpu_id}] CRITICAL WORKER ERROR: {e}")
        traceback.print_exc()

# ========================================================================== #
#  Main Execution
# ========================================================================== #

def main():
    # 1. 强制 Spawn 启动
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 2. 建立显卡映射 (物理 -> 逻辑)
    physical_ids = sorted(GEN_GPU_MAP.keys())
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, physical_ids))
    id_mapping = {p_id: i for i, p_id in enumerate(physical_ids)}
    
    print(f"🔧 显卡配置:")
    print(f"   物理 ID: {physical_ids}")
    print(f"   逻辑映射: {id_mapping}")
    print(f"   进程分布: {GEN_GPU_MAP}")

    # 3. 准备输出目录
    folders = [
        "t1", "t2", "label1", "label2", "label1_rgb", "label2_rgb",
        "label2_t2l", "label2_t2l_rgb", "change",
        "mask_vlm_layout", "mask2_t2l", "mask3_vlm", "logs"
    ]
    dir_map = {}
    for f in folders:
        path = os.path.join(BASE_OUTPUT_DIR, f)
        os.makedirs(path, exist_ok=True)
        dir_map[f] = path
    os.makedirs(TEMP_DIR_ROOT, exist_ok=True)

    # 4. 扫描文件
    print("📂 扫描文件中...")
    img_files = sorted([f for f in os.listdir(OEM_IMAGE_DIR) if f.lower().endswith((".png", ".tif", ".tiff"))])
    valid_pairs = []
    for f in img_files:
        p_img = os.path.join(OEM_IMAGE_DIR, f)
        p_mask = os.path.join(OEM_MASK_DIR, f)
        if os.path.exists(p_mask):
            valid_pairs.append((p_img, p_mask))
    
    total_files = len(valid_pairs)
    print(f"✅ 找到 {total_files} 对有效数据。")

    # ========================================================================== #
    #  🔍 新增：检查已生成文件，过滤任务列表
    # ========================================================================== #
    print("🔍 正在检查已生成的文件 (断点续传检测)...")
    todo_pairs = []
    skipped_count = 0
    
    # 以 't2' (生成的最终结果图) 目录作为检查标准
    check_dir = dir_map["t2"]

    for img_path, mask_path in valid_pairs:
        # 使用统一逻辑生成目标文件名
        target_filename = get_target_filename(img_path)
        target_path = os.path.join(check_dir, target_filename)
        
        if os.path.exists(target_path):
            skipped_count += 1
        else:
            todo_pairs.append((img_path, mask_path))

    print(f"⏭️  已跳过: {skipped_count} 张 (文件已存在)")
    print(f"📋 剩余任务: {len(todo_pairs)} 张")

    if len(todo_pairs) == 0:
        print("🎉 所有任务已完成，无需处理！")
        return

    # 5. 分配任务 (只分配 todo_pairs)
    total_procs = sum(GEN_GPU_MAP.values())
    chunk_size = math.ceil(len(todo_pairs) / total_procs)
    
    # 注意：这里使用 todo_pairs 进行切分
    chunks = [todo_pairs[i:i + chunk_size] for i in range(0, len(todo_pairs), chunk_size)]

    manager = mp.Manager()
    queue = manager.Queue()
    process_list = []
    
    print(f"🚀 启动 {total_procs} 个进程处理剩余任务...")
    
    chunk_idx = 0
    for phys_id, num_procs in GEN_GPU_MAP.items():
        logic_id = id_mapping[phys_id]
        for _ in range(num_procs):
            if chunk_idx >= len(chunks): break
            
            task_subset = chunks[chunk_idx]
            chunk_idx += 1
            
            if not task_subset: continue

            p = mp.Process(
                target=worker_process,
                args=(logic_id, phys_id, task_subset, dir_map, queue)
            )
            p.start()
            process_list.append(p)

    # 6. 监控进度 (总数为剩余任务数)
    pbar = tqdm(total=len(todo_pairs), unit="img", desc="Hybrid Gen")
    completed = 0
    
    while completed < len(todo_pairs):
        if not any(p.is_alive() for p in process_list) and queue.empty():
            print("\n⚠️ 所有子进程已退出。")
            break
        try:
            while not queue.empty():
                queue.get_nowait()
                completed += 1
                pbar.update(1)
        except: pass
        time.sleep(1)
    
    pbar.close()
    for p in process_list: p.join()
    print(f"\n✨ 全部完成！输出目录: {BASE_OUTPUT_DIR}")

if __name__ == "__main__":
    main()

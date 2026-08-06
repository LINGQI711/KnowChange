import os
import sys
import glob
import json
import torch
import numpy as np
import cv2
import multiprocessing as mp
from PIL import Image
from typing import Dict, List
from tqdm import tqdm

from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    ControlNetModel,
    DDIMScheduler,
    StableDiffusionControlNetInpaintPipeline
)
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor


# ============================================================
# 基础配置
# ============================================================

CONFIG = {
    # --------------------------------------------------------
    # GPU 多进程调度配置 (核心修改点)
    # --------------------------------------------------------
    # 列表的长度代表启动的进程总数。
    # 列表中的数字代表该进程被分配到的 GPU ID。
    # 例如 [2, 2] 表示启动 2 个进程，都在 cuda:2 上运行。
    # 例如 [0, 0, 1, 1, 2, 2] 表示 0,1,2 号卡各跑 2 个进程。
    "gpu_allocation": [1,1,6], 

    # --------------------------------------------------------
    # HySCDG 模型路径
    # --------------------------------------------------------
    "model_path": "/home/data03/pc/qyy/Code/HySCDG/HySCDG_Inpainting",
    "controlnet_path": "/home/data03/pc/qyy/Code/HySCDG/HySCDG_ControlNet",

    # --------------------------------------------------------
    # 输入目录
    # --------------------------------------------------------
    "img_dir": "/home/data03/pc/qyy/dataset/merged_repaint_test/images",
    "label_dir": "/home/data03/pc/qyy/dataset/merged_repaint_test/gray_labels",
    "mask_dir": "/home/data03/pc/qyy/dataset/merged_repaint_test/masks",

    # --------------------------------------------------------
    # 输出目录
    # --------------------------------------------------------
    "save_dir": "/home/data03/pc/qyy/Code/FID/hyscdg_fid_img",
    "debug_dir": "/home/data03/pc/qyy/Code/FID/hyscdg_debug",

    # --------------------------------------------------------
    # 生成参数
    # --------------------------------------------------------
    "num_inference_steps": 20,
    "guidance_scale": 10.0,
    "controlnet_conditioning_scale": 2.0,

    # 是否保存 debug 文件
    "save_debug": True,

    # 断点续跑
    "skip_existing": True,
}


# ============================================================
# SECOND / 7 类颜色与类别名
# ============================================================

CLASS_INFO = {
    0: {"name": "non-change", "color": [255, 255, 255]},
    1: {"name": "low vegetation", "color": [0, 128, 0]},
    2: {"name": "non-vegetated surface", "color": [128, 128, 128]},
    3: {"name": "tree", "color": [0, 255, 0]},
    4: {"name": "water", "color": [0, 0, 255]},
    5: {"name": "building", "color": [128, 0, 0]},
    6: {"name": "playground", "color": [255, 0, 0]},
}


# ============================================================
# 工具函数 (保持不变)
# ============================================================

def find_files_by_stem(directory, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
    file_map = {}
    for ext in exts:
        for p in glob.glob(os.path.join(directory, f"*{ext}")):
            stem = os.path.splitext(os.path.basename(p))[0]
            file_map[stem] = p
    return file_map

def load_gray_label(label_path: str) -> np.ndarray:
    label = Image.open(label_path)
    if label.mode != "L":
        label = label.convert("L")
    return np.array(label).astype(np.uint8)

def load_binary_mask(mask_path: str, target_hw=None) -> np.ndarray:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"无法读取 mask: {mask_path}")
    if target_hw is not None:
        h, w = target_hw
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8) * 255

def label_to_color_image(label_np: np.ndarray) -> np.ndarray:
    if label_np.ndim == 3:
        label_np = np.squeeze(label_np)
    h, w = label_np.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, info in CLASS_INFO.items():
        color_img[label_np == cls_id] = info["color"]
    return color_img

def build_prompt_from_label(label_np: np.ndarray) -> str:
    unique_ids = sorted([int(x) for x in np.unique(label_np)])
    class_names = []
    for cls_id in unique_ids:
        if cls_id == 0:
            continue
        if cls_id in CLASS_INFO:
            name = CLASS_INFO[cls_id]["name"]
            if name:
                class_names.append(name)
    if len(class_names) == 0:
        return "remote sensing scene"
    return ", ".join(class_names)

def save_output_image(output, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image = output.images[0]
    if isinstance(image, Image.Image):
        image.save(save_path)
        return
    image_np = np.array(image)
    if image_np.dtype != np.uint8:
        if image_np.max() <= 1.0:
            image_np = image_np * 255.0
        image_np = np.clip(image_np, 0, 255).astype(np.uint8)
    Image.fromarray(image_np).save(save_path)

def check_model_dirs(config: Dict):
    model_path = config["model_path"]
    controlnet_path = config["controlnet_path"]
    required_subdirs = ["vae", "text_encoder", "tokenizer", "unet", "scheduler"]
    
    if not os.path.exists(model_path): raise FileNotFoundError(f"model_path 不存在: {model_path}")
    if not os.path.exists(controlnet_path): raise FileNotFoundError(f"controlnet_path 不存在: {controlnet_path}")
    
    for sub in required_subdirs:
        p = os.path.join(model_path, sub)
        if not os.path.exists(p):
            raise FileNotFoundError(f"HySCDG model_path 缺少子目录: {p}")


# ============================================================
# HySCDG Generator (修改以接收指定的 GPU ID)
# ============================================================

class HySCDGGenerator:
    def __init__(self, config: Dict, gpu_id: int):
        self.config = config
        self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

        check_model_dirs(config)

        model_path = config["model_path"]
        controlnet_path = config["controlnet_path"]

        # 为了避免多进程时终端输出过于混乱，可以考虑注释掉部分 Load 打印
        vae = AutoencoderKL.from_pretrained(os.path.join(model_path, "vae"), torch_dtype=torch.float32).to(self.device)
        text_encoder = CLIPTextModel.from_pretrained(os.path.join(model_path, "text_encoder"), torch_dtype=torch.float32).to(self.device)
        tokenizer = CLIPTokenizer.from_pretrained(os.path.join(model_path, "tokenizer"))
        unet = UNet2DConditionModel.from_pretrained(os.path.join(model_path, "unet"), torch_dtype=torch.float32).to(self.device)
        controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.float32).to(self.device)
        scheduler = DDIMScheduler.from_pretrained(os.path.join(model_path, "scheduler"))

        feature_extractor_path = os.path.join(model_path, "feature_extractor")
        feature_extractor = CLIPImageProcessor.from_pretrained(feature_extractor_path) if os.path.exists(feature_extractor_path) else None

        self.pipe = StableDiffusionControlNetInpaintPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            controlnet=controlnet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=feature_extractor,
            requires_safety_checker=False
        ).to(self.device)

        # 关闭默认进度条，避免多进程终端显示错乱
        self.pipe.set_progress_bar_config(disable=True)


    @torch.no_grad()
    def process_one(self, img_path: str, label_path: str, mask_path: str, save_img_path: str, save_debug_dir: str = None):
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        
        label_np = load_gray_label(label_path)
        h, w = label_np.shape
        unique_labels = sorted([int(x) for x in np.unique(label_np)])

        control_image_np = label_to_color_image(label_np)
        control_image_pil = Image.fromarray(control_image_np).convert("RGB")

        mask_np = load_binary_mask(mask_path, target_hw=(h, w))
        mask_pil = Image.fromarray(mask_np).convert("L")

        source_image = Image.open(img_path).convert("RGB")
        if source_image.size != (w, h):
            source_image = source_image.resize((w, h), Image.LANCZOS)

        prompt = build_prompt_from_label(label_np)
        negative_prompt = ""

        output = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=source_image,
            mask_image=mask_pil,
            control_image=control_image_pil,
            num_inference_steps=self.config.get("num_inference_steps", 30),
            guidance_scale=self.config.get("guidance_scale", 10),
            controlnet_conditioning_scale=self.config.get("controlnet_conditioning_scale", 2.0),
            output_type="pil"
        )

        save_output_image(output, save_img_path)

        if save_debug_dir is not None:
            os.makedirs(save_debug_dir, exist_ok=True)
            source_image.save(os.path.join(save_debug_dir, f"{base_name}_input.png"))
            control_image_pil.save(os.path.join(save_debug_dir, f"{base_name}_control_label_color.png"))
            mask_pil.save(os.path.join(save_debug_dir, f"{base_name}_repaint_mask.png"))
            Image.fromarray(label_np.astype(np.uint8)).save(os.path.join(save_debug_dir, f"{base_name}_label_gray.png"))

            log_data = {
                "base_name": base_name,
                "prompt": prompt,
                "unique_labels": unique_labels
            }
            with open(os.path.join(save_debug_dir, f"{base_name}_log.json"), "w") as f:
                json.dump(log_data, f, indent=4)


# ============================================================
# 多进程 Worker 函数
# ============================================================

def worker_process(worker_id: int, gpu_id: int, task_list: List[str], img_map: Dict, label_map: Dict, mask_map: Dict, config: Dict):
    """
    单个进程的工作函数：初始化模型并处理分配给它的任务列表
    """
    print(f"🚀 [Worker {worker_id}] 启动于 GPU {gpu_id} | 分配任务数: {len(task_list)}")
    
    # 仅在当前进程初始化模型，绑定到指定的 GPU
    generator = HySCDGGenerator(config, gpu_id)
    
    save_dir = config["save_dir"]
    debug_dir = config["debug_dir"] if config.get("save_debug", True) else None

    # 使用 position 参数让不同进程的进度条在不同行显示
    for base_name in tqdm(task_list, desc=f"GPU {gpu_id} (W{worker_id})", position=worker_id):
        img_path = img_map[base_name]
        label_path = label_map[base_name]
        mask_path = mask_map[base_name]
        save_img_path = os.path.join(save_dir, f"{base_name}.png")

        try:
            generator.process_one(
                img_path=img_path,
                label_path=label_path,
                mask_path=mask_path,
                save_img_path=save_img_path,
                save_debug_dir=debug_dir
            )
        except Exception as e:
            print(f"\n❌ [Worker {worker_id}] 处理失败: {base_name}, error: {e}")


# ============================================================
# Main
# ============================================================

def main():
    # ⚠️ 必须设置为 spawn，否则 PyTorch CUDA 多进程会报错
    mp.set_start_method('spawn', force=True)

    img_dir = CONFIG["img_dir"]
    label_dir = CONFIG["label_dir"]
    mask_dir = CONFIG["mask_dir"]
    save_dir = CONFIG["save_dir"]
    debug_dir = CONFIG["debug_dir"] if CONFIG.get("save_debug", True) else None

    os.makedirs(save_dir, exist_ok=True)
    if debug_dir is not None:
        os.makedirs(debug_dir, exist_ok=True)

    print("📂 扫描输入文件...")
    img_map = find_files_by_stem(img_dir)
    label_map = find_files_by_stem(label_dir)
    mask_map = find_files_by_stem(mask_dir)

    common_names = sorted(set(img_map.keys()) & set(label_map.keys()) & set(mask_map.keys()))
    print(f"✅ 可匹配样本总数: {len(common_names)}")

    if len(common_names) == 0:
        raise RuntimeError("没有找到同名匹配文件，请检查文件名是否一致。")

    # 1. 预先过滤掉已经生成的文件，保证各进程分配到的真实计算量均衡
    pending_tasks = []
    for name in common_names:
        if CONFIG.get("skip_existing", True) and os.path.exists(os.path.join(save_dir, f"{name}.png")):
            continue
        pending_tasks.append(name)
    
    print(f"⏳ 实际需要生成的任务数: {len(pending_tasks)}")
    if len(pending_tasks) == 0:
        print("🎉 所有任务已生成完毕！")
        return

    # 2. 获取 GPU 分配策略并切分任务
    gpu_allocation = CONFIG.get("gpu_allocation", [0])
    num_workers = len(gpu_allocation)
    
    # 均匀切分任务列表
    chunk_size = int(np.ceil(len(pending_tasks) / num_workers))
    task_chunks = [pending_tasks[i:i + chunk_size] for i in range(0, len(pending_tasks), chunk_size)]

    # 3. 启动多进程
    processes = []
    for worker_id, gpu_id in enumerate(gpu_allocation):
        if worker_id < len(task_chunks):
            tasks_for_worker = task_chunks[worker_id]
            p = mp.Process(
                target=worker_process,
                args=(worker_id, gpu_id, tasks_for_worker, img_map, label_map, mask_map, CONFIG)
            )
            p.start()
            processes.append(p)

    # 等待所有进程结束
    for p in processes:
        p.join()

    print("\n🎉 全部进程处理完成！")

if __name__ == "__main__":
    main()

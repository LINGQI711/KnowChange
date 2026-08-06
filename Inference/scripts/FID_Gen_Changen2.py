import os
import sys
import glob
import json
import math
import traceback
import enum

import torch
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image
from tqdm import tqdm
from typing import Dict
from diffusers import AutoencoderKL, DDIMScheduler


# ============================================================
# 添加项目路径
# ============================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

Project_Root = "/home/data03/pc/qyy/Code/Inference"

sys.path.insert(0, Project_Root)
sys.path.insert(0, CURRENT_DIR)

print("[DEBUG] CURRENT_DIR:", CURRENT_DIR)
print("[DEBUG] HYSCDG_ROOT:", Project_Root)
print("[DEBUG] sys.path[0:3]:", sys.path[:3])


# ============================================================
# 添加 torchange / Changen2 路径
# ============================================================

TORCHANGE_ROOT = os.path.join(CURRENT_DIR, "pytorch-change-models")

if TORCHANGE_ROOT not in sys.path:
    sys.path.insert(0, TORCHANGE_ROOT)

print("[DEBUG] TORCHANGE_ROOT:", TORCHANGE_ROOT)


# ============================================================
# Python 3.10 兼容 Python 3.11 的 enum.StrEnum
# ============================================================

if not hasattr(enum, "StrEnum"):
    class StrEnum(str, enum.Enum):
        def __str__(self):
            return self.value

    enum.StrEnum = StrEnum


from torchange.models.changen2.rsdit import RSDiT_models, RSDiT


# ============================================================
# 文件扫描工具
# ============================================================

def find_files_by_stem(directory, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
    file_map = {}
    for ext in exts:
        for p in glob.glob(os.path.join(directory, f"*{ext}")):
            stem = os.path.splitext(os.path.basename(p))[0]
            file_map[stem] = p
    return file_map


# ============================================================
# SECOND 标签定义
# ============================================================

SECOND_RGB_TO_ID = {
    (255, 255, 255): 0,  # background / non-change
    (0, 128, 0):     1,  # low vegetation
    (128, 128, 128): 2,  # ground
    (0, 255, 0):     3,  # tree
    (0, 0, 255):     4,  # water
    (128, 0, 0):     5,  # building
    (255, 0, 0):     6,  # playground
}

# SECOND 共 7 个类别（0~6）
SECOND_NUM_CLASSES = 7


def load_second_label_as_id(label_path: str) -> np.ndarray:
    """
    读取 SECOND 标签，输出 0~6 的类别 ID 图。
    支持灰度 ID 图 / P 模式调色板图 / SECOND RGB 彩色标签图。
    """
    img = Image.open(label_path)
    arr = np.array(img)

    # 情况 1：灰度 / P 模式，像素值已经是 SECOND ID: 0~6
    if arr.ndim == 2:
        arr = arr.astype(np.int64)
        unique_vals = np.unique(arr)
        invalid_vals = [int(v) for v in unique_vals if int(v) not in range(SECOND_NUM_CLASSES)]
        if invalid_vals:
            raise ValueError(
                f"[SECOND Label Error] {label_path} 不是合法 SECOND 灰度 ID 图。"
                f"期望像素值为 0~6，但发现: {invalid_vals[:30]}"
            )
        return arr

    # 情况 2：RGB / RGBA 彩色标签，按 SECOND 颜色表转 ID
    if arr.ndim == 3:
        arr = arr[:, :, :3].astype(np.uint8)
        h, w, _ = arr.shape
        out = np.full((h, w), 255, dtype=np.uint8)

        for rgb, cls_id in SECOND_RGB_TO_ID.items():
            rgb_arr = np.array(rgb, dtype=np.uint8)
            hit = np.all(arr == rgb_arr, axis=-1)
            out[hit] = cls_id

        unknown = out == 255
        if np.any(unknown):
            unknown_colors = np.unique(arr[unknown].reshape(-1, 3), axis=0)
            raise ValueError(
                f"[SECOND Label Error] {label_path} 存在未定义 RGB 颜色。"
                f"前 30 个未知颜色: {unknown_colors[:30].tolist()}"
            )

        return out.astype(np.int64)

    raise ValueError(
        f"[SECOND Label Error] 不支持的标签格式: {label_path}, shape={arr.shape}"
    )


def colorize_second_label(label_np: np.ndarray) -> np.ndarray:
    """SECOND 彩色可视化。"""
    colors_rgb = {
        0: [255, 255, 255],  # background / non-change
        1: [0, 128, 0],      # low vegetation
        2: [128, 128, 128],  # ground
        3: [0, 255, 0],      # tree
        4: [0, 0, 255],      # water
        5: [128, 0, 0],      # building
        6: [255, 0, 0],      # playground
    }
    h, w = label_np.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, rgb in colors_rgb.items():
        color[label_np == cls_id] = rgb
    return color


# ============================================================
# 通用工具函数
# ============================================================

def load_binary_mask(mask_path: str, target_hw=None) -> np.ndarray:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"无法读取 mask: {mask_path}")
    if target_hw is not None:
        h, w = target_hw
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.float32)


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


def mask_np_to_tensor(mask_np: np.ndarray, label_channels: int, device) -> torch.Tensor:
    if label_channels == 1:
        t = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    else:
        t = torch.from_numpy(mask_np).long()
        max_label = int(t.max().item())
        min_label = int(t.min().item())
        if min_label < 0 or max_label >= label_channels:
            raise ValueError(
                f"语义标签类别超出 RSDiT label_channels 范围: "
                f"label min={min_label}, max={max_label}, label_channels={label_channels}"
            )
        t = F.one_hot(t, num_classes=label_channels)
        t = t.permute(2, 0, 1).unsqueeze(0).float()
    return t.to(device)


def postprocess_image(tensor: torch.Tensor) -> Image.Image:
    tensor = (tensor / 2 + 0.5).clamp(0, 1)
    arr = tensor.detach().cpu().permute(0, 2, 3, 1).numpy()[0]
    return Image.fromarray((arr * 255).astype(np.uint8))


def save_pil_image(image_pil: Image.Image, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image_pil.save(save_path)


def save_debug_files(
    save_debug_dir: str,
    base_name: str,
    input_image: Image.Image,
    repaint_mask_np: np.ndarray,
    semantic_second_np: np.ndarray,
    save_img_path: str,
    img_path: str,
    label_path: str,
    mask_path: str,
):
    """
    保存 debug 文件。
    直接使用 SECOND 原始标签（0~6），无 OEM 映射。
    """
    os.makedirs(save_debug_dir, exist_ok=True)

    input_image.save(os.path.join(save_debug_dir, f"{base_name}_input.png"))

    # repaint mask
    mask_vis = (repaint_mask_np * 255).astype(np.uint8)
    cv2.imwrite(
        os.path.join(save_debug_dir, f"{base_name}_repaint_mask.png"),
        mask_vis
    )

    # SECOND 灰度标签
    cv2.imwrite(
        os.path.join(save_debug_dir, f"{base_name}_label_second_gray.png"),
        semantic_second_np.astype(np.uint8)
    )

    # SECOND 彩色可视化
    second_color = colorize_second_label(semantic_second_np)
    second_color_bgr = cv2.cvtColor(second_color, cv2.COLOR_RGB2BGR)
    cv2.imwrite(
        os.path.join(save_debug_dir, f"{base_name}_label_second_color.png"),
        second_color_bgr
    )

    log_data = {
        "base_name": base_name,
        "img_path": img_path,
        "label_path": label_path,
        "mask_path": mask_path,
        "save_img_path": save_img_path,
        "semantic_second_shape": list(semantic_second_np.shape),
        "mask_shape": list(repaint_mask_np.shape),
        "unique_second_labels": sorted([int(x) for x in np.unique(semantic_second_np)]),
        "mask_values": sorted([float(x) for x in np.unique(repaint_mask_np)]),
        "label_note": "直接使用 SECOND 原始类别 ID（0~6），无 OEM 映射",
    }

    with open(os.path.join(save_debug_dir, f"{base_name}_log.json"), "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=4, ensure_ascii=False)


# ============================================================
# RSDiT / Changen2 Generator
# ============================================================

class RSDiTOnlyGenerator:
    """
    使用 Changen2 的生成模型：AutoencoderKL + DDIMScheduler + RSDiT

    输入：
        - img_path:   原图 im2
        - label_path: SECOND 灰度语义标签，0~6（直接作为条件，不做映射）
        - mask_path:  repaint mask

    注意：
        权重的 label_channels 必须与 SECOND_NUM_CLASSES=7 匹配，
        否则会在 mask_np_to_tensor 阶段抛出越界错误。
    """

    def __init__(self, config: Dict):
        self.config = config

        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

        print(f"🚀 初始化 RSDiT / Changen2 Generator: {self.device}")

        # 1. 加载 VAE
        vae_path = config.get("vae_path", os.path.join(config["model_path"], "vae"))
        print(f"📦 Loading VAE from: {vae_path}")
        self.vae = AutoencoderKL.from_pretrained(vae_path).to(self.device)
        self.vae.eval()

        # 2. 初始化 DDIM Scheduler
        self.scheduler = DDIMScheduler(
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            num_train_timesteps=1000,
            prediction_type="epsilon",
            clip_sample=False,
        )

        # 3. 加载 RSDiT
        self.rsdit_model, self.label_channels = self._create_rsdit_from_weights(
            config["rsdit_weight_path"],
            self.device
        )

        print(f"✅ RSDiT Generator 加载完成")
        print(f"   label_channels = {self.label_channels}")

        # ⚠️ 提醒：直接用 SECOND 7 类，权重 label_channels 应为 7
        if self.label_channels != SECOND_NUM_CLASSES:
            print(
                f"⚠️ Warning: 权重 label_channels={self.label_channels}，"
                f"但 SECOND 类别数为 {SECOND_NUM_CLASSES}（0~6）。"
                f"请确认权重与数据集匹配，否则 one-hot 编码会出错。"
            )

    def _create_rsdit_from_weights(self, weight_path: str, device) -> tuple:
        print(f"📦 Loading RSDiT weights from: {weight_path}")

        state_dict = torch.load(weight_path, map_location=device)
        if isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]

        y_w = state_dict.get("y_embedder.convs.0.weight")
        label_channels = int(y_w.shape[1]) if y_w is not None else 1

        t_w = state_dict.get("t_embedder.mlp.0.weight")
        hidden_size = int(t_w.shape[0]) if t_w is not None else 768

        variant_map = {
            384:  "RSDiT-S/2",
            768:  "RSDiT-B/2",
            1024: "RSDiT-L/2",
            1152: "RSDiT-XL/2",
        }
        model_key = variant_map.get(hidden_size, "RSDiT-B/2")

        print(f"🧠 RSDiT variant: {model_key}")
        print(f"🧩 label_channels: {label_channels}")

        model: RSDiT = RSDiT_models[model_key](label_channels=label_channels)
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()

        return model, label_channels

    @torch.no_grad()
    def process_one(
        self,
        img_path: str,
        label_path: str,
        mask_path: str,
        save_img_path: str,
        save_debug_dir: str = None,
    ):
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"🎨 正在生成: {base_name}")

        # 1. 读取 SECOND 语义标签（直接使用，不做映射）
        semantic_second_np = load_second_label_as_id(label_path)
        h, w = semantic_second_np.shape

        print(
            f"[DEBUG] {base_name} SECOND labels:",
            sorted([int(x) for x in np.unique(semantic_second_np)])
        )

        # 2. 读取 repaint mask
        repaint_mask_np = load_binary_mask(mask_path, target_hw=(h, w))

        # 3. 读取输入图像
        pil_image = Image.open(img_path).convert("RGB")
        if pil_image.size != (w, h):
            pil_image = pil_image.resize((w, h), Image.Resampling.LANCZOS)
        orig_w, orig_h = pil_image.size

        # 4. 处理尺寸
        processing_size = self.config.get("processing_size", None)
        if processing_size is None:
            proc_h = _round_up(orig_h, 16)
            proc_w = _round_up(orig_w, 16)
        else:
            proc_h = _round_up(processing_size, 16)
            proc_w = _round_up(processing_size, 16)

        # 5. 准备 RSDiT 输入
        I_t = preprocess_image_pil(pil_image, proc_h, proc_w).to(self.device)

        # 直接使用 SECOND 原始标签作为条件
        semantic_proc = resize_mask_np(semantic_second_np, proc_h, proc_w)

        y_cond = mask_np_to_tensor(
            semantic_proc,
            self.label_channels,
            self.device
        )

        mask_proc = resize_mask_np(repaint_mask_np.astype(np.uint8), proc_h, proc_w)
        mask_proc = (mask_proc > 0).astype(np.float32)
        C_proc = torch.from_numpy(mask_proc).unsqueeze(0).unsqueeze(0).float().to(self.device)

        # 6. VAE 编码原图 latent
        latent_dist = self.vae.encode(I_t).latent_dist
        x_t_0 = latent_dist.sample() * self.vae.config.scaling_factor

        C_latent = F.interpolate(C_proc, size=x_t_0.shape[-2:], mode="nearest")

        # 7. DDIM + RSDiT 采样
        num_inference_steps = self.config.get("num_inference_steps", 50)
        lambda_guidance = self.config.get("lambda_guidance", 0.5)

        self.scheduler.set_timesteps(num_inference_steps)

        x_t_plus_1_i = torch.randn_like(x_t_0)
        noise_fixed = torch.randn_like(x_t_0)
        guidance_steps = int(lambda_guidance * num_inference_steps)

        for step_idx, t_step in enumerate(self.scheduler.timesteps):
            x_t_noisy = self.scheduler.add_noise(x_t_0, noise_fixed, t_step)

            if step_idx < guidance_steps:
                guide_w = lambda_guidance * (1.0 - step_idx / max(guidance_steps, 1))
                changed_part = (1.0 - guide_w) * x_t_plus_1_i + guide_w * x_t_noisy
                x_t_plus_1_i = C_latent * changed_part + (1.0 - C_latent) * x_t_noisy
            else:
                x_t_plus_1_i = C_latent * x_t_plus_1_i + (1.0 - C_latent) * x_t_noisy

            t_tensor = t_step.unsqueeze(0).to(self.device)
            model_output = self.rsdit_model(x_t_plus_1_i, t_tensor, y_cond)

            if model_output.shape[1] > x_t_plus_1_i.shape[1]:
                noise_pred = model_output[:, :x_t_plus_1_i.shape[1]]
            else:
                noise_pred = model_output

            x_t_plus_1_i = self.scheduler.step(noise_pred, t_step, x_t_plus_1_i).prev_sample

        # 8. VAE 解码
        x_decoded = x_t_plus_1_i / self.vae.config.scaling_factor
        I_t_plus_1 = self.vae.decode(x_decoded).sample
        gen_img_pil = postprocess_image(I_t_plus_1)

        if gen_img_pil.size != (orig_w, orig_h):
            gen_img_pil = gen_img_pil.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

        # 9. 保存结果
        save_pil_image(gen_img_pil, save_img_path)

        # 10. 保存 debug
        if save_debug_dir is not None:
            save_debug_files(
                save_debug_dir=save_debug_dir,
                base_name=base_name,
                input_image=pil_image,
                repaint_mask_np=repaint_mask_np,
                semantic_second_np=semantic_second_np,
                save_img_path=save_img_path,
                img_path=img_path,
                label_path=label_path,
                mask_path=mask_path,
            )

        print(f"✅ 生成完成: {save_img_path}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    IMG_DIR   = "/home/data03/pc/qyy/dataset/merged_repaint_test/images"
    LABEL_DIR = "/home/data03/pc/qyy/dataset/merged_repaint_test/gray_labels"
    MASK_DIR  = "/home/data03/pc/qyy/dataset/merged_repaint_test/masks"

    SAVE_DIR  = "/home/data03/pc/qyy/Code/FID/changen2_fid_img"
    DEBUG_DIR = "/home/data03/pc/qyy/Code/FID/changen2_debug"

    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(DEBUG_DIR, exist_ok=True)

    CONFIG = {
        "gpu_id": 0,
        "model_path": "/home/data03/pc/qyy/Code/HySCDG/HySCDG_Inpainting",
        # RSDiT 权重：需要是 SECOND 7 类权重（label_channels=7）
        "rsdit_weight_path": "/home/data03/pc/qyy/Code/Pretrain_model/Changen2_RSDiT-B-2-OEM-256/0500000.pt",
        "num_inference_steps": 50,
        "lambda_guidance": 0.5,
        "processing_size": None,
    }

    print("📂 扫描输入文件...")
    img_map   = find_files_by_stem(IMG_DIR)
    label_map = find_files_by_stem(LABEL_DIR)
    mask_map  = find_files_by_stem(MASK_DIR)

    common_names = sorted(set(img_map.keys()) & set(label_map.keys()) & set(mask_map.keys()))

    print(f"📊 images 数量: {len(img_map)}")
    print(f"📊 gray_labels 数量: {len(label_map)}")
    print(f"📊 masks 数量: {len(mask_map)}")
    print(f"✅ 可匹配样本数: {len(common_names)}")

    if len(common_names) == 0:
        raise RuntimeError(
            "没有找到同名匹配文件，请检查 images / gray_labels / masks 的文件名是否一致。"
        )

    generator = RSDiTOnlyGenerator(CONFIG)

    for base_name in tqdm(common_names):
        img_path   = img_map[base_name]
        label_path = label_map[base_name]
        mask_path  = mask_map[base_name]

        save_img_path = os.path.join(SAVE_DIR, f"{base_name}.png")

        if os.path.exists(save_img_path):
            print(f"⏭️ 已存在，跳过: {base_name}")
            continue

        try:
            generator.process_one(
                img_path=img_path,
                label_path=label_path,
                mask_path=mask_path,
                save_img_path=save_img_path,
                save_debug_dir=DEBUG_DIR,
            )
        except Exception as e:
            print(f"❌ 处理失败: {base_name}, error: {e}")
            traceback.print_exc()

    print("🎉 全部处理完成！")

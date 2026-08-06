import os
import sys
import glob
import json
import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms
from typing import Dict
from tqdm import tqdm


# ============================================================
# 添加项目路径
# ============================================================
# 添加项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 你的 HySCDG 项目根目录，里面应该包含 models / utils 等模块
Project_Root = "/home/data03/pc/qyy/Code/Inference"

sys.path.insert(0, Project_Root)
sys.path.insert(0, CURRENT_DIR)

print("[DEBUG] CURRENT_DIR:", CURRENT_DIR)
print("[DEBUG] HYSCDG_ROOT:", Project_Root)
print("[DEBUG] sys.path[0:3]:", sys.path[:3])

from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, get_class_info_for_dataset
from utils import dataset_type_get


# ============================================================
# 工具函数
# ============================================================

def find_files_by_stem(directory, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
    """
    将目录下文件按 base_name 建立索引:
    xxx.png -> {"xxx": "/path/xxx.png"}
    """
    file_map = {}

    for ext in exts:
        for p in glob.glob(os.path.join(directory, f"*{ext}")):
            stem = os.path.splitext(os.path.basename(p))[0]
            file_map[stem] = p

    return file_map


def load_gray_label(label_path: str) -> np.ndarray:
    """
    读取灰度语义标签图。
    要求 label2_gray 里的像素值就是类别 ID，例如 0~6。
    """
    label = Image.open(label_path)

    # 如果是调色板图 / RGB 图，先转灰度
    if label.mode != "L":
        label = label.convert("L")

    label_np = np.array(label).astype(np.int64)
    return label_np


def load_binary_mask(mask_path: str, target_hw=None) -> np.ndarray:
    """
    读取 repaint_mask，并转成 0/1 float mask。
    返回 shape: [H, W]
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"无法读取 mask: {mask_path}")

    if target_hw is not None:
        h, w = target_hw
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    mask = (mask > 0).astype(np.float32)
    return mask


def save_np_image(image_np, save_path: str):
    """
    保存 diffusion 输出图像。
    兼容常见输出:
    - [B, H, W, C]
    - [H, W, C]
    - float 0~1
    - uint8 0~255
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if isinstance(image_np, list):
        image_np = image_np[0]

    image_np = np.array(image_np)

    if image_np.ndim == 4:
        image_np = image_np[0]

    if image_np.dtype != np.uint8:
        if image_np.max() <= 1.0:
            image_np = image_np * 255.0
        image_np = np.clip(image_np, 0, 255).astype(np.uint8)

    # RGB -> BGR for cv2
    if image_np.ndim == 3 and image_np.shape[-1] == 3:
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image_np

    cv2.imwrite(save_path, image_bgr)


def colorize_label(label_np: np.ndarray) -> np.ndarray:
    """
    可选：保存彩色语义图，方便检查。
    按你前面给的图例颜色表。
    """
    colors_rgb = {
        0: [255, 255, 255],  # Non-change
        1: [0, 128, 0],      # Low vegetation
        2: [128, 128, 128],  # N.v.g. surface
        3: [0, 255, 0],      # Tree
        4: [0, 0, 255],      # Water
        5: [128, 0, 0],      # Building
        6: [255, 0, 0],      # Playground
    }

    h, w = label_np.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)

    for cls_id, rgb in colors_rgb.items():
        color[label_np == cls_id] = rgb

    return color


# ============================================================
# Diffusion Only Generator
# ============================================================

class DiffusionOnlyGenerator:
    def __init__(self, config: Dict):
        self.config = config

        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

        print(f"🚀 初始化 Diffusion Inpainting Pipeline: {self.device}")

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

        dataset_name = config.get("dataset_name", "SECOND")
        self.class_info = get_class_info_for_dataset(dataset_name)

        self.diffusion_pipeline.class_info = self.class_info
        self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=self.class_info)

        print("✅ Diffusion Pipeline 加载完成")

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

        # ----------------------------------------------------
        # 1. 读取语义标签
        # ----------------------------------------------------
        semantic_np = load_gray_label(label_path)

        h, w = semantic_np.shape

        # ----------------------------------------------------
        # 2. 读取 repaint mask
        # ----------------------------------------------------
        repaint_mask_np = load_binary_mask(mask_path, target_hw=(h, w))

        # mask tensor: [B, 1, H, W]
        final_mask_tensor = torch.from_numpy(repaint_mask_np).float()
        final_mask_tensor = final_mask_tensor.unsqueeze(0).unsqueeze(0).to(self.device)

        # ----------------------------------------------------
        # 3. 读取输入图像 im2
        # ----------------------------------------------------
        pil_image = Image.open(img_path).convert("RGB")

        if pil_image.size != (w, h):
            pil_image = pil_image.resize((w, h), Image.LANCZOS)

        tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0).to(self.device)

        # ----------------------------------------------------
        # 4. 生成 CLIP semantic embeddings
        # ----------------------------------------------------
        clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(
            device=self.device
        )

        clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut,
            semantic_label_map=semantic_np
        )

        # ----------------------------------------------------
        # 5. 只调用 diffusion_pipeline
        # ----------------------------------------------------
        images = self.diffusion_pipeline(
            style_prompts=[''],
            category_texts=[''],
            image=tensor_image,
            negative_style_prompts=[" "],
            num_inference_steps=self.config.get("num_inference_steps", 30),
            guidance_scale=self.config.get("guidance_scale", 10.0),
            controlnet_conditioning_scale=self.config.get("controlnet_conditioning_scale", 2.0),
            return_dict=False,
            output_type='np',
            clip_embeddings=clip_embeddings,
            mask=final_mask_tensor,
            mode="inpainting"
        )

        # ----------------------------------------------------
        # 6. 保存生成结果
        # ----------------------------------------------------
        save_np_image(images, save_img_path)

        # ----------------------------------------------------
        # 7. 可选保存 debug 文件
        # ----------------------------------------------------
        if save_debug_dir is not None:
            os.makedirs(save_debug_dir, exist_ok=True)

            # 保存原图
            pil_image.save(os.path.join(save_debug_dir, f"{base_name}_input.png"))

            # 保存 mask
            mask_vis = (repaint_mask_np * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(save_debug_dir, f"{base_name}_repaint_mask.png"), mask_vis)

            # 保存灰度 label
            cv2.imwrite(
                os.path.join(save_debug_dir, f"{base_name}_label_gray.png"),
                semantic_np.astype(np.uint8)
            )

            # 保存彩色 label
            color_label = colorize_label(semantic_np)
            color_label_bgr = cv2.cvtColor(color_label, cv2.COLOR_RGB2BGR)
            cv2.imwrite(
                os.path.join(save_debug_dir, f"{base_name}_label_color.png"),
                color_label_bgr
            )

            # 保存运行信息
            log_data = {
                "base_name": base_name,
                "img_path": img_path,
                "label_path": label_path,
                "mask_path": mask_path,
                "save_img_path": save_img_path,
                "semantic_shape": list(semantic_np.shape),
                "mask_shape": list(repaint_mask_np.shape),
                "unique_labels": sorted([int(x) for x in np.unique(semantic_np)]),
                "mask_values": sorted([float(x) for x in np.unique(repaint_mask_np)]),
            }

            with open(os.path.join(save_debug_dir, f"{base_name}_log.json"), "w") as f:
                json.dump(log_data, f, indent=4)

        print(f"✅ 生成完成: {save_img_path}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    # --------------------------------------------------------
    # 路径配置
    # --------------------------------------------------------
    IMG_DIR = "/home/data03/pc/qyy/dataset/merged_repaint_test/images"
    LABEL_DIR = "/home/data03/pc/qyy/dataset/merged_repaint_test/gray_labels"
    MASK_DIR = "/home/data03/pc/qyy/dataset/merged_repaint_test/masks"

    SAVE_DIR = "/home/data03/pc/qyy/Code/FID/knowchange_fid_img"
    DEBUG_DIR = "/home/data03/pc/qyy/Code/FID/knowchange_debug"

    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(DEBUG_DIR, exist_ok=True)

    # --------------------------------------------------------
    # 模型配置
    # --------------------------------------------------------
    CONFIG = {
        "gpu_id": 0,

        # 这里按你原来的路径
        "model_path": "/home/data03/pc/qyy/Code/HySCDG/HySCDG_Inpainting",
        "controltextnet_path": "/home/data03/pc/qyy/Code/Pretrain_model/KnowChange_ControlNet_Text",
        "unet_path": "/home/data03/pc/qyy/Code/Pretrain_model/KnowChange_SD",

        # 数据集名称：如果 get_class_info_for_dataset 支持 SECOND，就用 SECOND
        # 如果你实际是自定义 7 类数据集，需要改成项目里支持的名称
        "dataset_name": "SECOND",

        # 生成参数
        "num_inference_steps": 30,
        "guidance_scale": 10.0,
        "controlnet_conditioning_scale": 2.0,
    }

    # --------------------------------------------------------
    # 扫描文件
    # --------------------------------------------------------
    print("📂 扫描输入文件...")

    img_map = find_files_by_stem(IMG_DIR)
    label_map = find_files_by_stem(LABEL_DIR)
    mask_map = find_files_by_stem(MASK_DIR)

    common_names = sorted(set(img_map.keys()) & set(label_map.keys()) & set(mask_map.keys()))

    print(f"📊 im2 数量: {len(img_map)}")
    print(f"📊 label2_gray 数量: {len(label_map)}")
    print(f"📊 repaint_mask 数量: {len(mask_map)}")
    print(f"✅ 可匹配样本数: {len(common_names)}")

    if len(common_names) == 0:
        raise RuntimeError("没有找到同名匹配文件，请检查 im2 / label2_gray / repaint_mask 的文件名是否一致。")

    # --------------------------------------------------------
    # 加载模型
    # --------------------------------------------------------
    generator = DiffusionOnlyGenerator(CONFIG)

    # --------------------------------------------------------
    # 批量生成
    # --------------------------------------------------------
    for base_name in tqdm(common_names):
        img_path = img_map[base_name]
        label_path = label_map[base_name]
        mask_path = mask_map[base_name]

        save_img_path = os.path.join(SAVE_DIR, f"{base_name}.png")

        # 断点续跑
        if os.path.exists(save_img_path):
            print(f"⏭️ 已存在，跳过: {base_name}")
            continue

        try:
            generator.process_one(
                img_path=img_path,
                label_path=label_path,
                mask_path=mask_path,
                save_img_path=save_img_path,
                save_debug_dir=DEBUG_DIR
            )
        except Exception as e:
            print(f"❌ 处理失败: {base_name}, error: {e}")
            import traceback
            traceback.print_exc()

    print("🎉 全部处理完成！")

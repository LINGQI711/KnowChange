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

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (
    CustomDualEncoderInpaintPipeline, 
    MaskgetPipeline, 
    get_class_info_for_dataset,
    run_t2l_inference_no_save,
    load_pipeline_with_lora
)
from utils import convert_pipeline_class_info_to_t2l_format, dataset_type_get, save_dataset_sample
from vlm import VLMAgent 

# 将 torchange 所在目录加入 sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TORCHANGE_ROOT = os.path.join(SCRIPT_DIR, "pytorch-change-models")
if TORCHANGE_ROOT not in sys.path:
    sys.path.insert(0, TORCHANGE_ROOT)

# 导入 Changen2 官方库
from torchange.models.changen2 import change_event_simulation as ces
from torchange.models.changen2.rsdit import RSDiT_models, RSDiT

# OEM 数据集类别数
NUM_OEM_CLASSES = 9


# ========================================================================== #
#  JSON 序列化辅助函数
# ========================================================================== #

def convert_to_json_serializable(obj: Any) -> Any:
    """递归转换对象为 JSON 可序列化格式"""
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


# ========================================================================== #
#  工具类
# ========================================================================== #

class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🤖 [VLM] 初始化 VLM Agent (Device: {self.device})...")
        self.agent = VLMAgent(
            provider=config.get("vlm_provider", "qwen"), 
            model=config.get("vlm_model", "qwen3-vl-flash")
        )


class HybridGenerator:
    """集成 Changen2 + Flux T2L + Diffusion Inpainting 的混合生成器"""
    
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 [Hybrid Gen] 初始化混合生成器 (Device: {self.device})...")

        # 1. 加载 Flux T2L
        print("🎨 Loading Flux T2L Model...")
        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"], 
            config["t2l_checkpoint"],
            device=self.device
        )

        # 2. 加载 Diffusion Inpainting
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
        
        # 3. 加载 Changen2 组件
        print("🌍 Loading Changen2 Components...")
        vae_path = os.path.join(config["model_path"], "vae")
        self.vae = AutoencoderKL.from_pretrained(vae_path).to(self.device)
        self.vae.eval()

        self.scheduler = DDIMScheduler(
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            num_train_timesteps=1000,
            prediction_type="epsilon",
            clip_sample=False,
        )

        print(f"   -> 加载 RS-DiT 权重: {config['rsdit_weight_path']}")
        self.rsdit_model, self.label_channels = self._create_rsdit_from_weights(
            config['rsdit_weight_path'], self.device
        )

        print("✅ 混合生成器加载完成！")

    def _create_rsdit_from_weights(self, weight_path: str, device: str) -> tuple:
        """从权重文件创建 RSDiT 模型"""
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
#  辅助函数
# ========================================================================== #

def _round_up(value: int, divisor: int) -> int:
    """向上取整到 divisor 的倍数"""
    return int(np.ceil(value / divisor) * divisor)


def preprocess_image_pil(img_pil: Image.Image, target_h: int, target_w: int) -> torch.Tensor:
    """将 PIL 图像 resize 并归一化到 [-1, 1]"""
    img = img_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def resize_mask_np(mask_np: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """resize 语义掩码 (最近邻插值)"""
    pil = Image.fromarray(mask_np.astype(np.uint8))
    pil = pil.resize((target_w, target_h), Image.Resampling.NEAREST)
    return np.array(pil, dtype=np.int64)


def mask_np_to_tensor(mask_np: np.ndarray, label_channels: int, device: str = "cuda") -> torch.Tensor:
    """将 numpy 掩码转换为 RSDiT 期望的条件张量"""
    if label_channels == 1:
        t = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    else:
        t = torch.from_numpy(mask_np).long()
        t = F.one_hot(t, num_classes=label_channels).permute(2, 0, 1).unsqueeze(0).float()
    return t.to(device)


def postprocess_image(tensor: torch.Tensor) -> Image.Image:
    """将张量转为 PIL 图像"""
    tensor = (tensor / 2 + 0.5).clamp(0, 1)
    arr = tensor.cpu().permute(0, 2, 3, 1).numpy()[0]
    return Image.fromarray((arr * 255).astype(np.uint8))


def normalize_mask(mask):
    """将掩码标准化为 2D 数组"""
    if mask is None:
        return None
    
    if isinstance(mask, (list, tuple)):
        mask = np.array(mask)
    
    while mask.ndim > 2:
        if mask.shape[0] == 1:
            mask = mask[0]
        else:
            mask = mask[0]
    
    return mask


def save_semantic_mask_as_png(semantic_np: np.ndarray, save_path: str):
    """将语义掩码保存为 PNG (用于 T2L 输入)"""
    Image.fromarray(semantic_np.astype(np.uint8)).save(save_path)


# ========================================================================== #
#  核心 Pipeline: Changen2 + VLM + Flux T2L + VLM Style + Diffusion
# ========================================================================== #

# ========================================================================== #
#  核心 Pipeline: Changen2 + VLM + Flux T2L + VLM Style + Diffusion
# ========================================================================== #

def generate_hybrid_change_data_with_t2l(
    image_t_path: str,
    mask_t_path: str,
    hybrid_generator: HybridGenerator,
    vlm_agent: VLMAgent,
    lambda_guidance: float = 0.5,
    num_inference_steps: int = 50,
    processing_size: int | None = None,
    temp_dir: str = None,
):
    """
    完整流程 (三阶段串行):
    1. Changen2 事件模拟 → 语义图1 (S1), 遮罩1
    2. VLM 分析 + Flux T2L 布局 (基于 S1) → 语义图2 (S2), 遮罩2
    3. VLM Style Transfer (基于 S2) → 语义图3 (S3), 遮罩3
    4. 合并所有遮罩 (遮罩1 ∪ 遮罩2 ∪ 遮罩3) → 最终遮罩
    5. Diffusion Inpainting (使用 S3 + 最终遮罩)
    """
    
    device = hybrid_generator.device
    
    # ------------------------------------------------------------------
    # 0. 加载原始数据
    # ------------------------------------------------------------------
    orig_img_pil = Image.open(image_t_path).convert("RGB")
    orig_w, orig_h = orig_img_pil.size
    orig_img_np = np.array(orig_img_pil)

    orig_mask_pil = Image.open(mask_t_path).convert("L")
    S0_original = np.array(orig_mask_pil, dtype=np.int64)

    # ------------------------------------------------------------------
    # 1. 确定处理分辨率
    # ------------------------------------------------------------------
    if processing_size is None:
        proc_h = _round_up(orig_h, 16)
        proc_w = _round_up(orig_w, 16)
    elif isinstance(processing_size, int):
        proc_h = proc_w = _round_up(processing_size, 16)
    else:
        proc_h, proc_w = processing_size
        proc_h = _round_up(proc_h, 16)
        proc_w = _round_up(proc_w, 16)

    print(f"原始分辨率: {orig_w}x{orig_h} | 扩散处理分辨率: {proc_w}x{proc_h}")

    # ------------------------------------------------------------------
    # 📍 Step 1: Changen2 事件模拟
    # ------------------------------------------------------------------
    print("📍 Step 1: Changen2 随机变化生成...")
    S1_changen2 = ces.random_transition(
        S0_original,
        num_classes=NUM_OEM_CLASSES,
        p=0.3,
    )
    
    # 遮罩1: Changen2 变化区域
    mask1_changen2 = (S0_original != S1_changen2).astype(np.uint8)
    
    print(f"   -> 语义图1 (S1) 生成完成")
    print(f"   -> 遮罩1 (Changen2): {mask1_changen2.sum()} 像素 ({mask1_changen2.sum() / mask1_changen2.size * 100:.2f}%)")

    # ------------------------------------------------------------------
    # 📍 Step 2: VLM 分析与规划 (基于 S1)
    # ------------------------------------------------------------------
    print("📍 Step 2: VLM 分析场景并生成规划 (基于 S1)...")
    
    current_dataset = 'openearthmap'
    current_class_info = get_class_info_for_dataset(current_dataset)
    current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

    # 2.1 VLM 分析 (获取目标类别和矩形框)
    print("   -> VLM 分析目标类别和布局...")
    target_classes, boxes, vlm_layout_mask = vlm_agent.analyze_natural(
        image_input=orig_img_np,
        mask_input=S1_changen2,  # 🔧 基于 Changen2 结果
        class_info=current_class_info,
        dataset_name=current_dataset
    )

    # 如果 VLM 没有返回布局掩码，使用 Changen2 的变化区域
    if vlm_layout_mask is None or (isinstance(vlm_layout_mask, np.ndarray) and vlm_layout_mask.sum() == 0):
        print("   ⚠️ VLM 未返回有效布局掩码，使用 Changen2 变化区域")
        vlm_layout_mask = mask1_changen2 * 255
    else:
        vlm_layout_mask = (vlm_layout_mask > 0).astype(np.uint8) * 255

    print(f"   -> VLM 布局掩码: {(vlm_layout_mask > 0).sum()} 像素 ({(vlm_layout_mask > 0).sum() / vlm_layout_mask.size * 100:.2f}%)")

    # 2.2 VLM 生成转换规划
    print("   -> VLM 生成转换规划...")
    transition_plan = vlm_agent.suggest_random_transition_plan_V3(
        image_input=orig_img_np,
        mask_input=S1_changen2,  # 🔧 基于 S1
        class_info=current_class_info,
        instruction=None,
        constraints="",
        dataset_name=current_dataset
    )

    # 2.3 VLM 生成掩码规划
    print("   -> VLM 生成掩码规划...")
    mask_plan = vlm_agent.suggest_balanced_mask_plan(
        image_input=orig_img_np,
        mask_input=S1_changen2,  # 🔧 基于 S1
        class_info=current_class_info,
        dataset_name=current_dataset,
        restricted_classes=["building"]
    )

    # 2.4 提取目标类别
    if not target_classes:
        if transition_plan and isinstance(transition_plan, list):
            for item in transition_plan:
                if isinstance(item, dict) and "target_class" in item:
                    target_class = item["target_class"]
                    if target_class and target_class not in target_classes:
                        target_classes.append(target_class)
    
    if not target_classes:
        target_classes = [
            class_data["name"] 
            for class_id, class_data in current_class_info.items() 
            if class_id != 0 and class_id != 9
        ]
    
    print(f"   -> VLM 规划完成，目标类别: {target_classes}")

    # ------------------------------------------------------------------
    # 📍 Step 3: Flux T2L 布局生成 (基于 S1 + VLM 布局掩码)
    # ------------------------------------------------------------------
    print("📍 Step 3: Flux T2L 布局生成 (基于 S1)...")
    
    # 保存 S1 为临时文件
    if temp_dir is None:
        temp_dir = "/tmp/changen2_hybrid"
    os.makedirs(temp_dir, exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(image_t_path))[0]
    temp_semantic1_path = os.path.join(temp_dir, f"{base_name}_semantic1.png")
    save_semantic_mask_as_png(S1_changen2, temp_semantic1_path)

    print(f"   -> T2L 输入: 语义图1 (S1), VLM 布局掩码 ({(vlm_layout_mask > 0).sum()} 像素)")

    # 运行 T2L
    t2l_result = run_t2l_inference_no_save(
        semantic_image_path=temp_semantic1_path,  # 🔧 输入 S1
        mask=vlm_layout_mask,  # 🔧 使用 VLM 布局掩码
        dataset_name=current_dataset,
        target_class_names=target_classes,
        pipe=hybrid_generator.flux_pipeline,
        class_info=current_class_info_single
    )

    S2_t2l_output = t2l_result['decoded_semantic_map']
    mask2_t2l_raw = t2l_result['mask']

    # 🔧 关键修正: 遮罩2 直接使用 T2L 输出的掩码
    mask2_t2l = (mask2_t2l_raw > 127).astype(np.uint8)

    # 语义图2: 在 T2L 掩码区域使用 T2L 结果，其他区域保持 S1
    S2_t2l = S1_changen2.copy()
    S2_t2l[mask2_t2l > 0] = S2_t2l_output[mask2_t2l > 0]

    print(f"   -> 语义图2 (S2) 生成完成")
    print(f"   -> 遮罩2 (T2L): {mask2_t2l.sum()} 像素 ({mask2_t2l.sum() / mask2_t2l.size * 100:.2f}%)")

    # ------------------------------------------------------------------
    # 📍 Step 4: VLM Guided Style Transfer (基于 S2)
    # ------------------------------------------------------------------
    print("📍 Step 4: VLM Guided Style Transfer (基于 S2)...")
    
    # 🔧 关键修正: VLM 输入应该包含所有已有变化区域
    # 合并遮罩1、VLM布局掩码、遮罩2
    mask_union_for_vlm = np.maximum(
        mask1_changen2,
        np.maximum((vlm_layout_mask > 0).astype(np.uint8), mask2_t2l)
    )
    vlm_input_mask = mask_union_for_vlm * 255

    print(f"   -> VLM 输入: 语义图2 (S2), 合并遮罩 ({(vlm_input_mask > 0).sum()} 像素)")

    modified_semantic_final, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = \
        MaskgetPipeline.generate_vlm_guided_style_transfer_V3(
            self=hybrid_generator.diffusion_pipeline,
            input_semantic=S2_t2l,  # 🔧 输入 S2
            input_mask=vlm_input_mask,  # 🔧 使用合并遮罩
            class_info=current_class_info_single,
            transition_plan=transition_plan,
            mask_plan=mask_plan,
            min_area=100
        )

    # 语义图3: VLM 精细化后的最终语义
    S3_final = normalize_mask(modified_semantic_final).astype(np.int64)

    # 🔧 关键修正: 遮罩3 使用 VLM 返回的掩码
    if mask_transition_3d is not None:
        mask3_vlm = normalize_mask(mask_transition_3d).astype(np.uint8)
        if mask3_vlm.max() > 1:
            mask3_vlm = (mask3_vlm > 0).astype(np.uint8)
    else:
        # 如果 VLM 没有返回掩码，使用语义图差异
        mask3_vlm = (S2_t2l != S3_final).astype(np.uint8)

    print(f"   -> 语义图3 (S3) 生成完成")
    print(f"   -> 遮罩3 (VLM Style): {mask3_vlm.sum()} 像素 ({mask3_vlm.sum() / mask3_vlm.size * 100:.2f}%)")

    # ------------------------------------------------------------------
    # 📍 Step 5: 合并所有变化掩码
    # ------------------------------------------------------------------
    print("📍 Step 5: 合并所有变化掩码...")
    
    # 🔧 关键修正: 最终遮罩 = 遮罩1 ∪ VLM布局掩码 ∪ 遮罩2 ∪ 遮罩3
    mask_final = np.maximum(
        mask1_changen2,
        np.maximum(
            (vlm_layout_mask > 0).astype(np.uint8),
            np.maximum(mask2_t2l, mask3_vlm)
        )
    )

    # 也可以直接用原始与最终的差异作为补充
    mask_final_alternative = (S0_original != S3_final).astype(np.uint8)

    # 使用两者的并集确保完整覆盖
    mask_final = np.maximum(mask_final, mask_final_alternative)

    print(f"   -> 最终遮罩: {mask_final.sum()} 像素 ({mask_final.sum() / mask_final.size * 100:.2f}%)")
    print(f"   📊 变化统计:")
    print(f"      - 遮罩1 (Changen2): {mask1_changen2.sum()} 像素")
    print(f"      - VLM 布局掩码: {(vlm_layout_mask > 0).sum()} 像素")
    print(f"      - 遮罩2 (T2L): {mask2_t2l.sum()} 像素")
    print(f"      - 遮罩3 (VLM Style): {mask3_vlm.sum()} 像素")
    print(f"      - 最终遮罩 (并集): {mask_final.sum()} 像素")

    # ------------------------------------------------------------------
    # 📍 Step 6: Diffusion Inpainting 生成图像
    # ------------------------------------------------------------------
    print("📍 Step 6: Diffusion Inpainting 图像生成 (使用 S3 + 最终遮罩)...")
    
    hybrid_generator.scheduler.set_timesteps(num_inference_steps)
    
    # 准备输入数据
    I_t = preprocess_image_pil(orig_img_pil, proc_h, proc_w).to(device)
    
    # 🔧 使用 S3 (最终语义图)
    S3_proc = resize_mask_np(S3_final, proc_h, proc_w)
    y_cond = mask_np_to_tensor(S3_proc, hybrid_generator.label_channels, device)

    # 🔧 使用最终遮罩
    mask_final_proc = resize_mask_np(mask_final.astype(np.int64), proc_h, proc_w).astype(np.float32)
    C_proc = torch.from_numpy(mask_final_proc).unsqueeze(0).unsqueeze(0).to(device)

    # 编码原始图像
    with torch.no_grad():
        latent_dist = hybrid_generator.vae.encode(I_t).latent_dist
        x_t_0 = latent_dist.sample() * hybrid_generator.vae.config.scaling_factor

    # 将遮罩调整到 latent 空间
    C_latent = F.interpolate(C_proc, size=x_t_0.shape[-2:], mode="nearest")

    # 初始化噪声
    x_t_plus_1_i = torch.randn_like(x_t_0)
    guidance_steps = int(lambda_guidance * num_inference_steps)

    print(f"   -> 开始扩散采样 ({num_inference_steps} 步, 前 {guidance_steps} 步使用引导)...")

    # 扩散采样循环
    for step_idx, t_step in enumerate(hybrid_generator.scheduler.timesteps):
        # 添加噪声到原始 latent
        noise = torch.randn_like(x_t_0)
        x_t_noisy = hybrid_generator.scheduler.add_noise(x_t_0, noise, t_step)

        # 引导阶段: 混合原始和生成的 latent
        if step_idx < guidance_steps:
            guide_w = 1.0 - step_idx / max(guidance_steps, 1)
            changed_part = (1 - guide_w) * x_t_plus_1_i + guide_w * x_t_noisy
            x_t_plus_1_i = C_latent * changed_part + (1 - C_latent) * x_t_noisy
        else:
            # 非引导阶段: 直接使用遮罩混合
            x_t_plus_1_i = C_latent * x_t_plus_1_i + (1 - C_latent) * x_t_noisy

        # 🔧 关键: 使用 RSDiT 预测噪声 (基于 S3)
        with torch.no_grad():
            t_tensor = t_step.unsqueeze(0).to(device)
            model_output = hybrid_generator.rsdit_model(x_t_plus_1_i, t_tensor, y_cond)

        # 提取噪声预测
        if model_output.shape[1] == x_t_plus_1_i.shape[1] * 2:
            noise_pred = model_output[:, :x_t_plus_1_i.shape[1], :, :]
        else:
            noise_pred = model_output

        # 去噪步骤
        x_t_plus_1_i = hybrid_generator.scheduler.step(
            noise_pred, t_step, x_t_plus_1_i
        ).prev_sample

    # 解码生成的 latent
    with torch.no_grad():
        x_decoded = x_t_plus_1_i / hybrid_generator.vae.config.scaling_factor
        I_t_plus_1 = hybrid_generator.vae.decode(x_decoded).sample

    gen_img_pil = postprocess_image(I_t_plus_1)

    # ------------------------------------------------------------------
    # 📍 Step 7: 像素级合成
    # ------------------------------------------------------------------
    print("📍 Step 7: 像素级合成 (保留未变区域)...")
    
    if (proc_h, proc_w) != (orig_h, orig_w):
        gen_img_pil = gen_img_pil.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

    orig_arr = np.array(orig_img_pil)
    gen_arr = np.array(gen_img_pil)
    mask_final_3ch = np.stack([mask_final] * 3, axis=-1)

    result_arr = np.where(mask_final_3ch, gen_arr, orig_arr)
    result_img = Image.fromarray(result_arr.astype(np.uint8))

    # ------------------------------------------------------------------
    # 返回结果
    # ------------------------------------------------------------------
    vlm_info = {
        "transition_plan": convert_to_json_serializable(transition_plan),
        "mask_plan": convert_to_json_serializable(mask_plan),
        "action_infos": convert_to_json_serializable(action_infos),
        "target_classes": target_classes,
        "boxes": convert_to_json_serializable(boxes) if boxes else [],
        "masks": {
            "mask1_changen2": mask1_changen2,
            "vlm_layout_mask": vlm_layout_mask,
            "mask2_t2l": mask2_t2l,
            "mask3_vlm": mask3_vlm,
            "mask_final": mask_final
        },
        "change_stats": {
            "mask1_changen2_pixels": int(mask1_changen2.sum()),
            "vlm_layout_pixels": int((vlm_layout_mask > 0).sum()),
            "mask2_t2l_pixels": int(mask2_t2l.sum()),
            "mask3_vlm_pixels": int(mask3_vlm.sum()),
            "mask_final_pixels": int(mask_final.sum()),
            "total_pixels": int(S0_original.size),
            "change_percentage": float(mask_final.sum() / S0_original.size * 100)
        },
        "intermediate_semantics": {
            "S0_original": S0_original,
            "S1_changen2": S1_changen2,
            "S2_t2l": S2_t2l,
            "S3_final": S3_final
        }
    }

    # 返回: 生成图像, 最终语义(S3), 最终遮罩, T2L输出语义, VLM信息
    return result_img, S3_final, mask_final, S2_t2l_output, vlm_info




# ========================================================================== #
#  调色板与保存函数
# ========================================================================== #

OEM_PALETTE = [
    0, 0, 0,        # 0: Background
    128, 0, 0,      # 1: Bareland
    0, 255, 0,      # 2: Rangeland
    128, 128, 128,  # 3: Developed space
    255, 255, 0,    # 4: Road
    0, 128, 0,      # 5: Tree
    0, 0, 255,      # 6: Water
    255, 165, 0,    # 7: Agriculture land
    255, 0, 0,      # 8: Building
] + [0, 0, 0] * (256 - 9)


def save_rgb_mask(mask_np, save_path):
    """保存为带调色板的 RGB 彩色图像"""
    img = Image.fromarray(mask_np.astype(np.uint8), mode='P')
    img.putpalette(OEM_PALETTE)
    img = img.convert("RGB")
    img.save(save_path)


def save_gray_mask(mask_np, save_path):
    """保存为单通道灰度图像"""
    img = Image.fromarray(mask_np.astype(np.uint8), mode='L')
    img.save(save_path)


# ========================================================================== #
#  主程序
# ========================================================================== #
if __name__ == "__main__":

    BASE_CONFIG = {
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
        "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
        "rsdit_weight_path": "/home/user/KnowChange/retrain_generation/Changen2/changen2_weights/Changen2_RSDiT-B-2-OEM-256/0500000.pt",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash",
        "gpu_id": 0
    }

    OEM_IMAGE_DIR = "/home/user/datasets/Changen2-S9-10K/A"
    OEM_MASK_DIR = "/home/user/datasets/Changen2-S9-10K/semantic_A"
    BASE_OUTPUT_DIR = "/home/user/Gen/data_Gen_Changen2_Hybrid"
    TEMP_DIR = "/home/user/Gen/temp_changen2_hybrid"
    
    folders = [
        "t1", "t2",
        "label1", "label2",
        "label1_rgb", "label2_rgb",
        "label1_changen2", "label1_changen2_rgb",  # S1 (Changen2)
        "label2_t2l", "label2_t2l_rgb",  # S2 (T2L)
        "change",
        "mask1_changen2",  # 遮罩1
        "mask_vlm_layout",  # VLM 布局掩码
        "mask2_t2l",  # 遮罩2
        "mask3_vlm",  # 遮罩3
        "logs"
    ]

    dir_map = {}
    for f in folders:
        path = os.path.join(BASE_OUTPUT_DIR, f)
        os.makedirs(path, exist_ok=True)
        dir_map[f] = path

    os.makedirs(TEMP_DIR, exist_ok=True)

    print("=" * 80)
    print("🤖 初始化 VLM Agent...")
    print("=" * 80)
    vlm_processor = VLMProcessor(BASE_CONFIG)

    print("\n" + "=" * 80)
    print("🚀 初始化混合生成器 (Changen2 + VLM + Flux T2L + Diffusion)...")
    print("=" * 80)
    hybrid_gen = HybridGenerator(BASE_CONFIG)

    image_files = sorted([f for f in os.listdir(OEM_IMAGE_DIR) 
                         if f.lower().endswith((".png", ".tif", ".tiff"))])
    
    print("\n" + "=" * 80)
    print(f"🚀 开始处理，共计 {len(image_files)} 对影像...")
    print("=" * 80 + "\n")

    for idx, img_file in enumerate(image_files, 1):
        image_path = os.path.join(OEM_IMAGE_DIR, img_file)
        mask_path = os.path.join(OEM_MASK_DIR, img_file)
        
        pure_name = os.path.splitext(img_file)[0]
        if pure_name.lower().endswith('.tif'):
            pure_name = os.path.splitext(pure_name)[0]
        
        target_filename = f"{pure_name}.png"

        print(f"[{idx}/{len(image_files)}] 处理: {img_file}")

        if not os.path.exists(mask_path):
            print(f"⚠️ 跳过: 找不到对应的语义图 {mask_path}\n")
            continue

        try:
            output_img, final_semantic, final_mask, t2l_semantic, vlm_info = \
                generate_hybrid_change_data_with_t2l(
                    image_t_path=image_path,
                    mask_t_path=mask_path,
                    hybrid_generator=hybrid_gen,
                    vlm_agent=vlm_processor.agent,
                    lambda_guidance=0.5,
                    processing_size=None,
                    temp_dir=TEMP_DIR
                )

            # --- A. 保存影像对 ---
            orig_img = Image.open(image_path).convert("RGB")
            orig_img.save(os.path.join(dir_map["t1"], target_filename))
            output_img.save(os.path.join(dir_map["t2"], target_filename))
            
            # --- B. 保存原始语义 (S0) ---
            orig_mask_np = np.array(Image.open(mask_path).convert("L"))
            save_gray_mask(orig_mask_np, os.path.join(dir_map["label1"], target_filename))
            save_rgb_mask(orig_mask_np, os.path.join(dir_map["label1_rgb"], target_filename))
            
            # --- C. 保存最终语义 (S3) ---
            save_gray_mask(final_semantic, os.path.join(dir_map["label2"], target_filename))
            save_rgb_mask(final_semantic, os.path.join(dir_map["label2_rgb"], target_filename))
            
            # --- D. 保存中间语义 ---
            if "intermediate_semantics" in vlm_info:
                # S1 (Changen2)
                S1_changen2 = vlm_info["intermediate_semantics"]["S1_changen2"]
                save_gray_mask(S1_changen2, os.path.join(dir_map["label1_changen2"], target_filename))
                save_rgb_mask(S1_changen2, os.path.join(dir_map["label1_changen2_rgb"], target_filename))
                
                # S2 (T2L)
                S2_t2l = vlm_info["intermediate_semantics"]["S2_t2l"]
                save_gray_mask(S2_t2l, os.path.join(dir_map["label2_t2l"], target_filename))
                save_rgb_mask(S2_t2l, os.path.join(dir_map["label2_t2l_rgb"], target_filename))

            # --- E. 保存最终变化掩码 ---
            change_mask_img = Image.fromarray((final_mask * 255).astype(np.uint8), mode='L')
            change_mask_img.save(os.path.join(dir_map["change"], target_filename))

            # --- F. 保存所有中间掩码 ---
            if "masks" in vlm_info:
                # 遮罩1 (Changen2)
                mask1 = vlm_info["masks"]["mask1_changen2"]
                Image.fromarray((mask1 * 255).astype(np.uint8)).save(
                    os.path.join(dir_map["mask1_changen2"], target_filename))
                
                # VLM 布局掩码
                vlm_layout = vlm_info["masks"]["vlm_layout_mask"]
                Image.fromarray(vlm_layout.astype(np.uint8)).save(
                    os.path.join(dir_map["mask_vlm_layout"], target_filename))
                
                # 遮罩2 (T2L)
                mask2 = vlm_info["masks"]["mask2_t2l"]
                Image.fromarray((mask2 * 255).astype(np.uint8)).save(
                    os.path.join(dir_map["mask2_t2l"], target_filename))
                
                # 遮罩3 (VLM Style)
                mask3 = vlm_info["masks"]["mask3_vlm"]
                Image.fromarray((mask3 * 255).astype(np.uint8)).save(
                    os.path.join(dir_map["mask3_vlm"], target_filename))

            # --- G. 保存日志 ---
            log_data = {
                "image_name": target_filename,
                "target_classes": vlm_info.get("target_classes", []),
                "boxes": vlm_info.get("boxes", []),
                "transition_plan": vlm_info.get("transition_plan", {}),
                "mask_plan": vlm_info.get("mask_plan", {}),
                "action_infos": vlm_info.get("action_infos", []),
                "change_stats": vlm_info.get("change_stats", {})
            }
            
            log_path = os.path.join(dir_map["logs"], f"{pure_name}.json")
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, indent=4, ensure_ascii=False)

            print(f"✅ 已完成: {target_filename}\n")

        except Exception as e:
            print(f"❌ 处理 {img_file} 时出错: {e}")
            import traceback
            traceback.print_exc()
            print()
            continue

    print("\n" + "=" * 80)
    print(f"✨ 所有任务完成！数据已分类存储至: {BASE_OUTPUT_DIR}")
    print("=" * 80)

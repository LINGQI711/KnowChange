import os
import sys
import glob
import json
import torch
import numpy as np
import cv2
import time
import shutil
import multiprocessing
from multiprocessing import Process, Queue
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from typing import Dict, List, Optional

# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CustomDualEncoderInpaintPipeline, MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora, get_class_info_for_dataset
from utils import convert_pipeline_class_info_to_t2l_format
from vlm import VLMAgent_V2 

# ==========================================
# 🔥 统一的保存函数
# ==========================================
def save_dataset_sample(
    save_dir,
    base_name,
    img1_path,           # T1 原图
    img2_np,             # 伪图像（修改后）
    img3_np,             # 最终生成的 T2
    label1,              # T1 原始语义图
    label2,              # 伪图像语义图（修改后）
    label3,              # T2 最终语义图
    class_info,
    log_data,
    combined_masks=None,
    mask_transition=None,
    mask_style=None,
    flux_semantic=None
):
    """
    三阶段保存：img1(原始T1) → img2(伪图像) → img3(最终T2)
    为每个版本创建完整的变化检测对
    """
    
    # --- 1. 定义目录结构 ---
    sub_dirs = {
        "img1":            os.path.join(save_dir, "img1"),
        "img2":            os.path.join(save_dir, "img2"),
        "img3":            os.path.join(save_dir, "img3"),
        "label1":          os.path.join(save_dir, "label1"),
        "label2":          os.path.join(save_dir, "label2"),
        "label3":          os.path.join(save_dir, "label3"),
        "label_rgb1":      os.path.join(save_dir, "label_rgb1"),
        "label_rgb2":      os.path.join(save_dir, "label_rgb2"),
        "label_rgb3":      os.path.join(save_dir, "label_rgb3"),
        "change_1_2":      os.path.join(save_dir, "change_1_2"),
        "change_2_3":      os.path.join(save_dir, "change_2_3"),
        "change_1_3":      os.path.join(save_dir, "change_1_3"),
        "log":             os.path.join(save_dir, "log"),
        "mask_combined":   os.path.join(save_dir, "mask_combined"),
        "mask_transition": os.path.join(save_dir, "mask_transition"),
        "mask_style":      os.path.join(save_dir, "mask_style"),
        "flux_semantic":   os.path.join(save_dir, "flux_semantic"),
        "legend":          os.path.join(save_dir, "legend"),
        "version_pairs":   os.path.join(save_dir, "version_pairs")  # 保存完整的版本对
    }
    
    for path in sub_dirs.values():
        os.makedirs(path, exist_ok=True)

    # --- 2. 辅助函数 ---
    def to_numpy_hw(data):
        if hasattr(data, 'cpu'): data = data.cpu().numpy()
        if isinstance(data, list): data = np.array(data)
        if isinstance(data, np.ndarray):
            while data.ndim > 2: data = data[0]
        return data.astype(np.uint8)

    def to_numpy_hwc(data):
        if hasattr(data, 'cpu'): data = data.cpu().numpy()
        if isinstance(data, list): data = np.array(data)
        if data.ndim == 4: data = data[0]
        if data.ndim == 3 and data.shape[0] in [1, 3]:
            data = np.transpose(data, (1, 2, 0))
        if data.max() <= 1.05:
            data = (data * 255).clip(0, 255)
        return data.astype(np.uint8)

    def get_color_for_id(uid):
        if uid == 0: return (0, 0, 0)
        if class_info and uid in class_info:
            info = class_info[uid]
            if isinstance(info, dict) and 'color' in info:
                return tuple(info['color'])
        np.random.seed(int(uid) * 10)
        return tuple(np.random.randint(50, 255, 3).tolist())

    def simple_color_consistent(mask, h, w):
        if mask.ndim == 3 and mask.shape[2] == 3: return mask
        c_mask = np.zeros((h, w, 3), dtype=np.uint8)
        unique_ids = np.unique(mask)
        for uid in unique_ids:
            if uid == 0: continue
            color = get_color_for_id(uid)
            c_mask[mask == uid] = color
        return c_mask

    # --- 3. 数据准备 ---
    img2 = to_numpy_hwc(img2_np) if img2_np is not None else None
    img3 = to_numpy_hwc(img3_np) if img3_np is not None else None
    lbl1 = to_numpy_hw(label1)
    lbl2 = to_numpy_hw(label2)
    lbl3 = to_numpy_hw(label3) if label3 is not None else lbl2

    h, w = lbl1.shape
    if img2 is not None and img2.shape[:2] != (h, w):
        img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_LINEAR)
    if img3 is not None and img3.shape[:2] != (h, w):
        img3 = cv2.resize(img3, (w, h), interpolation=cv2.INTER_LINEAR)
    if lbl2.shape != (h, w):
        lbl2 = cv2.resize(lbl2, (w, h), interpolation=cv2.INTER_NEAREST)
    if lbl3.shape != (h, w):
        lbl3 = cv2.resize(lbl3, (w, h), interpolation=cv2.INTER_NEAREST)

    save_name = os.path.splitext(base_name)[0] + ".png"

    # --- 4. 保存图像（🔥 避免重复复制）---
    img1_dst = os.path.join(sub_dirs["img1"], save_name)
    if not os.path.exists(img1_dst):
        shutil.copy(img1_path, img1_dst)
    
    if img2 is not None:
        img2_dst = os.path.join(sub_dirs["img2"], save_name)
        if not os.path.exists(img2_dst):
            Image.fromarray(img2).save(img2_dst)
    
    if img3 is not None:
        Image.fromarray(img3).save(os.path.join(sub_dirs["img3"], save_name))

    # --- 5. 保存语义图（🔥 避免重复保存）---
    label1_dst = os.path.join(sub_dirs["label1"], save_name)
    if not os.path.exists(label1_dst):
        Image.fromarray(lbl1).save(label1_dst)
    
    label2_dst = os.path.join(sub_dirs["label2"], save_name)
    if not os.path.exists(label2_dst):
        Image.fromarray(lbl2).save(label2_dst)
    
    Image.fromarray(lbl3).save(os.path.join(sub_dirs["label3"], save_name))

    # --- 6. 保存可视化 ---
    vis1 = simple_color_consistent(lbl1, h, w)
    vis2 = simple_color_consistent(lbl2, h, w)
    vis3 = simple_color_consistent(lbl3, h, w)
    
    vis1_dst = os.path.join(sub_dirs["label_rgb1"], save_name)
    if not os.path.exists(vis1_dst):
        Image.fromarray(vis1).save(vis1_dst)
    
    vis2_dst = os.path.join(sub_dirs["label_rgb2"], save_name)
    if not os.path.exists(vis2_dst):
        Image.fromarray(vis2).save(vis2_dst)
    
    Image.fromarray(vis3).save(os.path.join(sub_dirs["label_rgb3"], save_name))

    # --- 7. 生成变化检测图 ---
    change_1_2 = (lbl1 != lbl2).astype(np.uint8) * 255
    change_2_3 = (lbl2 != lbl3).astype(np.uint8) * 255
    change_1_3 = (lbl1 != lbl3).astype(np.uint8) * 255
    
    change_1_2_dst = os.path.join(sub_dirs["change_1_2"], save_name)
    if not os.path.exists(change_1_2_dst):
        Image.fromarray(change_1_2).save(change_1_2_dst)
    
    Image.fromarray(change_2_3).save(os.path.join(sub_dirs["change_2_3"], save_name))
    Image.fromarray(change_1_3).save(os.path.join(sub_dirs["change_1_3"], save_name))

    # --- 8. 保存其他掩码 ---
    if flux_semantic is not None:
        fs = to_numpy_hw(flux_semantic)
        if fs.shape != (h, w):
            fs = cv2.resize(fs, (w, h), interpolation=cv2.INTER_NEAREST)
        vis_flux = simple_color_consistent(fs, h, w)
        Image.fromarray(vis_flux).save(os.path.join(sub_dirs["flux_semantic"], save_name))

    if mask_transition is not None:
        mt = to_numpy_hw(mask_transition)
        if mt.shape != (h, w): mt = cv2.resize(mt, (w, h), interpolation=cv2.INTER_NEAREST)
        if mt.max() <= 1: mt = mt * 255
        Image.fromarray(mt).save(os.path.join(sub_dirs["mask_transition"], save_name))

    if mask_style is not None:
        ms = to_numpy_hw(mask_style)
        if ms.shape != (h, w): ms = cv2.resize(ms, (w, h), interpolation=cv2.INTER_NEAREST)
        if ms.max() <= 1: ms = ms * 255
        Image.fromarray(ms).save(os.path.join(sub_dirs["mask_style"], save_name))

    if combined_masks is not None:
        mc = to_numpy_hw(combined_masks)
        if mc.shape != (h, w):
            mc = cv2.resize(mc, (w, h), interpolation=cv2.INTER_NEAREST)
        if mc.max() <= 1:
            mc = mc * 255
        Image.fromarray(mc.astype(np.uint8)).save(os.path.join(sub_dirs["mask_combined"], save_name))

    # --- 9. 保存日志 ---
    def convert_obj(obj):
        if isinstance(obj, (np.int64, np.int32)): return int(obj)
        if isinstance(obj, (np.float64, np.float32)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    log_path = os.path.join(sub_dirs["log"], f"{os.path.splitext(base_name)[0]}.json")
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=4, ensure_ascii=False, default=convert_obj)

    print(f"💾 Dataset Saved: {save_name}")



# ==========================================
# 🔥 阶段 A - 生成伪 T1 (保存到 img2)
# ==========================================
class PseudoT1Generator:
    """生成伪 T1：随机替换 Non-Changed 区域并重绘 → 保存到 img2"""
    
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        
        print(f"🎨 [阶段 A] 初始化 Pseudo-T1 Generator (GPU: {gpu_id})...")
        
        current_dataset = 'SECOND'
        self.class_info = get_class_info_for_dataset(current_dataset)
        print(f"✅ class_info 加载完成，包含 {len(self.class_info)} 个类别")
        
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
        
        self.diffusion_pipeline.class_info = self.class_info
        assert self.diffusion_pipeline.class_info is not None, "❌ class_info 设置失败！"
        print(f"✅ [阶段 A] 模型加载完成")

    def process(self, t1_img_path: str, t1_msk_path: str, t2_msk_path: str, save_dir: str, version: int = 1, base_source: str = "T1"):
        """生成伪图像并保存到 img2"""
        try:
            filename = os.path.basename(t1_img_path)
            base_name = os.path.splitext(filename)[0]
            
            # 添加版本后缀
            version_suffix = f"_v{version}" if version > 1 else ""
            versioned_base_name = f"{base_name}{version_suffix}"
            
            # 🔥 检查 img2 是否已生成
            expected_output = os.path.join(save_dir, "img2", f"{versioned_base_name}.png")
            if os.path.exists(expected_output):
                return
            
            print(f"🎲 [阶段 A] 生成伪图像 (基于{base_source}): {filename} (版本{version})")
            
            if self.diffusion_pipeline.class_info is None:
                self.diffusion_pipeline.class_info = self.class_info
            
            # 1. 加载数据
            t1_img = Image.open(t1_img_path).convert("RGB")
            t1_mask = np.array(Image.open(t1_msk_path))
            t2_mask = np.array(Image.open(t2_msk_path))
            
            # 根据base_source选择基础图像和语义图
            if base_source == "T2":
                # 基于T2生成伪图像
                # 直接使用传入的T2图像路径
                base_img = Image.open(t1_img_path).convert("RGB")
                base_mask = t2_mask
                print(f"   📸 使用 T2 图像: {os.path.basename(t1_img_path)}")
                print(f"   🎨 使用 T2 语义图")
            else:
                # 基于T1生成伪图像
                base_img = t1_img
                base_mask = t1_mask
                print(f"   📸 使用 T1 图像: {os.path.basename(t1_img_path)}")
                print(f"   🎨 使用 T1 语义图")
            
            h, w = t1_mask.shape
            if t2_mask.shape != (h, w):
                t2_mask = cv2.resize(t2_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            
            # 使用前面选择的基础图像和语义图
            img_to_use = base_img
            mask_to_use = base_mask
            
            # 2. 计算需要随机替换的区域
            if base_source == "T2":
                # 对于基于T2的生成，我们需要与T1比较来找到变化区域
                non_changed_mask = (mask_to_use == t1_mask) & (mask_to_use != 0)
                background_mask = (mask_to_use == 0)
                regions_to_randomize = non_changed_mask | background_mask
                
                # 确保不会替换整个图像
                if np.count_nonzero(regions_to_randomize) > 0.9 * mask_to_use.size:
                    # 如果替换区域太大，只替换背景和部分非变化区域
                    num_pixels_to_replace = int(0.5 * mask_to_use.size)
                    non_zero_indices = np.where((mask_to_use != 0) & (mask_to_use == t1_mask))
                    if len(non_zero_indices[0]) > 0:
                        # 随机选择部分非变化区域
                        num_to_select = min(num_pixels_to_replace - np.count_nonzero(background_mask), len(non_zero_indices[0]))
                        if num_to_select > 0:
                            selected_indices = np.random.choice(len(non_zero_indices[0]), num_to_select, replace=False)
                            selected_coords = (non_zero_indices[0][selected_indices], non_zero_indices[1][selected_indices])
                            regions_to_randomize = np.zeros_like(mask_to_use, dtype=bool)
                            regions_to_randomize[background_mask] = True
                            regions_to_randomize[selected_coords] = True
            else:
                # 对于基于T1的生成，保持原有逻辑
                non_changed_mask = (mask_to_use == t2_mask) & (mask_to_use != 0)
                background_mask = (mask_to_use == 0)
                regions_to_randomize = non_changed_mask | background_mask
            
            valid_geo_classes = [1, 2, 3, 4]
            modified_semantic = mask_to_use.copy()
            
            if np.any(regions_to_randomize):
                indices = np.where(regions_to_randomize)
                num_pixels = len(indices[0])
                random_class = np.random.choice(valid_geo_classes)
                modified_semantic[indices] = random_class
                
                print(f"   🎲 随机替换统计:")
                print(f"      - Non-Changed: {np.count_nonzero(non_changed_mask)} 像素")
                print(f"      - 背景: {np.count_nonzero(background_mask)} 像素")
                print(f"      - 实际替换: {num_pixels} 像素 ({num_pixels/mask_to_use.size*100:.1f}%)")
                print(f"      - 统一替换为类别: {random_class}")
            
            assert np.all(modified_semantic > 0), f"❌ 语义图中仍存在背景（0）！"
            print(f"   ✅ 验证通过：语义图类别 {np.unique(modified_semantic)}")
            
            # 3. 生成重绘 Mask
            inpaint_mask = (regions_to_randomize.astype(np.uint8) * 255)
            
            # 4. 生成 Clip Embeddings
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut,
                semantic_label_map=modified_semantic
            )
            
            # 5. 准备 Tensors
            mask_tensor = torch.from_numpy(inpaint_mask).float() / 255.0
            mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0).to(self.device)
            
            if t1_img.size != (w, h):
                t1_img = t1_img.resize((w, h), Image.LANCZOS)
            img_tensor = transforms.ToTensor()(t1_img).unsqueeze(0).to(self.device)
            
            # 6. Diffusion 生成
            generated_imgs = self.diffusion_pipeline(
                style_prompts=[''],
                category_texts=[''],
                image=img_tensor,
                negative_style_prompts=[" "],
                num_inference_steps=30,
                guidance_scale=10.0,
                controlnet_conditioning_scale=2.0,
                return_dict=False,
                output_type='np',
                clip_embeddings=clip_embeddings,
                mask=mask_tensor,
                mode="inpainting"
            )
            
            # 🔥 7. 保存到 img2（阶段 A 结果）
            log_data = {
                "stage": "Stage_A_Pseudo_Image",
                "original_source": base_source,
                "original_t1": t1_img_path,
                "randomization_stats": {
                    "non_changed_pixels": int(np.count_nonzero(non_changed_mask)),
                    "background_pixels": int(np.count_nonzero(background_mask)),
                    "unified_class": int(random_class)
                }
            }
            
            save_dataset_sample(
                save_dir=save_dir,
                base_name=versioned_base_name,
                img1_path=t1_img_path,
                img2_np=generated_imgs,
                img3_np=None,
                label1=t1_mask,
                label2=modified_semantic,
                label3=None,
                class_info=self.class_info,
                log_data=log_data,
                combined_masks=inpaint_mask
            )
            
            # 保存完整的版本对信息
            version_info = {
                "version": version,
                "base_source": base_source,
                "img1": os.path.join("img1", f"{base_name}.png"),
                "img2": os.path.join("img2", f"{versioned_base_name}.png"),
                "label1": os.path.join("label1", f"{base_name}.png"),
                "label2": os.path.join("label2", f"{versioned_base_name}.png")
            }
            
            version_pairs_dir = os.path.join(save_dir, "version_pairs")
            os.makedirs(version_pairs_dir, exist_ok=True)
            version_info_path = os.path.join(version_pairs_dir, f"{versioned_base_name}.json")
            with open(version_info_path, 'w') as f:
                json.dump(version_info, f, indent=4)
            
            print(f"   ✅ 伪图像已保存到 img2")
            print(f"   📋 版本对信息已保存: {versioned_base_name}.json")
            
        except Exception as e:
            print(f"❌ [阶段 A] 失败 {filename}: {e}")
            import traceback
            traceback.print_exc()


# ==========================================
# Phase 1: VLM 处理类（基于 img2）
# ==========================================
class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🤖 [Phase 1] 初始化 VLM Agent (GPU: {gpu_id})...")
        
        self.agent = VLMAgent(
            provider=config.get("vlm_provider", "qwen"),
            model=config.get("vlm_model", "qwen3-vl-flash")
        )

    def process(self, save_dir: str, base_name: str, temp_save_dir: str):
        """基于 img2 进行 VLM 分析"""
        try:
            # 🔥 从 img2 读取伪图像
            img2_path = os.path.join(save_dir, "img2", f"{base_name}.png")
            label2_path = os.path.join(save_dir, "label2", f"{base_name}.png")
            
            if not os.path.exists(img2_path) or not os.path.exists(label2_path):
                return
            
            json_save_path = os.path.join(temp_save_dir, f"{base_name}.json")
            mask_save_path = os.path.join(temp_save_dir, f"{base_name}_vlm_mask.png")
            
            if os.path.exists(json_save_path) and os.path.exists(mask_save_path):
                return

            print(f"🧠 [VLM] 分析 img2: {base_name}")

            pil_image = Image.open(img2_path).convert("RGB")
            original_img_np = np.array(pil_image)
            
            original_mask_pil = Image.open(label2_path)
            original_mask_np = np.array(original_mask_pil)
            
            current_dataset = 'SECOND'
            current_class_info = get_class_info_for_dataset(current_dataset)
            
            # VLM 分析
            target_classes, boxes, mask_array = self.agent.analyze(
                image_input=original_img_np,
                mask_input=original_mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset
            )

            transition_plan = self.agent.suggest_transition_plan(
                image_input=original_img_np,
                mask_input=original_mask_np,
                class_info=current_class_info,
                instruction=None,
                constraints="",
                dataset_name=current_dataset
            )

            mask_plan = self.agent.suggest_mask_plan(
                image_input=original_img_np,
                mask_input=original_mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset,
                restricted_classes=["building"]
            )

            # 保存结果
            if mask_array is not None:
                cv2.imwrite(mask_save_path, mask_array)
            else:
                cv2.imwrite(mask_save_path, np.zeros_like(original_mask_np))

            data_to_save = {
                "dataset": current_dataset,
                "target_classes": target_classes,
                "boxes": boxes,
                "transition_plan": transition_plan,
                "mask_plan": mask_plan,
                "base_img": img2_path,
                "base_sem": label2_path,
                "base_mode": "Stage_A_Output"
            }

            with open(json_save_path, 'w') as f:
                json.dump(data_to_save, f, indent=4)
            
            print(f"✅ [VLM] 完成: {base_name}")

        except Exception as e:
            print(f"❌ [VLM] 失败 {base_name}: {e}")
            import traceback
            traceback.print_exc()


# ==========================================
# Phase 2: T2 图像生成类（保存到 img3）
# ==========================================
class T2Generator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        
        print(f"🚀 [Phase 2] 初始化 T2 Generator (GPU: {gpu_id})...")

        print("🎨 Loading Flux...")
        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"],
            config["t2l_checkpoint"],
            device=self.device
        )

        print("🖌️ Loading Diffusion...")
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
        print(f"✅ [Phase 2] 模型加载完成")

    def process(self, temp_dir: str, base_name: str, save_dir: str, version: int = 1):
        """基于 img2 生成最终 T2 → 保存到 img3"""
        try:
            # 处理版本化的基础名称
            version_suffix = f"_v{version}" if version > 1 else ""
            versioned_base_name = f"{base_name}{version_suffix}"
            
            json_path = os.path.join(temp_dir, f"{versioned_base_name}.json")
            mask_path = os.path.join(temp_dir, f"{versioned_base_name}_vlm_mask.png")
            
            # 🔥 检查 img3 是否已生成
            expected_output = os.path.join(save_dir, "img3", f"{versioned_base_name}.png")
            if os.path.exists(expected_output):
                return
            
            if not os.path.exists(json_path):
                return

            with open(json_path, 'r') as f:
                vlm_data = json.load(f)

            img2_path = vlm_data["base_img"]
            label2_path = vlm_data["base_sem"]
            
            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data["target_classes"]
            transition_plan = vlm_data["transition_plan"]
            mask_plan = vlm_data["mask_plan"]

            vlm_generated_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            print(f"🎨 [Gen T2] 处理: {versioned_base_name} (版本{version})")
            
            # 读取版本对信息
            version_pairs_dir = os.path.join(save_dir, "version_pairs")
            version_info_path = os.path.join(version_pairs_dir, f"{versioned_base_name}.json")
            if os.path.exists(version_info_path):
                with open(version_info_path, 'r') as f:
                    version_info = json.load(f)
                print(f"   📋 版本信息: 基于{version_info['base_source']}生成")

            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            # 加载 label2
            label2_mask = np.array(Image.open(label2_path))
            
            h, w = vlm_generated_mask.shape
            if label2_mask.shape != (h, w):
                label2_mask = cv2.resize(label2_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            # Flux 生成布局
            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=label2_path,
                mask=vlm_generated_mask,
                dataset_name=current_dataset,
                target_class_names=target_classes,
                pipe=self.flux_pipeline,
                class_info=current_class_info_single,
                top_k=2
            )
            
            flux_semantic = t2l_result['decoded_semantic_map']
            
            # 合并语义图
            h, w = flux_semantic.shape
            if label2_mask.shape != (h, w):
                label2_mask = cv2.resize(label2_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            if vlm_generated_mask.shape != (h, w):
                vlm_generated_mask = cv2.resize(vlm_generated_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            merged_semantic = label2_mask.copy()
            vlm_indices = (vlm_generated_mask > 127)
            merged_semantic[vlm_indices] = flux_semantic[vlm_indices]

            # VLM Guided Style Transfer
            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer_V2(
                self=self.diffusion_pipeline,
                input_semantic=merged_semantic,
                input_mask=vlm_generated_mask,
                class_info=current_class_info_single,
                transition_plan=transition_plan,
                mask_plan=mask_plan,
                min_area=100
            )

            # 生成 Clip Embeddings
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut,
                semantic_label_map=modified_semantic
            )

            # 处理 Mask
            final_mask_tensor = None
            if final_mask_3d is not None:
                if isinstance(final_mask_3d, list):
                    final_mask_3d = np.array(final_mask_3d)
                final_mask_tensor = torch.from_numpy(final_mask_3d).float()
                if final_mask_tensor.max() > 1.0:
                    final_mask_tensor = final_mask_tensor / 255.0
                final_mask_tensor = final_mask_tensor.to(self.device)
                if final_mask_tensor.ndim == 2:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0).unsqueeze(0)
                elif final_mask_tensor.ndim == 3:
                    final_mask_tensor = final_mask_tensor.unsqueeze(0)

            # 最终生成
            pil_image = Image.open(img2_path).convert("RGB")
            w, h = modified_semantic.shape[-1], modified_semantic.shape[-2]
            if pil_image.size != (w, h):
                pil_image = pil_image.resize((w, h), Image.LANCZOS)

            tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0).to(self.device)

            images = self.diffusion_pipeline(
                style_prompts=[''],
                category_texts=[''],
                image=tensor_image,
                negative_style_prompts=[" "],
                num_inference_steps=30,
                guidance_scale=10.0,
                controlnet_conditioning_scale=2.0,
                return_dict=False,
                output_type='np',
                clip_embeddings=clip_embeddings,
                mask=final_mask_tensor,
                mode="inpainting"
            )

            # 🔥 保存到 img3（最终结果）
            # 读取 img1 和 label1
            img1_path = os.path.join(save_dir, "img1", f"{base_name}.png")
            label1_path = os.path.join(save_dir, "label1", f"{base_name}.png")
            label1 = np.array(Image.open(label1_path))
            
            # 读取 img2（已生成）
            img2 = np.array(Image.open(img2_path))
            
            log_data = {
                "stage": "Stage_B_Final_T2",
                "image_name": versioned_base_name,
                "dataset": current_dataset,
                "base_image": "img2",
                "generation_mode": "Two_Stage_Generation",
                "transition_plan": transition_plan
            }

            save_dataset_sample(
                save_dir=save_dir,
                base_name=versioned_base_name,
                img1_path=img1_path,
                img2_np=img2,
                img3_np=images,
                label1=label1,
                label2=label2_mask,
                label3=modified_semantic,
                class_info=current_class_info,
                log_data=log_data,
                combined_masks=final_mask_3d,
                mask_transition=mask_transition_3d,
                mask_style=mask_style_3d,
                flux_semantic=flux_semantic
            )
            
            print(f"✅ [Gen T2] 完成，已保存到 img3: {versioned_base_name}")

        except Exception as e:
            print(f"❌ [Gen T2] 失败 {base_name}: {e}")
            import traceback
            traceback.print_exc()


# ==========================================
# Worker Functions
# ==========================================

def pseudo_t1_worker(gpu_id, config, task_queue, save_dir):
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    try:
        generator = PseudoT1Generator(local_config)
        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception:
                break
            t1_img, t1_lab, t2_lab, version, base_source = task
            generator.process(t1_img, t1_lab, t2_lab, save_dir, version, base_source)
    except Exception as e:
        print(f"❌ Pseudo-T1 Worker {gpu_id} Crash: {e}")


def vlm_worker_process(gpu_id, config, task_queue, save_dir, temp_dir):
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    try:
        processor = VLMProcessor(local_config)
        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception:
                break
            base_name, version = task
            version_suffix = f"_v{version}" if version > 1 else ""
            versioned_base_name = f"{base_name}{version_suffix}"
            processor.process(save_dir, versioned_base_name, temp_dir)
    except Exception as e:
        print(f"❌ VLM Worker {gpu_id} Crash: {e}")


def gen_worker_process(gpu_id, config, task_queue, temp_dir, save_dir):
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    try:
        generator = T2Generator(local_config)
        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception:
                break
            base_name, version = task
            generator.process(temp_dir, base_name, save_dir, version)
    except Exception as e:
        print(f"❌ Gen Worker {gpu_id} Crash: {e}")


if __name__ == "__main__":
    # 配置
    DATA_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND_5%/train"
    T1_IMG_DIR = os.path.join(DATA_ROOT, "t1")
    T1_LAB_DIR = os.path.join(DATA_ROOT, "label1")
    T2_LAB_DIR = os.path.join(DATA_ROOT, "label2")

    SAVE_DIR = "/home/user/Gen/data_SECOND_100Version_5%"
    TEMP_DIR = "/home/user/Gen/Temp_VLM_Analysis"
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)

    BASE_CONFIG = {
        "model_path": "/home/user/datasets/local/HySCDG_Inpainting",
        "controltextnet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_controltextnet",
        "unet_path": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-22560-Controltextnet-third_unet",
        "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000",
        "vlm_provider": "qwen",
        "vlm_model": "qwen3-vl-flash"
    }

    PSEUDO_T1_GPU_MAP = {1:1}
    VLM_GPU_MAP = {7: 2, 6: 2, 5: 2}
    GEN_GPU_MAP = {1:1}

    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 扫描文件
    print("📂 扫描文件...")
    t1_img_files = sorted(glob.glob(os.path.join(T1_IMG_DIR, "*.png")))
    t1_lab_files = sorted(glob.glob(os.path.join(T1_LAB_DIR, "*.png")))
    t2_lab_files = sorted(glob.glob(os.path.join(T2_LAB_DIR, "*.png")))
    t2_img_files = sorted(glob.glob(os.path.join(DATA_ROOT, "t2", "*.png")))
    
    t1_img_dict = {os.path.basename(p): p for p in t1_img_files}
    t1_lab_dict = {os.path.basename(p): p for p in t1_lab_files}
    t2_lab_dict = {os.path.basename(p): p for p in t2_lab_files}
    t2_img_dict = {os.path.basename(p): p for p in t2_img_files}
    
    valid_triplets = []
    for name, t1_img_p in t1_img_dict.items():
        if name in t1_lab_dict and name in t2_lab_dict and name in t2_img_dict:
            valid_triplets.append((t1_img_p, t1_lab_dict[name], t2_lab_dict[name]))
    
    print(f"📊 找到 {len(valid_triplets)} 组有效数据")

    # ========== 阶段 A: 生成伪图像 → img2 ==========
    print(f"\n{'='*20} 阶段 A: 生成伪图像 → img2 {'='*20}")
    
    # 配置多版本参数
    NUM_VERSIONS = 100  # 每个图片生成4个不同版本
    VERSIONS_PER_SOURCE = 50  # 每个来源生成2个版本
    
    pseudo_queue = Queue()
    pseudo_count = 0
    
    for t1_img, t1_lab, t2_lab in valid_triplets:
        base_name = os.path.splitext(os.path.basename(t1_img))[0]
        
        # 检查是否已经生成了足够多的版本
        existing_versions = []
        for version in range(1, NUM_VERSIONS + 1):
            version_suffix = f"_v{version}" if version > 1 else ""
            expected_output = os.path.join(SAVE_DIR, "img2", f"{base_name}{version_suffix}.png")
            if os.path.exists(expected_output):
                existing_versions.append(version)
        
        # 为每个缺失的版本添加任务
        for version in range(1, NUM_VERSIONS + 1):
            if version not in existing_versions:
                # 版本1-2基于T1，版本3-4基于T2
                base_source = "T1" if version <= VERSIONS_PER_SOURCE else "T2"
                # 当基于T2生成时，传递T2图像路径
                img_to_use = t1_img
                if base_source == "T2":
                    t2_img_path = os.path.join(DATA_ROOT, "t2", os.path.basename(t1_img))
                    if os.path.exists(t2_img_path):
                        img_to_use = t2_img_path
                pseudo_queue.put((img_to_use, t1_lab, t2_lab, version, base_source))
                pseudo_count += 1
    
    print(f"📊 待生成伪图像 (共 {NUM_VERSIONS} 版本/图片): {pseudo_count}")
    print(f"   - 版本 1-{VERSIONS_PER_SOURCE}: 基于 T1")
    print(f"   - 版本 {VERSIONS_PER_SOURCE+1}-{NUM_VERSIONS}: 基于 T2")
    
    if pseudo_count > 0:
        procs = []
        for gpu_id, num_workers in PSEUDO_T1_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=pseudo_t1_worker, args=(gpu_id, BASE_CONFIG, pseudo_queue, SAVE_DIR))
                p.start()
                procs.append(p)
                time.sleep(1)
        for p in procs:
            p.join()
        print("✅ 阶段 A 完成")

    # ========== Phase 1: VLM 分析 img2 ==========
    print(f"\n{'='*20} Phase 1: VLM 分析 img2 {'='*20}")
    
    vlm_queue = Queue()
    vlm_count = 0
    
    for t1_img, _, _ in valid_triplets:
        base_name = os.path.splitext(os.path.basename(t1_img))[0]
        
        # 为每个版本生成独立的VLM分析
        for version in range(1, NUM_VERSIONS + 1):
            version_suffix = f"_v{version}" if version > 1 else ""
            img2_path = os.path.join(SAVE_DIR, "img2", f"{base_name}{version_suffix}.png")
            json_path = os.path.join(TEMP_DIR, f"{base_name}{version_suffix}.json")
            mask_path = os.path.join(TEMP_DIR, f"{base_name}{version_suffix}_vlm_mask.png")
            
            if os.path.exists(img2_path) and (not os.path.exists(json_path) or not os.path.exists(mask_path)):
                vlm_queue.put((base_name, version))
                vlm_count += 1
    
    print(f"📊 待 VLM 分析 (共 {NUM_VERSIONS} 版本/图片): {vlm_count}")
    
    if vlm_count > 0:
        procs = []
        for gpu_id, num_workers in VLM_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=vlm_worker_process, args=(gpu_id, BASE_CONFIG, vlm_queue, SAVE_DIR, TEMP_DIR))
                p.start()
                procs.append(p)
                time.sleep(1)
        for p in procs:
            p.join()
        print("✅ Phase 1 完成")

    # ========== Phase 2: 生成最终 T2 → img3 ==========
    print(f"\n{'='*20} Phase 2: 生成最终 T2 → img3 {'='*20}")
    
    
    gen_queue = Queue()
    gen_count = 0
    
    for t1_img, _, _ in valid_triplets:
        base_name = os.path.splitext(os.path.basename(t1_img))[0]
        
        # 为每个版本生成最终的T2
        for version in range(1, NUM_VERSIONS + 1):
            version_suffix = f"_v{version}" if version > 1 else ""
            expected_output = os.path.join(SAVE_DIR, "img3", f"{base_name}{version_suffix}.png")
            json_path = os.path.join(TEMP_DIR, f"{base_name}{version_suffix}.json")
            
            if os.path.exists(json_path) and not os.path.exists(expected_output):
                gen_queue.put((base_name, version))
                gen_count += 1
    
    print(f"📊 待生成 T2 (共 {NUM_VERSIONS} 版本/图片): {gen_count}")
    
    if gen_count > 0:
        procs = []
        for gpu_id, num_workers in GEN_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=gen_worker_process, args=(gpu_id, BASE_CONFIG, gen_queue, TEMP_DIR, SAVE_DIR))
                p.start()
                procs.append(p)
                time.sleep(10)
        for p in procs:
            p.join()
        print("✅ Phase 2 完成")
    
    print("\n🎉 全部流程完成！")

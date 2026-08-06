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
# 🔥 统一的保存函数 (保持不变)
# ==========================================
def save_dataset_sample(
    save_dir, base_name, img1_np, img2_np, img3_np, label1, label2, label3,
    class_info, log_data, combined_masks=None, mask_transition=None,
    mask_style=None, flux_semantic=None, ref_t2_np=None
):
    # --- 1. 定义目录结构 ---
    sub_dirs = {
        "img1":            os.path.join(save_dir, "img1"),
        "img2":            os.path.join(save_dir, "img2"),
        "img3":            os.path.join(save_dir, "img3"),
        "ref_target":      os.path.join(save_dir, "ref_target"),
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
        "version_pairs":   os.path.join(save_dir, "version_pairs")
    }
    for path in sub_dirs.values(): os.makedirs(path, exist_ok=True)

    # --- 2. 转换函数 ---
    def to_numpy_hwc(data):
        if data is None: return None
        if hasattr(data, 'cpu'): data = data.detach().cpu().numpy()
        if isinstance(data, list): data = np.array(data)
        if data.ndim == 4: data = data[0]
        if data.ndim == 3:
            c, h, w = data.shape
            if c in [1, 3] and h > 10 and w > 10: data = np.transpose(data, (1, 2, 0))
        if data.dtype in [np.float32, np.float64]:
            if data.max() <= 1.05: data = (data * 255).clip(0, 255)
            else: data = data.clip(0, 255)
        return data.astype(np.uint8)

    def to_numpy_hw(data):
        if data is None: return None
        if hasattr(data, 'cpu'): data = data.cpu().numpy()
        if isinstance(data, list): data = np.array(data)
        data = data.squeeze()
        return data.astype(np.uint8)

    def get_color_for_id(uid):
        if uid == 0: return (0, 0, 0)
        if class_info and uid in class_info:
            info = class_info[uid]
            if isinstance(info, dict) and 'color' in info: return tuple(info['color'])
        np.random.seed(int(uid) * 10)
        return tuple(np.random.randint(50, 255, 3).tolist())

    def simple_color_consistent(mask, h, w):
        if mask is None: return None
        if mask.ndim == 3 and mask.shape[2] == 3: return mask
        c_mask = np.zeros((h, w, 3), dtype=np.uint8)
        unique_ids = np.unique(mask)
        for uid in unique_ids:
            if uid == 0: continue
            color = get_color_for_id(uid)
            c_mask[mask == uid] = color
        return c_mask

    # --- 3. 保存逻辑 ---
    img1 = to_numpy_hwc(img1_np) 
    img2 = to_numpy_hwc(img2_np)
    img3 = to_numpy_hwc(img3_np)
    ref_t2 = to_numpy_hwc(ref_t2_np)
    lbl1 = to_numpy_hw(label1)
    lbl2 = to_numpy_hw(label2)
    lbl3 = to_numpy_hw(label3) if label3 is not None else lbl2
    h, w = lbl1.shape
    save_name = os.path.splitext(base_name)[0] + ".png"

    if img1 is not None: Image.fromarray(img1).save(os.path.join(sub_dirs["img1"], save_name))
    if img2 is not None: Image.fromarray(img2).save(os.path.join(sub_dirs["img2"], save_name))
    if img3 is not None: Image.fromarray(img3).save(os.path.join(sub_dirs["img3"], save_name))
    if ref_t2 is not None: Image.fromarray(ref_t2).save(os.path.join(sub_dirs["ref_target"], save_name))
    Image.fromarray(lbl1).save(os.path.join(sub_dirs["label1"], save_name))
    Image.fromarray(lbl2).save(os.path.join(sub_dirs["label2"], save_name))
    Image.fromarray(lbl3).save(os.path.join(sub_dirs["label3"], save_name))

    vis1 = simple_color_consistent(lbl1, h, w)
    vis2 = simple_color_consistent(lbl2, h, w)
    vis3 = simple_color_consistent(lbl3, h, w)
    if vis1 is not None: Image.fromarray(vis1).save(os.path.join(sub_dirs["label_rgb1"], save_name))
    if vis2 is not None: Image.fromarray(vis2).save(os.path.join(sub_dirs["label_rgb2"], save_name))
    if vis3 is not None: Image.fromarray(vis3).save(os.path.join(sub_dirs["label_rgb3"], save_name))

    change_1_2 = (lbl1 != lbl2).astype(np.uint8) * 255
    change_2_3 = (lbl2 != lbl3).astype(np.uint8) * 255
    change_1_3 = (lbl1 != lbl3).astype(np.uint8) * 255
    Image.fromarray(change_1_2).save(os.path.join(sub_dirs["change_1_2"], save_name))
    Image.fromarray(change_2_3).save(os.path.join(sub_dirs["change_2_3"], save_name))
    Image.fromarray(change_1_3).save(os.path.join(sub_dirs["change_1_3"], save_name))

    if flux_semantic is not None:
        fs = to_numpy_hw(flux_semantic)
        if fs.shape != (h, w): fs = cv2.resize(fs, (w, h), interpolation=cv2.INTER_NEAREST)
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
        if mc.shape != (h, w): mc = cv2.resize(mc, (w, h), interpolation=cv2.INTER_NEAREST)
        if mc.max() <= 1: mc = mc * 255
        Image.fromarray(mc.astype(np.uint8)).save(os.path.join(sub_dirs["mask_combined"], save_name))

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
# 阶段 A - 预处理 + 生成伪 T1
# ==========================================
class PseudoT1Generator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🎨 [Generator] 初始化 (GPU: {gpu_id})...")
        current_dataset = 'SECOND'
        self.class_info = get_class_info_for_dataset(current_dataset)
        self.non_building_classes = self._get_non_building_classes()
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

    def _get_non_building_classes(self):
        valid_ids = []
        for uid, info in self.class_info.items():
            if uid == 0: continue 
            name = info['name'].lower() if isinstance(info, dict) and 'name' in info else str(info).lower()
            if 'building' not in name and 'construction' not in name:
                valid_ids.append(uid)
        return valid_ids if valid_ids else [k for k in self.class_info.keys() if k != 0]

    def _fill_background_and_inpaint(self, img_pil, mask_np, size=(512, 512)):
        w, h = size
        if img_pil.size != (w, h): img_pil = img_pil.resize((w, h), Image.LANCZOS)
        if mask_np.shape != (h, w): mask_np = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
        
        modified_mask = mask_np.copy()
        background_indices = (modified_mask == 0)
        cls_id = -1
        
        if np.any(background_indices):
            random_class = np.random.choice(self.non_building_classes)
            modified_mask[background_indices] = random_class
            cls_id = random_class
        
        inpaint_mask = background_indices.astype(np.uint8) * 255
        
        if not np.any(background_indices):
            return np.array(img_pil).astype(np.float32) / 255.0, modified_mask, cls_id

        clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
        clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut,
            semantic_label_map=modified_mask
        )
        
        mask_tensor = torch.from_numpy(inpaint_mask).float() / 255.0
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0).to(self.device)
        img_tensor = transforms.ToTensor()(img_pil).unsqueeze(0).to(self.device)
        
        generated_imgs = self.diffusion_pipeline(
            style_prompts=[''], category_texts=[''], image=img_tensor,
            negative_style_prompts=[" "], num_inference_steps=30,
            guidance_scale=10.0, controlnet_conditioning_scale=2.0,
            return_dict=False, output_type='np', clip_embeddings=clip_embeddings,
            mask=mask_tensor, mode="inpainting"
        )
        return generated_imgs[0], modified_mask, cls_id

    def process(self, t1_img_path, t1_msk_path, t2_img_path, t2_msk_path, save_dir, version):
        try:
            filename = os.path.basename(t1_img_path)
            base_name = os.path.splitext(filename)[0]
            versioned_base_name = f"{base_name}_v{version}"
            
            t1_done = os.path.exists(os.path.join(save_dir, "img2", f"{versioned_base_name}_t1.png"))
            t2_done = os.path.exists(os.path.join(save_dir, "img2", f"{versioned_base_name}_t2.png"))
            
            if t1_done and t2_done: return
            
            print(f"🎲 [Pre-Process] 处理: {versioned_base_name}")
            t1_img_pil = Image.open(t1_img_path).convert("RGB")
            t1_mask_np = np.array(Image.open(t1_msk_path))
            t2_img_pil = Image.open(t2_img_path).convert("RGB")
            t2_mask_np = np.array(Image.open(t2_msk_path))
            
            if not t1_done:
                aug_t1_img, aug_t1_mask, cls_t1 = self._fill_background_and_inpaint(t1_img_pil, t1_mask_np)
                self._save_single_task(save_dir, f"{versioned_base_name}_t1", aug_t1_img, aug_t1_mask, t1_img_path, cls_t1, version)

            if not t2_done:
                aug_t2_img, aug_t2_mask, cls_t2 = self._fill_background_and_inpaint(t2_img_pil, t2_mask_np)
                self._save_single_task(save_dir, f"{versioned_base_name}_t2", aug_t2_img, aug_t2_mask, t2_img_path, cls_t2, version)
            
            print(f"   ✅ [Pre-Process] 完成: {versioned_base_name}")
        except Exception as e:
            print(f"❌ [Pre-Process] 失败 {filename}: {e}")

    def _save_single_task(self, save_dir, base_name, img_np, mask_np, source_path, fill_class, version):
        log_data = {"stage": "Stage_A", "source": source_path, "version": version, "fill_class": int(fill_class)}
        save_dataset_sample(save_dir, base_name, img1_np=img_np, img2_np=img_np, img3_np=None,
                            label1=mask_np, label2=mask_np, label3=None, class_info=self.class_info, log_data=log_data)

# ==========================================
# Phase 1: VLM Processor
# ==========================================
class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        # VLM 不需要 GPU ID，因为是 API 调用，但保持初始化一致性
        print(f"🤖 [VLM] 初始化 VLM Agent (API Mode)...")
        self.agent = VLMAgent_V2(provider=config.get("vlm_provider", "qwen"), model=config.get("vlm_model", "qwen3-vl-flash"))

    def process(self, save_dir: str, base_name: str, temp_save_dir: str):
        try:
            img2_path = os.path.join(save_dir, "img2", f"{base_name}.png")
            label2_path = os.path.join(save_dir, "label2", f"{base_name}.png")
            
            if not os.path.exists(img2_path) or not os.path.exists(label2_path): return
            
            json_save_path = os.path.join(temp_save_dir, f"{base_name}.json")
            mask_save_path = os.path.join(temp_save_dir, f"{base_name}_vlm_mask.png")
            
            if os.path.exists(json_save_path) and os.path.exists(mask_save_path): return

            print(f"🧠 [VLM] 分析: {base_name}")
            pil_image = Image.open(img2_path).convert("RGB")
            original_mask_pil = Image.open(label2_path)
            
            current_dataset = 'SECOND'
            current_class_info = get_class_info_for_dataset(current_dataset)
            
            target_classes, boxes, mask_array = self.agent.analyze(
                image_input=np.array(pil_image), mask_input=np.array(original_mask_pil),
                class_info=current_class_info, dataset_name=current_dataset
            )
            transition_plan = self.agent.suggest_transition_plan(
                image_input=np.array(pil_image), mask_input=np.array(original_mask_pil),
                class_info=current_class_info, instruction=None, constraints="", dataset_name=current_dataset
            )
            mask_plan = self.agent.suggest_mask_generation_plan(
                image_input=np.array(pil_image), mask_input=np.array(original_mask_pil),
                class_info=current_class_info, dataset_name=current_dataset, restricted_classes=["building"]
            )

            cv2.imwrite(mask_save_path, mask_array if mask_array is not None else np.zeros_like(np.array(original_mask_pil)))
            data_to_save = {
                "dataset": current_dataset, "target_classes": target_classes, "boxes": boxes,
                "transition_plan": transition_plan, "mask_plan": mask_plan,
                "base_img": img2_path, "base_sem": label2_path
            }
            with open(json_save_path, 'w') as f: json.dump(data_to_save, f, indent=4)
            print(f"✅ [VLM] 完成: {base_name}")
        except Exception as e:
            print(f"❌ [VLM] 失败 {base_name}: {e}")

# ==========================================
# Phase 2: T2 Generator
# ==========================================
class T2Generator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 [Gen] 初始化 T2 Generator (GPU: {gpu_id})...")
        self.flux_pipeline, _ = load_pipeline_with_lora(config["t2l_base_model"], config["t2l_checkpoint"], device=self.device)
        self.diffusion_pipeline = CustomDualEncoderInpaintPipeline.from_pretrained_custom(
            style_model_path=config["model_path"], unet_path=config["unet_path"],
            vae_path=os.path.join(config["model_path"], "vae"), scheduler_path=os.path.join(config["model_path"], "scheduler"),
            conditioning_channels=320, torch_dtype=torch.float32, controltextnet_path=config["controltextnet_path"], device=self.device
        )

    def process(self, temp_dir: str, base_name: str, save_dir: str):
        try:
            json_path = os.path.join(temp_dir, f"{base_name}.json")
            mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")
            expected_output = os.path.join(save_dir, "img3", f"{base_name}.png")
            
            if os.path.exists(expected_output): return
            if not os.path.exists(json_path): return

            with open(json_path, 'r') as f: vlm_data = json.load(f)
            
            img2_path = vlm_data["base_img"]
            label2_path = vlm_data["base_sem"]
            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data["target_classes"]
            transition_plan = vlm_data["transition_plan"]
            mask_plan = vlm_data["mask_plan"]

            vlm_generated_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            print(f"🎨 [Gen T2] 处理: {base_name}")
            
            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)
            label2_mask = np.array(Image.open(label2_path))
            h, w = vlm_generated_mask.shape
            if label2_mask.shape != (h, w): label2_mask = cv2.resize(label2_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=label2_path, mask=vlm_generated_mask, dataset_name=current_dataset,
                target_class_names=target_classes, pipe=self.flux_pipeline, class_info=current_class_info_single, top_k=2
            )
            flux_semantic = t2l_result['decoded_semantic_map']
            merged_semantic = label2_mask.copy()
            vlm_indices = (vlm_generated_mask > 127)
            merged_semantic[vlm_indices] = flux_semantic[vlm_indices]

            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)
            modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, _ = MaskgetPipeline.generate_vlm_guided_style_transfer_V2(
                self=self.diffusion_pipeline, input_semantic=merged_semantic, input_mask=vlm_generated_mask,
                class_info=current_class_info_single, transition_plan=transition_plan, mask_plan=mask_plan, min_area=100
            )

            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)
            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut, semantic_label_map=modified_semantic
            )
            
            final_mask_tensor = None
            if final_mask_3d is not None:
                if isinstance(final_mask_3d, list): final_mask_3d = np.array(final_mask_3d)
                final_mask_tensor = torch.from_numpy(final_mask_3d).float()
                if final_mask_tensor.max() > 1.0: final_mask_tensor = final_mask_tensor / 255.0
                final_mask_tensor = final_mask_tensor.to(self.device)
                if final_mask_tensor.ndim == 2: final_mask_tensor = final_mask_tensor.unsqueeze(0).unsqueeze(0)
                elif final_mask_tensor.ndim == 3: final_mask_tensor = final_mask_tensor.unsqueeze(0)

            pil_image = Image.open(img2_path).convert("RGB")
            w, h = modified_semantic.shape[-1], modified_semantic.shape[-2]
            if pil_image.size != (w, h): pil_image = pil_image.resize((w, h), Image.LANCZOS)
            tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0).to(self.device)

            images = self.diffusion_pipeline(
                style_prompts=[''], category_texts=[''], image=tensor_image, negative_style_prompts=[" "],
                num_inference_steps=30, guidance_scale=10.0, controlnet_conditioning_scale=2.0, return_dict=False,
                output_type='np', clip_embeddings=clip_embeddings, mask=final_mask_tensor, mode="inpainting"
            )

            img1_path = os.path.join(save_dir, "img1", f"{base_name}.png")
            label1_path = os.path.join(save_dir, "label1", f"{base_name}.png")
            img1 = np.array(Image.open(img1_path))
            label1 = np.array(Image.open(label1_path))
            img2 = np.array(Image.open(img2_path))
            
            log_data = {"stage": "Stage_B_Final_T2", "image_name": base_name, "dataset": current_dataset}
            save_dataset_sample(
                save_dir=save_dir, base_name=base_name, img1_np=img1, img2_np=img2, img3_np=images,
                label1=label1, label2=label2_mask, label3=modified_semantic, class_info=current_class_info,
                log_data=log_data, combined_masks=final_mask_3d, mask_transition=mask_transition_3d,
                mask_style=mask_style_3d, flux_semantic=flux_semantic
            )
            print(f"✅ [Gen T2] 完成: {base_name}")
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
            except Exception: break
            t1_img, t1_msk, t2_img, t2_msk, version = task
            generator.process(t1_img, t1_msk, t2_img, t2_msk, save_dir, version)
    except Exception as e: print(f"❌ Pseudo-T1 Worker {gpu_id} Crash: {e}")

# 🔥 🔥 🔥 核心修改：合并 VLM 和 Gen 的 Worker
def combined_vlm_gen_worker(gpu_id, config, task_queue, save_dir, temp_dir):
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id
    
    print(f"🔒 [Worker {gpu_id}] 正在启动... 准备锁定显卡...")
    
    try:
        # 1. 优先初始化生成模型 (T2Generator)
        # 这会加载 Flux 和 SD 模型到显存，确保显卡被占用，别人抢不走
        gen_generator = T2Generator(local_config)
        print(f"🔒 [Worker {gpu_id}] 生成模型加载完毕，显卡已锁定！")

        # 2. 初始化 VLM (API Client)
        vlm_processor = VLMProcessor(local_config)

        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception: 
                break
            
            task_name = task # e.g., "sample_v1_t1"
            
            # 检查最终结果是否存在
            expected_output = os.path.join(save_dir, "img3", f"{task_name}.png")
            if os.path.exists(expected_output):
                continue

            # Step A: VLM 分析 (显卡虽然空闲但被占显存)
            # VLM 结果会保存到 temp_dir
            vlm_processor.process(save_dir, task_name, temp_dir)

            # Step B: 生成 (使用已加载的模型)
            # Gen 读取 temp_dir 的 VLM 结果进行生成
            gen_generator.process(temp_dir, task_name, save_dir)

    except Exception as e:
        print(f"❌ Combined Worker {gpu_id} Crash: {e}")
        import traceback
        traceback.print_exc()

# ==========================================
# 🔥 MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    DATA_ROOT = "/home/user/KnowChange/Lab/Lab2/Change3D/datas/SECOND_5%/train"
    T1_IMG_DIR = os.path.join(DATA_ROOT, "t1")
    T1_LAB_DIR = os.path.join(DATA_ROOT, "label1")
    T2_IMG_DIR = os.path.join(DATA_ROOT, "t2")
    T2_LAB_DIR = os.path.join(DATA_ROOT, "label2")

    SAVE_DIR = "/home/user/Gen/data_SECOND_Augmented_100Version_5%"
    TEMP_DIR = "/home/user/Gen/data_SECOND_Augmented_100Version/Temp_VLM_Analysis_Augmented_5%"
    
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

    # GPU 分配
    # Stage A (Pseudo) 使用这些卡
    PSEUDO_T1_GPU_MAP = {0:2,2:2,3:2,7:2,4:2,5:2,6:2}
    
    # Stage B (VLM + Gen) 使用这些卡
    # 注意：这里我们使用 GEN_GPU_MAP 的配置，因为每个进程都会加载生成模型
    COMBINED_GPU_MAP = {0:2,3:2,2:2,7:2,4:2,5:2,6:2}

    try: multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError: pass

    # 扫描文件
    print("📂 扫描文件...")
    t1_img_files = sorted(glob.glob(os.path.join(T1_IMG_DIR, "*.png")))
    valid_pairs = []
    for t1_p in t1_img_files:
        name = os.path.basename(t1_p)
        t1_l = os.path.join(T1_LAB_DIR, name)
        t2_i = os.path.join(T2_IMG_DIR, name)
        t2_l = os.path.join(T2_LAB_DIR, name)
        if os.path.exists(t1_l) and os.path.exists(t2_i) and os.path.exists(t2_l):
            valid_pairs.append((t1_p, t1_l, t2_i, t2_l))
    print(f"📊 找到 {len(valid_pairs)} 组有效数据")

    # ========== 阶段 A: 预处理(Augment) + 生成伪图像 ==========
    print(f"\n{'='*20} 阶段 A: Augment & Pseudo Gen {'='*20}")
    NUM_VERSIONS = 20
    pseudo_queue = Queue()
    pseudo_count = 0
    
    for t1_img, t1_lab, t2_img, t2_lab in valid_pairs:
        base_name = os.path.splitext(os.path.basename(t1_img))[0]
        for version in range(1, NUM_VERSIONS + 1):
            versioned_base_name = f"{base_name}_v{version}"
            # 检查是否已经生成了 _t1 和 _t2
            t1_done = os.path.exists(os.path.join(SAVE_DIR, "img2", f"{versioned_base_name}_t1.png"))
            t2_done = os.path.exists(os.path.join(SAVE_DIR, "img2", f"{versioned_base_name}_t2.png"))
            
            if not (t1_done and t2_done):
                pseudo_queue.put((t1_img, t1_lab, t2_img, t2_lab, version))
                pseudo_count += 1
    
    print(f"📊 待处理 (共 {NUM_VERSIONS} 版本/图片): {pseudo_count}")
    
    if pseudo_count > 0:
        procs = []
        for gpu_id, num_workers in PSEUDO_T1_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(target=pseudo_t1_worker, args=(gpu_id, BASE_CONFIG, pseudo_queue, SAVE_DIR))
                p.start()
                procs.append(p)
                time.sleep(1)
        for p in procs: p.join()
        print("✅ 阶段 A 完成")

    # ========== 阶段 B: VLM 分析 + 最终生成 (合并) ==========
    print(f"\n{'='*20} 阶段 B: VLM & Final Gen (Combined) {'='*20}")
    combined_queue = Queue()
    combined_count = 0
    
    for t1_img, _, _, _ in valid_pairs:
        base_name = os.path.splitext(os.path.basename(t1_img))[0]
        for version in range(1, NUM_VERSIONS + 1):
            versioned_base_name = f"{base_name}_v{version}"
            
            # 分别处理 t1 和 t2
            for sub_task in ["t1", "t2"]:
                task_name = f"{versioned_base_name}_{sub_task}"
                
                # 检查输入是否存在 (Phase A output)
                img2_path = os.path.join(SAVE_DIR, "img2", f"{task_name}.png")
                
                # 检查最终输出是否存在 (Phase B output)
                final_output = os.path.join(SAVE_DIR, "img3", f"{task_name}.png")
                
                # 只有当 Input 存在 且 Output 不存在时才加入队列
                if os.path.exists(img2_path) and not os.path.exists(final_output):
                    combined_queue.put(task_name)
                    combined_count += 1
    
    print(f"📊 待处理任务 (VLM + Gen): {combined_count}")
    
    if combined_count > 0:
        procs = []
        for gpu_id, num_workers in COMBINED_GPU_MAP.items():
            for _ in range(num_workers):
                # 使用合并后的 Worker
                p = Process(target=combined_vlm_gen_worker, args=(gpu_id, BASE_CONFIG, combined_queue, SAVE_DIR, TEMP_DIR))
                p.start()
                procs.append(p)
                # 稍微间隔启动，避免瞬间挤爆 CPU/IO
                time.sleep(10) 
        for p in procs: p.join()
        print("✅ 阶段 B 完成")
    
    print("\n🎉 全部流程完成！")

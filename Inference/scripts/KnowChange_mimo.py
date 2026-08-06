import os
import sys
import glob
import json
import torch
import numpy as np
import cv2
import random
import torchvision.transforms as transforms
from PIL import Image
from typing import Dict
import multiprocessing
from multiprocessing import Process, Queue
import time

# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (
    CustomDualEncoderInpaintPipeline,
    MaskgetPipeline,
    run_t2l_inference_no_save,
    load_pipeline_with_lora,
    get_class_info_for_dataset
)

from utils import (
    convert_pipeline_class_info_to_t2l_format,
    dataset_type_get,
    save_dataset_sample
)

from vlm import VLMAgent_V2


# ============================================================
# Basic Validation / Clean Utilities
# ============================================================

FORBIDDEN_FALLBACK_KEYWORDS = [
    "building", "house", "structure", "construction", "roof",
    "road", "street", "highway", "pavement", "bridge", "track",
    "impervious", "parking", "railway", "runway",
    "playground", "swimming pool", "greenhouse"
]

BACKGROUND_FALLBACK_KEYWORDS = [
    "background", "unknown", "null", "void", "ignore", "unlabeled",
    "non-change", "no-damage", "unclassified"
]


def is_forbidden_class(name: str) -> bool:
    """
    判断类别是否应被排除。

    注意：
    这里不做主流程 fallback，只用于清洗 VLM 返回结果，
    避免建筑、道路、背景等类别进入自然地物变换。
    """
    if name is None:
        return True

    name_l = str(name).lower().strip()

    if any(k in name_l for k in BACKGROUND_FALLBACK_KEYWORDS):
        return True

    if any(k in name_l for k in FORBIDDEN_FALLBACK_KEYWORDS):
        return True

    return False


def normalize_class_info(class_info):
    """
    兼容多种 class_info 格式:
    1. {0: "background", 1: "building"}
    2. {"0": "background", "1": "building"}
    3. {0: {"name": "background"}}
    4. {"building": 1}
    5. [{"id": 0, "name": "background"}, ...]
    """
    id_to_name = {}
    name_to_id = {}

    if class_info is None:
        return id_to_name, name_to_id

    if isinstance(class_info, list):
        for idx, item in enumerate(class_info):
            if isinstance(item, dict):
                cid = item.get("id", item.get("label", idx))
                name = item.get("name", item.get("class_name", item.get("category", str(cid))))
            else:
                cid = idx
                name = str(item)

            try:
                cid = int(cid)
            except Exception:
                continue

            name = str(name)
            id_to_name[cid] = name
            name_to_id[name] = cid

        return id_to_name, name_to_id

    if isinstance(class_info, dict):
        for k, v in class_info.items():
            if isinstance(v, str):
                try:
                    cid = int(k)
                    name = v
                    id_to_name[cid] = name
                    name_to_id[name] = cid
                except Exception:
                    pass

            elif isinstance(v, dict):
                try:
                    cid = int(k)
                except Exception:
                    cid = v.get("id", v.get("label", None))

                name = v.get("name", v.get("class_name", v.get("category", None)))

                if cid is None or name is None:
                    continue

                try:
                    cid = int(cid)
                except Exception:
                    continue

                name = str(name)
                id_to_name[cid] = name
                name_to_id[name] = cid

            elif isinstance(v, int):
                name = str(k)
                cid = int(v)
                id_to_name[cid] = name
                name_to_id[name] = cid

    return id_to_name, name_to_id


def get_dataset_natural_classes(dataset_name: str):
    """
    数据集允许参与自然地物变化的类别。
    这里只作为 VLM 结果清洗约束，不做随机兜底。
    """
    dataset_map = {
        "openearthmap": [
            "bareland", "rangeland", "developed space", "road",
            "tree", "water", "agriculture land", "building"
        ],
        "flair": [
            "building", "pervious surface", "road", "bare soil", "water",
            "coniferous trees", "deciduous trees", "brushwood", "vineyard",
            "grass", "agricultural vegetation", "plowed land", "swimming pool",
            "snow", "cut", "mixed", "lignous", "greenhouse"
        ],
        "xbd": [
            "no-damage", "minor damage building", "major damage building",
            "destroyed building", "unclassified building"
        ],
        "second": [
            "non-change", "low vegetation", "non-vegetated ground surface",
            "tree", "water", "building", "playground"
        ]
    }

    key = dataset_name.lower() if dataset_name and dataset_name.lower() in dataset_map else "openearthmap"

    valid = [
        c for c in dataset_map[key]
        if not is_forbidden_class(c)
    ]

    return valid


def smart_match(raw_name, candidates):
    """
    对 VLM 返回类别进行温和匹配。
    不做随机替代，只做 exact / substring / difflib 近似匹配。
    """
    if raw_name is None:
        return None

    if not isinstance(candidates, list) or len(candidates) == 0:
        return None

    raw_norm = str(raw_name).lower().strip()

    for c in candidates:
        if str(c).lower() == raw_norm:
            return c

    for c in candidates:
        c_l = str(c).lower()
        if c_l in raw_norm or raw_norm in c_l:
            return c

    import difflib
    matches = difflib.get_close_matches(raw_norm, candidates, n=1, cutoff=0.5)

    return matches[0] if matches else None


def get_present_natural_classes_from_mask(mask_np, class_info, dataset_name):
    """
    从当前图片语义 mask 中提取真实存在的自然类别。
    """
    dataset_natural = get_dataset_natural_classes(dataset_name)
    id_to_name, _ = normalize_class_info(class_info)

    if mask_np is None:
        return dataset_natural

    if mask_np.ndim == 3:
        return dataset_natural

    if len(id_to_name) == 0:
        return dataset_natural

    present = []

    for uid in np.unique(mask_np):
        try:
            uid_int = int(uid)
        except Exception:
            continue

        if uid_int == 255:
            continue

        if uid_int not in id_to_name:
            continue

        name = id_to_name[uid_int]
        matched = smart_match(name, dataset_natural)

        if matched and not is_forbidden_class(matched):
            present.append(matched)

    seen = set()
    clean = []

    for c in present:
        if c not in seen:
            clean.append(c)
            seen.add(c)

    return clean


def clamp_ratio(value, low, high, default):
    try:
        value = float(value)
    except Exception:
        value = default

    return round(max(low, min(high, value)), 2)


def sanitize_transition_plan(plan, mask_np, class_info, dataset_name):
    """
    只清洗 VLM 返回的 transition_plan，不做 fallback。

    规则：
    - source 必须来自当前图片真实存在的自然类别；
    - target 必须来自当前数据集自然类别；
    - source 和 target 不能相同；
    - 禁止建筑、道路、背景类；
    - ratio 限制到 0.5 - 0.7。
    """
    if not isinstance(plan, list):
        return []

    present_classes = get_present_natural_classes_from_mask(mask_np, class_info, dataset_name)
    valid_targets = get_dataset_natural_classes(dataset_name)

    clean_plan = []

    for item in plan:
        if not isinstance(item, dict):
            continue

        src = item.get("source", "")
        tgt = item.get("target", "")
        ratio = item.get("ratio", 0.6)

        clean_src = smart_match(src, present_classes)
        clean_tgt = smart_match(tgt, valid_targets)

        if clean_src is None or clean_tgt is None:
            continue

        if clean_src == clean_tgt:
            continue

        if is_forbidden_class(clean_src) or is_forbidden_class(clean_tgt):
            continue

        clean_plan.append({
            "source": clean_src,
            "target": clean_tgt,
            "ratio": clamp_ratio(ratio, 0.5, 0.7, 0.6)
        })

    return clean_plan


def sanitize_mask_plan(plan, mask_np, class_info, dataset_name):
    """
    只清洗 VLM 返回的 mask_plan，不做 fallback。

    规则：
    - category 必须来自当前图片真实存在的自然类别；
    - 禁止建筑、道路、背景类；
    - ratio 限制到 0.3 - 0.95。
    """
    if not isinstance(plan, list):
        return []

    present_classes = get_present_natural_classes_from_mask(mask_np, class_info, dataset_name)

    clean_plan = []

    for item in plan:
        if not isinstance(item, dict):
            continue

        cat = item.get("category", "")
        ratio = item.get("ratio", 0.8)

        clean_cat = smart_match(cat, present_classes)

        if clean_cat is None:
            continue

        if is_forbidden_class(clean_cat):
            continue

        clean_plan.append({
            "category": clean_cat,
            "ratio": clamp_ratio(ratio, 0.3, 0.95, 0.8)
        })

    return clean_plan


def is_temp_file_valid(json_path, vlm_mask_path):
    """
    快速判断 Temp 是否有效。

    有效条件：
    - JSON 存在；
    - VLM mask 存在；
    - transition_plan 或 mask_plan 至少一个非空；
    - target_classes 非空；
    - original_img_path / original_msk_path 存在；
    - mask 可读且非空。
    """
    if not os.path.exists(json_path):
        return False

    if not os.path.exists(vlm_mask_path):
        return False

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        transition_plan = data.get("transition_plan", [])
        mask_plan = data.get("mask_plan", [])
        target_classes = data.get("target_classes", [])

        if not isinstance(transition_plan, list):
            return False

        if not isinstance(mask_plan, list):
            return False

        if len(transition_plan) == 0 and len(mask_plan) == 0:
            return False

        if not isinstance(target_classes, list) or len(target_classes) == 0:
            return False

        if not data.get("original_img_path", None):
            return False

        if not data.get("original_msk_path", None):
            return False

        m = cv2.imread(vlm_mask_path, cv2.IMREAD_GRAYSCALE)

        if m is None:
            return False

        if m.sum() == 0:
            return False

        return True

    except Exception:
        return False


# ==========================================
# Phase 1: VLM 处理类
# ==========================================

class VLMProcessor:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")

        print(f"🤖 [Phase 1] 初始化 VLM Agent (Device: {self.device})...")

        self.agent = VLMAgent_V2(
            provider=config.get("vlm_provider", "qwen"),
            model=config.get("vlm_model", "qwen3-vl-flash")
        )

    def process(self, img_path: str, msk_path: str, temp_save_dir: str, instruction: str = None):
        try:
            filename = os.path.basename(img_path)
            base_name = os.path.splitext(filename)[0]

            json_save_path = os.path.join(temp_save_dir, f"{base_name}.json")
            mask_save_path = os.path.join(temp_save_dir, f"{base_name}_vlm_mask.png")

            # Temp 有效就直接跳过，不重写、不修复
            if is_temp_file_valid(json_save_path, mask_save_path):
                print(f"✅ [VLM] Temp 已有效，跳过: {filename}")
                return

            print(f"🧠 [VLM] 正在分析: {filename}")

            pil_image = Image.open(img_path).convert("RGB")
            original_img_np = np.array(pil_image)

            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)

            current_dataset = dataset_type_get(img_path)
            current_class_info = get_class_info_for_dataset(current_dataset)

            present_classes = get_present_natural_classes_from_mask(
                original_mask_np,
                current_class_info,
                current_dataset
            )

            target_classes, boxes, mask_array = self.agent.analyze(
                image_input=original_img_np,
                mask_input=original_mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset,
                base_name=base_name
            )

            transition_plan = self.agent.suggest_transition_plan(
                image_input=original_img_np,
                existing_classes=present_classes,
                mask_input=original_mask_np,
                class_info=current_class_info,
                instruction=instruction,
                constraints="",
                dataset_name=current_dataset,
                base_name=base_name
            )

            mask_plan = self.agent.suggest_mask_generation_plan(
                image_input=original_img_np,
                existing_classes=present_classes,
                mask_input=original_mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset,
                restricted_classes=["building"],
                base_name=base_name
            )

            # 只清洗 VLM 输出，不做任何随机 fallback
            transition_plan = sanitize_transition_plan(
                transition_plan,
                original_mask_np,
                current_class_info,
                current_dataset
            )

            mask_plan = sanitize_mask_plan(
                mask_plan,
                original_mask_np,
                current_class_info,
                current_dataset
            )

            if len(transition_plan) == 0 and len(mask_plan) == 0:
                print(f"⚠️ [VLM] {base_name}: VLM 未返回有效 transition_plan/mask_plan，不保存 Temp。")
                return

            # target_classes 只从 VLM 和有效 plan 中整理，不随机生成
            clean_target_classes = []

            for item in transition_plan:
                tgt = item.get("target", "")
                if tgt and tgt not in clean_target_classes:
                    clean_target_classes.append(tgt)

            if isinstance(target_classes, list):
                valid_targets = get_dataset_natural_classes(current_dataset)

                for c in target_classes:
                    matched = smart_match(c, valid_targets)

                    if matched and matched not in clean_target_classes:
                        clean_target_classes.append(matched)

            if len(clean_target_classes) == 0:
                for item in mask_plan:
                    cat = item.get("category", "")
                    if cat and cat not in clean_target_classes:
                        clean_target_classes.append(cat)

            if len(clean_target_classes) == 0:
                print(f"⚠️ [VLM] {base_name}: target_classes 为空，不保存 Temp。")
                return

            target_classes = clean_target_classes

            # mask 必须来自 VLM 真实输出，不构造 fallback mask
            if mask_array is None:
                print(f"⚠️ [VLM] {base_name}: VLM mask 为 None，不保存 Temp。")
                return

            mask_array = np.array(mask_array)

            if mask_array.ndim == 3:
                mask_array = cv2.cvtColor(mask_array, cv2.COLOR_RGB2GRAY)

            if mask_array.sum() == 0:
                print(f"⚠️ [VLM] {base_name}: VLM mask 为空，不保存 Temp。")
                return

            mask_array = mask_array.astype(np.uint8)

            data_to_save = {
                "dataset": current_dataset,
                "target_classes": target_classes,
                "boxes": boxes,
                "transition_plan": transition_plan,
                "mask_plan": mask_plan,
                "original_img_path": img_path,
                "original_msk_path": msk_path
            }

            # 所有检查通过后再写文件，避免半成品 Temp
            cv2.imwrite(mask_save_path, mask_array)

            with open(json_save_path, "w", encoding="utf-8") as f:
                json.dump(data_to_save, f, indent=4, ensure_ascii=False)

            print(f"✅ [VLM] 分析完成并保存: {filename}")

        except Exception as e:
            print(f"❌ [VLM] 处理失败 {img_path}: {e}")
            import traceback
            traceback.print_exc()
            print(f"⚠️ [VLM] 本次失败，不创建 fallback Temp，后续可重新请求 VLM。")


# ==========================================
# Phase 2: 图像生成类
# ==========================================

class ImageGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")

        print(f"🚀 [Phase 2] 初始化 Generator (Device: {self.device})...")

        print("🎨 Loading Flux T2L Model...")

        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"],
            config["t2l_checkpoint"],
            device=self.device
        )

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

        print("✅ 生成模型加载完成！")

    def process(self, temp_dir: str, base_name: str, save_dir: str):
        try:
            json_path = os.path.join(temp_dir, f"{base_name}.json")
            mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")

            # 生成前只检查，不修复、不重写
            if not is_temp_file_valid(json_path, mask_path):
                print(f"⚠️ [Gen] {base_name}: Temp 无效，不生成。")
                return

            with open(json_path, "r", encoding="utf-8") as f:
                vlm_data = json.load(f)

            img_path = vlm_data.get("original_img_path", None)
            msk_path = vlm_data.get("original_msk_path", None)

            if img_path is None or msk_path is None:
                print(f"⚠️ [Gen] JSON 缺少 original_img_path/original_msk_path: {base_name}, 跳过。")
                return

            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data.get("target_classes", [])
            transition_plan = vlm_data.get("transition_plan", [])
            mask_plan = vlm_data.get("mask_plan", [])

            if len(target_classes) == 0:
                print(f"⚠️ [Gen] {base_name}: target_classes 为空，跳过。")
                return

            if len(transition_plan) == 0 and len(mask_plan) == 0:
                print(f"⚠️ [Gen] {base_name}: transition_plan 和 mask_plan 都为空，跳过。")
                return

            vlm_generated_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            # mask 缺失或为空直接跳过，不现场重建
            if vlm_generated_mask is None or vlm_generated_mask.sum() == 0:
                print(f"⚠️ [Gen] {base_name}: VLM mask 缺失或为空，不生成。")
                return

            filename = os.path.basename(img_path)
            print(f"🎨 [Gen] 正在生成: {filename}")

            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)

            # 1. T2L 布局生成
            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=msk_path,
                mask=vlm_generated_mask,
                dataset_name=current_dataset,
                target_class_names=target_classes,
                pipe=self.flux_pipeline,
                class_info=current_class_info_single
            )

            t2l_mask = t2l_result["mask"]
            t2l_semantic = t2l_result["decoded_semantic_map"]

            # 2. VLM Guided 语义修改与遮罩合并
            self.diffusion_pipeline.class_info = current_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=current_class_info)

            modified_semantic, final_mask_3d, mask_transition_3d, mask_style_3d, action_infos = (
                MaskgetPipeline.generate_vlm_guided_style_transfer_V2(
                    self=self.diffusion_pipeline,
                    input_semantic=t2l_semantic,
                    input_mask=t2l_mask,
                    class_info=current_class_info_single,
                    transition_plan=transition_plan,
                    mask_plan=mask_plan,
                    min_area=100
                )
            )

            # 3. 生成 Diffusion 条件
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)

            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut,
                semantic_label_map=modified_semantic
            )

            final_mask_tensor = None

            if final_mask_3d is not None:
                if isinstance(final_mask_3d, list):
                    final_mask_3d = np.array(final_mask_3d)

                final_mask_tensor = torch.from_numpy(final_mask_3d).to(self.device)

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
                style_prompts=[""],
                category_texts=[""],
                image=tensor_image,
                negative_style_prompts=[" "],
                num_inference_steps=30,
                guidance_scale=10.0,
                controlnet_conditioning_scale=2.0,
                return_dict=False,
                output_type="np",
                clip_embeddings=clip_embeddings,
                mask=final_mask_tensor,
                mode="inpainting"
            )

            # 4. 保存结果
            log_data = {
                "image_name": filename,
                "dataset": current_dataset,
                "vlm_target_classes": target_classes,
                "vlm_transition_plan": transition_plan,
                "vlm_mask_plan": mask_plan,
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
                combined_masks=final_mask_3d,
                class_info=current_class_info,
                log_data=log_data,
                mask_transition=mask_transition_3d,
                mask_style=mask_style_3d
            )

            print(f"✅ [Gen] 生成完成: {filename}")

        except Exception as e:
            print(f"❌ [Gen] 处理失败 {base_name}: {e}")
            import traceback
            traceback.print_exc()


# ==========================================
# Pipeline Worker: 单 worker 内部逐图 VLM -> Gen
# ==========================================

def pipeline_worker_process(worker_id, gpu_id, config, task_queue, temp_dir, save_dir):
    """
    多卡逐图完整流水线 Worker。

    每个 worker：
    - 只初始化一次 VLMProcessor；
    - 只初始化一次 ImageGenerator；
    - 每次从队列取一张图；
    - 单张图完整执行 VLM -> Gen；
    - 完成后再取下一张。
    """
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id

    try:
        print(f"🚀 [Worker {worker_id}] 启动，绑定 GPU {gpu_id}")

        # 每个 worker 只加载一次 VLM Agent
        vlm_processor = VLMProcessor(local_config)

        # 每个 worker 只加载一次 Flux + Inpainting
        image_generator = ImageGenerator(local_config)

        print(f"✅ [Worker {worker_id}] 模型加载完成，开始处理任务。")

        while True:
            try:
                task = task_queue.get(timeout=5)
            except Exception:
                print(f"✅ [Worker {worker_id}] 队列已空，退出。")
                break

            img_path, msk_path = task

            filename = os.path.basename(img_path)
            base_name = os.path.splitext(filename)[0]

            json_path = os.path.join(temp_dir, f"{base_name}.json")
            mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")
            expected_output = os.path.join(save_dir, "img2", base_name + ".png")

            print(f"\n{'=' * 20} [Worker {worker_id} | GPU {gpu_id}] 开始处理 {base_name} {'=' * 20}")

            # ------------------------------------------------
            # 0. 输出已存在，跳过整图流程
            # ------------------------------------------------
            if os.path.exists(expected_output):
                print(f"✅ [Worker {worker_id}] 输出已存在，跳过: {expected_output}")
                continue

            # ------------------------------------------------
            # 1. VLM 阶段
            # ------------------------------------------------
            if is_temp_file_valid(json_path, mask_path):
                print(f"✅ [Worker {worker_id}] Temp 已有效，跳过 GLM 请求: {base_name}")
            else:
                print(f"🧠 [Worker {worker_id}] 开始 GLM VLM 分析: {base_name}")

                vlm_processor.process(
                    img_path=img_path,
                    msk_path=msk_path,
                    temp_save_dir=temp_dir
                )

            # ------------------------------------------------
            # 2. VLM 后检查 Temp
            # ------------------------------------------------
            if not is_temp_file_valid(json_path, mask_path):
                print(f"❌ [Worker {worker_id}] {base_name}: GLM 后 Temp 仍无效，跳过生成。")
                continue

            # ------------------------------------------------
            # 3. 生成阶段
            # ------------------------------------------------
            print(f"🎨 [Worker {worker_id}] 开始生成: {base_name}")

            image_generator.process(
                temp_dir=temp_dir,
                base_name=base_name,
                save_dir=save_dir
            )

            # ------------------------------------------------
            # 4. 检查输出
            # ------------------------------------------------
            if os.path.exists(expected_output):
                print(f"✅ [Worker {worker_id}] 完成: {base_name}")
            else:
                print(f"⚠️ [Worker {worker_id}] {base_name}: 生成后未检测到输出文件。")

            # ------------------------------------------------
            # 5. 清缓存，不卸载模型
            # ------------------------------------------------
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    except Exception as e:
        print(f"❌ [Worker {worker_id}] Crash on GPU {gpu_id}: {e}")
        import traceback
        traceback.print_exc()


# ==========================================
# Main: GLM 多卡逐图完整流水线
# ==========================================

if __name__ == "__main__":

    BASE_CONFIG = {
        "model_path": "/home/data03/pc/qyy/Code/HySCDG/HySCDG_Inpainting",
        "controltextnet_path": "/home/data03/pc/qyy/Code/Pretrain_model/KnowChange_ControlNet_Text",
        "unet_path": "/home/data03/pc/qyy/Code/Pretrain_model/KnowChange_SD",
        "t2l_base_model": "/home/data03/pc/qyy/model/FLUX.1-Fill-dev/AI-ModelScope/FLUX___1-Fill-dev",
        "t2l_checkpoint": "/home/data03/pc/qyy/Code/Pretrain_model/M2I_Flux_lora",

        # GLM 配置
        "vlm_provider": "mimo",
        "vlm_model": "mimo-v2-flash"
    }

    IMG_DIR = "/home/data03/pc/qyy/dataset/KnowChange_BCD_SEC_HR/dataset_Gen_Final_SEC/img1"
    ANN_DIR = "/home/data03/pc/qyy/dataset/KnowChange_BCD_SEC_HR/dataset_Gen_Final_SEC/label1"

    # GLM 输出目录
    SAVE_DIR = "/home/data03/pc/qyy/Code/mimo_data"

    # GLM Temp 目录
    TEMP_DIR = "/home/data03/pc/qyy/Code/mimo_Temp"
    os.makedirs(TEMP_DIR, exist_ok=True)

    # ========================================================
    # 多卡逐图完整流水线 GPU 分配
    # ========================================================
    # 含义：
    #   {GPU_ID: worker数量}
    #
    # 建议每张 GPU 先放 1 个 worker。
    # 因为每个 worker 都会加载完整 Flux + Inpainting。
    # 如果同一张 GPU 开多个 worker，显存可能不够。
    PIPELINE_GPU_MAP = {
        0: 1,
        1: 1,
        2: 1,
        5: 1,
        4: 1,
    }

    MAX_DATASET_SIZE = 11000

    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    # ========================================================
    # 1. 扫描文件
    # ========================================================
    print("📂 扫描文件...")

    img_files = sorted(
        glob.glob(os.path.join(IMG_DIR, "*.tif")) +
        glob.glob(os.path.join(IMG_DIR, "*.png"))
    )

    msk_files = sorted(
        glob.glob(os.path.join(ANN_DIR, "*.tif")) +
        glob.glob(os.path.join(ANN_DIR, "*.png"))
    )

    assert len(img_files) == len(msk_files), "图片和标签数量不一致！"

    all_pairs = list(zip(img_files, msk_files))

    # ========================================================
    # 2. 随机抽取最多 MAX_DATASET_SIZE 张
    # ========================================================
    if len(all_pairs) > MAX_DATASET_SIZE:
        print(f"✂️ 检测到文件总数 ({len(all_pairs)}) 超过上限 {MAX_DATASET_SIZE}")
        print("   -> 正在随机抽取...")

        random.seed(42)
        random.shuffle(all_pairs)

        all_pairs = all_pairs[:MAX_DATASET_SIZE]

        print(f"✅ 已随机抽取并截断列表，当前任务数: {len(all_pairs)}")
    else:
        print(f"✅ 文件数量 ({len(all_pairs)}) 未超过上限，全部处理。")

    # ========================================================
    # 3. 构建任务队列
    # ========================================================
    print(f"\n{'=' * 20} 构建多卡逐图任务队列 {'=' * 20}")

    task_queue = Queue()
    total_count = len(all_pairs)
    enqueue_count = 0
    skip_existing_count = 0

    for img_p, msk_p in all_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        expected_output = os.path.join(SAVE_DIR, "img2", base_name + ".png")

        # 输出已存在则不入队
        if os.path.exists(expected_output):
            skip_existing_count += 1
            continue

        # 没有输出的都入队：
        # - Temp 有效：worker 内会跳过 VLM，直接生成；
        # - Temp 无效：worker 内会先请求 GLM，再生成。
        task_queue.put((img_p, msk_p))
        enqueue_count += 1

    print("📊 队列统计:")
    print(f"   总样本数             : {total_count}")
    print(f"   输出已存在跳过       : {skip_existing_count}")
    print(f"   本次入队任务数       : {enqueue_count}")

    if enqueue_count == 0:
        print("🎉 所有任务均已完成，无需启动 worker。")
        sys.exit(0)

    # ========================================================
    # 4. 启动多卡 Pipeline Workers
    # ========================================================
    print(f"\n{'=' * 20} 启动 GLM 多卡逐图完整流水线 {'=' * 20}")

    procs = []
    worker_id = 0

    for gpu_id, num_workers in PIPELINE_GPU_MAP.items():
        for _ in range(num_workers):
            p = Process(
                target=pipeline_worker_process,
                args=(
                    worker_id,
                    gpu_id,
                    BASE_CONFIG,
                    task_queue,
                    TEMP_DIR,
                    SAVE_DIR
                )
            )

            p.start()
            procs.append(p)

            print(f"🚀 已启动 Worker {worker_id} on GPU {gpu_id}")

            worker_id += 1

            # 避免多个进程同时加载模型造成瞬时 IO / 显存冲击
            time.sleep(3)

    for p in procs:
        p.join()

    # ========================================================
    # 5. 最终统计
    # ========================================================
    print(f"\n{'=' * 24} GLM 多卡逐图流水线结束 {'=' * 24}")

    final_done = 0
    final_missing = 0
    final_valid_temp_but_missing_output = 0
    final_invalid_temp = 0

    for img_p, _ in all_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]

        expected_output = os.path.join(SAVE_DIR, "img2", base_name + ".png")
        json_path = os.path.join(TEMP_DIR, f"{base_name}.json")
        mask_path = os.path.join(TEMP_DIR, f"{base_name}_vlm_mask.png")

        if os.path.exists(expected_output):
            final_done += 1
        else:
            final_missing += 1

            if is_temp_file_valid(json_path, mask_path):
                final_valid_temp_but_missing_output += 1
            else:
                final_invalid_temp += 1

    print("📦 最终统计:")
    print(f"   总样本数                    : {total_count}")
    print(f"   已完成生成                  : {final_done}")
    print(f"   未完成生成                  : {final_missing}")
    print(f"   未完成但 Temp 有效           : {final_valid_temp_but_missing_output}")
    print(f"   未完成且 Temp 无效           : {final_invalid_temp}")
    print(f"   本次启动 worker 数           : {worker_id}")

    if final_done == total_count:
        print("🎉 全部图片处理完成。")
    else:
        print("⚠️ 部分图片未完成，请查看 worker 日志定位是 GLM、Temp 还是 Gen 阶段的问题。")

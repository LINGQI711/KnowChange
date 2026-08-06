import os
import sys
import glob
import json
import torch
import numpy as np
import cv2
import random
import shutil
import hashlib
import torchvision.transforms as transforms
from PIL import Image
from typing import Union, Dict, List, Optional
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
    save_dataset_sample,
    random_drop_classes
)

from vlm import VLMAgent_V2


# ============================================================
# Fallback / Repair Utilities
# 用于修复 VLM 失败、Temp 缺失、plan 为空等问题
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


def stable_seed_from_name(name: str, extra: str = "") -> int:
    key = f"{name}_{extra}".encode("utf-8")
    return int(hashlib.md5(key).hexdigest()[:8], 16)


def is_forbidden_fallback_class(name: str) -> bool:
    if name is None:
        return True

    name_l = str(name).lower().strip()

    if any(k in name_l for k in BACKGROUND_FALLBACK_KEYWORDS):
        return True

    if any(k in name_l for k in FORBIDDEN_FALLBACK_KEYWORDS):
        return True

    return False


def normalize_class_info_for_fallback(class_info):
    """
    尽量兼容不同格式的 class_info。

    支持:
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

            # {0: "tree"} 或 {"0": "tree"}
            if isinstance(v, str):
                try:
                    cid = int(k)
                    name = v
                    id_to_name[cid] = name
                    name_to_id[name] = cid
                except Exception:
                    pass

            # {0: {"name": "tree"}}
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

            # {"tree": 4}
            elif isinstance(v, int):
                name = str(k)
                cid = int(v)
                id_to_name[cid] = name
                name_to_id[name] = cid

    return id_to_name, name_to_id


def get_dataset_natural_classes(dataset_name: str):
    """
    数据集类别定义。
    与 VLMAgent_V2 里的 self.datasets 保持一致。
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

    return [
        c for c in dataset_map[key]
        if not is_forbidden_fallback_class(c)
    ]


def smart_match_fallback(raw_name, candidates):
    if raw_name is None:
        return None

    raw_norm = str(raw_name).lower().strip()

    for c in candidates:
        if c.lower() == raw_norm:
            return c

    for c in candidates:
        if c.lower() in raw_norm or raw_norm in c.lower():
            return c

    import difflib
    matches = difflib.get_close_matches(raw_norm, candidates, n=1, cutoff=0.5)
    return matches[0] if matches else None


def get_present_natural_classes_from_mask(mask_np, class_info, dataset_name):
    """
    从当前图片的语义 mask 中提取真实出现的自然类别。
    fallback plan 的 source/category 会优先来自这里。
    """
    dataset_natural = get_dataset_natural_classes(dataset_name)
    id_to_name, name_to_id = normalize_class_info_for_fallback(class_info)

    if mask_np is None:
        return dataset_natural

    if mask_np.ndim == 3:
        # RGB mask 无法稳定解析类别 id，退化为数据集自然类别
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
        matched = smart_match_fallback(name, dataset_natural)

        if matched and not is_forbidden_fallback_class(matched):
            present.append(matched)

    # 去重，保持顺序
    seen = set()
    clean = []
    for c in present:
        if c not in seen:
            clean.append(c)
            seen.add(c)

    if len(clean) == 0:
        return dataset_natural

    return clean


def clamp_ratio(value, low, high, default):
    try:
        value = float(value)
    except Exception:
        value = default

    return round(max(low, min(high, value)), 2)


def sanitize_transition_plan(plan, mask_np, class_info, dataset_name):
    """
    清洗已有 transition_plan：
    - source 必须来自当前图片实际出现的自然类别；
    - target 必须是当前数据集自然类别；
    - source != target；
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

        clean_src = smart_match_fallback(src, present_classes)
        clean_tgt = smart_match_fallback(tgt, valid_targets)

        if clean_src is None or clean_tgt is None:
            continue

        if clean_src == clean_tgt:
            continue

        if is_forbidden_fallback_class(clean_src) or is_forbidden_fallback_class(clean_tgt):
            continue

        clean_plan.append({
            "source": clean_src,
            "target": clean_tgt,
            "ratio": clamp_ratio(ratio, 0.5, 0.7, 0.6)
        })

    return clean_plan


def sanitize_mask_plan(plan, mask_np, class_info, dataset_name):
    """
    清洗已有 mask_plan：
    - category 必须来自当前图片实际出现的自然类别；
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

        clean_cat = smart_match_fallback(cat, present_classes)

        if clean_cat is None:
            continue

        if is_forbidden_fallback_class(clean_cat):
            continue

        clean_plan.append({
            "category": clean_cat,
            "ratio": clamp_ratio(ratio, 0.3, 0.95, 0.8)
        })

    return clean_plan


def generate_fallback_transition_plan(mask_np, class_info, dataset_name, base_name, min_num=2, max_num=4):
    """
    随机生成 transition_plan。
    source 严格优先来自当前图中真实存在的自然类别。
    """
    rng = random.Random(stable_seed_from_name(base_name, "transition"))

    present_classes = get_present_natural_classes_from_mask(mask_np, class_info, dataset_name)
    valid_targets = get_dataset_natural_classes(dataset_name)

    present_classes = [
        c for c in present_classes
        if c in valid_targets and not is_forbidden_fallback_class(c)
    ]

    valid_targets = [
        c for c in valid_targets
        if not is_forbidden_fallback_class(c)
    ]

    if len(present_classes) == 0 or len(valid_targets) == 0:
        print(f"⚠️ [Fallback Transition] {base_name}: 没有可用自然类别")
        return []

    preferred_targets = {
        "tree": [
            "low vegetation", "non-vegetated ground surface", "water",
            "grass", "bare soil", "bareland", "rangeland"
        ],
        "water": [
            "low vegetation", "non-vegetated ground surface",
            "bare soil", "bareland", "grass"
        ],
        "low vegetation": [
            "non-vegetated ground surface", "tree", "water"
        ],
        "non-vegetated ground surface": [
            "low vegetation", "tree", "water"
        ],
        "bareland": [
            "rangeland", "agriculture land", "tree", "grass"
        ],
        "rangeland": [
            "bareland", "tree", "agriculture land"
        ],
        "agriculture land": [
            "bareland", "rangeland", "tree"
        ],
        "grass": [
            "bare soil", "brushwood", "agricultural vegetation"
        ],
        "bare soil": [
            "grass", "agricultural vegetation", "brushwood"
        ],
        "coniferous trees": [
            "grass", "bare soil", "brushwood"
        ],
        "deciduous trees": [
            "grass", "bare soil", "brushwood"
        ],
        "brushwood": [
            "grass", "bare soil", "deciduous trees"
        ],
        "agricultural vegetation": [
            "bare soil", "grass", "plowed land"
        ],
        "plowed land": [
            "agricultural vegetation", "grass", "bare soil"
        ],
        "pervious surface": [
            "grass", "bare soil", "brushwood"
        ],
        "vineyard": [
            "grass", "bare soil", "agricultural vegetation"
        ],
        "snow": [
            "bare soil", "grass", "water"
        ],
        "cut": [
            "grass", "bare soil", "agricultural vegetation"
        ],
        "mixed": [
            "grass", "bare soil", "brushwood"
        ],
        "lignous": [
            "grass", "bare soil", "brushwood"
        ],
    }

    rng.shuffle(present_classes)

    num_plan = rng.randint(min_num, max_num)
    num_plan = min(num_plan, len(present_classes))

    plan = []

    for src in present_classes:
        candidate_targets = []

        for k, vals in preferred_targets.items():
            if k.lower() in src.lower() or src.lower() in k.lower():
                for v in vals:
                    matched = smart_match_fallback(v, valid_targets)
                    if matched and matched != src and matched not in candidate_targets:
                        candidate_targets.append(matched)

        for tgt in valid_targets:
            if tgt != src and tgt not in candidate_targets:
                candidate_targets.append(tgt)

        candidate_targets = [
            c for c in candidate_targets
            if c != src and not is_forbidden_fallback_class(c)
        ]

        if len(candidate_targets) == 0:
            continue

        tgt = rng.choice(candidate_targets)
        ratio = round(rng.uniform(0.5, 0.7), 2)

        plan.append({
            "source": src,
            "target": tgt,
            "ratio": ratio
        })

        if len(plan) >= num_plan:
            break

    print(f"🛟 [Fallback Transition] {base_name}: {plan}")
    return plan


def generate_fallback_mask_plan(mask_np, class_info, dataset_name, base_name, min_num=2, max_num=4):
    """
    随机生成 mask_plan。
    category 必须优先来自当前图中真实存在的自然类别。
    """
    rng = random.Random(stable_seed_from_name(base_name, "mask_plan"))

    present_classes = get_present_natural_classes_from_mask(mask_np, class_info, dataset_name)
    valid_classes = get_dataset_natural_classes(dataset_name)

    candidates = [
        c for c in present_classes
        if c in valid_classes and not is_forbidden_fallback_class(c)
    ]

    if len(candidates) == 0:
        candidates = valid_classes[:]

    candidates = [
        c for c in candidates
        if not is_forbidden_fallback_class(c)
    ]

    if len(candidates) == 0:
        print(f"⚠️ [Fallback MaskPlan] {base_name}: 没有可用自然类别")
        return []

    rng.shuffle(candidates)

    num_plan = rng.randint(min_num, max_num)
    num_plan = min(num_plan, len(candidates))

    selected = candidates[:num_plan]

    plan = []
    for cat in selected:
        plan.append({
            "category": cat,
            "ratio": round(rng.uniform(0.6, 0.95), 2)
        })

    print(f"🛟 [Fallback MaskPlan] {base_name}: {plan}")
    return plan


def build_fallback_vlm_mask(mask_np, class_info, dataset_name, mask_plan, base_name):
    """
    根据 mask_plan 从原始语义 mask 里生成二值 mask。
    如果选中的 category 没有对应区域，则退化为当前图第一个自然类别区域。
    """
    if mask_np is None:
        return None

    if mask_np.ndim == 3:
        h, w = mask_np.shape[:2]
        return np.zeros((h, w), dtype=np.uint8)

    id_to_name, name_to_id = normalize_class_info_for_fallback(class_info)

    h, w = mask_np.shape[:2]
    out_mask = np.zeros((h, w), dtype=np.uint8)

    if len(id_to_name) == 0:
        return out_mask

    selected_categories = []

    if isinstance(mask_plan, list):
        for item in mask_plan:
            if isinstance(item, dict):
                cat = item.get("category", "")
                if cat:
                    selected_categories.append(cat)

    selected_ids = []

    for cid, cname in id_to_name.items():
        for cat in selected_categories:
            cname_match = smart_match_fallback(cname, [cat])
            cat_match = smart_match_fallback(cat, [cname])

            if cname_match is not None or cat_match is not None:
                if not is_forbidden_fallback_class(cname):
                    selected_ids.append(cid)

    for cid in selected_ids:
        out_mask[mask_np == cid] = 255

    # 如果没有命中，则选择当前图中真实存在的自然类别区域
    if out_mask.sum() == 0:
        present_classes = get_present_natural_classes_from_mask(mask_np, class_info, dataset_name)

        for cid, cname in id_to_name.items():
            matched = smart_match_fallback(cname, present_classes)

            if matched and not is_forbidden_fallback_class(matched):
                candidate = np.zeros((h, w), dtype=np.uint8)
                candidate[mask_np == cid] = 255

                if candidate.sum() > 0:
                    out_mask = candidate
                    break

    return out_mask.astype(np.uint8)


def repair_or_create_temp_file(img_path, msk_path, temp_dir, reason="unknown"):
    """
    修复或创建单个样本的 Temp 文件：
    - xxx.json
    - xxx_vlm_mask.png

    会校验并修复:
    - transition_plan
    - mask_plan
    - target_classes
    - vlm mask
    """
    os.makedirs(temp_dir, exist_ok=True)

    filename = os.path.basename(img_path)
    base_name = os.path.splitext(filename)[0]

    json_path = os.path.join(temp_dir, f"{base_name}.json")
    vlm_mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")

    try:
        current_dataset = dataset_type_get(img_path)
        current_class_info = get_class_info_for_dataset(current_dataset)

        mask_np = np.array(Image.open(msk_path))

        data = {}

        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"⚠️ [Repair] {base_name}: JSON 损坏，将重建。error={e}")
                data = {}

        # 基础字段补齐
        data["dataset"] = data.get("dataset", current_dataset)
        data["original_img_path"] = data.get("original_img_path", img_path)
        data["original_msk_path"] = data.get("original_msk_path", msk_path)

        # 用 JSON 内 dataset 修正一次
        current_dataset = data["dataset"]
        current_class_info = get_class_info_for_dataset(current_dataset)

        # 清洗已有 plan
        clean_transition = sanitize_transition_plan(
            data.get("transition_plan", []),
            mask_np,
            current_class_info,
            current_dataset
        )

        clean_mask_plan = sanitize_mask_plan(
            data.get("mask_plan", []),
            mask_np,
            current_class_info,
            current_dataset
        )

        # 若为空则随机生成
        if len(clean_transition) == 0:
            clean_transition = generate_fallback_transition_plan(
                mask_np=mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset,
                base_name=base_name
            )

        if len(clean_mask_plan) == 0:
            clean_mask_plan = generate_fallback_mask_plan(
                mask_np=mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset,
                base_name=base_name
            )

        data["transition_plan"] = clean_transition
        data["mask_plan"] = clean_mask_plan

        # target_classes 修复
        target_classes = []

        # 优先使用 transition_plan 的 target
        for item in clean_transition:
            tgt = item.get("target", "")
            if tgt and tgt not in target_classes:
                target_classes.append(tgt)

        # 其次使用原 target_classes 中合法项
        old_targets = data.get("target_classes", [])
        if isinstance(old_targets, list):
            valid_targets = get_dataset_natural_classes(current_dataset)

            for c in old_targets:
                matched = smart_match_fallback(c, valid_targets)
                if matched and matched not in target_classes:
                    target_classes.append(matched)

        # 再次使用 mask_plan 的 category
        if len(target_classes) == 0:
            for item in clean_mask_plan:
                cat = item.get("category", "")
                if cat and cat not in target_classes:
                    target_classes.append(cat)

        # 最后兜底使用当前图真实自然类别
        if len(target_classes) == 0:
            present = get_present_natural_classes_from_mask(mask_np, current_class_info, current_dataset)
            target_classes = present[:2]

        data["target_classes"] = target_classes
        data["boxes"] = data.get("boxes", [])
        data["fallback_repaired"] = True
        data["fallback_reason"] = reason

        # 修复 / 创建 vlm mask
        need_rebuild_mask = False

        if not os.path.exists(vlm_mask_path):
            need_rebuild_mask = True
        else:
            tmp_mask = cv2.imread(vlm_mask_path, cv2.IMREAD_GRAYSCALE)

            if tmp_mask is None:
                need_rebuild_mask = True
            elif tmp_mask.shape[:2] != mask_np.shape[:2]:
                need_rebuild_mask = True
            elif tmp_mask.sum() == 0:
                need_rebuild_mask = True

        if need_rebuild_mask:
            fallback_mask = build_fallback_vlm_mask(
                mask_np=mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset,
                mask_plan=clean_mask_plan,
                base_name=base_name
            )

            if fallback_mask is None:
                fallback_mask = np.zeros(mask_np.shape[:2], dtype=np.uint8)

            cv2.imwrite(vlm_mask_path, fallback_mask.astype(np.uint8))

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"✅ [Repair] {base_name}: Temp 已修复。reason={reason}")
        return True

    except Exception as e:
        print(f"❌ [Repair] {base_name}: 修复失败。error={e}")
        import traceback
        traceback.print_exc()
        return False


def is_temp_file_valid(json_path, vlm_mask_path):
    """
    快速判断 Temp 是否完整。
    严格清洗逻辑在 repair_or_create_temp_file 中。
    """
    if not os.path.exists(json_path):
        return False

    if not os.path.exists(vlm_mask_path):
        return False

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data.get("transition_plan", None), list) or len(data.get("transition_plan", [])) == 0:
            return False

        if not isinstance(data.get("mask_plan", None), list) or len(data.get("mask_plan", [])) == 0:
            return False

        if not isinstance(data.get("target_classes", None), list) or len(data.get("target_classes", [])) == 0:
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

            pil_image = Image.open(img_path).convert("RGB")
            original_img_np = np.array(pil_image)

            # 断点续传检查：只有 Temp 完整且有效才跳过
            if is_temp_file_valid(json_save_path, mask_save_path):
                return

            print(f"🧠 [VLM] 正在分析: {filename}")

            # 1. 数据准备
            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)

            current_dataset = dataset_type_get(img_path)
            current_class_info = get_class_info_for_dataset(current_dataset)

            # 2. VLM 分析
            target_classes, boxes, mask_array = self.agent.analyze(
                image_input=original_img_np,
                mask_input=original_mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset,
                base_name=base_name
            )

            # 3. VLM Transition Plan
            transition_plan = self.agent.suggest_transition_plan(
                image_input=original_img_np,
                mask_input=original_mask_np,
                class_info=current_class_info,
                instruction=instruction,
                constraints="",
                dataset_name=current_dataset,
                base_name=base_name
            )

            # 4. VLM Mask Plan
            mask_plan = self.agent.suggest_mask_generation_plan(
                image_input=original_img_np,
                mask_input=original_mask_np,
                class_info=current_class_info,
                dataset_name=current_dataset,
                restricted_classes=["building"],
                base_name=base_name
            )

            # 5. 保存结果前，先清洗 / 兜底 plan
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

            if len(transition_plan) == 0:
                transition_plan = generate_fallback_transition_plan(
                    mask_np=original_mask_np,
                    class_info=current_class_info,
                    dataset_name=current_dataset,
                    base_name=base_name
                )

            if len(mask_plan) == 0:
                mask_plan = generate_fallback_mask_plan(
                    mask_np=original_mask_np,
                    class_info=current_class_info,
                    dataset_name=current_dataset,
                    base_name=base_name
                )

            # target_classes 兜底
            clean_target_classes = []

            # 优先使用 transition_plan 的 target
            for item in transition_plan:
                tgt = item.get("target", "")
                if tgt and tgt not in clean_target_classes:
                    clean_target_classes.append(tgt)

            # 其次使用原 target_classes 中合法项
            if isinstance(target_classes, list):
                valid_targets = get_dataset_natural_classes(current_dataset)

                for c in target_classes:
                    matched = smart_match_fallback(c, valid_targets)

                    if matched and matched not in clean_target_classes:
                        clean_target_classes.append(matched)

            # 再次使用 mask_plan 的 category
            if len(clean_target_classes) == 0:
                for item in mask_plan:
                    cat = item.get("category", "")
                    if cat and cat not in clean_target_classes:
                        clean_target_classes.append(cat)

            target_classes = clean_target_classes

            # 保存 VLM 生成的 mask；如果为空则用当前 mask 中真实类别区域兜底
            if mask_array is not None and np.array(mask_array).sum() > 0:
                cv2.imwrite(mask_save_path, mask_array)
            else:
                fallback_mask = build_fallback_vlm_mask(
                    mask_np=original_mask_np,
                    class_info=current_class_info,
                    dataset_name=current_dataset,
                    mask_plan=mask_plan,
                    base_name=base_name
                )

                if fallback_mask is None:
                    fallback_mask = np.zeros(original_mask_np.shape[:2], dtype=np.uint8)

                cv2.imwrite(mask_save_path, fallback_mask.astype(np.uint8))

            data_to_save = {
                "dataset": current_dataset,
                "target_classes": target_classes,
                "boxes": boxes,
                "transition_plan": transition_plan,
                "mask_plan": mask_plan,
                "original_img_path": img_path,
                "original_msk_path": msk_path
            }

            with open(json_save_path, "w", encoding="utf-8") as f:
                json.dump(data_to_save, f, indent=4, ensure_ascii=False)

            print(f"✅ [VLM] 分析完成并保存: {filename}")

        except Exception as e:
            print(f"❌ [VLM] 处理失败 {img_path}: {e}")
            import traceback
            traceback.print_exc()

            # VLM 单图失败时，直接生成 fallback Temp 文件
            repair_or_create_temp_file(
                img_path=img_path,
                msk_path=msk_path,
                temp_dir=temp_save_dir,
                reason=f"VLM exception: {str(e)}"
            )


# ==========================================
# Phase 2: 图像生成类
# ==========================================

class ImageGenerator:
    def __init__(self, config: Dict):
        self.config = config
        gpu_id = config.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{gpu_id}")
        print(f"🚀 [Phase 2] 初始化 Generator (Device: {self.device})...")

        # 加载 Flux
        print("🎨 Loading Flux T2L Model...")
        self.flux_pipeline, _ = load_pipeline_with_lora(
            config["t2l_base_model"],
            config["t2l_checkpoint"],
            device=self.device
        )

        # 加载 Diffusion Inpainting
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
            # 1. 读取 Phase 1 的结果
            json_path = os.path.join(temp_dir, f"{base_name}.json")
            mask_path = os.path.join(temp_dir, f"{base_name}_vlm_mask.png")

            if not os.path.exists(json_path):
                print(f"⚠️ 找不到 VLM 预处理结果: {base_name}, 跳过。")
                return

            with open(json_path, "r", encoding="utf-8") as f:
                vlm_data = json.load(f)

            img_path = vlm_data.get("original_img_path", None)
            msk_path = vlm_data.get("original_msk_path", None)

            if img_path is None or msk_path is None:
                print(f"⚠️ JSON 缺少 original_img_path/original_msk_path: {base_name}, 跳过。")
                return

            # Phase 2 再修复一次，防止已有 Temp 是坏的
            repair_or_create_temp_file(
                img_path=img_path,
                msk_path=msk_path,
                temp_dir=temp_dir,
                reason="Phase 2 pre-check"
            )

            # 重新读取修复后的 JSON
            with open(json_path, "r", encoding="utf-8") as f:
                vlm_data = json.load(f)

            img_path = vlm_data["original_img_path"]
            msk_path = vlm_data["original_msk_path"]
            current_dataset = vlm_data["dataset"]
            target_classes = vlm_data.get("target_classes", [])
            transition_plan = vlm_data.get("transition_plan", [])
            mask_plan = vlm_data.get("mask_plan", [])

            if len(target_classes) == 0:
                print(f"⚠️ {base_name}: target_classes 仍为空，跳过。")
                return

            if len(transition_plan) == 0 and len(mask_plan) == 0:
                print(f"⚠️ {base_name}: transition_plan 和 mask_plan 都为空，跳过。")
                return

            # 读取 VLM 生成的 Mask
            vlm_generated_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if vlm_generated_mask is None or vlm_generated_mask.sum() == 0:
                print(f"🛟 [Gen Repair] {base_name}: VLM mask 缺失或为空，现场重建。")

                tmp_class_info = get_class_info_for_dataset(current_dataset)
                tmp_mask_np = np.array(Image.open(msk_path))

                vlm_generated_mask = build_fallback_vlm_mask(
                    mask_np=tmp_mask_np,
                    class_info=tmp_class_info,
                    dataset_name=current_dataset,
                    mask_plan=mask_plan,
                    base_name=base_name
                )

                if vlm_generated_mask is None:
                    vlm_generated_mask = np.zeros(tmp_mask_np.shape[:2], dtype=np.uint8)

                cv2.imwrite(mask_path, vlm_generated_mask.astype(np.uint8))

            filename = os.path.basename(img_path)
            print(f"🎨 [Gen] 正在生成: {filename}")

            # 2. 准备 Class Info
            current_class_info = get_class_info_for_dataset(current_dataset)
            current_class_info_single = convert_pipeline_class_info_to_t2l_format(current_class_info)

            original_mask_pil = Image.open(msk_path)
            original_mask_np = np.array(original_mask_pil)

            # 3. T2L 布局生成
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

            # 4. VLM Guided 语义修改与遮罩合并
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

            # 5. 生成 Diffusion 条件
            clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.device)

            clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
                class_clip_embeddings_np=clip_embeddings_lut,
                semantic_label_map=modified_semantic
            )

            # 遮罩处理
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

            # 7. 保存结果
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
# Worker Functions
# ==========================================

def vlm_worker_process(gpu_id, config, task_queue, temp_dir):
    """
    Phase 1 Worker
    """
    local_config = config.copy()
    local_config["gpu_id"] = gpu_id

    try:
        processor = VLMProcessor(local_config)

        while True:
            try:
                task = task_queue.get(timeout=3)
            except Exception:
                break

            img_path, msk_path = task
            processor.process(img_path, msk_path, temp_dir)

    except Exception as e:
        print(f"❌ VLM Worker {gpu_id} Crash: {e}")
        import traceback
        traceback.print_exc()


def gen_worker_process(gpu_id, config, task_queue, temp_dir, save_dir):
    """
    Phase 2 Worker
    """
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
        import traceback
        traceback.print_exc()


# ==========================================
# Main
# ==========================================

if __name__ == "__main__":

    # ---------------- 配置区域 ----------------
    BASE_CONFIG = {
        "model_path": "/home/data03/pc/qyy/Code/HySCDG/HySCDG_Inpainting",
        "controltextnet_path": "/home/data03/pc/qyy/Code/Pretrain_model/KnowChange_ControlNet_Text",
        "unet_path": "/home/data03/pc/qyy/Code/Pretrain_model/KnowChange_SD",
        "t2l_base_model": "/home/data03/pc/qyy/model/FLUX.1-Fill-dev/AI-ModelScope/FLUX___1-Fill-dev",
        "t2l_checkpoint": "/home/data03/pc/qyy/Code/Pretrain_model/M2I_Flux_lora",
        "vlm_provider": "doubao",
        "vlm_model": "doubao-seed-2-0-mini-260215"
    }

    IMG_DIR = "/home/data03/pc/qyy/dataset/KnowChange_BCD_SEC_HR/dataset_Gen_Final_SEC/img1"
    ANN_DIR = "/home/data03/pc/qyy/dataset/KnowChange_BCD_SEC_HR/dataset_Gen_Final_SEC/label1"
    SAVE_DIR = "/home/data03/pc/qyy/Code/doubao_data_V3_more"

    TEMP_DIR = "/home/data03/pc/qyy/Code/doubao_Temp"
    os.makedirs(TEMP_DIR, exist_ok=True)

    VLM_GPU_MAP = {
        0: 1,
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
        6: 1
    }

    GEN_GPU_MAP = {
        0: 1,
        2:1,
        3: 1,
        5: 1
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
    # PHASE 1: VLM Batch Processing
    # ========================================================
    print(f"\n{'=' * 20} 开始 Phase 1: VLM 分析与规划 {'=' * 20}")

    vlm_queue = Queue()
    vlm_tasks_count = 0

    for img_p, msk_p in all_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        json_path = os.path.join(TEMP_DIR, f"{base_name}.json")
        mask_path = os.path.join(TEMP_DIR, f"{base_name}_vlm_mask.png")

        # 只有 Temp 完整且有效才跳过 VLM
        if not is_temp_file_valid(json_path, mask_path):
            vlm_queue.put((img_p, msk_p))
            vlm_tasks_count += 1

    print(f"📊 [Phase 1] 待处理 VLM 任务数: {vlm_tasks_count}")

    if vlm_tasks_count > 0:
        vlm_procs = []

        for gpu_id, num_workers in VLM_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(
                    target=vlm_worker_process,
                    args=(gpu_id, BASE_CONFIG, vlm_queue, TEMP_DIR)
                )

                p.start()
                vlm_procs.append(p)
                time.sleep(1)

        for p in vlm_procs:
            p.join()

        print("✅ Phase 1: VLM 分析全部完成。")
    else:
        print("✅ Phase 1: 所有 VLM 任务已存在，跳过。")

    # ========================================================
    # PHASE 1.5: 修复已经发生的 VLM 失败 / Temp 缺失 / plan 为空
    # ========================================================
    print(f"\n{'=' * 20} 开始 Phase 1.5: 修复 Temp / Plan / Mask {'=' * 20}")

    repair_count = 0
    valid_before_count = 0

    for img_p, msk_p in all_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        json_path = os.path.join(TEMP_DIR, f"{base_name}.json")
        mask_path = os.path.join(TEMP_DIR, f"{base_name}_vlm_mask.png")

        if is_temp_file_valid(json_path, mask_path):
            valid_before_count += 1

        ok = repair_or_create_temp_file(
            img_path=img_p,
            msk_path=msk_p,
            temp_dir=TEMP_DIR,
            reason="Phase 1.5 repair existing failed VLM result"
        )

        if ok:
            repair_count += 1

    print(f"✅ Phase 1.5 完成")
    print(f"   修复前看似有效 Temp 数量 : {valid_before_count}")
    print(f"   检查 / 修复 / 新建数量    : {repair_count}")

    # ========================================================
    # PHASE 2: Image Generation
    # ========================================================
    print(f"\n{'=' * 20} 开始 Phase 2: 图像生成 {'=' * 20}")

    gen_queue = Queue()
    gen_tasks_count = 0

    for img_p, msk_p in all_pairs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        expected_output = os.path.join(SAVE_DIR, "img2", base_name + ".png")

        if not os.path.exists(expected_output):
            json_path = os.path.join(TEMP_DIR, f"{base_name}.json")
            mask_path = os.path.join(TEMP_DIR, f"{base_name}_vlm_mask.png")

            # Phase 2 入队前再兜底一次
            if not is_temp_file_valid(json_path, mask_path):
                print(f"🛟 [Phase 2 Enqueue Repair] {base_name}: Temp 无效，正在修复。")

                repair_or_create_temp_file(
                    img_path=img_p,
                    msk_path=msk_p,
                    temp_dir=TEMP_DIR,
                    reason="Phase 2 enqueue repair"
                )

            if is_temp_file_valid(json_path, mask_path):
                gen_queue.put(base_name)
                gen_tasks_count += 1
            else:
                print(f"⚠️ [Phase 2] 修复后 Temp 仍无效，跳过: {base_name}")

    print(f"📊 [Phase 2] 待处理生成任务数: {gen_tasks_count}")

    if gen_tasks_count > 0:
        gen_procs = []

        for gpu_id, num_workers in GEN_GPU_MAP.items():
            for _ in range(num_workers):
                p = Process(
                    target=gen_worker_process,
                    args=(gpu_id, BASE_CONFIG, gen_queue, TEMP_DIR, SAVE_DIR)
                )

                p.start()
                gen_procs.append(p)
                time.sleep(2)

        for p in gen_procs:
            p.join()

        print("✅ Phase 2: 图像生成全部完成。")
    else:
        print("🎉 所有任务均已完成！")

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Mask_generate import build_addition_prompt_for_existing_components
from Mask_generate import build_prompt_with_class_list
from scripts import (
    load_jsonl_map,
    build_class_info_for_image,
    build_extended_class_info,
    convert_semantic_map_to_combined,
    save_used_classes_legend
)
import os
import json
import glob
import numpy as np
import rasterio
from tqdm import tqdm
import random
import re


# -----------------------------
# 3. 连通域面积提取（关键）
# -----------------------------
from skimage import measure

def extract_component_sizes_from_semantic_map(semantic_map: np.ndarray, class_info: dict) -> tuple:
    """
    返回:
      - current_classes: list of int
      - component_sizes_info: dict {class_id: [area1, area2, ...]} (降序)
    """
    unique_vals = np.unique(semantic_map)
    current_classes = [int(v) for v in unique_vals if v != 0 and v in class_info]
    
    comp_info = {}
    for cid in current_classes:
        mask = (semantic_map == cid)
        if not np.any(mask):
            continue
        labeled = measure.label(mask, connectivity=2)
        regions = measure.regionprops(labeled)
        areas = sorted([r.area for r in regions], reverse=True)
        if areas:
            comp_info[cid] = areas
    
    return current_classes, comp_info


# -----------------------------
# 4. 模拟器 & 校验器（同上，略作精简）
# -----------------------------
def simulate_task1_output(class_info, current_classes, component_sizes_info, user_request):
    request_lower = user_request.lower()
    all_names = {info['name'].lower(): cid for cid, info in class_info.items() if cid != 0}
    target_names = []
    for name in all_names:
        if name in request_lower or name.rstrip('s') in request_lower:
            target_names.append(name)

    if not target_names:
        non_host = [n for n in all_names if all_names[n] not in current_classes]
        target_names = random.sample(non_host, min(2, len(non_host))) if non_host else []

    edits = []
    host_list = []
    for cid in current_classes:
        if cid == 0 or cid not in component_sizes_info:
            continue
        name = class_info[cid]['name']
        for idx, area in enumerate(component_sizes_info[cid]):
            if area < 1000:
                continue
            host_list.append((area, cid, name, idx))
    host_list.sort(reverse=True)

    used_targets = set()
    shape_types = ["compact", "l-shaped", "polygon", "irregular"]

    for area, cid, name, idx in host_list[:5]:
        possible_targets = [t for t in target_names if t != name.lower()]
        if not possible_targets:
            continue
        tname = random.choice(possible_targets)
        if tname in used_targets:
            continue
        min_a = max(100, int(area * 0.05))
        max_a = int(area * 0.3)
        if min_a >= max_a:
            continue
        new_area = random.randint(min_a, max_a)
        edits.append({
            "host_class": name,
            "host_index": idx,
            "new_object": tname,
            "new_area_px": new_area,
            "shape_type": random.choice(shape_types)
        })
        used_targets.add(tname)
        if len(edits) >= 3:
            break

    return json.dumps({"edits": edits}, indent=2)


def simulate_task2_output(class_info, current_classes, component_sizes_info):
    # ... [同上文 simulate_task2_output] ...
    source_names = {}
    for cid in current_classes:
        if cid in class_info and cid != 0:
            source_names[cid] = class_info[cid]['name']

    all_targets = {info['name'] for cid, info in class_info.items() if cid != 0}

    lines = []
    used_src, used_tgt = set(), set()
    for cid in current_classes:
        if cid not in source_names or cid not in component_sizes_info:
            continue
        name = source_names[cid]
        valid_idx = [i for i, a in enumerate(component_sizes_info[cid]) if 500 < a <= 100000]
        if not valid_idx:
            continue
        candidates = [t for t in all_targets if t != name]
        if not candidates:
            continue
        target = random.choice(candidates)
        if name in used_src or target in used_tgt:
            continue
        if (name == "river" and target == "building") or (name == "building" and target == "river"):
            continue
        lines.append(f"{name} → {target}")
        used_src.add(name)
        used_tgt.add(target)
        if len(lines) >= 4:
            break
    return "\n".join(lines) if lines else "grass → tree"


def validate_task1(prompt, output):
    try:
        data = json.loads(output)
        if not isinstance(data.get("edits"), list):
            return False
        host_classes = re.findall(r"`([^`]+)` \(ID: \d+\)", prompt)
        for e in data["edits"]:
            if e["host_class"] not in host_classes:
                return False
            if not (isinstance(e["new_area_px"], int) and e["new_area_px"] > 0):
                return False
        return True
    except:
        return False


def validate_task2(prompt, output):
    if not output.strip():
        return False
    lines = [l.strip() for l in output.split("\n") if l.strip()]
    pattern = re.compile(r"^[a-zA-Z0-9_ ]+ → [a-zA-Z0-9_ ]+$")
    for line in lines:
        if not pattern.match(line):
            return False
    return True


# -----------------------------
# 5. 主生成逻辑（适配你的 pipeline）
# -----------------------------
def main():
    # === 配置 ===
    DATA_ROOT = "/home/user/datasets/dataset_release"
    IMG_DIR = os.path.join(DATA_ROOT, "img_dir")
    ANN_DIR = os.path.join(DATA_ROOT, "ann_dir")
    JSONL_PATH = os.path.join(DATA_ROOT, "skysa_dataset.jsonl")
    
    USER_REQUESTS = [
        "Add more buildings and trees",
        "Add cars and parking areas",
        "Enhance green vegetation",
        "Add urban infrastructure"
    ]
    Dataset_Type = "skysa"
    
    # 输出路径
    OUTPUT_DIR = "/home/user/outputs/Qwen"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_JSON = os.path.join(OUTPUT_DIR, "train_data.json")

    # 加载全局 jsonl_map
    jsonl_map = load_jsonl_map(JSONL_PATH)
    
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")) + 
                       glob.glob(os.path.join(IMG_DIR, "*.png")) + 
                       glob.glob(os.path.join(IMG_DIR, "*.tif")))
    msk_files = sorted(glob.glob(os.path.join(ANN_DIR, "*.tif")) + 
                       glob.glob(os.path.join(ANN_DIR, "*.png")))
    total_limit = 1000
    img_files = img_files[:total_limit]
    msk_files = msk_files[:total_limit]

    all_conversations = []  # 最终要保存的列表

    for idx, (img_file, msk_file) in enumerate(tqdm(zip(img_files, msk_files), total=len(img_files), desc="Generating samples")):
        try:
            base_name = os.path.splitext(os.path.basename(img_file))[0]
            class_info_current = build_class_info_for_image(base_name)
            class_info_current = build_extended_class_info(class_info_current)
            ann_list = jsonl_map.get(base_name, [])
            ctrl = (rasterio.open(msk_file).read()).astype(np.uint8)
            ctrl = convert_semantic_map_to_combined(
                ctrl, 
                dataset_name=Dataset_Type, 
                skysa_ann_list=ann_list, 
                skysa_class_info=class_info_current
            )
            if ctrl.ndim == 3:
                ctrl = ctrl[0]
            current_classes, component_sizes_info = extract_component_sizes_from_semantic_map(ctrl, class_info_current)
            if len(current_classes) < 2 or not component_sizes_info:
                continue

            for req in USER_REQUESTS:
                # 任务1
                prompt1 = build_addition_prompt_for_existing_components(
                    class_info_current, current_classes, component_sizes_info, req
                )
                output1 = simulate_task1_output(class_info_current, current_classes, component_sizes_info, req)
                if validate_task1(prompt1, output1):
                    all_conversations.append({
                        "id": f"identity_{len(all_conversations)}",
                        "conversations": [
                            {"from": "user", "value": prompt1},
                            {"from": "assistant", "value": output1}
                        ]
                    })

                # 任务2
                prompt2 = build_prompt_with_class_list(current_classes, class_info_current, component_sizes_info)
                output2 = simulate_task2_output(class_info_current, current_classes, component_sizes_info)
                if validate_task2(prompt2, output2):
                    all_conversations.append({
                        "id": f"identity_{len(all_conversations)}",
                        "conversations": [
                            {"from": "user", "value": prompt2},
                            {"from": "assistant", "value": output2}
                        ]
                    })

        except Exception as e:
            print(f"⚠️ Skip {img_file} due to error: {e}")
            continue

    # 保存为单个 JSON 文件
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(all_conversations, f, ensure_ascii=False, indent=2)

    print(f"✅ Successfully saved {len(all_conversations)} conversation samples to:")
    print(f"   {os.path.abspath(OUTPUT_JSON)}")


if __name__ == "__main__":
    main()
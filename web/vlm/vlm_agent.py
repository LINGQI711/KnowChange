import os
import json
import base64
import cv2
import numpy as np
from PIL import Image
import io
import random
import difflib # 记得在文件顶部导入
import random
from typing import Dict, List, Union, Any
class VLMAgent:
    def __init__(self, api_key: str = None, model: str = "qwen-vl-max", provider: str = "qwen"):
        """
        初始化 VLM Agent
        Args:
            model: 默认 "qwen-vl-max"
        """
        self.model = model
        self.provider = provider.lower()
        # ===========================
        # 1. 初始化数据集类别定义
        # ===========================
        self.datasets = {
            "openearthmap": list({
                "bareland": 1, "rangeland": 2, "developed space": 3, "road": 4,
                "tree": 5, "water": 6, "agriculture land": 7, "building": 8
            }.keys()),
            
            "flair": [info['name'] for info in {
                1: {'name': 'building'}, 2: {'name': 'pervious surface'},
                3: {'name': 'road'}, 4: {'name': 'bare soil'}, 5: {'name': 'water'},
                6: {'name': 'coniferous trees'}, 7: {'name': 'deciduous trees'}, 8: {'name': 'brushwood'},
                9: {'name': 'vineyard'}, 10: {'name': 'grass'}, 11: {'name': 'agricultural vegetation'},
                12: {'name': 'plowed land'}, 13: {'name': 'swimming pool'}, 14: {'name': 'snow'},
                15: {'name': 'cut'}, 16: {'name': 'mixed'}, 17: {'name': 'lignous'},
                18: {'name': 'greenhouse'}
            }.values()],

            # 新增 xBD 配置 (ID从0开始)
            "xBD": list({
                "no-damage": 0, 
                "minor damage building": 1, 
                "major damage building": 2, 
                "destroyed building": 3, 
                "unclassified building": 4
            }.keys())
        }

        # 定义前景/结构性类别集合 (用于比例控制)
        self.foreground_keywords = {"Building", "Road", "Developed", "Construction", "Structure", "Car", "Ship", "House", "Pool", "Greenhouse"}

        # ===========================
        # 2. 初始化 API 客户端
        # ===========================
        if self.provider == "gemini":
            from google import genai
            if api_key: os.environ['GEMINI_API_KEY'] = api_key
            if not os.getenv('GEMINI_API_KEY'):
                raise ValueError("请设置 GEMINI_API_KEY")
            self.client = genai.Client()
            print(f"✅ VLM Agent (Gemini: {self.model}) initialized.")

        elif self.provider == "qwen":
            from openai import OpenAI
            if not api_key: api_key = os.getenv('DASHSCOPE_API_KEY')
            if not api_key:
                raise ValueError("请设置 DASHSCOPE_API_KEY")
            
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            print(f"✅ VLM Agent (Qwen: {self.model}) initialized.")

    # ===========================
    # 辅助函数
    # ===========================

    def _smart_match_category(self, raw_name: str, candidates: list) -> str:
        """
        智能匹配：将 VLM 输出的名称映射回标准列表。
        策略：长度优先降序匹配，防止子串误判 (如 'Agricultural Land' 误判为 'Land')
        """
        if not raw_name: return None
        raw_norm = raw_name.lower().strip()
        
        # 按长度降序排列，优先匹配长词
        sorted_candidates = sorted(candidates, key=len, reverse=True)
        
        # 1. 精确匹配
        for cand in sorted_candidates:
            if raw_norm == cand.lower(): return cand
        
        # 2. 候选词包含在原始词中 (Raw: "Green Tree" -> Cand: "Tree")
        for cand in sorted_candidates:
            if cand.lower() in raw_norm: return cand
                
        # 3. 原始词包含在候选词中 (Raw: "Pool" -> Cand: "Swimming Pool")
        for cand in sorted_candidates:
            if raw_norm in cand.lower(): return cand
                
        return None

    def _find_closest_category(self, target_cat: str, available_cats: list) -> str:
        """
        在 available_cats 中寻找与 target_cat 语义最接近的类别 (纠错用)。
        """
        target_lower = target_cat.lower().strip()
        best_match = None
        best_score = 0
        
        for cand in available_cats:
            cand_lower = cand.lower().strip()
            # 简单的包含度匹配
            if target_lower in cand_lower or cand_lower in target_lower:
                # 计算重叠得分
                score = len(min(target_lower, cand_lower, key=len)) / len(max(target_lower, cand_lower, key=len))
                if score > best_score:
                    best_score = score
                    best_match = cand
        return best_match



    def generate_random_regions(self, img_shape, count_range=(1, 3), area_ratio=(0.1, 0.3)):
        """
        img_shape: (h, w, ...)
        count_range: 生成框的数量范围，默认 (1, 3)
        area_ratio: 生成框面积占图像总面积的比例范围，默认 (0.1, 0.3)
        """
        h, w = img_shape[:2]
        total_img_area = h * w
        
        # 确定生成的数量
        num_boxes = random.randint(count_range[0], count_range[1])
        boxes = []
        attempts = 0
        
        while len(boxes) < num_boxes and attempts < 100:
            attempts += 1
            
            # 1. 随机生成宽度 bw
            # 为了保证长宽比不至于太夸张，且能满足最小面积，设置一定的宽范围
            # 例如：宽至少是图像宽度的 10%
            min_w_limit = int(w * 0.1)
            max_w_limit = int(w * 0.9)
            
            if min_w_limit >= max_w_limit: # 防止图像极小的情况
                bw = random.randint(1, w)
            else:
                bw = random.randint(min_w_limit, max_w_limit)
                
            # 2. 根据面积约束计算高度 bh 的范围
            # 最小面积 = 总面积 * 0.1 => min_h = 最小面积 / bw
            min_area = total_img_area * area_ratio[0]
            max_area = total_img_area * area_ratio[1]
            
            min_h = int(min_area / bw)
            max_h = int(max_area / bw)
            
            # 3. 限制 bh 不能超过图像实际高度
            max_h = min(max_h, h - 1)
            
            # 如果计算出的最小高度比最大高度还大（说明这个 bw 不合适），则跳过重试
            if min_h >= max_h:
                continue
                
            bh = random.randint(min_h, max_h)
            
            # 4. 随机生成坐标
            if w - bw <= 0 or h - bh <= 0: # 边界检查
                continue
                
            bx = random.randint(0, w - bw)
            by = random.randint(0, h - bh)
            
            new_box = [bx, by, bw, bh]
            
            # 5. 计算 IoU 重叠
            overlap = False
            for eb in boxes:
                if self._compute_iou(new_box, eb) > 0.1: # 保持原有的重叠阈值
                    overlap = True
                    break
            
            if not overlap:
                boxes.append(new_box)
        
        # 如果尝试多次仍未生成框，生成一个符合 0.2 面积比例的居中框作为保底
        if not boxes:
            target_area = total_img_area * 0.2
            ratio = (h / w) # 保持图像长宽比
            new_w = int((target_area / ratio) ** 0.5)
            new_h = int(new_w * ratio)
            # 边界保护
            new_w = min(new_w, w)
            new_h = min(new_h, h)
            boxes.append([(w - new_w)//2, (h - new_h)//2, new_w, new_h])
            
        return boxes

    def _compute_iou(self, box1, box2):
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        xA, yA = max(x1, x2), max(y1, y2)
        xB, yB = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        interArea = max(0, xB - xA) * max(0, yB - yA)
        return interArea / float(w1*h1 + w2*h2 - interArea + 1e-6)

    def _prepare_context_image(self, original_img: np.ndarray, crop_box: list, expand_ratio: float = 2.0):
        h, w = original_img.shape[:2]
        x, y, cw, ch = crop_box
        center_x, center_y = x + cw // 2, y + ch // 2
        context_w = max(int(cw * expand_ratio), 512)
        context_h = max(int(ch * expand_ratio), 512)
        x1 = max(0, center_x - context_w // 2)
        y1 = max(0, center_y - context_h // 2)
        x2 = min(w, center_x + context_w // 2)
        y2 = min(h, center_y + context_h // 2)
        context_img = original_img[y1:y2, x1:x2].copy()
        rel_x1 = x - x1
        rel_y1 = y - y1
        cv2.rectangle(context_img, (rel_x1, rel_y1), (rel_x1 + cw, rel_y1 + ch), (0, 0, 255), 3)
        return cv2.cvtColor(context_img, cv2.COLOR_BGR2RGB)

    def _encode_image(self, img_rgb):
        pil_img = Image.fromarray(img_rgb)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG")
        return buffer.getvalue()

    def _generate_single_channel_mask(self, boxes, original_shape, target_size=(512, 512)):
        h_orig, w_orig = original_shape[:2]
        h_tgt, w_tgt = target_size
        mask = np.zeros((h_tgt, w_tgt), dtype=np.uint8)
        scale_x = w_tgt / w_orig
        scale_y = h_tgt / h_orig
        
        for box in boxes:
            x, y, w, h = box
            x1 = max(0, int(x * scale_x))
            y1 = max(0, int(y * scale_y))
            x2 = min(w_tgt, int((x + w) * scale_x))
            y2 = min(h_tgt, int((y + h) * scale_y))
            mask[y1:y2, x1:x2] = 255
        return mask

    # ===========================
    # 核心业务逻辑
    # ===========================

    def analyze(self, image_input, region_boxes: list = None, dataset_name: str = "openearthmap") -> tuple:
        """
        分析区域并返回 1-3 个最合适的类别 + Mask
        """
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
        else:
            img = image_input
        if img is None: raise ValueError("无法读取图片")

        if region_boxes is None or len(region_boxes) == 0:
            region_boxes = self.generate_random_regions(img.shape, count_range=(1, 3))
        
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        candidate_classes = self.datasets[dataset_key]
        candidates_str = ", ".join(candidate_classes)

        prompt_text = f"""
        You are a remote sensing expert. I will provide {len(region_boxes)} image crop(s).
        Each crop shows a specific area marked with a RED RECTANGLE.
        
        Your task is to suggest **1 to 3** object categories that are **PHYSICALLY REASONABLE** to add into these red box areas.
        
        **Decision Logic:**
        1. **Context Check**: Is the background Water, Road, or Forest or land?
           - DO NOT suggest 'Building' inside a lake/river. Suggest 'Bareland' or 'Grassland' instead.
           - DO NOT block major highways.
        2. **Foreground Priority**: IF the area is suitable land:
           - **PRIORITY 1**: Suggest Foreground Objects (e.g., **Building**, **Greenhouse**, **Pool**, **Facility**).
        3. **Fallback**: Suggest background categories (e.g., Tree, Bareland) only if foreground is impossible or as secondary options.
        
        You MUST choose categories strictly from this list:
        [{candidates_str}]
        
        Return a JSON object with key "categories" containing a list of 1 to 2 strings.
        """
        
        content_parts = []
        if self.provider == "qwen":
            content_parts.append({"type": "text", "text": prompt_text})
            for i, box in enumerate(region_boxes):
                context_img_rgb = self._prepare_context_image(img, box)
                b64_img = base64.b64encode(self._encode_image(context_img_rgb)).decode('utf-8')
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})
                content_parts.append({"type": "text", "text": f"Region {i+1}"})
        elif self.provider == "gemini":
            gemini_contents = [prompt_text]
            for box in region_boxes:
                context_img_rgb = self._prepare_context_image(img, box)
                gemini_contents.append({"mime_type": "image/jpeg", "data": self._encode_image(context_img_rgb)})

        target_classes = []
        try:
            result_json = {}
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"}
                )
                result_json = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                response = self.client.models.generate_content(
                    model=self.model, contents=gemini_contents, config={"response_mime_type": "application/json"}
                )
                result_json = json.loads(response.text)

            raw_list = result_json.get("categories", [])
            for raw_cat in raw_list:
                matched = self._smart_match_category(raw_cat, candidate_classes)
                if matched and matched not in target_classes:
                    target_classes.append(matched)
            target_classes = target_classes[:2]

        except Exception as e:
            print(f"❌ VLM 调用异常: {e}")
            
        if not target_classes:
            fg_candidates = [c for c in candidate_classes if any(k.lower() in c.lower() for k in ["Building", "House", "Structure", "Pool"])]
            target_classes.append(random.choice(fg_candidates) if fg_candidates else random.choice(candidate_classes))

        mask_array = self._generate_single_channel_mask(region_boxes, img.shape)
        print(f"✅ VLM 建议: {target_classes}")
        return target_classes, region_boxes, mask_array


    def _find_closest_category(self, target: str, candidates: list, threshold: float = 0.6) -> str:
        """
        在 candidates 中寻找与 target 最相似的类别。
        逻辑：
        1. 优先检查包含关系 (如 'Tree' 匹配 'Coniferous Tree')。
        2. 计算字符序列相似度 (SequenceMatcher)。
        3. 如果最高分低于阈值，返回 None。
        """
        if not target or not candidates:
            return None
            
        target_lower = target.lower().strip()
        best_match = None
        best_score = 0.0
        
        for cand in candidates:
            cand_lower = cand.lower().strip()
            
            # 1. 包含关系 (权重最高，设为 1.0)
            # 防止 "Land" 匹配到 "Island" 这种不完全相关的，所以加了长度限制逻辑更好，
            # 但在这里，通常 "Agricultural Land" 和 "Land" 是相关的。
            if target_lower in cand_lower or cand_lower in target_lower:
                score = 1.0
                # 优先选择更长的词（信息量更大），或者根据具体需求调整
                # 这里简单处理：如果包含，直接视为极高相似度，但为了区分多个包含项，
                # 我们结合 SequenceMatcher 微调分数
                base_score = 1.0
            else:
                base_score = 0.0
                
            # 2. 序列相似度 (0.0 - 1.0)
            # 使用 difflib 计算编辑距离相似度
            matcher = difflib.SequenceMatcher(None, target_lower, cand_lower)
            similarity = matcher.ratio()
            
            # 综合得分 (包含关系给予加成)
            final_score = base_score * 0.5 + similarity * 0.5 + (0.5 if base_score > 0 else 0)
            
            if final_score > best_score:
                best_score = final_score
                best_match = cand
                
        if best_score >= threshold:
            return best_match
        return None 
    def suggest_transition_plan(self, image_input, existing_classes: list = None, instruction: str = None, constraints: str = "", dataset_name: str = "openearthmap") -> list:
        """
        ⚖️ 平衡调整版 VLM 规划：
        1. 聚焦核心变换: 鼓励 VLM 找出 1-2 个最符合语境的变换。
        2. 降低重绘幅度: Ratio 控制在 0.3 - 0.5 (响应"微调/低重绘幅度")。
        3. 严格保护建筑: 依然绝对禁止动 Building/Road。
        """
        # ===========================
        # 0. 定义黑名单 (严格保护前景)
        # ===========================
        FORBIDDEN_KEYWORDS = [
            "building","road"
        ]

        # ===========================
        # 1. 图片预处理
        # ===========================
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)

        h, w = img_rgb.shape[:2]
        if max(h, w) > 1024:
            scale = 1024 / max(h, w)
            img_rgb = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))

        # ===========================
        # 2. 准备候选类别
        # ===========================
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        all_valid_classes = self.datasets[dataset_key]

        # 过滤目标类别 (必须是背景)
        valid_background_targets = [
            c for c in all_valid_classes 
            if not any(f in c.lower() for f in FORBIDDEN_KEYWORDS)
        ]
        targets_str = ", ".join(valid_background_targets)

        # 过滤源类别
        if existing_classes:
            available_sources = [
                c for c in existing_classes 
                if not any(f in c.lower() for f in FORBIDDEN_KEYWORDS)
            ]
        else:
            available_sources = valid_background_targets
        
        sources_str = ", ".join(available_sources)

        if not available_sources:
            print("⚠️ No valid background classes detected. Returning empty plan.")
            return []

        # ===========================
        # 3. 构造 Prompt (⚖️ 调整 Ratio 范围)
        # ===========================
        prompt_text = f"""
        You are a remote sensing expert planning realistic ecological transitions.

        **Current Image Context:**
        - Detected Background Elements: [{sources_str}]
        - Available Target Textures: [{targets_str}]

        **Goal:** Suggest a logical transition plan based on the instruction.

        **Rules:**
        1. **PROTECT STRUCTURES:** NEVER change buildings, roads, or man-made structures.
        2. **FOCUS & SIMPLICITY:** Do NOT suggest too many random changes. Focus on the most natural ecological shift.
        3. **MODERATE IMPACT:** Suggest a **MODERATE RATIO (0.3 - 0.5)**. The change should be visible but preserve the underlying structure.
        4. **LOGICAL MAPPING:** - Good: Grass -> Soil (Drought), Forest -> Grass (Deforestation).
           - Avoid: Water -> Forest (Unlikely without specific instruction).

        **Instruction:** "{instruction if instruction else 'Simulate a natural seasonal or ecological change.'}"

        **Output JSON Example:**
        {{
            "plan": [ 
                {{"source": "DETECTED_CAT_A", "target": "TARGET_CAT_B", "ratio": 0.4}}
            ]
        }}
        """

        # ===========================
        # 4. API 调用
        # ===========================
        content_parts = []
        encoded_image = self._encode_image(img_rgb)
        
        if self.provider == "qwen":
            b64_img = base64.b64encode(encoded_image).decode('utf-8')
            content_parts = [
                {"type": "text", "text": prompt_text}, 
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
            ]
        elif self.provider == "gemini":
            content_parts = [prompt_text, {"mime_type": "image/jpeg", "data": encoded_image}]

        transition_plan = []
        try:
            result_json = {}
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, 
                    messages=[{"role": "user", "content": content_parts}], 
                    response_format={"type": "json_object"}
                )
                result_json = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                response = self.client.models.generate_content(
                    model=self.model, 
                    contents=content_parts, 
                    config={"response_mime_type": "application/json"}
                )
                result_json = json.loads(response.text)

            # ===========================
            # 5. 后处理与逻辑过滤
            # ===========================
            raw_plan = result_json.get("plan", [])
            print(f"🧐 [VLM Suggestion] Raw: {raw_plan}")

            for item in raw_plan:
                src = item.get("source", "")
                tgt = item.get("target", "")
                raw_ratio = float(item.get("ratio", 0.4)) # 默认值调整为 0.4
                
                clean_src = self._smart_match_category(src, all_valid_classes)
                clean_tgt = self._smart_match_category(tgt, all_valid_classes)
                
                if not clean_src or not clean_tgt or clean_src == clean_tgt: continue

                # A. 严格的前景/结构过滤
                is_src_bad = any(f in clean_src.lower() for f in FORBIDDEN_KEYWORDS)
                is_tgt_bad = any(f in clean_tgt.lower() for f in FORBIDDEN_KEYWORDS)
                
                if is_src_bad or is_tgt_bad:
                    print(f"⚠️ [Blocked] Foreground protection: {clean_src} -> {clean_tgt}")
                    continue
                
                # B. 源类别存在性校验
                if existing_classes:
                    is_valid_source = False
                    for existing in existing_classes:
                        if clean_src.lower() in existing.lower() or existing.lower() in clean_src.lower():
                            clean_src = existing 
                            is_valid_source = True
                            break
                    if not is_valid_source:
                        print(f"⚠️ [Skipped] Source not in existing classes: {clean_src}")
                        continue

                # C. 🔥 比例控制 (响应你的需求：0.3 - 0.5)
                # 限制最大为 0.5，最小为 0.3
                final_ratio = max(0.3, min(0.5, raw_ratio)) 

                transition_plan.append({
                    "source": clean_src,
                    "target": clean_tgt,
                    "ratio": final_ratio
                })

        except Exception as e:
            print(f"❌ Planning Failed: {e}")
            return []

        print(f"✅ [Final Plan] {transition_plan}")
        return transition_plan



    def suggest_mask_generation_plan(self, image_input, existing_classes: list = None, dataset_name: str = "openearthmap", restricted_classes: list = None) -> list:
        """
        🔥 激进全覆盖重绘版 (Aggressive & Exhaustive):
        1. 绝对黑名单: 剔除 Building 和 Road。
        2. 强制全覆盖: 输入中存在的其他所有类别 (树/水/土/车等)，必须全部重绘。
        3. 极高比例: 强制 Ratio >= 0.9。
        """
        # ===========================
        # 0. 定义绝对黑名单 (完全不重绘)
        # ===========================
        IGNORED_KEYWORDS = [
            "Building", "construction", "structure",  # 建筑
            "Road", "street", "highway", "track", "pavement","building","road", # 道路
            "non-change","background",  # 非变更类
        ]

        # ===========================
        # 1. 图片读取与缩放
        # ===========================
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)

        h, w = img_rgb.shape[:2]
        if max(h, w) > 1024:
            scale = 1024 / max(h, w)
            img_rgb = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))

        # ===========================
        # 2. 准备强制目标列表 (target_classes)
        # ===========================
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        all_valid_classes = self.datasets[dataset_key]
        
        # 如果没有提供 existing_classes，则退化为全集（风险较大，建议提供 existing_classes）
        candidates = existing_classes if (existing_classes and len(existing_classes) > 0) else all_valid_classes

        # 🔥 核心筛选：只保留非黑名单类别
        # 这就是我们要强制重绘的“任务清单”
        target_classes = [
            c for c in candidates 
            if not any(k in c.lower() for k in IGNORED_KEYWORDS)
        ]
        
        context_list_str = ", ".join(target_classes)

        if not target_classes:
            print("⚠️ No valid background classes to mask. (Only buildings/roads found?)")
            return []

        # ===========================
        # 3. 构造 Prompt (强制枚举模式)
        # ===========================
        prompt_text = f"""
        You are an expert in aggressive image augmentation.
        
        **Target List (MUST include ALL of these):** [{context_list_str}]
        **Ignored Elements:** Buildings and Roads.
        
        **Task:** Generate a masking plan that includes **EVERY SINGLE CATEGORY** from the "Target List" above.
        Do not skip any category. We need to repaint all of them.

        **Rules:**
        1. **Exhaustive:** If the list has 3 items, your JSON must have 3 entries.
        2. **Aggressive Ratio:** All ratios must be extremely high (0.90 - 1.0).
        
        **Output JSON:**
        {{ "mask_plan": [ {{"category": "Target_A", "ratio": 0.95}}, {{"category": "Target_B", "ratio": 0.98}} ] }}
        """

        # ===========================
        # 4. 调用 API
        # ===========================
        content_parts = []
        encoded_image = self._encode_image(img_rgb)
        if self.provider == "qwen":
            b64_img = base64.b64encode(encoded_image).decode('utf-8')
            content_parts = [{"type": "text", "text": prompt_text}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}]
        elif self.provider == "gemini":
            content_parts = [prompt_text, {"mime_type": "image/jpeg", "data": encoded_image}]

        mask_plan = []
        try:
            result_json = {}
            # ... (API 调用代码保持不变) ...
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"})
                result_json = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                response = self.client.models.generate_content(model=self.model, contents=content_parts, config={"response_mime_type": "application/json"})
                result_json = json.loads(response.text)

            raw_plan = result_json.get("mask_plan", [])
            print(f"🧐 [VLM Raw Suggestion] {raw_plan}")
            
            # 为了方便查找，把 VLM 的结果转成字典映射: { "grass": 0.95, "water": 0.92 }
            vlm_suggestions = {}
            for item in raw_plan:
                cat = item.get("category", "")
                ratio = float(item.get("ratio", 0.9))
                # 简单清洗一下键名，方便匹配
                clean_key = self._smart_match_category(cat, target_classes)
                if clean_key:
                    vlm_suggestions[clean_key] = ratio

        except Exception as e:
            print(f"❌ VLM 调用失败: {e}，将切换到强制默认模式。")
            vlm_suggestions = {}

        # ===========================
        # 5. 后处理 (强制全覆盖逻辑)
        # ===========================
        # 🔥 核心变更：这里的循环源头是 target_classes，而不是 raw_plan
        # 这保证了只要 target_classes 里有，就一定会被加入 plan
        
        for required_cat in target_classes:
            
            # 1. 尝试从 VLM 结果里找比例
            # (如果 VLM 给了，就用 VLM 的；如果没给，就用默认值)
            suggested_ratio = vlm_suggestions.get(required_cat, 0.95)
            
            # 2. 强制拉高比例 (User 要求的激进重绘)
            final_ratio = max(0.95, suggested_ratio)
            if final_ratio > 0.99: final_ratio = 0.99

            # 3. 再次确保不是黑名单 (虽然 target_classes 已经滤过了，双重保险)
            if any(k in required_cat.lower() for k in IGNORED_KEYWORDS):
                continue

            mask_plan.append({"category": required_cat, "ratio": final_ratio})

        print(f"✅ [Final Exhaustive Plan] {mask_plan}")
        return mask_plan
    def suggest_creative_layout(self, dataset_name: str = "openearthmap", scene_type: str = "random") -> tuple:
        """
        🎨 创意布局生成 (无原图参考):
        让 VLM 构思一个合理的遥感场景布局。
        Returns:
            prompt: 描述该场景的文字
            mask_plan: 包含类别和空间分布建议的列表
        """
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        all_valid_classes = self.datasets[dataset_key]
        
        # 场景类型引导
        scenes = ["urban residential", "industrial park", "rural farmland", "coastal town", "mountainous village"]
        chosen_scene = scene_type if scene_type != "random" else random.choice(scenes)

        prompt_text = f"""
        You are a remote sensing cartographer. Design a synthetic 512x512 satellite image layout for a '{chosen_scene}' scene.
        
        Available Categories: [{", ".join(all_valid_classes)}]
        
        **Task:**
        1. Pick 3-5 categories that logically co-exist in this scene.
        2. Describe their spatial distribution (e.g., "Buildings in the center, surrounded by Grassland, with a Road crossing horizontally").
        
        Return a JSON object:
        {{
            "scene_description": "A detailed descriptive prompt for the whole image",
            "layout": [
                {{"category": "category_name", "description": "where it is", "importance": 0.8}},
                ...
            ]
        }}
        """

        try:
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, 
                    messages=[{"role": "user", "content": prompt_text}],
                    response_format={"type": "json_object"}
                )
                result = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                response = self.client.models.generate_content(
                    model=self.model, 
                    contents=[prompt_text],
                    config={"response_mime_type": "application/json"}
                )
                result = json.loads(response.text)

            description = result.get("scene_description", f"A satellite view of {chosen_scene}")
            layout_plan = result.get("layout", [])
            
            # 过滤并修正类别名称
            final_plan = []
            for item in layout_plan:
                clean_cat = self._smart_match_category(item['category'], all_valid_classes)
                if clean_cat:
                    item['category'] = clean_cat
                    final_plan.append(item)
            
            print(f"🚀 [VLM Creative Layout] Type: {chosen_scene}")
            return description, final_plan

        except Exception as e:
            print(f"❌ Layout Generation Failed: {e}")
            return f"Satellite view of {chosen_scene}", []
    def suggest_disaster_damage_plan(self, image_input, existing_class_info: dict, instruction: str = None) -> tuple[list, dict]:
        """
        🏗️ [New Function] 灾害损伤模拟规划 (Disaster Damage Plan):
        
        功能:
        1. 检查 existing_class_info，如果没有损伤类别，自动追加 (Auto-Append)。
        2. 让 VLM 生成针对 building 的损伤比例计划 (minor/major/destroyed)。
        3. 返回 (plan, updated_class_info)。
        """
        import copy
        import cv2
        import json
        
        # ===========================
        # 0. 定义标准损伤类别配置 (xBD Standard)
        # ===========================
        DAMAGE_SPECS = [
            {'name': 'minor-damage', 'color': [154, 205, 50], 'hex': '#9ACD32'}, # 黄绿色
            {'name': 'major-damage', 'color': [255, 140, 0], 'hex': '#FF8C00'},  # 深橙色
            {'name': 'destroyed',    'color': [255, 0, 0],   'hex': '#FF0000'},  # 红色
            {'name': 'un-classified','color': [200, 200, 200],'hex': '#C8C8C8'}  # 浅灰色
        ]
        VALID_TARGET_NAMES = [spec['name'] for spec in DAMAGE_SPECS]

        # ===========================
        # 1. 动态扩展 Class Info
        # ===========================
        updated_class_info = copy.deepcopy(existing_class_info)
        existing_names = {v['name'].lower() for v in updated_class_info.values()}
        current_max_id = max(updated_class_info.keys()) if updated_class_info else 0
        
        print(f"🔄 [VLM] Checking class info extensions... (Current Max ID: {current_max_id})")
        for spec in DAMAGE_SPECS:
            if spec['name'].lower() not in existing_names:
                current_max_id += 1
                updated_class_info[current_max_id] = spec
                print(f"   ➕ Appended new class: ID {current_max_id} -> {spec['name']}")

        # ===========================
        # 2. 图片预处理
        # ===========================
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)

        h, w = img_rgb.shape[:2]
        if max(h, w) > 1024:
            scale = 1024 / max(h, w)
            img_rgb = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))

        # ===========================
        # 3. 构造 Prompt
        # ===========================
        instruction_text = instruction if instruction else "Simulate a disaster event causing mixed structural damage."
        
        prompt_text = f"""
        You are a disaster simulation expert. 
        **Task:** Analyze the image and instruction. Determine how to distribute the 'building' category into specific damage levels.
        
        **Available Damage Classes:**
        - "minor-damage" (Slight damage)
        - "major-damage" (Significant damage)
        - "destroyed" (Total destruction)
        - "un-classified" (Unclear)

        **Instruction:** "{instruction_text}"

        **Rules:**
        1. **SOURCE IS ALWAYS 'building':** You are splitting the building mask.
        2. **REALISTIC MIX:** Use a mix of minor, major, and destroyed based on the instruction intensity.
        3. **RATIO:** Sum of ratios <= 1.0. Remainder stays as original 'building'.

        **Output JSON Format:**
        {{
            "plan": [
                {{"source": "building", "target": "minor-damage", "ratio": 0.2}},
                {{"source": "building", "target": "destroyed", "ratio": 0.5}}
            ]
        }}
        """

        # ===========================
        # 4. API 调用
        # ===========================
        content_parts = []
        encoded_image = self._encode_image(img_rgb)
        
        if self.provider == "qwen":
            import base64
            b64_img = base64.b64encode(encoded_image).decode('utf-8')
            content_parts = [
                {"type": "text", "text": prompt_text}, 
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
            ]
            completion = self.client.chat.completions.create(
                model=self.model, 
                messages=[{"role": "user", "content": content_parts}], 
                response_format={"type": "json_object"}
            )
            result_json = json.loads(completion.choices[0].message.content)
        elif self.provider == "gemini":
            content_parts = [prompt_text, {"mime_type": "image/jpeg", "data": encoded_image}]
            response = self.client.models.generate_content(
                model=self.model, 
                contents=content_parts, 
                config={"response_mime_type": "application/json"}
            )
            result_json = json.loads(response.text)

        # ===========================
        # 5. 后处理
        # ===========================
        raw_plan = result_json.get("plan", [])
        print(f"🧐 [VLM Damage Plan] Raw: {raw_plan}")

        transition_plan = []
        total_ratio_check = 0.0

        for item in raw_plan:
            tgt = item.get("target", "").strip()
            raw_ratio = float(item.get("ratio", 0.0))
            
            matched_target = None
            for valid_name in VALID_TARGET_NAMES:
                if valid_name.lower() in tgt.lower():
                    matched_target = valid_name
                    break
            
            if not matched_target or raw_ratio <= 0.01: continue
            
            if total_ratio_check + raw_ratio > 1.0:
                raw_ratio = 1.0 - total_ratio_check
                if raw_ratio <= 0: break

            total_ratio_check += raw_ratio

            transition_plan.append({
                "source": "building", 
                "target": matched_target,
                "ratio": round(raw_ratio, 2)
            })

        print(f"✅ [Final Plan] {transition_plan}")
        return transition_plan, updated_class_info
    def register_new_dataset(self, dataset_name: str, class_map: Union[Dict, List]):
        """
        动态注册新的数据集类别信息。
        兼容以下几种输入格式：
        1. 简单的 Hex JSON: {"#FF0000": "Building", "#00FF00": "Tree"}
        2. 内部 Class Info: {0: {"name": "Building"}, 1: {"name": "Tree"}}
        3. 纯列表: ["Building", "Tree"]
        """
        class_names = []

        if isinstance(class_map, list):
            # 情况 3: 直接传入名称列表
            class_names = [str(c) for c in class_map]
            
        elif isinstance(class_map, dict):
            # 检查字典的值是什么类型
            first_val = next(iter(class_map.values())) if class_map else None
            
            if isinstance(first_val, dict) and "name" in first_val:
                # 情况 2: 内部格式 {id: {'name': 'xyz', ...}}
                # 按 key 排序后提取 name，保证顺序
                sorted_keys = sorted(class_map.keys())
                class_names = [class_map[k]['name'] for k in sorted_keys]
            else:
                # 情况 1: Hex 格式 {"#hex": "name"}
                # 直接提取 values 作为类别名
                class_names = list(class_map.values())

        # 更新数据集字典
        self.datasets[dataset_name] = class_names
        
        # 可选：更新前景关键词 (将新的类别名加入关键词库，防止 VLM 忽略)
        # 这里的逻辑比较简单粗暴，只要包含 Building/Road 等词根就认为是前景，这里仅作记录
        # 如果需要更智能的判断，可以不加这行
        # for name in class_names:
        #     self.foreground_keywords.add(name.capitalize())

        print(f"📦 VLM Dataset Updated: Registered '{dataset_name}' with {len(class_names)} classes.")
        return class_names
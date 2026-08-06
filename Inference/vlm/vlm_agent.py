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

            "xBD": list({
                "no-damage": 0, 
                "minor damage building": 1, 
                "major damage building": 2, 
                "destroyed building": 3, 
                "unclassified building": 4
            }.keys()),

            # ✅ 修改: SECOND 转为字典形式 {id: name}
            "SECOND": {
                "non-change": 0,
                "low vegetation": 1,
                "non-vegetated ground surface": 2,
                "tree": 3,
                "water": 4,
                "building": 5,
                "playground": 6
            },
            "HRSCD": {
                "no information": 0,
                "artificial surfaces": 1,
                "agricultural areas": 2,
                "forests": 3,
                "wetlands": 4,
                "water": 5
            }
        }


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
    def suggest_comprehensive_transition_plan_Second(self, image_input, mask_input, class_info, instruction: str = None, constraints: str = "", dataset_name: str = "openearthmap") -> list:
        # ==================== 局部常量定义 ====================
        # SECOND 类别映射（局部定义）
        SECOND_CATEGORY_MAP = {
            0: "non-change",
            1: "low vegetation",
            2: "non-vegetated ground surface",
            3: "tree",
            4: "water",
            5: "building",
            6: "playground"
        }
        # 禁止替换的类别名称
        FORBIDDEN_CATEGORIES = ["non-change", "playground"]
        # 优先推荐的中间类别
        PREFERRED_MIDDLE_CATEGORIES = ["low vegetation", "non-vegetated ground surface", "tree", "water"]
        # 需要减少替换的类别
        REDUCED_CATEGORIES = ["building"]
        # 基础禁止关键词（扩展包含SECOND禁止类别）
        FORBIDDEN_KEYWORDS = ["building", "construction", "pavement", "structure"] + FORBIDDEN_CATEGORIES

        # 1. 准备 Mask
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        if mask_input.shape[:2] != (h_ref, w_ref):
            mask_input = cv2.resize(mask_input, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)

        mask_vis_rgb, legend_str, detected_existing_classes = self._prepare_mask_visual_and_legend(mask_input, class_info)
        
        # 过滤检测到的类别：移除禁止的类别
        detected_existing_classes = [
            cls for cls in detected_existing_classes 
            if cls.lower() not in [c.lower() for c in FORBIDDEN_CATEGORIES]
        ]
        
        # 2. 计算主导背景 (Dominant Background)
        unique_ids, counts = np.unique(mask_input, return_counts=True)
        total_pixels = mask_input.size
        
        dominant_bg_name = "None"
        max_bg_count = 0
        
        for uid, count in zip(unique_ids, counts):
            # 优先适配SECOND类别映射
            c_name = SECOND_CATEGORY_MAP.get(uid, "")
            if not c_name:
                c_info = class_info.get(uid)
                if c_info is None: c_info = class_info.get(str(uid))
                c_name = c_info if isinstance(c_info, str) else (c_info.get('name') if c_info else "")
            
            # 跳过禁止类别和需要减少的建筑物（主导背景计算时弱化建筑）
            if (not c_name 
                or c_name.lower() in [c.lower() for c in FORBIDDEN_CATEGORIES]
                or c_name.lower() in [c.lower() for c in REDUCED_CATEGORIES]):
                continue
                
            if count > max_bg_count:
                max_bg_count = count
                dominant_bg_name = c_name
        
        dominant_ratio = max_bg_count / total_pixels
        dominant_info_str = ""
        if dominant_bg_name != "None":
            dominant_info_str = f"**DOMINANT BACKGROUND DETECTED:** '{dominant_bg_name}' (Covering {dominant_ratio:.1%} of image)."
            print(f"📊 [Analysis] Dominant Background: {dominant_bg_name} ({dominant_ratio:.1%})")

        # 3. 候选集：过滤禁止类别，优先中间类别
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        all_valid_classes = self.datasets[dataset_key]

        # 过滤规则：排除禁止类别 + 优先中间类别
        valid_background_targets = [
            c for c in all_valid_classes 
            if not any(f in c.lower() for f in FORBIDDEN_KEYWORDS)
            and any(mid_cls.lower() in c.lower() for mid_cls in PREFERRED_MIDDLE_CATEGORIES)
        ]
        # 兜底：如果中间类别为空，放宽到仅排除禁止类别（仍排除建筑）
        if not valid_background_targets:
            valid_background_targets = [
                c for c in all_valid_classes 
                if not any(f in c.lower() for f in FORBIDDEN_KEYWORDS)
                and not any(red in c.lower() for red in REDUCED_CATEGORIES)
            ]
        targets_str = ", ".join(valid_background_targets)

        # 4. Prompt：强化规则（禁止non-change/playground、优先中间类别、减少建筑）
        prompt_text = f"""
        You are a remote sensing expert planning ecological transitions.

        **Input Provided:**
        - **Semantic Layout Map**: Exact layout where **{legend_str}**.
        {dominant_info_str}

        **Task:** Suggest a COMPREHENSIVE transition plan based on the layout.
        **Available Target Pool:** [{targets_str}]

        **Strict Rules (MUST FOLLOW):**
        1. **SOURCE VALIDATION:** Only suggest changing a category if it appears in the Mask Legend.
        2. **FORBIDDEN CATEGORIES:** NEVER use 'non-change' or 'playground' as source or target.
        3. **MINIMIZE BUILDINGS:** Avoid any transitions involving 'building' (source or target).
        4. **PREFER MIDDLE CATEGORIES:** Prioritize transitions between these core categories: {', '.join(PREFERRED_MIDDLE_CATEGORIES)}.
        5. **TARGET THE DOMINANT CLASS:** If a dominant background is detected ({dominant_bg_name}), focus on transforming it.
        6. **RATIO CONTROL:**
        - **For Dominant Background ({dominant_bg_name}):** Use ratio 0.5.
        - **For Minor Backgrounds:** Use ratio 0.7.
        7. **QUANTITY:** Suggest 2 to 3 transitions max (only between middle categories).

        **Instruction:** "{instruction if instruction else 'Simulate a drastic seasonal or ecological change.'}"

        **Output JSON Example:**
        {{
            "plan": [ 
                {{"source": "low vegetation", "target": "tree", "ratio": 0.5}},
                {{"source": "non-vegetated ground surface", "target": "water", "ratio": 0.7}}
            ]
        }}
        """

        # 5. API Payload 构建
        content_parts = []
        if self.provider == "qwen":
            content_parts.append({"type": "text", "text": prompt_text})
            b64_mask = base64.b64encode(self._encode_image(mask_vis_rgb)).decode('utf-8')
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_mask}"}})
            content_parts.append({"type": "text", "text": "Semantic Layout Map"})
        elif self.provider == "gemini":
            content_parts = [prompt_text, {"mime_type": "image/jpeg", "data": self._encode_image(mask_vis_rgb)}]

        transition_plan = []
        try:
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"}
                )
                result_json = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                response = self.client.models.generate_content(
                    model=self.model, contents=content_parts, config={"response_mime_type": "application/json"}
                )
                result_json = json.loads(response.text)

            raw_plan = result_json.get("plan", [])
            print(f"🧐 [VLM Raw] {raw_plan}")

            for item in raw_plan:
                src = item.get("source", "")
                tgt = item.get("target", "")
                raw_ratio = float(item.get("ratio", 0.75))
                
                # 智能匹配类别（过滤禁止/建筑类别）
                clean_src = self._smart_match_category(src, all_valid_classes)
                clean_tgt = self._smart_match_category(tgt, all_valid_classes)
                
                # 过滤无效项：空值、同类别、禁止类别、建筑类别
                if (not clean_src or not clean_tgt or clean_src == clean_tgt
                    or clean_src.lower() in [c.lower() for c in FORBIDDEN_CATEGORIES + REDUCED_CATEGORIES]
                    or clean_tgt.lower() in [c.lower() for c in FORBIDDEN_CATEGORIES + REDUCED_CATEGORIES]):
                    continue

                # 验证源类别是否存在于检测结果中
                is_valid_source = False
                for existing in detected_existing_classes:
                    if clean_src.lower() in existing.lower() or existing.lower() in clean_src.lower():
                        clean_src = existing 
                        is_valid_source = True
                        break
                if not is_valid_source: continue

                # 修正比例（主导背景0.5，其他0.7）
                if (dominant_bg_name != "None" 
                    and (clean_src.lower() in dominant_bg_name.lower() 
                        or dominant_bg_name.lower() in clean_src.lower())):
                    final_ratio = 0.5
                else:
                    final_ratio = 0.7

                transition_plan.append({"source": clean_src, "target": clean_tgt, "ratio": final_ratio})

        except Exception as e:
            print(f"❌ Planning Failed: {e}")

        # ==================== 加权兜底机制（强化中间类别） ====================
        if not transition_plan:
            print("⚠️ [Fallback] VLM failed, initiating Weighted Transition Plan...")
            
            # 1. 筛选可用源：排除禁止类别+建筑
            available_sources = [
                c for c in detected_existing_classes 
                if c.lower() not in [x.lower() for x in FORBIDDEN_CATEGORIES + REDUCED_CATEGORIES]
            ]
            if not available_sources: return []

            # 2. 中间类别优先的权重配置（降低建筑权重，优先中间类别）
            CATEGORY_BUCKETS = {
                "low vegetation": ["low vegetation", "grass", "lawn", "meadow", "rangeland"],
                "non-vegetated ground": ["non-vegetated ground surface", "bare", "soil", "sand", "ground"],
                "tree": ["tree", "forest", "shrub", "brush", "canopy"],
                "water": ["water", "lake", "river", "pond"],
                "building": ["building", "house"]  # 低权重
            }
            # 权重配置：中间类别权重最高，建筑极低（几乎不选）
            CATEGORY_WEIGHTS = {
                "low vegetation": 30,
                "non-vegetated ground": 30,
                "tree": 25,
                "water": 15,
                "building": 1  # 极低权重减少建筑替换
            }

            # 3. 准备目标池（仅保留非禁止+中间类别）
            available_buckets = {k: [] for k in CATEGORY_BUCKETS}
            for cand in all_valid_classes:
                cand_lower = cand.lower()
                # 跳过禁止类别
                if any(f in cand_lower for f in FORBIDDEN_CATEGORIES):
                    continue
                # 匹配类别桶
                for cat_key, keywords in CATEGORY_BUCKETS.items():
                    if any(k in cand_lower for k in keywords):
                        available_buckets[cat_key].append(cand)
                        break
            
            # 过滤空桶+建筑桶（减少建筑）
            valid_buckets = [k for k, v in available_buckets.items() if len(v) > 0 and k != "building"]
            # 兜底：如果无中间类别，才包含建筑桶
            if not valid_buckets:
                valid_buckets = [k for k, v in available_buckets.items() if len(v) > 0]
            valid_weights = [CATEGORY_WEIGHTS[k] for k in valid_buckets]

            # 4. 生成计划（优先主导背景，仅中间类别）
            sources_to_process = []
            # 优先处理主导背景
            if dominant_bg_name != "None" and dominant_bg_name in available_sources:
                sources_to_process.append(dominant_bg_name)
                available_sources.remove(dominant_bg_name)
            
            # 随机取剩余源（最多2个，总计划不超过3个）
            random.shuffle(available_sources)
            sources_to_process.extend(available_sources[:2])

            for src in sources_to_process:
                # 确定比例
                is_dominant = (src == dominant_bg_name)
                ratio = 0.5 if is_dominant else 0.7

                # 加权选择目标（优先中间类别）
                if valid_buckets:
                    # 尝试3次避免源=目标
                    for _ in range(3):
                        chosen_bucket = random.choices(valid_buckets, weights=valid_weights, k=1)[0]
                        target_cand = random.choice(available_buckets[chosen_bucket])
                        if target_cand.lower() != src.lower():
                            transition_plan.append({"source": src, "target": target_cand, "ratio": ratio})
                            print(f"🎲 [Fallback] Plan: {src} -> {target_cand} (Ratio: {ratio})")
                            break
                else:
                    # 极端兜底：仅从非禁止类别中随机选
                    valid_targets = [c for c in all_valid_classes if c.lower() not in [x.lower() for x in FORBIDDEN_CATEGORIES]]
                    if valid_targets:
                        tgt = random.choice(valid_targets)
                        if tgt.lower() != src.lower():
                            transition_plan.append({"source": src, "target": tgt, "ratio": ratio})

        return transition_plan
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

    def _encode_image(self, img_rgb, max_size=1024, quality=85):
        """
        安全编码函数：
        1. 强制转换为 uint8 (处理 16-bit TIF 问题)
        2. 强制缩放尺寸 (处理 400 Bad Request Payload 过大问题)
        3. JPEG 压缩
        """
        # 1. 类型检查与转换 (uint16 -> uint8)
        if img_rgb.dtype != np.uint8:
            # 如果是 16位图像，归一化到 8位
            if img_rgb.max() > 255:
                img_rgb = (img_rgb / 256).astype(np.uint8)
            else:
                img_rgb = img_rgb.astype(np.uint8)

        # 2. 尺寸检查与缩放
        h, w = img_rgb.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            # 使用 INTER_AREA 进行缩小，效果更好
            img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 3. 转换为 PIL 并编码
        pil_img = Image.fromarray(img_rgb)
        buffer = io.BytesIO()
        # 转换为 RGB 模式（防止 RGBA 或其他模式导致 JPEG 保存失败）
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
            
        pil_img.save(buffer, format="JPEG", quality=quality)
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

    def analyze(self, image_input, mask_input, class_info, region_boxes: list = None, dataset_name: str = "openearthmap") -> tuple:
        """
        结合原图和语义图进行分析。
        """
        # --- 图片预处理 ---
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = image_input

        # --- Mask 可视化 ---
        # 即使 mask 尺寸不匹配也强制缩放对齐
        if mask_input.shape[:2] != img_rgb.shape[:2]:
            mask_input = cv2.resize(mask_input, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            
        mask_vis_rgb, legend_str, _ = self._prepare_mask_visual_and_legend(mask_input, class_info)

        # --- 准备候选集 ---
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        candidate_classes = self.datasets[dataset_key]
        candidates_str = ", ".join(candidate_classes)

        if region_boxes is None or len(region_boxes) == 0:
            region_boxes = self.generate_random_regions(img_rgb.shape, count_range=(1, 3))

        # --- 构造 Prompt ---
        prompt_text = f"""
        You are a remote sensing expert.
        I provide TWO images:
        1. **Satellite Image**: Real texture.
        2. **Semantic Mask**: Layout map where {legend_str}.
        
        I have marked {len(region_boxes)} crop regions with RED RECTANGLES in the Satellite Image.
        
        **Task:** Suggest **1 to 3** valid object categories to fill these red box areas.
        
        **Logic:**
        1. Check the Semantic Mask to see what surrounds the red box.
        2. Suggest categories that are physically compatible with the surroundings.
        3. Select ONLY from: [{candidates_str}]
        
        **Output JSON:**
        {{ "categories": ["CATEGORY_A", "CATEGORY_B"] }}
        """

        # --- 构造 Payload (双图) ---
        content_parts = []
        if self.provider == "qwen":
            content_parts.append({"type": "text", "text": prompt_text})
            # 图1: 原图 (带框)
            for i, box in enumerate(region_boxes):
                context_img_rgb = self._prepare_context_image(img_rgb, box)
                b64_img = base64.b64encode(self._encode_image(context_img_rgb)).decode('utf-8')
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})
                content_parts.append({"type": "text", "text": f"Region {i+1} Context"})
            
            # 图2: Mask
            b64_mask = base64.b64encode(self._encode_image(mask_vis_rgb)).decode('utf-8')
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_mask}"}})
            content_parts.append({"type": "text", "text": "Semantic Layout Map"})

        # Gemini 逻辑略 (结构类似)...

        # --- 调用 API ---
        target_classes = []
        try:
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"}
                )
                result_json = json.loads(completion.choices[0].message.content)
            
            raw_list = result_json.get("categories", [])
            for raw_cat in raw_list:
                matched = self._smart_match_category(raw_cat, candidate_classes)
                if matched and matched not in target_classes:
                    target_classes.append(matched)
            target_classes = target_classes[:2]

        except Exception as e:
            print(f"❌ VLM Analyze Error: {e}")

        # Fallback
        if not target_classes:
            target_classes.append(random.choice(candidate_classes))

        mask_array = self._generate_single_channel_mask(region_boxes, img_rgb.shape)
        return target_classes, region_boxes, mask_array

    def analyze_natural(self, image_input, mask_input, class_info, region_boxes: list = None, dataset_name: str = "openearthmap") -> tuple:
        """
        🔥 优化版：只使用 Semantic Mask 进行分析 (节省 Payload，避免 Error 400)
        包含高级加权兜底机制 (Weighted Fallback)
        """
        # 1. 准备 Mask 可视化
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        
        if mask_input.shape[:2] != (h_ref, w_ref):
            mask_input = cv2.resize(mask_input, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)
            
        # 生成 Mask 可视化图与图例
        mask_vis_rgb, legend_str, _ = self._prepare_mask_visual_and_legend(mask_input, class_info)

        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        candidate_classes = self.datasets[dataset_key]
        candidates_str = ", ".join(candidate_classes)

        # 生成随机框
        if region_boxes is None or len(region_boxes) == 0:
            region_boxes = self.generate_random_regions((h_ref, w_ref), count_range=(1, 3))

        # 2. 构造 Prompt
        prompt_text = self._generate_nature_biased_prompt(
            legend_str=legend_str, 
            candidates_str=candidates_str, 
            num_boxes=len(region_boxes)
        )

        # 3. 构造 Payload (单图模式：只传带红框的 Mask)
        content_parts = []
        if self.provider == "qwen":
            content_parts.append({"type": "text", "text": prompt_text})
            # 在 Mask 可视化图上画框
            for i, box in enumerate(region_boxes):
                context_mask_rgb = self._prepare_context_image(mask_vis_rgb, box)
                b64_img = base64.b64encode(self._encode_image(context_mask_rgb)).decode('utf-8')
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})
                content_parts.append({"type": "text", "text": f"Region {i+1} Layout Context"})
            
        elif self.provider == "gemini":
            content_parts = [prompt_text]
            for box in region_boxes:
                 context_mask_rgb = self._prepare_context_image(mask_vis_rgb, box)
                 content_parts.append({"mime_type": "image/jpeg", "data": self._encode_image(context_mask_rgb)})
            content_parts.append({"mime_type": "image/jpeg", "data": self._encode_image(mask_vis_rgb)})

        # 4. 调用 API
        target_classes = []
        try:
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"}
                )
                result_json = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                 response = self.client.models.generate_content(
                    model=self.model, contents=content_parts, config={"response_mime_type": "application/json"}
                )
                 result_json = json.loads(response.text)
            
            raw_list = result_json.get("categories", [])
            for raw_cat in raw_list:
                matched = self._smart_match_category(raw_cat, candidate_classes)
                if matched and matched not in target_classes:
                    target_classes.append(matched)
            target_classes = target_classes[:2]

        except Exception as e:
            print(f"❌ VLM Analyze Error: {e}")

        # =======================================================
        # 🛡️ 高级加权兜底机制 (Weighted Fallback)
        # =======================================================
        if not target_classes:
            print("⚠️ [Fallback] VLM failed, initiating Weighted Nature Selection...")
            
            # 1. 定义大类关键词映射 (Keyword Mapping)
            # 越靠前的关键词匹配优先级越高
            CATEGORY_BUCKETS = {
                "grass": ["grass", "lawn", "field", "pasture", "meadow", "rangeland", "vegetation", "agriculture", "plowed", "crop"],
                "bare": ["bare", "soil", "sand", "ground", "earth", "rock", "desert", "pervious", "dirt"],
                "tree": ["tree", "forest", "wood", "shrub", "brush", "canopy"],
                "water": ["water", "lake", "river", "pond", "sea", "ocean"],
                "building": ["building", "house", "structure", "roof", "impervious", "developed", "construction"]
            }

            # 2. 定义目标概率权重 (Target Weights)

            CATEGORY_WEIGHTS = {
                "water": 20,
                "tree": 20,
                "bare": 20,
                "grass": 20,
                "building": 30
            }

            # 3. 将当前数据集的 candidate_classes 分桶
            available_buckets = {k: [] for k in CATEGORY_BUCKETS}
            
            for cand in candidate_classes:
                cand_lower = cand.lower()
                matched = False
                for cat_key, keywords in CATEGORY_BUCKETS.items():
                    if any(k in cand_lower for k in keywords):
                        available_buckets[cat_key].append(cand)
                        matched = True
                        break # 一个词只归一类，优先匹配前面的
                
                # 如果完全没匹配上（比如 'unknown'），暂时忽略或放入 building 作为兜底
                if not matched:
                    # 也可以选择放入 building 或者忽略，这里选择忽略以保持纯净
                    pass

            # 4. 构建可用的权重池
            valid_categories = []
            valid_weights = []

            for cat_key, weight in CATEGORY_WEIGHTS.items():
                if len(available_buckets[cat_key]) > 0:
                    valid_categories.append(cat_key)
                    valid_weights.append(weight)

            # 5. 执行加权随机选择
            if valid_categories:
                # random.choices 会自动处理权重的归一化
                chosen_category_key = random.choices(valid_categories, weights=valid_weights, k=1)[0]
                # 在选中的大类中，随机选一个具体的子类 (例如选中 'grass' 大类，再从 ['rangeland', 'agriculture'] 中选一个)
                final_choice = random.choice(available_buckets[chosen_category_key])
                print(f"🎲 [Fallback Logic] Selected Category: '{chosen_category_key}' -> '{final_choice}'")
                target_classes.append(final_choice)
            else:
                # 极端情况：数据集里连这些基本词都没有（极少见），完全随机
                fallback_random = random.choice(candidate_classes)
                print(f"🎲 [Fallback Logic] No keywords matched, fully random: {fallback_random}")
                target_classes.append(fallback_random)
        
        mask_array = self._generate_single_channel_mask(region_boxes, (h_ref, w_ref))
        return target_classes, region_boxes, mask_array

    def weighted_nature_selection(self, image_input, mask_input, class_info, region_boxes: list = None, dataset_name: str = "openearthmap") -> tuple:
        """
        🔥 独立的加权兜底机制
        接口与 analyze_natural 保持一致，只包含加权随机选择部分
        """
        print("🎲 [Weighted Selection] Initiating weighted category selection...")
        
        # 获取候选类别（与 analyze_natural 保持一致）
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        candidate_classes = self.datasets[dataset_key]
        
        # 生成随机框（与 analyze_natural 保持一致）
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        if region_boxes is None or len(region_boxes) == 0:
            region_boxes = self.generate_random_regions((h_ref, w_ref), count_range=(1, 3))
        
        # 1. 定义大类关键词映射
        CATEGORY_BUCKETS = {
            "grass": ["grass", "lawn", "field", "pasture", "meadow", "rangeland", "vegetation", "agriculture", "plowed", "crop"],
            "bare": ["bare", "soil", "sand", "ground", "earth", "rock", "desert", "pervious", "dirt"],
            "tree": ["tree", "forest", "wood", "shrub", "brush", "canopy"],
            "water": ["water", "lake", "river", "pond", "sea", "ocean"],
            "building": ["building", "house", "structure", "roof", "impervious", "developed", "construction"]
        }
        
        # 2. 定义目标概率权重 (确保类别均匀分布)
        CATEGORY_WEIGHTS = {
            "water": 5,
            "tree": 20,
            "bare": 20,
            "grass": 10,
            "building": 40
        }

        # 3. 将候选类别分桶
        available_buckets = {k: [] for k in CATEGORY_BUCKETS}
        
        for cand in candidate_classes:
            cand_lower = cand.lower()
            matched = False
            for cat_key, keywords in CATEGORY_BUCKETS.items():
                if any(k in cand_lower for k in keywords):
                    available_buckets[cat_key].append(cand)
                    matched = True
                    break # 一个词只归一类，优先匹配前面的
            
            # 如果完全没匹配上，暂时忽略
            if not matched:
                pass

        # 4. 构建可用的权重池
        valid_categories = []
        valid_weights = []

        for cat_key, weight in CATEGORY_WEIGHTS.items():
            if len(available_buckets[cat_key]) > 0:
                valid_categories.append(cat_key)
                valid_weights.append(weight)

        # 5. 执行平衡加权随机选择
        target_classes = []
        num_targets = 2  # 与 analyze_natural 保持一致，选择2个类别
        
        if valid_categories:
            # 确保至少选择num_targets个不同的类别
            selected_categories = []
            
            for i in range(min(num_targets, len(valid_categories))):
                if i == 0:
                    # 第一轮选择：使用加权随机
                    chosen_category_key = random.choices(valid_categories, weights=valid_weights, k=1)[0]
                else:
                    # 后续选择：优先选择与前面不同的类别
                    remaining_categories = [cat for cat in valid_categories if cat not in selected_categories]
                    if remaining_categories:
                        remaining_weights = [CATEGORY_WEIGHTS[cat] for cat in remaining_categories]
                        chosen_category_key = random.choices(remaining_categories, weights=remaining_weights, k=1)[0]
                    else:
                        # 如果没有不同的类别了，从已选类别中随机选择
                        chosen_category_key = random.choice(selected_categories)
                
                final_choice = random.choice(available_buckets[chosen_category_key])
                selected_categories.append(chosen_category_key)
                target_classes.append(final_choice)
            
            print(f"🎲 [Weighted Selection] Selected categories: {selected_categories}")
            print(f"🎲 [Weighted Selection] Final choices: {target_classes}")
        else:
            # 极端情况：数据集里连这些基本词都没有，完全随机
            target_classes = random.sample(candidate_classes, min(num_targets, len(candidate_classes)))
            print(f"🎲 [Weighted Selection] No keywords matched, fully random: {target_classes}")
        
        # 6. 最终检查：确保选择的类别在 class_info 范围内
        valid_target_classes = []
        
        # 处理 class_info 的不同结构
        if isinstance(class_info, dict):
            # 如果 class_info 是字典，检查键
            class_info_keys = list(class_info.keys())
            # 检查是否是数字键（类别ID映射）
            if all(isinstance(k, (int, float)) for k in class_info_keys):
                # 如果是数字键，使用值中的 'name' 字段作为类别名称
                class_names = []
                for v in class_info.values():
                    if isinstance(v, dict) and 'name' in v:
                        class_names.append(str(v['name']))
                    else:
                        class_names.append(str(v))
            else:
                # 如果是字符串键，直接使用键
                class_names = [str(k) for k in class_info_keys]
        elif isinstance(class_info, list):
            # 如果 class_info 是列表，直接使用
            class_names = [str(item) for item in class_info]
        else:
            # 其他情况，尝试转换为字符串列表
            class_names = [str(class_info)] if class_info else []
        
        print(f"🔍 [Class Info] Available class names: {class_names}")
        
        for target_class in target_classes:
            # 检查类别是否在 class_info 中
            target_lower = str(target_class).lower()
            class_names_lower = [str(name).lower() for name in class_names]
            
            # 使用更宽松的匹配策略
            matched = False
            for name_lower in class_names_lower:
                # 检查目标类别是否包含在类别名称中，或者类别名称是否包含在目标类别中
                if (target_lower in name_lower) or (name_lower in target_lower):
                    valid_target_classes.append(target_class)
                    matched = True
                    break
            
            if not matched:
                print(f"⚠️ [Weighted Selection] '{target_class}' not in class_info, skipping")
        
        # 如果有效类别不足，补充随机选择
        if len(valid_target_classes) < num_targets:
            if class_names:
                while len(valid_target_classes) < num_targets and class_names:
                    random_class = random.choice(class_names)
                    if random_class not in valid_target_classes:
                        valid_target_classes.append(random_class)
                        print(f"🔄 [Weighted Selection] Added random class: '{random_class}'")
            else:
                # 如果没有可用的类别，使用候选类别
                while len(valid_target_classes) < num_targets and candidate_classes:
                    random_class = random.choice(candidate_classes)
                    if random_class not in valid_target_classes:
                        valid_target_classes.append(random_class)
                        print(f"🔄 [Weighted Selection] Added random candidate: '{random_class}'")
        
        # 生成mask（与 analyze_natural 保持一致）
        mask_array = self._generate_single_channel_mask(region_boxes, (h_ref, w_ref))
        
        return valid_target_classes[:num_targets], region_boxes, mask_array

    def analyze_natural_SECOND(self, image_input, mask_input, class_info, region_boxes: list = None, dataset_name: str = "openearthmap") -> tuple:
        """
        🔥 优化版：只使用 Semantic Mask 进行分析 (节省 Payload，避免 Error 400)
        包含高级加权兜底机制 (Weighted Fallback)，适配 SECOND 类别体系，优先推荐建筑物
        """
        # ==================== 局部常量定义（SECOND 类别体系） ====================
        SECOND_CATEGORY_MAP = {
            0: "non-change",
            1: "low vegetation",
            2: "non-vegetated ground surface",
            3: "tree",
            4: "water",
            5: "building",
            6: "playground"
        }
        # 优先推荐的核心类别：建筑物
        PREFERRED_CATEGORY = "building"
        # SECOND类别对应的关键词桶（适配建筑物优先）
        SECOND_CATEGORY_BUCKETS = {
            "building": ["building", "construction", "structure"],  # 建筑物（最高优先级）
            "low vegetation": ["low vegetation", "grass", "lawn", "meadow"],
            "non-vegetated ground surface": ["bare", "soil", "sand", "ground"],
            "tree": ["tree", "forest", "shrub", "brush"],
            "water": ["water", "lake", "river", "pond"],
            "playground": ["playground"],
            "non-change": ["non-change"]
        }
        # 权重配置：建筑物权重最高，其他类别低权重
        SECOND_WEIGHTS = {
            "building": 80,          # 最高优先级
            "low vegetation": 5,
            "non-vegetated ground surface": 5,
            "tree": 5,
            "water": 4,
            "playground": 0,         # 不推荐
            "non-change": 0          # 不推荐
        }

        # 1. 准备 Mask 可视化
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        
        if mask_input.shape[:2] != (h_ref, w_ref):
            mask_input = cv2.resize(mask_input, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)
            
        # 生成 Mask 可视化图与图例（适配 SECOND 类别）
        mask_vis_rgb, legend_str, _ = self._prepare_mask_visual_and_legend(mask_input, class_info)

        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        candidate_classes = self.datasets[dataset_key]
        
        # 过滤候选类别：优先保留建筑物相关，排除 non-change/playground
        filtered_candidates = [
            cls for cls in candidate_classes 
            if any(key in cls.lower() for key in SECOND_CATEGORY_BUCKETS["building"])
            or cls.lower() in [v for k, v in SECOND_CATEGORY_MAP.items() if k not in [0, 6]]
        ]
        # 兜底：如果过滤后为空，使用原候选集
        if not filtered_candidates:
            filtered_candidates = candidate_classes
        candidates_str = ", ".join(filtered_candidates)

        # 生成随机框
        if region_boxes is None or len(region_boxes) == 0:
            region_boxes = self.generate_random_regions((h_ref, w_ref), count_range=(1, 3))

        # 2. 构造 Prompt（强化建筑物优先推荐）
        prompt_text = self._generate_nature_biased_prompt(
            legend_str=legend_str, 
            candidates_str=candidates_str, 
            num_boxes=len(region_boxes)
        )
        # 追加建筑物优先的提示
        prompt_text += f"""
        ### 关键补充规则（必须遵守）：
        1. 优先推荐 '{PREFERRED_CATEGORY}'（建筑物）相关类别，这是最高优先级。
        2. 禁止推荐 'non-change' (0) 和 'playground' (6) 类别。
        3. 输出结果中至少包含1个建筑物相关类别，最多返回2个类别。
        """

        # 3. 构造 Payload (单图模式：只传带红框的 Mask)
        content_parts = []
        if self.provider == "qwen":
            content_parts.append({"type": "text", "text": prompt_text})
            # 在 Mask 可视化图上画框
            for i, box in enumerate(region_boxes):
                context_mask_rgb = self._prepare_context_image(mask_vis_rgb, box)
                b64_img = base64.b64encode(self._encode_image(context_mask_rgb)).decode('utf-8')
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})
                content_parts.append({"type": "text", "text": f"Region {i+1} Layout Context"})
            
        elif self.provider == "gemini":
            content_parts = [prompt_text]
            for box in region_boxes:
                context_mask_rgb = self._prepare_context_image(mask_vis_rgb, box)
                content_parts.append({"mime_type": "image/jpeg", "data": self._encode_image(context_mask_rgb)})
            content_parts.append({"mime_type": "image/jpeg", "data": self._encode_image(mask_vis_rgb)})

        # 4. 调用 API
        target_classes = []
        try:
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"}
                )
                result_json = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                response = self.client.models.generate_content(
                    model=self.model, contents=content_parts, config={"response_mime_type": "application/json"}
                )
                result_json = json.loads(response.text)
            
            raw_list = result_json.get("categories", [])
            for raw_cat in raw_list:
                matched = self._smart_match_category(raw_cat, filtered_candidates)
                # 过滤：只保留建筑物相关或其他有效类别，排除 non-change/playground
                if (matched and matched not in target_classes 
                    and not any(key in matched.lower() for key in ["non-change", "playground"])):
                    target_classes.append(matched)
            
            # 强制保证建筑物优先：如果结果中无建筑物，补充一个
            has_building = any(key in cls.lower() for cls in target_classes for key in SECOND_CATEGORY_BUCKETS["building"])
            if not has_building and len(filtered_candidates) > 0:
                # 从候选集中找建筑物相关类别补充
                building_candidates = [
                    cls for cls in filtered_candidates 
                    if any(key in cls.lower() for key in SECOND_CATEGORY_BUCKETS["building"])
                ]
                if building_candidates:
                    target_classes.insert(0, building_candidates[0])
            
            # 限制最多2个类别
            target_classes = target_classes[:2]

        except Exception as e:
            print(f"❌ VLM Analyze Error: {e}")

        # =======================================================
        # 🛡️ 高级加权兜底机制 (Weighted Fallback) - 建筑物优先
        # =======================================================
        if not target_classes:
            print("⚠️ [Fallback] VLM failed, initiating Building-Priority Weighted Selection...")
            
            # 1. 将当前数据集的 candidate_classes 按 SECOND 体系分桶
            available_buckets = {k: [] for k in SECOND_CATEGORY_BUCKETS}
            
            for cand in candidate_classes:
                cand_lower = cand.lower()
                # 跳过 non-change/playground
                if any(key in cand_lower for key in ["non-change", "playground"]):
                    continue
                    
                matched = False
                for cat_key, keywords in SECOND_CATEGORY_BUCKETS.items():
                    if any(k in cand_lower for k in keywords):
                        available_buckets[cat_key].append(cand)
                        matched = True
                        break # 一个词只归一类，优先匹配前面的

            # 2. 构建可用的权重池（过滤空桶）
            valid_categories = []
            valid_weights = []
            for cat_key, weight in SECOND_WEIGHTS.items():
                if len(available_buckets[cat_key]) > 0 and weight > 0:
                    valid_categories.append(cat_key)
                    valid_weights.append(weight)

            # 3. 执行加权随机选择（建筑物权重最高）
            if valid_categories:
                # 第一次选择：优先选建筑物
                chosen_category_key = random.choices(valid_categories, weights=valid_weights, k=1)[0]
                final_choice = random.choice(available_buckets[chosen_category_key])
                target_classes.append(final_choice)
                
                # 第二次选择：可选其他类别（避免重复）
                if len(valid_categories) > 1:
                    # 移除已选类别，重新计算权重
                    remaining_cats = [c for c in valid_categories if c != chosen_category_key]
                    remaining_weights = [SECOND_WEIGHTS[c] for c in remaining_cats]
                    if remaining_cats:
                        second_cat = random.choices(remaining_cats, weights=remaining_weights, k=1)[0]
                        second_choice = random.choice(available_buckets[second_cat])
                        target_classes.append(second_choice)
            else:
                # 极端情况：数据集里无有效类别，完全随机（排除 non-change/playground）
                valid_candidates = [
                    cls for cls in candidate_classes 
                    if not any(key in cls.lower() for key in ["non-change", "playground"])
                ]
                if valid_candidates:
                    fallback_random = random.choice(valid_candidates)
                    print(f"🎲 [Fallback Logic] No valid buckets, random choice: {fallback_random}")
                    target_classes.append(fallback_random)
                else:
                    # 终极兜底：选第一个候选
                    target_classes = candidate_classes[:1]
            
            # 限制最多2个类别
            target_classes = target_classes[:2]
        
        mask_array = self._generate_single_channel_mask(region_boxes, (h_ref, w_ref))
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
        4. **LOGICAL MAPPING:** - Good: Grass -> Soil (Drought), Forest -> Grass (Deforestation).Grass->Water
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
            "Road", "street", "highway", "track", "pavement","building","road" # 道路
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
        You are an expert in  image augmentation.
        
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
    def suggest_balanced_mask_plan(self, image_input, mask_input, class_info, dataset_name: str = "openearthmap", restricted_classes: list = None) -> list:
        """
        🔥 优化版：只使用 Semantic Mask 进行规划
        包含兜底机制：对所有非 Building 类别，如果 VLM 未覆盖，强制使用 0.2-0.4 的比例。
        """
        # 0. 定义忽略关键词 (Building 相关)
        IGNORED_KEYWORDS = ["Building", "construction", "structure", "pavement"]

        # 1. 准备 Mask
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        if mask_input.shape[:2] != (h_ref, w_ref):
            mask_input = cv2.resize(mask_input, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)

        mask_vis_rgb, legend_str, detected_existing_classes = self._prepare_mask_visual_and_legend(mask_input, class_info)

        # 2. 候选集筛选 (Target = Existing - Ignored)
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        all_valid_classes = self.datasets[dataset_key]
        
        potential_targets = [
            c for c in detected_existing_classes 
            if not any(k.lower() in c.lower() for k in IGNORED_KEYWORDS)
        ]
        
        if not potential_targets:
            print("⚠️ No valid background classes found in Mask (Only buildings?).")
            return []

        targets_str = ", ".join(potential_targets)

        # 3. Prompt (移除 Satellite Image 描述)
        # [修改 1] 更新 Prompt 中的指导比例为 0.2 - 0.4
        prompt_text = f"""
        You are an expert in image augmentation.
        
        **Input:**
        - Semantic Layout Map (Legend: {legend_str}).
        
        **Detected Backgrounds in Layout:** [{targets_str}]
        **Ignored:** Buildings and Structures.
        
        **Task:** Generate a masking plan for the Detected Backgrounds.
        We want to refresh these areas with SUBTLE variations.

        **Rules:**
        1. **Coverage:** Include ALL detected background categories from the list above.
        2. **Ratio:** Low/Subtle (0.2 - 0.4).
        
        **Output JSON Example:**
        {{ "mask_plan": [ {{"category": "DETECTED_CLASS_A", "ratio": 0.35}} ] }}
        """

        # 4. Payload (只传 Mask)
        content_parts = []
        if self.provider == "qwen":
            content_parts.append({"type": "text", "text": prompt_text})
            b64_mask = base64.b64encode(self._encode_image(mask_vis_rgb)).decode('utf-8')
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_mask}"}})
            content_parts.append({"type": "text", "text": "Semantic Layout Map"})
        elif self.provider == "gemini":
            content_parts = [prompt_text, {"mime_type": "image/jpeg", "data": self._encode_image(mask_vis_rgb)}]

        # 5. API 调用与解析
        vlm_suggestions = {}
        try:
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"})
                result_json = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                response = self.client.models.generate_content(model=self.model, contents=content_parts, config={"response_mime_type": "application/json"})
                result_json = json.loads(response.text)
            
            raw_plan = result_json.get("mask_plan", [])
            print(f"🧐 [VLM Suggestion] {raw_plan}")
            
            for item in raw_plan:
                cat = item.get("category", "")
                ratio = float(item.get("ratio", 0.3))
                clean_key = self._smart_match_category(cat, all_valid_classes)
                if clean_key:
                    vlm_suggestions[clean_key] = ratio

        except Exception as e:
            print(f"❌ VLM Failed: {e}")
            vlm_suggestions = {}

        # =======================================================
        # 6. 生成最终计划 (含 Fallback 机制)
        # =======================================================
        mask_plan = []
        
        for required_cat in potential_targets:
            # 标准化名称匹配
            matched_name = self._smart_match_category(required_cat, all_valid_classes)
            if not matched_name: continue

            if matched_name in vlm_suggestions:
                # ✅ 情况 A: VLM 给出了建议
                suggested_ratio = vlm_suggestions[matched_name]
                # [修改 2] 限制 VLM 的建议在 0.2 - 0.4 范围内
                final_ratio = max(0.0, min(suggested_ratio, 0.1))
            else:
                # 🛡️ 情况 B: Fallback (VLM 没给建议，或 VLM 挂了)
                # [修改 3] 强制对所有非 Building 类别进行重绘，比例 0.2 - 0.4
                final_ratio = random.uniform(0.0, 0.1)
                print(f"⚠️ [Fallback] Force masking '{matched_name}' with ratio {final_ratio:.2f}")

            mask_plan.append({"category": matched_name, "ratio": final_ratio})

        print(f"✅ [Balanced Plan] {mask_plan}")
        return mask_plan
    

    def suggest_comprehensive_transition_plan(self, image_input, mask_input, class_info, instruction: str = None, constraints: str = "", dataset_name: str = "openearthmap") -> list:
        FORBIDDEN_KEYWORDS = ["building", "construction", "pavement", "structure"]

        # 1. 准备 Mask
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        if mask_input.shape[:2] != (h_ref, w_ref):
            mask_input = cv2.resize(mask_input, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)

        mask_vis_rgb, legend_str, detected_existing_classes = self._prepare_mask_visual_and_legend(mask_input, class_info)
        
        # 2. 计算主导背景 (Dominant Background)
        unique_ids, counts = np.unique(mask_input, return_counts=True)
        total_pixels = mask_input.size
        
        dominant_bg_name = "None"
        max_bg_count = 0
        
        for uid, count in zip(unique_ids, counts):
            c_info = class_info.get(uid)
            if c_info is None: c_info = class_info.get(str(uid))
            c_name = c_info if isinstance(c_info, str) else (c_info.get('name') if c_info else "")
            
            if not c_name: continue
            if uid == 255 or any(f in c_name.lower() for f in FORBIDDEN_KEYWORDS):
                continue
                
            if count > max_bg_count:
                max_bg_count = count
                dominant_bg_name = c_name
        
        dominant_ratio = max_bg_count / total_pixels
        dominant_info_str = ""
        if dominant_bg_name != "None":
            dominant_info_str = f"**DOMINANT BACKGROUND DETECTED:** '{dominant_bg_name}' (Covering {dominant_ratio:.1%} of image)."
            print(f"📊 [Analysis] Dominant Background: {dominant_bg_name} ({dominant_ratio:.1%})")

        # 3. 候选集
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        all_valid_classes = self.datasets[dataset_key]

        valid_background_targets = [c for c in all_valid_classes if not any(f in c.lower() for f in FORBIDDEN_KEYWORDS)]
        targets_str = ", ".join(valid_background_targets)

        # 4. Prompt
        prompt_text = f"""
        You are a remote sensing expert planning ecological transitions.

        **Input Provided:**
        - **Semantic Layout Map**: Exact layout where **{legend_str}**.
        
        {dominant_info_str}

        **Task:** Suggest a COMPREHENSIVE transition plan based on the layout.
        **Available Target Pool:** [{targets_str}]

        **Rules:**
        1. **SOURCE VALIDATION:** Only suggest changing a category if it appears in the Mask Legend.
        2. **PROTECT STRUCTURES:** NEVER change Buildings/Roads.
        3. **TARGET THE DOMINANT CLASS:** If a dominant background is detected (e.g., {dominant_bg_name}), you strongly consider transforming it to change the scene's atmosphere.
        4. **RATIO CONTROL:**
           - **For Dominant Background ({dominant_bg_name}):** Use ratio **0.5**.
           - **For Minor Backgrounds:** Use ratio **0.7**.
        5. **QUANTITY:** Suggest 2 to 3 transitions max.

        **Instruction:** "{instruction if instruction else 'Simulate a drastic seasonal or ecological change.'}"

        **Output JSON Example:**
        {{
            "plan": [ 
                {{"source": "DOMINANT_CLASS", "target": "NEW_TARGET", "ratio": 0.5}},
                {{"source": "MINOR_CLASS", "target": "ANOTHER_TARGET", "ratio": 0.7}}
            ]
        }}
        """

        # 5. API Payload
        content_parts = []
        if self.provider == "qwen":
            content_parts.append({"type": "text", "text": prompt_text})
            b64_mask = base64.b64encode(self._encode_image(mask_vis_rgb)).decode('utf-8')
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_mask}"}})
            content_parts.append({"type": "text", "text": "Semantic Layout Map"})
        elif self.provider == "gemini":
            content_parts = [prompt_text, {"mime_type": "image/jpeg", "data": self._encode_image(mask_vis_rgb)}]

        transition_plan = []
        try:
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"}
                )
                result_json = json.loads(completion.choices[0].message.content)
            elif self.provider == "gemini":
                response = self.client.models.generate_content(
                    model=self.model, contents=content_parts, config={"response_mime_type": "application/json"}
                )
                result_json = json.loads(response.text)

            raw_plan = result_json.get("plan", [])
            print(f"🧐 [VLM Raw] {raw_plan}")

            for item in raw_plan:
                src = item.get("source", "")
                tgt = item.get("target", "")
                raw_ratio = float(item.get("ratio", 0.75))
                
                clean_src = self._smart_match_category(src, all_valid_classes)
                clean_tgt = self._smart_match_category(tgt, all_valid_classes)
                
                if not clean_src or not clean_tgt or clean_src == clean_tgt: continue

                is_valid_source = False
                for existing in detected_existing_classes:
                    if clean_src.lower() in existing.lower() or existing.lower() in clean_src.lower():
                        clean_src = existing 
                        is_valid_source = True
                        break
                
                if not is_valid_source: continue

                if any(f in clean_src.lower() for f in FORBIDDEN_KEYWORDS) or \
                   any(f in clean_tgt.lower() for f in FORBIDDEN_KEYWORDS):
                    continue
                
                # VLM 结果的比例修正
                if dominant_bg_name != "None" and (clean_src.lower() in dominant_bg_name.lower() or dominant_bg_name.lower() in clean_src.lower()):
                    final_ratio = 0.3 # 强制定为 0.5
                else:
                    final_ratio = 0.5 # 强制定为 0.7

                transition_plan.append({"source": clean_src, "target": clean_tgt, "ratio": final_ratio})

        except Exception as e:
            print(f"❌ Planning Failed: {e}")

        # =======================================================
        # 🛡️ 高级加权兜底机制 (Weighted Fallback)
        # =======================================================
        if not transition_plan:
            print("⚠️ [Fallback] VLM failed, initiating Weighted Transition Plan...")
            
            # 1. 筛选可用源 (非 Building)
            available_sources = [c for c in detected_existing_classes if not any(f in c.lower() for f in FORBIDDEN_KEYWORDS)]
            
            if not available_sources: return []

            # 2. 定义目标权重桶 (同 analyze_natural)
            CATEGORY_BUCKETS = {
                "grass": ["grass", "lawn", "field", "pasture", "meadow", "rangeland", "vegetation", "agriculture", "plowed", "crop"],
                "bare": ["bare", "soil", "sand", "ground", "earth", "rock", "desert", "pervious", "dirt"],
                "tree": ["tree", "forest", "wood", "shrub", "brush", "canopy"],
                "water": ["water", "lake", "river", "pond", "sea", "ocean"],
                "building": ["building", "house"] 
            }
            # 目标概率: 草地=裸地 > 树 > 水 > 建筑(极低)
            CATEGORY_WEIGHTS = { "water": 10,"tree":20,"building": 15,"grass":15,"bare":15}

            # 3. 准备目标池
            available_buckets = {k: [] for k in CATEGORY_BUCKETS}
            for cand in all_valid_classes:
                for cat_key, keywords in CATEGORY_BUCKETS.items():
                    if any(k in cand.lower() for k in keywords):
                        available_buckets[cat_key].append(cand)
                        break
            
            valid_target_categories = [k for k, v in available_buckets.items() if len(v) > 0]
            valid_target_weights = [CATEGORY_WEIGHTS[k] for k in valid_target_categories]

            # 4. 生成计划 (限制 2-3 个)
            # 优先处理主导背景
            sources_to_process = []
            if dominant_bg_name != "None" and dominant_bg_name in available_sources:
                sources_to_process.append(dominant_bg_name)
                available_sources.remove(dominant_bg_name)
            
            # 随机打乱剩余源，取前 1-2 个
            random.shuffle(available_sources)
            sources_to_process.extend(available_sources[:2]) # 最多再加2个，总共不超过3个

            for src in sources_to_process:
                # 确定比例
                is_dominant = (src == dominant_bg_name)
                ratio = 0.5 if is_dominant else 0.7

                # 加权选择目标
                if valid_target_categories:
                    # 尝试 3 次以避免 Source == Target
                    for _ in range(3):
                        chosen_bucket = random.choices(valid_target_categories, weights=valid_target_weights, k=1)[0]
                        target_cand = random.choice(available_buckets[chosen_bucket])
                        if target_cand.lower() != src.lower():
                            transition_plan.append({"source": src, "target": target_cand, "ratio": ratio})
                            print(f"🎲 [Fallback] Plan: {src} -> {target_cand} (Ratio: {ratio})")
                            break
                else:
                    # 极端兜底：完全随机
                    tgt = random.choice(all_valid_classes)
                    if tgt != src:
                        transition_plan.append({"source": src, "target": tgt, "ratio": ratio})

        return transition_plan
    
    def suggest_random_transition_planV2(self, image_input, mask_input, class_info, instruction: str = None, constraints: str = "", dataset_name: str = "openearthmap") -> list:
        import cv2
        import numpy as np
        import random

        # --- 1. Mask 扫描：获取当前图中所有可用 Source ---
        # (保持原有的 Mask 读取逻辑不变)
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        if mask_input.shape[:2] != (h_ref, w_ref):
            mask_input = cv2.resize(mask_input, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)

        unique_ids = np.unique(mask_input)
        available_sources = []
        
        # Source 黑名单 (仅技术性过滤)
        SOURCE_FORBIDDEN = ["unknown", "void", "occlusion", "255"]

        for uid in unique_ids:
            if uid == 255: continue 
            
            c_info = class_info.get(uid)
            if c_info is None: c_info = class_info.get(str(uid))
            c_name = c_info if isinstance(c_info, str) else (c_info.get('name') if c_info else "")
            
            if not c_name: continue
            if any(f in c_name.lower() for f in SOURCE_FORBIDDEN):
                continue
            
            available_sources.append(c_name)

        if not available_sources:
            return []

        # --- 2. 定义转移矩阵 (基于提供的图片) ---
        # 图片中的 Target 集合
        TARGET_POOL_GENERAL = ["Bareland", "Rangeland", "Developed space", "Tree", "Water", "Agriculture land"]
        TARGET_POOL_ROAD    = ["Bareland", "Developed space", "Road", "Tree", "Water"]
        TARGET_POOL_BUILDING= ["Developed space", "Tree", "Water", "Building"]

        def get_transition_probs(source_name):
            s_lower = source_name.lower()
            
            # 逻辑 A: Building 行 (0.25 x 4)
            # 规则: Building -> Dev(0.25), Tree(0.25), Water(0.25), Building(0.25)
            if "building" in s_lower or "house" in s_lower or "structure" in s_lower:
                return TARGET_POOL_BUILDING, [0.25, 0.25, 0.25, 0.25]
            
            # 逻辑 B: Road 行 (0.20 x 5)
            # 规则: Road -> Bareland(0.2), Dev(0.2), Road(0.2), Tree(0.2), Water(0.2)
            elif "road" in s_lower or "highway" in s_lower:
                return TARGET_POOL_ROAD, [0.2, 0.2, 0.2, 0.2, 0.2]
            
            # 逻辑 C: 其他所有行 (Bareland, Rangeland, Dev, Tree, Water, Agri)
            # 规则: 均分到 6 类 (不含 Road 和 Building)，概率约为 0.166
            else:
                prob = 1.0 / len(TARGET_POOL_GENERAL)
                return TARGET_POOL_GENERAL, [prob] * len(TARGET_POOL_GENERAL)

        # --- 3. 生成计划 ---
        transition_plan = []

        # 这里的逻辑是：对 Mask 中出现的每一个类别，都按照矩阵概率生成一个变换目标
        # 如果你想限制变换数量，可以保留之前的 random.sample 逻辑
        # 这里默认处理所有检测到的有效类别
        
        for src in available_sources:
            # 1. 获取该 Source 对应的 Target 候选池和概率
            candidates, probabilities = get_transition_probs(src)
            
            # 2. 根据概率采样 Target
            target = np.random.choice(candidates, p=probabilities)
            
            # 3. 确定变换强度 (Ratio)
            # 如果 Source 和 Target 相同 (例如 Building -> Building)，属于风格/纹理微调，Ratio 较低
            # 如果 Source 和 Target 不同 (例如 Building -> Water)，属于语义变换，Ratio 较高
            is_same_class = (src.lower() in target.lower()) or (target.lower() in src.lower())
            
            if is_same_class:
                # 同类变换 (0.2 ~ 0.4)
                ratio = round(random.uniform(0.2, 0.4), 2)
            else:
                # 异类变换 (0.5 ~ 0.8)
                ratio = round(random.uniform(0.5, 0.8), 2)

            transition_plan.append({
                "source": src,
                "target": target,
                "ratio": ratio
            })
            # print(f"🎲 [Matrix-Plan] {src} -> {target} (Ratio: {ratio})")

        return transition_plan

    def suggest_random_transition_plan(self, image_input, mask_input, class_info, instruction: str = None, constraints: str = "", dataset_name: str = "openearthmap") -> list:
        import cv2
        import numpy as np
        import random
        import math

        # --- 配置：关键词过滤系统 ---
        
        # 1. Source 黑名单 (仅技术性过滤)
        SOURCE_FORBIDDEN = ["unknown", "void", "occlusion", "255"]
        
        # 2. 结构性关键词 (触发同类变换逻辑)
        STRUCTURAL_KEYWORDS = ["building", "house", "structure", "developed", "urban", "settlement", "construction", "road", "pavement"]

        # 3. Target 白名单 (全面开放)
        TARGET_ALLOWED_KEYWORDS = [
            # 自然类
            "land", "grass", "tree", "forest", "water", "lake", "river", "sea", 
            "field", "soil", "sand", "rock", "marsh", "wetland", "shrub",
            "vegetation", "brushwood", "lignous", "natural", "snow", 
            # 农业类
            "agri", "crop", "farm", "cultivated", "plowed", "vineyard", "plantation",
            # 人工/开发类
            "developed", "urban", "settlement", "building", "house", "structure",
            "road", "highway", "pavement", "impervious", "construction"
        ]
        
        TARGET_FORBIDDEN_KEYWORDS = ["unknown", "void", "occlusion", "255", "background"]

        # --- 1. Mask 扫描：获取当前图中所有可用 Source ---
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        if mask_input.shape[:2] != (h_ref, w_ref):
            mask_input = cv2.resize(mask_input, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)

        unique_ids = np.unique(mask_input)
        available_sources = []

        for uid in unique_ids:
            if uid == 255: continue 
            
            c_info = class_info.get(uid)
            if c_info is None: c_info = class_info.get(str(uid))
            c_name = c_info if isinstance(c_info, str) else (c_info.get('name') if c_info else "")
            
            if not c_name: continue
            if any(f in c_name.lower() for f in SOURCE_FORBIDDEN):
                continue
            
            available_sources.append(c_name)

        if not available_sources:
            return []

        # --- 2. 动态构建 Target 候选池 ---
        dataset_key = dataset_name.lower()
        if hasattr(self, 'datasets') and dataset_key in self.datasets:
            raw_candidates = self.datasets[dataset_key]
        else:
            raw_candidates = [
                "bareland", "rangeland", "forest", "water", 
                "agriculture land", "developed space", "road", "building"
            ]

        valid_targets = []
        for cand in raw_candidates:
            c_lower = cand.lower()
            is_allowed = any(allowed in c_lower for allowed in TARGET_ALLOWED_KEYWORDS)
            is_forbidden = any(forbidden in c_lower for forbidden in TARGET_FORBIDDEN_KEYWORDS)
            if is_allowed and not is_forbidden:
                valid_targets.append(cand)

        if not valid_targets:
            valid_targets = ["Water", "Forest", "Agriculture Land", "Developed Space"]

        # --- 3. 生成计划 (双轨制) ---
        transition_plan = []

        # 数量控制：至少 80%
        total_src_count = len(available_sources)
        min_count = math.ceil(total_src_count * 0.8) 
        num_sources_to_mod = random.randint(min_count, total_src_count)
        
        selected_sources = random.sample(available_sources, num_sources_to_mod)

        for src in selected_sources:
            # 判断是否为结构性物体 (建筑/道路)
            is_structure = any(k in src.lower() for k in STRUCTURAL_KEYWORDS)
            
            # 🎲 策略 A: 结构性微调 (Structural Variation)
            # 如果是建筑，有 60% 的概率进行同类变换 (如 Building->Building)，用于改变风格/纹理
            if is_structure and random.random() < 0.2:
                tgt = src # 默认同类变换
                
                # 尝试在 Target 池中找其他建筑词汇 (增加文本多样性，例如 House -> Building)
                struct_targets = [t for t in valid_targets if any(k in t.lower() for k in STRUCTURAL_KEYWORDS)]
                if struct_targets and random.random() < 0.3:
                    tgt = random.choice(struct_targets)
                
                # ⬇️ 关键：结构微调使用低 Ratio (0.1 ~ 0.3)，避免破坏轮廓
                ratio = round(random.uniform(0.1, 0.3), 2)
                
                transition_plan.append({
                    "source": src,
                    "target": tgt,
                    "ratio": ratio
                })
                # print(f"🏗️ [Plan-Struct] {src} -> {tgt} (Ratio: {ratio})")

            # 🎲 策略 B: 自然/剧烈变换 (Natural/Drastic Change)
            # 适用于自然地物，或者 40% 概率下的建筑拆除 (Building -> Forest)
            else:
                # 分裂逻辑 (1分2)
                split_count = 2 if random.random() < 0.3 else 1
                
                if len(valid_targets) >= split_count:
                    # 排除自己 (Source != Target)
                    possible_tgts = [t for t in valid_targets if t.lower() != src.lower()]
                    if not possible_tgts: possible_tgts = valid_targets 
                    final_targets = random.sample(possible_tgts, min(len(possible_tgts), split_count))
                else:
                    final_targets = valid_targets

                # ⬆️ 关键：自然变换使用高 Ratio (0.4 ~ 0.8)
                if len(final_targets) > 1:
                    total_change_ratio = random.uniform(0.6, 0.8)
                    ratio_1 = round(total_change_ratio * random.uniform(0.3, 0.5), 2)
                    ratio_2 = round(total_change_ratio - ratio_1, 2)
                    ratios = [ratio_1, ratio_2]
                else:
                    ratios = [round(random.uniform(0.4, 0.8), 2)]

                for i, tgt in enumerate(final_targets):
                    current_ratio = ratios[i] if i < len(ratios) else 0.5
                    transition_plan.append({
                        "source": src,
                        "target": tgt,
                        "ratio": current_ratio
                    })

        return transition_plan
    def suggest_random_transition_plan_V3(self, image_input, mask_input, class_info, instruction: str = None, constraints: str = "", dataset_name: str = "openearthmap") -> list:
        import cv2
        import numpy as np
        import random

        # --- 1. 定义目标候选列表 (Flair Dataset) ---
        # 包含了你要求的所有类别
        target_candidates = [
            'building', 'pervious surface', 'road', 'bare soil', 'water',
            'coniferous trees', 'deciduous trees', 'brushwood', 'vineyard',
            'grass', 'agricultural vegetation', 'plowed land', 'swimming pool',
            'snow', 'cut', 'mixed', 'lignous', 'greenhouse'
        ]

        # 过滤掉不需要处理的 Source ID (如背景、未知区域)
        # 假设 0 是背景，255 是忽略区域，根据你的数据集调整
        IGNORE_IDS = [0, 255] 
        MIN_COMPONENT_AREA = 200  # 忽略太小的噪点斑块 (像素数)

        # --- 2. 扫描所有连通域 (Connected Components) ---
        h, w = mask_input.shape[:2]
        unique_ids = np.unique(mask_input)
        
        # 存储所有候选斑块信息: {'source_name': str, 'area': int, 'total_class_area': int}
        all_components = []

        for uid in unique_ids:
            if uid in IGNORE_IDS:
                continue

            # 获取类名
            c_info = class_info.get(uid) or class_info.get(str(uid))
            source_name = c_info if isinstance(c_info, str) else (c_info.get('name') if c_info else "")
            if not source_name: 
                continue

            # 创建该类别的二值 Mask
            class_mask = (mask_input == uid).astype(np.uint8)
            total_class_area = np.sum(class_mask)
            
            if total_class_area == 0:
                continue

            # 计算连通域
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(class_mask, connectivity=8)

            # 遍历该类别的每一个斑块 (label 0 是背景，跳过)
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                
                # 只保留面积足够大的斑块
                if area > MIN_COMPONENT_AREA:
                    all_components.append({
                        "source_name": source_name,
                        "component_area": area,
                        "total_class_area": total_class_area
                    })

        # --- 3. 随机选择 2-3 个斑块 ---
        if not all_components:
            return []

        # 随机决定修改 2 个还是 3 个 (如果斑块总数不够，就全选)
        num_to_change = random.randint(2, 3)
        num_to_change = min(num_to_change, len(all_components))
        
        selected_components = random.sample(all_components, num_to_change)

        # --- 4. 生成变换计划 ---
        # 使用字典来合并相同 Source -> Target 的请求
        # key: (source, target), value: accumulated_ratio
        plan_dict = {}

        for comp in selected_components:
            src = comp["source_name"]
            
            # 随机选择一个目标类别 (排除自身)
            possible_targets = [t for t in target_candidates if t.lower() != src.lower()]
            if not possible_targets:
                continue
            
            target = random.choice(possible_targets)

            # 计算该斑块占整个类别的比例
            # 例如：这个房子占所有房子面积的 0.05
            ratio = comp["component_area"] / comp["total_class_area"]
            
            # 稍微放大一点比例，防止因为边缘像素导致 mask 没覆盖全
            ratio = min(1.0, ratio * 1.05) 

            # 记录到计划中
            key = (src, target)
            if key in plan_dict:
                plan_dict[key] += ratio
            else:
                plan_dict[key] = ratio

        # --- 5. 格式化输出 ---
        transition_plan = []
        for (src, tgt), ratio in plan_dict.items():
            transition_plan.append({
                "source": src,
                "target": tgt,
                "ratio": round(min(1.0, ratio), 4) # 确保不超过 1.0
            })

        return transition_plan

    def suggest_random_transition_plan_V2(self, image_input, mask_input, class_info, instruction: str = None, constraints: str = "", dataset_name: str = "openearthmap") -> list:
        import cv2
        import numpy as np
        import random
        import math

        # --- 1. 比例控制配置表 (你可以根据需求修改这里的数值) ---
        # min/max 控制该类地物被替换的面积比例
        ratio_config = {
            "bareland":         {"min": 0.3, "max": 0.6},
            "rangeland":        {"min": 0.4, "max": 0.7},
            "developed space":  {"min": 0.4, "max": 0.6},
            "road":             {"min": 0.05, "max": 0.15},
            "tree":             {"min": 0.5, "max": 0.7},
            "water":            {"min": 0.5, "max": 0.7}, # 水体通常希望变动小一些
            "agriculture land": {"min": 0.5, "max": 0.8},
            "building":         {"min": 0.1, "max": 0.4},
            "default":          {"min": 0.2, "max": 0.5}  # 兜底配置
        }

        # 过滤配置
        SOURCE_FORBIDDEN = ["unknown", "void", "occlusion", "255"]
        TARGET_FORBIDDEN_KEYWORDS = ["unknown", "void", "occlusion", "255", "background"]

        # --- 2. Mask 扫描：获取当前图中存在的 Source ---
        h_ref, w_ref = image_input.shape[:2] if hasattr(image_input, 'shape') else (512, 512)
        if mask_input.shape[:2] != (h_ref, w_ref):
            mask_input = cv2.resize(mask_input, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)

        unique_ids = np.unique(mask_input)
        available_sources = []

        for uid in unique_ids:
            if uid == 255: continue 
            c_info = class_info.get(uid) or class_info.get(str(uid))
            c_name = c_info if isinstance(c_info, str) else (c_info.get('name') if c_info else "")
            
            if not c_name or any(f in c_name.lower() for f in SOURCE_FORBIDDEN):
                continue
            available_sources.append(c_name)

        if not available_sources:
            return []

        # --- 3. 获取 Target 候选池 ---
        dataset_key = dataset_name.lower()
        if hasattr(self, 'datasets') and dataset_key in self.datasets:
            raw_candidates = self.datasets[dataset_key]
        else:
            raw_candidates = list(ratio_config.keys())
            if "default" in raw_candidates: raw_candidates.remove("default")

        valid_targets = [cand for cand in raw_candidates if not any(f in cand.lower() for f in TARGET_FORBIDDEN_KEYWORDS)]

        # --- 4. 生成变换计划 ---
        transition_plan = []
        
        # 随机选择 80%~100% 的现有类别进行变换
        num_to_mod = math.ceil(len(available_sources) * random.uniform(0.8, 1.0))
        selected_sources = random.sample(available_sources, num_to_mod)

        for src in selected_sources:
            src_lower = src.lower()
            
            # A. 获取该类别的比例范围
            # 匹配配置表，如果没找到则使用 default
            conf = ratio_config.get(src_lower, ratio_config["default"])
            target_ratio = round(random.uniform(conf["min"], conf["max"]), 2)

            # B. 决定是 1 变 1 还是 1 变 2 (增加多样性)
            split_count = 2 if random.random() < 0.3 else 1
            possible_tgts = [t for t in valid_targets if t.lower() != src_lower]
            
            if not possible_tgts:
                continue
                
            final_targets = random.sample(possible_tgts, min(len(possible_tgts), split_count))

            # C. 分配比例
            if len(final_targets) > 1:
                # 将总比例拆分给两个目标
                r1 = round(target_ratio * random.uniform(0.4, 0.6), 2)
                r2 = round(target_ratio - r1, 2)
                ratios = [r1, r2]
            else:
                ratios = [target_ratio]

            for i, tgt in enumerate(final_targets):
                if ratios[i] > 0:
                    transition_plan.append({
                        "source": src,
                        "target": tgt,
                        "ratio": ratios[i]
                    })

        return transition_plan
    
    def _prepare_mask_visual_and_legend(self, mask_input: np.ndarray, class_info: dict) -> tuple:
        """
        1. 将灰度 Mask 转为 RGB 可视化图。
        2. 根据 Mask 中实际存在的 ID，生成图例文字。
        3. 返回: (RGB图像, 图例字符串, 实际存在的类别名称列表)
        """
        if mask_input is None or class_info is None:
            return None, "", []

        # 定义一组易于区分的颜色 (RGB)
        distinct_colors = [
            ((255, 0, 0), "Red"), ((0, 255, 0), "Green"), ((0, 0, 255), "Blue"),
            ((255, 255, 0), "Yellow"), ((255, 0, 255), "Magenta"), ((0, 255, 255), "Cyan"),
            ((255, 128, 0), "Orange"), ((128, 0, 128), "Purple"), ((0, 128, 128), "Teal"),
            ((128, 128, 0), "Olive"), ((128, 0, 0), "Maroon"), ((0, 128, 0), "Dark Green")
        ]

        h, w = mask_input.shape[:2]
        rgb_vis = np.zeros((h, w, 3), dtype=np.uint8)
        
        # 获取 Mask 中实际存在的 ID (排除 255 忽略区域)
        unique_ids = np.unique(mask_input)
        legend_parts = []
        present_class_names = [] # 记录当前图中实际有的类别名
        
        for i, class_id in enumerate(unique_ids):
            if class_id == 255: continue 
            
            # 1. 循环取色
            color_rgb, color_name = distinct_colors[i % len(distinct_colors)]
            
            # 2. 上色
            rgb_vis[mask_input == class_id] = color_rgb
            
            # 3. 解析类别名称
            # 兼容 class_info = {1: "name"} 或 {1: {"name": "name"}}
            info = class_info.get(class_id)
            if info is None:
                # 尝试转字符串key查找
                info = class_info.get(str(class_id), f"Unknown_{class_id}")
                
            class_name = info if isinstance(info, str) else info.get('name', f"Class_{class_id}")
            
            legend_parts.append(f"{color_name}='{class_name}'")
            present_class_names.append(class_name)

        legend_text = ", ".join(legend_parts)
        return rgb_vis, legend_text, present_class_names
    
    def _generate_nature_biased_prompt(self, legend_str: str, candidates_str: str, num_boxes: int) -> str:
        """
        构建偏向自然地物（生态优先）的提示词。
        优先推荐：Water, Forest, Grassland, Bareland 等自然类别。
        """
        # 定义高优先级的自然关键词
        PRIORITY_CLASSES = ["Water", "Forest", "Grassland", "Bareland", "Vegetation", "Soil","Building"]
        
        prompt = f"""
        You are a remote sensing expert specializing in **Ecological Restoration** and **Nature Synthesis**.
        
        **Input Data:**
        1. **Satellite Image**: Real world context.
        2. **Semantic Mask**: Layout context where {legend_str}.
        
        I have marked {num_boxes} regions with RED RECTANGLES.
        
        **Task:** Suggest **1 to 3** object categories to fill these regions.
        
        **🔥 CRITICAL PRIORITY (Nature First):**
        You MUST prioritize suggesting **Natural Elements** to replace or fill the area, even if the surroundings are urban.
        
        **High Priority Categories:**
        - **Water** (Lake, River, Pond)
        - **Forest** (Trees, Woods)
        - **Grassland** (Lawn, Field)
        - **Bareland** (Soil, Sand, Ground)
        - **Building**(Building,House)
        
        **Decision Logic:**
        1. **Context Check:** look at the semantic mask. 
           - If surrounded by buildings, can we add a **Park (Grass/Trees)** or a **Pond (Water)**?
           - If surrounded by nature, continue extending **Forest** or **Water**.
           - If surrounded by Large scale vacant land,we add some **Buillding** and Other Category.
        2. **Avoid Structures:** Unless absolutely necessary, AVOID suggesting 'Building' or 'Road'. 
           - We want to increase green/blue space.
        
        **Select ONLY from available candidates:** [{candidates_str}]
        
        **Output JSON:**
        {{ "categories": ["Preferred_Nature_Category_1", "Preferred_Nature_Category_2"] }}
        """
        return prompt


    def suggest_playground_region(self, image_input, mask_input, class_info) -> tuple:
        """
        🚀 [New Function] 智能选址：寻找图中合适的空地生成 Playground 遮罩
        包含两级策略：
        1. VLM 视觉规划 (优先，明确要求长方形)
        2. 语义规则搜索 (兜底，强制生成长方形)
        """
        # --- 0. 基础配置 ---
        AVOID_KEYWORDS = ['building', 'house', 'structure', 'road', 'pavement', 'water', 'river', 'lake']
        
        # 1. 图像预处理
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = image_input

        h, w = img_rgb.shape[:2]
        
        # 准备语义图
        if mask_input.shape[:2] != (h, w):
            mask_input = cv2.resize(mask_input, (w, h), interpolation=cv2.INTER_NEAREST)
        
        mask_vis_rgb, legend_str, _ = self._prepare_mask_visual_and_legend(mask_input, class_info)

        # 2. 尝试 VLM 规划
        target_box = None
        try:
            # 构造 Prompt (强调 Rectangular)
            prompt_text = f"""
            You are an urban planner. 
            **Task:** Find ONE suitable **RECTANGULAR** empty area in the satellite image to build a 'Playground' (e.g., a soccer field or sports ground).
            
            **Constraints:**
            1. **Location:** The area should be flat (e.g., currently Grass, Bareland, or empty soil). 
            2. **Avoidance:** Strictly AVOID buildings, roads, or dense forests.
            3. **Shape:** MUST be a **RECTANGLE** (Width != Height), NOT a square.
            4. **Size:** The shorter side > 100 pixels, longer side > 250 pixels.
            5. **Boundary:** Stay within image ({w}x{h}).
            
            **Input Reference:**
            - Semantic Mask Legend: {legend_str}
            
            **Output Format (JSON ONLY):**
            {{ "playground_box": [x, y, width, height] }}
            """

            # 构造 Payload
            content_parts = []
            if self.provider == "qwen":
                content_parts.append({"type": "text", "text": prompt_text})
                b64_img = base64.b64encode(self._encode_image(img_rgb)).decode('utf-8')
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})
                b64_mask = base64.b64encode(self._encode_image(mask_vis_rgb)).decode('utf-8')
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_mask}"}})
            
            # 调用 API
            if self.provider == "qwen":
                completion = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": content_parts}], response_format={"type": "json_object"}
                )
                result_json = json.loads(completion.choices[0].message.content)
                target_box = result_json.get("playground_box")

            # 校验与修正
            if target_box and len(target_box) == 4:
                bx, by, bw, bh = target_box
                # 简单限制范围
                bw = max(150, min(int(bw), 350))
                bh = max(150, min(int(bh), 350))
                bx = max(0, min(int(bx), w - bw))
                by = max(0, min(int(by), h - bh))
                target_box = [bx, by, bw, bh]
            else:
                raise ValueError("VLM returned invalid box")

        except Exception as e:
            print(f"⚠️ VLM 选址失败 ({e})，启动智能语义搜索兜底 (长方形模式)...")
            
            # --- 🔥 核心修改：基于语义规则的长方形搜索 ---
            
            # 1. 识别避让 ID
            avoid_ids = []
            for k, v in class_info.items():
                c_name = v['name'] if isinstance(v, dict) else v
                if any(bad in c_name.lower() for bad in AVOID_KEYWORDS):
                    avoid_ids.append(int(k))
            
            # 2. 蒙特卡洛采样 (50次)
            best_candidate = None
            
            for _ in range(50):
                # 🔥 强制生成长方形 (Aspect Ratio Logic)
                # 随机短边：80 - 150 像素
                short_side = random.randint(80, 150)
                # 随机长宽比：1.5 到 2.5 倍 (保证是明显的长方形)
                aspect_ratio = random.uniform(1.5, 2.5) 
                long_side = int(short_side * aspect_ratio)
                
                # 随机决定横向还是纵向
                if random.random() < 0.5:
                    bw, bh = long_side, short_side # 横向长方形
                else:
                    bw, bh = short_side, long_side # 纵向长方形
                
                # 边界检查
                if bw >= w or bh >= h: continue

                # 随机位置
                bx = random.randint(0, w - bw)
                by = random.randint(0, h - bh)
                
                # --- 语义检查逻辑 (同前) ---
                crop = mask_input[by:by+bh, bx:bx+bw]
                avoid_mask = np.isin(crop, avoid_ids)
                avoid_ratio = np.mean(avoid_mask)
                
                if avoid_ratio > 0.05: continue # 避开建筑
                
                valid_pixels = crop[crop != 255]
                if valid_pixels.size == 0: continue
                counts = np.bincount(valid_pixels.flatten())
                dominant_ratio = np.max(counts) / valid_pixels.size if len(counts) > 0 else 0
                
                # 找到纯净空地
                if dominant_ratio > 0.70:
                    best_candidate = [bx, by, bw, bh]
                    print(f" ✅ [Fallback] 找到长方形空地 ({bw}x{bh}): 纯度 {dominant_ratio:.2%}")
                    break
            
            # 3. 最终兜底 (盲选长方形)
            if best_candidate:
                target_box = best_candidate
            else:
                # print(" ⚠️ [Fallback] 未找到完美空地，执行全随机长方形...")
                short_side = random.randint(80, 150)
                long_side = int(short_side * random.uniform(1.5, 2.0))
                if random.random() < 0.5:
                    bw, bh = long_side, short_side
                else:
                    bw, bh = short_side, long_side
                
                bx = random.randint(0, w - bw)
                by = random.randint(0, h - bh)
                target_box = [bx, by, bw, bh]

        # 生成最终 Mask
        playground_mask = np.zeros((h, w), dtype=np.uint8)
        bx, by, bw, bh = target_box
        playground_mask[by:by+bh, bx:bx+bw] = 255

        return target_box, playground_mask
import os
import json
import base64
import cv2
import numpy as np
from PIL import Image
import io
import random
import difflib
from datetime import datetime
from typing import Dict, List, Union, Any

class VLMAgent_V2:
    def __init__(self, api_key: str = None, model: str = "qwen-vl-max", provider: str = "qwen"):
        """
        初始化 VLM Agent
        """
        self.model = model
        self.provider = provider.lower()
        
        # 日志保存路径
        self.log_dir = "/home/user/Gen/vlm/VLM_test"
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
            
        # 预定义数据集类别
        self.datasets = {
            "openearthmap": ["bareland", "rangeland", "developed space", "road", "tree", "water", "agriculture land", "building"],
            "flair": ['building', 'pervious surface', 'road', 'bare soil', 'water', 'coniferous trees', 'deciduous trees', 
                      'brushwood', 'vineyard', 'grass', 'agricultural vegetation', 'plowed land', 'swimming pool', 
                      'snow', 'cut', 'mixed', 'lignous', 'greenhouse'],
            "xbd": ["no-damage", "minor damage building", "major damage building", "destroyed building", "unclassified building"],
            "second": ["non-change", "low vegetation", "non-vegetated ground surface", "tree", "water", "building", "playground"]
        }

        # 初始化客户端
        if self.provider == "gemini":
            from google import genai
            if api_key: os.environ['GEMINI_API_KEY'] = api_key
            self.client = genai.Client()
        elif self.provider == "qwen":
            from openai import OpenAI
            if not api_key: api_key = os.getenv('DASHSCOPE_API_KEY')
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
        print(f"✅ VLM Agent ({self.provider}: {self.model}) initialized.")
        print(f"📂 Logging directory set to: {self.log_dir}")

    # ===========================
    # 辅助：统一图片保存 (解决颜色偏差)
    # ===========================
    def _save_log_image(self, filename, img_rgb):
        """
        将 RGB 图片转为 BGR 并保存，确保 cv2.imwrite 颜色正确。
        """
        path = os.path.join(self.log_dir, filename)
        # cv2.imwrite 需要 BGR 格式
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, img_bgr)

    def _load_image_as_rgb(self, image_input):
        """
        统一加载图片为 RGB 格式 (numpy array)
        """
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            if img is None: raise ValueError(f"Could not read image: {image_input}")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, np.ndarray):
            return image_input
        else:
            raise ValueError("Unsupported image format")

    # ===========================
    # 核心功能 1: Analyze (Inpainting Suggestion)
    # ===========================

    # ===========================
    # 核心功能 1: Analyze (V8 - 命名规范 + 坐标修正版)
    # ===========================
    def analyze(self, image_input, mask_input, class_info, region_boxes: list = None, dataset_name: str = "openearthmap", base_name: str = "image") -> tuple:
        """
        核心分析函数：
        1. 参数：接收 base_name。
        2. 命名：{base_name}_ANALYZE_{时间戳}_...
        3. 逻辑：纯红框 + 坐标强制修正 + 语义图例。
        4. [修改] Prompt输出格式：Regions 和 Categories 分开的列表。
        5. [保留] 后处理：若3个框出现3种不同类别，随机剔除一个。
        """
        # 1. 构造统一的文件前缀 (Run ID)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{base_name}_ANALYZE_{timestamp}"
        print(f"📝 [Log] Starting analyze run: {run_id}")

        # 2. 图片加载 (RGB)
        img_rgb = self._load_image_as_rgb(image_input)
        
        # Mask 预处理
        if mask_input.shape[:2] != img_rgb.shape[:2]:
            mask_input = cv2.resize(mask_input, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        
        # 生成语义可视化图 和 图例字符串
        mask_vis_rgb, legend_str, _ = self._prepare_mask_visual_and_legend(mask_input, class_info)

        # 3. 区域框处理
        if region_boxes is None or len(region_boxes) == 0:
            region_boxes = self._generate_random_regions(img_rgb.shape, count_range=(1, 3))

        # 准备 Prompt 用的坐标列表
        prompt_coords = [] 
        coords_list_str = ""
        for i, (x, y, w, h) in enumerate(region_boxes):
            box_xyxy = [x, y, x + w, y + h]
            prompt_coords.append(box_xyxy)
            coords_list_str += f"- Region {i+1}: {box_xyxy}\n"

        # ==================================================
        # 视觉标记 (纯红框)
        # ==================================================
        img_marked = img_rgb.copy()
        mask_marked = mask_vis_rgb.copy()
        
        for (x, y, w, h) in region_boxes:
            cv2.rectangle(img_marked, (x, y), (x + w, y + h), (255, 0, 0), 3)
            cv2.rectangle(mask_marked, (x, y), (x + w, y + h), (255, 255, 255), 2)

        # [Log] 保存图片
        self._save_log_image(f"{run_id}_01_input_marked.jpg", img_marked)
        self._save_log_image(f"{run_id}_02_mask_marked.jpg", mask_marked)

        # ==================================================
        # 构造 Prompt
        # ==================================================
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        candidate_classes = self.datasets[dataset_key]
        candidates_str = ", ".join(candidate_classes)

        # 🔥 [修改] Output Format 部分改为双列表格式
        prompt_text = f"""
        You are an expert in remote sensing image analysis.
        
        **Context:**
        You will receive a satellite image and a corresponding semantic map, both containing marked bounding boxes with specific Region IDs and coordinates. You are also provided with the semantic color-to-category mapping.
        
        **Your Task:**
        1. **Visual Analysis & Filtering:** Comprehensively analyze the visual features of each region using both images. Determine if the region is suitable for modification or object generation. Filter and retain only the suitable regions (identify them by their Region ID).
        2. **Categorization:** For each suitable region, infer the most logical category for the change/object placement.
           - **Constraint:** The assigned category MUST be selected strictly from the provided **Candidate Categories** list.
           - **Constraint:** For boxes in the background category, priority can be given to foreground categories (such as buildings, trees, water bodies, relative to farmland, grassland, and similar foreground background relationships)
           - **Constraint:** The number of categories should not exceed two, and the number of boxes can exclude areas that you know are not suitable for change.
        3. Please note that I do not want too many changes to appear on a single image, so you can only select two categories at most, allowing all boxes that are suitable for changes to be retained, but still retain boxes that are relatively more suitable for changes

        **Output Format:**
        Return the result in the following JSON format.
        - "Regions": A list of the Region IDs you selected (e.g., ["Region1", "Region3"]).
        - "Categories": A list of the corresponding categories (e.g., ["Category_A", "Category_B"]).
        - **Important:** Ensure the order in "Categories" matches the order in "Regions".

        Example:
        {{
            "Regions": ["Region1", "Region3"],
            "Categories": ["Category_1", "Category_2"]
        }}
                {{
            "Regions": ["Region1","Region2","Region3"],
            "Categories": ["Category_1", "Category_2"]
        }}
        **Input Data:**
        - **Candidate Categories:** [{candidates_str}]
        - **Semantic Legend (Color Mapping):** {legend_str}
        - **Region IDs and Coordinates:**
        {coords_list_str}
        
        **Visual Inputs:**
        1. **Image 1**: Satellite image with {len(region_boxes)} regions marked with RED BOXES.
        2. **Image 2**: Semantic layout map with the same BOXES.
        """

        # [Log] 保存 Prompt
        with open(os.path.join(self.log_dir, f"{run_id}_00_prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt_text)

        # 准备 Base64
        base64_logs = {}
        img_bytes = self._encode_image(img_marked)
        b64_img_str = base64.b64encode(img_bytes).decode('utf-8')
        base64_logs["input_marked"] = b64_img_str

        mask_bytes = self._encode_image(mask_marked)
        b64_mask_str = base64.b64encode(mask_bytes).decode('utf-8')
        base64_logs["mask_marked"] = b64_mask_str

        # [Log] 保存 Base64 JSON
        with open(os.path.join(self.log_dir, f"{run_id}_03_debug_base64.json"), "w", encoding="utf-8") as f:
            json.dump(base64_logs, f, indent=4)

        # 构造 Payload
        content_parts = []
        if self.provider == "qwen":
            content_parts = [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img_str}"}},
                {"type": "text", "text": "Marked Satellite Image"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_mask_str}"}},
                {"type": "text", "text": "Marked Semantic Layout"}
            ]
        elif self.provider == "gemini":
            content_parts = [
                prompt_text,
                {"mime_type": "image/jpeg", "data": img_bytes},
                {"mime_type": "image/jpeg", "data": mask_bytes}
            ]

        # ==================================================
        # API 调用与解析
        # ==================================================
        final_categories = [None] * len(region_boxes)
        result_json = {}
        corrected_vlm_output = [] 
        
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
            
            # [Log] 保存原始响应
            with open(os.path.join(self.log_dir, f"{run_id}_04_response_raw.json"), "w", encoding="utf-8") as f:
                json.dump(result_json, f, indent=4, ensure_ascii=False)

            # 🔥 [修改] 解析新的双列表格式
            regions_list = result_json.get("Regions", [])
            categories_list = result_json.get("Categories", [])

            print(f"🧐 [VLM Raw] Regions: {regions_list}, Categories: {categories_list}")

            # 简单的对齐检查
            if len(regions_list) != len(categories_list):
                print(f"⚠️ Warning: Regions count ({len(regions_list)}) != Categories count ({len(categories_list)}). Truncating.")
                min_len = min(len(regions_list), len(categories_list))
                regions_list = regions_list[:min_len]
                categories_list = categories_list[:min_len]

            # 遍历并填充 final_categories
            for r_str, cat_str in zip(regions_list, categories_list):
                # 提取 Region ID (例如 "Region1" -> 1)
                idx_str = "".join(filter(str.isdigit, str(r_str)))
                
                if idx_str:
                    target_region_idx = int(idx_str) - 1 # 转为 0-based 索引
                    
                    # 验证索引有效性
                    if 0 <= target_region_idx < len(final_categories):
                        clean_cat = self._smart_match_category(cat_str, candidate_classes)
                        if clean_cat:
                            final_categories[target_region_idx] = clean_cat
                            corrected_vlm_output.append({
                                "original_index": target_region_idx,
                                "category": clean_cat
                            })
                    else:
                        print(f"⚠️ Ignored invalid Region ID: {r_str}")

        except Exception as e:
            print(f"❌ VLM Analyze Error: {e}")
            with open(os.path.join(self.log_dir, f"{run_id}_error.txt"), "w") as f:
                f.write(str(e))

        # --------------------------------------------------
        # 兜底 (Fallback) - 保持不变
        # --------------------------------------------------
        for i in range(len(final_categories)):
            if final_categories[i] is None:
                fallback = random.choice([c for c in candidate_classes if 'building' not in c.lower()])
                final_categories[i] = fallback

        # --------------------------------------------------
        # 🔥 [保留] 3框3类 强制剔除逻辑
        # --------------------------------------------------
        # 检查条件：只有当有3个框，且分配了3个互不相同的类别时触发
        if len(region_boxes) == 3 and len(final_categories) == 3:
            unique_cats = set(final_categories)
            if len(unique_cats) == 3:
                print(f"🎲 [Constraint] Detected 3 regions with 3 different categories: {final_categories}")
                print("   -> Too chaotic. Randomly removing one region.")

                # 随机选择一个索引移除 (0, 1, 或 2)
                remove_idx = random.randint(0, 2)

                print(f"   -> Dropping Region {remove_idx + 1} ({final_categories[remove_idx]})")

                # 从列表中移除该元素
                # 注意：pop 会改变列表长度，所以要同步操作
                region_boxes.pop(remove_idx)
                final_categories.pop(remove_idx)

        # --------------------------------------------------
        # 结束处理
        # --------------------------------------------------

        # [Log] 保存最终结果
        final_data = {
            "run_id": run_id,
            "base_name": base_name,
            "input_boxes": region_boxes,
            "vlm_corrected_output": corrected_vlm_output,
            "final_categories": final_categories
        }
        with open(os.path.join(self.log_dir, f"{run_id}_05_result_final.json"), "w", encoding="utf-8") as f:
            json.dump(final_data, f, indent=4, ensure_ascii=False)

        # 根据最终保留的 region_boxes 生成 Mask
        mask_array = self._generate_single_channel_mask(region_boxes, img_rgb.shape)
        
        return final_categories, region_boxes, mask_array



    # ===========================
    # 核心功能 2: Transition Plan (V8 - 命名规范版)
    # ===========================
    def suggest_transition_plan(self, image_input, existing_classes: list = None, mask_input = None, class_info = None, instruction: str = None, constraints: str = "", dataset_name: str = "openearthmap", base_name: str = "image") -> list:
        """
        生成变换计划并保存所有 Prompt 和结果。
        命名格式: {base_name}_TRANSITION_{timestamp}_...
        逻辑更新: 接收语义图 + 图例，辅助 VLM 进行决策。
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{base_name}_TRANSITION_{timestamp}"
        print(f"📝 [Log] Starting transition plan run: {run_id}")

        # 1. 图片加载 (RGB)
        img_rgb = self._load_image_as_rgb(image_input)
        
        # ==================================================
        # 🔥 [新增] Mask 预处理与可视化
        # ==================================================
        legend_str = "No semantic legend provided."
        mask_vis_rgb = None

        if mask_input is not None and class_info is not None:
            # 确保尺寸一致
            if mask_input.shape[:2] != img_rgb.shape[:2]:
                mask_input = cv2.resize(mask_input, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            
            # 生成可视化图和图例
            mask_vis_rgb, legend_str, _ = self._prepare_mask_visual_and_legend(mask_input, class_info)
            
            # [Log] 保存可视化 Mask
            self._save_log_image(f"{run_id}_02_mask_vis.jpg", mask_vis_rgb)
        else:
            print("⚠️ [Warning] No mask_input or class_info provided for transition plan.")

        # [Log] 保存原图
        self._save_log_image(f"{run_id}_01_input_image.jpg", img_rgb)

        # ==================================================
        # 准备候选类别
        # ==================================================
        FORBIDDEN_KEYWORDS = ["building", "road", "impervious", "construction"]
        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        all_valid_classes = self.datasets[dataset_key]

        # 目标池：排除人造物
        valid_background_targets = [c for c in all_valid_classes if not any(f in c.lower() for f in FORBIDDEN_KEYWORDS)]
        targets_str = ", ".join(valid_background_targets)

        # 来源池：如果有 existing_classes 则使用，否则使用所有背景类
        if existing_classes:
            available_sources = [c for c in existing_classes if not any(f in c.lower() for f in FORBIDDEN_KEYWORDS)]
        else:
            available_sources = valid_background_targets
        sources_str = ", ".join(available_sources)

        if not available_sources:
            print("❌ No valid source categories found (all filtered out).")
            return []

        # ==================================================
        # 🔥 [修改] 构造 Prompt (加入语义图上下文)
        # ==================================================
        prompt_text = f"""
        You are a remote sensing expert planning realistic ecological transitions.

        **Context:**
        You are provided with two images:
        1. **Satellite Image:** The actual optical image of the terrain.
        2. **Semantic Segmentation Map:** A color-coded map representing land cover types.
        
        **Semantic Legend (Color Mapping):**
        {legend_str}

        **Current Scene Context:**
        - Potential Source Elements (based on detection): [{sources_str}]
        - Available Target Textures for Generation: [{targets_str}]

        **Goal:** Suggest **2 to 4 logical ecological transitions** based on the instruction and the provided visual evidence.

        **Rules:**
        1. **PROTECT STRUCTURES:** NEVER change buildings, roads, or man-made structures detected in the Semantic Map.
        2. **QUANTITY:** Propose **2 to 4 distinct transitions**. It is okay to suggest just 1 if that is the most logical. Do not exceed 4.
        3. **MODERATE IMPACT:** Suggest a **MODERATE RATIO (0.5 - 0.7)**. The change should be visible but preserve the underlying structure.
        4. **LOGICAL MAPPING:** 
           - Use the Semantic Map to confirm what the source material actually is (e.g., verify if a green area is Forest or Grass).
           - Good: Grass -> Soil (Drought), Forest -> Grass (Deforestation).
           - Avoid: Water -> Forest (Unlikely without specific instruction).

        **Instruction:** "{instruction if instruction else 'Simulate a natural seasonal or ecological change.'}"

        **Output JSON Example:**
        {{
            "plan": [ 
                {{"source": "Source_Cat_A", "target": "Target_Cat_B", "ratio": 0.6}},
                {{"source": "Source_Cat_C", "target": "Target_Cat_D", "ratio": 0.5}}
            ]
        }}
        """

        # [Log] 保存 Prompt
        with open(os.path.join(self.log_dir, f"{run_id}_00_prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt_text)

        # ==================================================
        # 🔥 [修改] 构造 Payload (加入 Mask 图片)
        # ==================================================
        content_parts = []
        
        # 编码 RGB
        img_bytes = self._encode_image(img_rgb)
        
        # 编码 Mask (如果存在)
        mask_bytes = None
        if mask_vis_rgb is not None:
            mask_bytes = self._encode_image(mask_vis_rgb)

        if self.provider == "qwen":
            b64_img = base64.b64encode(img_bytes).decode('utf-8')
            content_parts = [
                {"type": "text", "text": prompt_text}, 
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                {"type": "text", "text": "Satellite Image"}
            ]
            # 如果有 Mask，追加进去
            if mask_bytes:
                b64_mask = base64.b64encode(mask_bytes).decode('utf-8')
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_mask}"}})
                content_parts.append({"type": "text", "text": "Semantic Segmentation Map"})

        elif self.provider == "gemini":
            content_parts = [prompt_text, {"mime_type": "image/jpeg", "data": img_bytes}]
            # 如果有 Mask，追加进去
            if mask_bytes:
                content_parts.append({"mime_type": "image/jpeg", "data": mask_bytes})

        # ==================================================
        # API 调用与解析
        # ==================================================
        transition_plan = []
        try:
            result_json = {}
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

            # [Log] 保存原始回复
            with open(os.path.join(self.log_dir, f"{run_id}_04_response_raw.json"), "w", encoding="utf-8") as f:
                json.dump(result_json, f, indent=4, ensure_ascii=False)

            raw_plan = result_json.get("plan", [])
            print(f"🧐 [VLM Suggestion] Raw: {raw_plan}")

            # 过滤与校验逻辑
            for item in raw_plan:
                src = item.get("source", "")
                tgt = item.get("target", "")
                raw_ratio = float(item.get("ratio", 0.4))
                
                clean_src = self._smart_match_category(src, all_valid_classes)
                clean_tgt = self._smart_match_category(tgt, all_valid_classes)
                
                if not clean_src or not clean_tgt or clean_src == clean_tgt: continue

                is_src_bad = any(f in clean_src.lower() for f in FORBIDDEN_KEYWORDS)
                is_tgt_bad = any(f in clean_tgt.lower() for f in FORBIDDEN_KEYWORDS)
                if is_src_bad or is_tgt_bad: continue
                
                final_ratio = max(0.3, min(0.5, raw_ratio)) 
                transition_plan.append({"source": clean_src, "target": clean_tgt, "ratio": final_ratio})

        except Exception as e:
            print(f"❌ Planning Failed: {e}")
            with open(os.path.join(self.log_dir, f"{run_id}_error.txt"), "w") as f:
                f.write(str(e))
            return []

        # [Log] 保存最终计划
        with open(os.path.join(self.log_dir, f"{run_id}_05_plan_final.json"), "w", encoding="utf-8") as f:
            json.dump(transition_plan, f, indent=4, ensure_ascii=False)

        print(f"✅ [Final Plan] {transition_plan}")
        return transition_plan



    # ===========================
    # 核心功能 3: Mask Generation Plan (V8 - 命名规范版)
    # ===========================
    def suggest_mask_generation_plan(self, image_input, class_info = None, existing_classes: list = None, dataset_name: str = "openearthmap", mask_input = None, restricted_classes: list = None, base_name: str = "image") -> list:
        """
        生成 Mask 计划 (V13 - 语义增强版)：
        1. 核心规则：【绝对禁止】选取建筑、道路、人造结构。
        2. 逻辑：只允许从自然地物（如森林、水体、草地、裸地）中选择 2-4 个。
        3. 增强：接收语义分割图和图例，辅助 VLM 确认地物类型。
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{base_name}_MASKGEN_{timestamp}"
        print(f"📝 [Log] Starting mask gen run: {run_id}")

        # 1. 图片加载 (RGB)
        img_rgb = self._load_image_as_rgb(image_input)
        
        # ==================================================
        # 🔥 [新增] Mask 预处理与可视化
        # ==================================================
        legend_str = "No semantic legend provided."
        mask_vis_rgb = None

        if mask_input is not None and class_info is not None:
            # 确保尺寸一致
            if mask_input.shape[:2] != img_rgb.shape[:2]:
                mask_input = cv2.resize(mask_input, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            
            # 生成可视化图和图例
            mask_vis_rgb, legend_str, _ = self._prepare_mask_visual_and_legend(mask_input, class_info)
            
            # [Log] 保存可视化 Mask
            self._save_log_image(f"{run_id}_02_mask_vis.jpg", mask_vis_rgb)
        else:
            print("⚠️ [Warning] No mask_input or class_info provided for mask generation.")

        # [Log] 保存原图
        self._save_log_image(f"{run_id}_01_input_image.jpg", img_rgb)

        # ==========================================
        # 关键步骤：定义禁止词，并在输入前直接剔除
        # ==========================================
        FORBIDDEN_KEYWORDS = [
            'building', 'house', 'structure', 'construction', 'roof', 
            'road', 'street', 'highway', 'pavement', 'bridge', 'track', 'impervious'
        ]

        dataset_key = dataset_name.lower()
        if dataset_key not in self.datasets: dataset_key = "openearthmap"
        all_valid_classes = self.datasets[dataset_key]
        
        # 初始候选列表
        raw_candidates = existing_classes if (existing_classes and len(existing_classes) > 0) else all_valid_classes
        
        # ⚠️ 严格过滤：剔除所有包含禁止词的类别
        valid_candidates = []
        for c in raw_candidates:
            c_lower = c.lower()
            if c_lower in ['background', 'unknown', 'null']: continue
            # 如果类别名称包含任何禁止词（如 'residential building'），直接丢弃
            if any(bad_word in c_lower for bad_word in FORBIDDEN_KEYWORDS):
                continue
            valid_candidates.append(c)

        context_list_str = ", ".join(valid_candidates)

        # 如果过滤后没有可选类别（例如全是建筑），则返回空
        if not valid_candidates:
            print(f"⚠️ No valid natural/background classes found in {base_name}. Skipping mask gen.")
            return []

        # ==================================================
        # 🔥 [修改] 构造 Prompt (加入语义图上下文)
        # ==================================================
        prompt_text = f"""
        You are an expert in Remote Sensing Data Augmentation.
        
        **Context:**
        You are provided with two images:
        1. **Satellite Image:** The actual optical image of the terrain.
        2. **Semantic Segmentation Map:** A color-coded map representing land cover types.
        
        **Semantic Legend (Color Mapping):**
        {legend_str}

        **Available Natural Elements:**
        Based on the data, the following natural categories are available for modification:
        [{context_list_str}]
        
        **Task:** 
        Select **2 to 4 categories** from the list above to apply inpainting/augmentation.
        
        **Rules:**
        1. **Strictly Natural Only:** Do NOT select buildings, roads, or man-made structures. Only pick from the provided natural list.
        2. **Verify with Semantic Map:** Use the Semantic Map to confirm the location and extent of these natural categories (e.g., ensure you are selecting actual Forest or Water areas).
        3. **High Ratio:** Since these are natural textures (forest, grass, water, soil), use a **High Ratio (0.7 - 0.95)** to create diverse variations.
        
        **Output JSON Format:**
        {{ 
            "mask_plan": [ 
                {{"category": "Category_A", "ratio": 0.85}}, 
                {{"category": "Category_B", "ratio": 0.90}} 
            ] 
        }}
        """

        # [Log] 保存 Prompt
        with open(os.path.join(self.log_dir, f"{run_id}_00_prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt_text)

        # ==================================================
        # 🔥 [修改] 构造 Payload (加入 Mask 图片)
        # ==================================================
        content_parts = []
        
        # 编码 RGB
        img_bytes = self._encode_image(img_rgb)
        
        # 编码 Mask (如果存在)
        mask_bytes = None
        if mask_vis_rgb is not None:
            mask_bytes = self._encode_image(mask_vis_rgb)

        if self.provider == "qwen":
            b64_img = base64.b64encode(img_bytes).decode('utf-8')
            content_parts = [
                {"type": "text", "text": prompt_text}, 
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                {"type": "text", "text": "Satellite Image"}
            ]
            # 如果有 Mask，追加进去
            if mask_bytes:
                b64_mask = base64.b64encode(mask_bytes).decode('utf-8')
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_mask}"}})
                content_parts.append({"type": "text", "text": "Semantic Segmentation Map"})

        elif self.provider == "gemini":
            content_parts = [prompt_text, {"mime_type": "image/jpeg", "data": img_bytes}]
            # 如果有 Mask，追加进去
            if mask_bytes:
                content_parts.append({"mime_type": "image/jpeg", "data": mask_bytes})

        # ==================================================
        # API 调用与解析
        # ==================================================
        mask_plan = []
        try:
            result_json = {}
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

            # [Log] 保存原始回复
            with open(os.path.join(self.log_dir, f"{run_id}_04_response_raw.json"), "w", encoding="utf-8") as f:
                json.dump(result_json, f, indent=4, ensure_ascii=False)

            raw_plan = result_json.get("mask_plan", [])
            print(f"🧐 [VLM Selection] {raw_plan}")
            
            # 解析并再次验证
            for item in raw_plan:
                cat = item.get("category", "")
                raw_ratio = float(item.get("ratio", 0.8))
                
                # 智能匹配 (只能匹配到 valid_candidates 里的词)
                clean_key = self._smart_match_category(cat, valid_candidates)
                
                if clean_key:
                    # 二次检查：防止 smart_match 匹配回了建筑类（理论上不可能，但为了保险）
                    if any(bad in clean_key.lower() for bad in FORBIDDEN_KEYWORDS):
                        continue

                    # 既然是自然地物，允许较高比例
                    final_ratio = max(0.6, min(0.98, raw_ratio))
                    mask_plan.append({"category": clean_key, "ratio": final_ratio})

        except Exception as e:
            print(f"❌ VLM Mask Plan Failed: {e}")
            with open(os.path.join(self.log_dir, f"{run_id}_error.txt"), "w") as f:
                f.write(str(e))
            return []

        # [Log] 保存最终计划
        with open(os.path.join(self.log_dir, f"{run_id}_05_plan_final.json"), "w", encoding="utf-8") as f:
            json.dump(mask_plan, f, indent=4, ensure_ascii=False)

        print(f"✅ [Final Plan] {mask_plan}")
        return mask_plan




    # ===========================
    # 辅助工具函数
    # ===========================

    def _find_matching_box_index(self, vlm_box, input_coords_xyxy, tolerance=5):
        if not isinstance(vlm_box, list) or len(vlm_box) != 4: return -1
        vx1, vy1, vx2, vy2 = vlm_box
        best_idx = -1
        min_diff = float('inf')
        for i, (ix1, iy1, ix2, iy2) in enumerate(input_coords_xyxy):
            diff = abs(vx1 - ix1) + abs(vy1 - iy1) + abs(vx2 - ix2) + abs(vy2 - iy2)
            if diff < min_diff:
                min_diff = diff
                best_idx = i
        if min_diff <= tolerance * 4: return best_idx
        return -1

    def _generate_random_regions(self, img_shape, count_range=(1, 3)):
        h, w = img_shape[:2]
        boxes = []
        for _ in range(random.randint(*count_range)):
            bw = random.randint(int(w*0.3), int(w*0.5))
            bh = random.randint(int(h*0.3), int(h*0.5))
            bx = random.randint(0, w - bw)
            by = random.randint(0, h - bh)
            boxes.append([bx, by, bw, bh])
        return boxes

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
        return context_img # 已经是 RGB

    def _prepare_mask_visual_and_legend(self, mask_input, class_info):
        distinct_colors = [((255, 0, 0), "Red"), ((0, 255, 0), "Green"), ((0, 0, 255), "Blue"), ((255, 255, 0), "Yellow"), ((0, 255, 255), "Cyan"), ((255, 0, 255), "Magenta")]
        h, w = mask_input.shape[:2]
        rgb_vis = np.zeros((h, w, 3), dtype=np.uint8)
        unique_ids = np.unique(mask_input)
        legend_parts = []
        present_classes = []
        for i, uid in enumerate(unique_ids):
            if uid == 255: continue
            color, color_name = distinct_colors[i % len(distinct_colors)]
            rgb_vis[mask_input == uid] = color
            c_info = class_info.get(uid) or class_info.get(str(uid))
            c_name = c_info if isinstance(c_info, str) else (c_info.get('name', f"Class_{uid}") if c_info else f"Class_{uid}")
            legend_parts.append(f"{color_name}={c_name}")
            present_classes.append(c_name)
        return rgb_vis, ", ".join(legend_parts), present_classes

    def _encode_image(self, img_rgb, max_size=1024):
        if img_rgb.dtype != np.uint8: img_rgb = img_rgb.astype(np.uint8)
        h, w = img_rgb.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img_rgb = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))
        pil_img = Image.fromarray(img_rgb)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()

    def _generate_single_channel_mask(self, boxes, original_shape):
        h, w = original_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for (x, y, bw, bh) in boxes:
            mask[y:y+bh, x:x+bw] = 255
        return mask

    def _smart_match_category(self, raw_name, candidates):
        if not raw_name: return None
        raw_norm = raw_name.lower().strip()
        for c in candidates:
            if c.lower() == raw_norm: return c
        for c in candidates:
            if c.lower() in raw_norm or raw_norm in c.lower(): return c
        matches = difflib.get_close_matches(raw_norm, candidates, n=1, cutoff=0.5)
        return matches[0] if matches else None

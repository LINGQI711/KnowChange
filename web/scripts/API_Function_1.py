import torch
import numpy as np
from PIL import Image
from typing import Union, Dict, List, Optional, Any, Tuple
import os
import sys
import requests
from io import BytesIO
import glob
import json
import cv2
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import random
import math
# 假设当前文件路径正确，保留原有路径添加逻辑
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入自定义模块
from models import CustomDualEncoderInpaintPipeline
from models import MaskgetPipeline, run_t2l_inference_no_save, load_pipeline_with_lora
from utils import (
    save_dataset_sample,
    convert_pipeline_class_info_to_t2l_format,
    random_drop_classes,
    dataset_type_get
)
from vlm import VLMAgent 

# ==========================================
# 🎨 1. 新增：颜色适配器类 (用于处理 Hex JSON 和 RGB Mask)
# ==========================================
class SemanticColorAdapter:
    """
    负责处理 Hex 颜色表与 RGB/灰度图像之间的双向转换。
    """
    def __init__(self, hex_map_json: Dict[str, str]):
        self.hex_map = hex_map_json
        self.class_info = {} # 内部 API 需要的格式 {id: {name, color}}
        self.color_to_id = {} # RGB tuple -> int ID
        self.id_to_color = {} # int ID -> RGB tuple
        
        # 解析 JSON 并构建映射表，默认 ID 从 0 开始递增
        for idx, (hex_code, class_name) in enumerate(hex_map_json.items()):
            rgb = self._hex_to_rgb(hex_code)
            self.class_info[idx] = {
                "name": class_name,
                "color": list(rgb)
            }
            self.color_to_id[rgb] = idx
            self.id_to_color[idx] = rgb

    def _hex_to_rgb(self, hex_str: str) -> Tuple[int, int, int]:
        """将 '#RRGGBB' 转换为 (R, G, B)"""
        hex_str = hex_str.lstrip('#')
        return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))

    def rgb_mask_to_index(self, rgb_image: Image.Image) -> np.ndarray:
        """【编码】将 RGB PIL 图像转换为单通道灰度索引图"""
        rgb_np = np.array(rgb_image.convert("RGB"))
        h, w, _ = rgb_np.shape
        index_map = np.zeros((h, w), dtype=np.uint8)

        # 遍历所有颜色进行匹配
        for rgb_tuple, idx in self.color_to_id.items():
            matches = np.all(rgb_np == np.array(rgb_tuple), axis=-1)
            index_map[matches] = idx
        return index_map

    def index_mask_to_rgb(self, index_map: np.ndarray) -> Image.Image:
        """
        【解码】将单通道灰度索引图转换回 RGB PIL 图像
        兼容形状: (H, W), (1, H, W), (H, W, 1)
        """
        # 1. 处理 (1, H, W) -> PyTorch 常见格式
        if index_map.ndim == 3 and index_map.shape[0] == 1:
            index_map = index_map[0, :, :]
            
        # 2. 处理 (H, W, 1) -> TensorFlow/CV2 常见格式
        elif index_map.ndim == 3 and index_map.shape[-1] == 1:
            index_map = index_map[:, :, 0]
            
        # 3. 处理 (1, 1, H, W) -> 极端情况
        elif index_map.ndim == 4:
            index_map = index_map.squeeze()

        # 4. 最终检查：必须是 2D 数组
        if index_map.ndim != 2:
            raise ValueError(f"index_mask_to_rgb 期望输入最终为 2D 数组 (H, W)，但得到了形状: {index_map.shape}")

        h, w = index_map.shape  # 现在可以安全解包了
        rgb_out = np.zeros((h, w, 3), dtype=np.uint8)

        for idx, rgb_tuple in self.id_to_color.items():
            # 使用 numpy 的 boolean indexing 填充颜色
            rgb_out[index_map == idx] = np.array(rgb_tuple)

        return Image.fromarray(rgb_out)
    
    def get_internal_class_info(self):
        """返回给 Pipeline 使用的标准 class_info"""
        return self.class_info

def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """将十六进制颜色 (#RRGGBB) 转换为 RGB 元组"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """将 RGB 元组转换为十六进制颜色 (#RRGGBB)"""
    return '#{:02X}{:02X}{:02X}'.format(*rgb)

def calculate_color_distance(c1: Tuple[int, int, int], c2: Tuple[int, int, int]) -> float:
    """计算两个颜色在RGB空间中的欧几里得距离"""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))

def generate_distinct_color(existing_colors_rgb: List[Tuple[int, int, int]], threshold: float = 60.0) -> Tuple[int, int, int]:
    """
    随机生成一个与现有颜色列表都有明显区别的颜色。
    threshold: 颜色距离阈值，值越大区分度越高，但生成难度也越大。
    """
    max_attempts = 1000
    for _ in range(max_attempts):
        # 随机生成 RGB
        candidate = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        
        # 检查与所有现有颜色的距离
        if not existing_colors_rgb:
            return candidate
            
        is_distinct = True
        for existing in existing_colors_rgb:
            dist = calculate_color_distance(candidate, existing)
            if dist < threshold:
                is_distinct = False
                break
        
        if is_distinct:
            return candidate
            
    # 如果尝试多次未找到（极少情况），返回最后生成的颜色
    return candidate

def process_prompt_text(prompt: str) -> Dict[int, str]:
    """处理文本提示"""
    delimiters = [',', '，', '.', '。', ';', '；', '\n','、']
    for delim in delimiters:
        prompt = prompt.replace(delim, '|')
    parts = [part.strip() for part in prompt.split('|') if part.strip()]
    prompt_dict = {}
    for idx, part in enumerate(parts):
        prompt_dict[idx] = part
    return prompt_dict

def assign_colors_to_prompt(prompt: str, legend_json: Dict[str, str]) -> Tuple[List[str], Dict[int, Tuple[int, int, int]], Dict[str, str], Dict[int, Tuple[int, int, int]]]:
    """
    主函数：
    1. 解析提示词。
    2. 匹配已有颜色（忽略大小写）或生成具有区分度的新颜色。
    3. 返回提示词列表、RGB索引映射、更新后的Hex图例字典、以及所有地物对应的颜色字典。
    """
    
    # 1. 预处理现有的图例数据
    name_lower_to_hex = {v.lower(): k for k, v in legend_json.items()}
    used_rgbs = [hex_to_rgb(k) for k in legend_json.keys()]
    updated_legend_json = legend_json.copy()
    
    # 2. 解析提示词
    prompt_dict = process_prompt_text(prompt)
    
    # 结果容器
    color_map = {} # 格式为 {idx: (r, g, b)}
    prompt_class_names = []
    
    # 3. 遍历提示词中的每一个地物类别
    for idx, class_name in prompt_dict.items():
        prompt_class_names.append(class_name)
        class_name_lower = class_name.lower()
        
        if class_name_lower in name_lower_to_hex:
            # 匹配成功（忽略大小写）
            existing_hex = name_lower_to_hex[class_name_lower]
            color_rgb = hex_to_rgb(existing_hex)
        else:
            # 这是一个新类别，生成一个独特的新颜色
            new_rgb = generate_distinct_color(used_rgbs, threshold=80.0)
            new_hex = rgb_to_hex(new_rgb)
            
            # 更新状态
            used_rgbs.append(new_rgb)
            updated_legend_json[new_hex] = class_name
            name_lower_to_hex[class_name_lower] = new_hex
            
            # 存入结果
    id=0
    for color_hex, class_name in updated_legend_json.items():
        color_rgb = hex_to_rgb(color_hex)
        color_map[id] = color_rgb
        id+=1
    # 返回四个结果：地物名称列表、索引映射(同下)、更新后的图例、以及你要的Dict[int, (r,g,b)]
    # 这里的 prompt_color_map 正是满足 Dict[int, Tuple[int, int, int]] 格式的结果
    return prompt_class_names, color_map, updated_legend_json

# ==========================================
# 🚀 2. 修改：API 服务类 (inference 接口已更新)
# ==========================================
class RemoteSensingInpaintingAPI:
    def __init__(self, model_config: Dict[str, str], device: str = "cuda"):
        self.device = device
        print("🚀 正在初始化服务，加载模型中...")

        # 1. 初始化 VLM Agent
        print("Loading VLM Agent...")
        self.agent = VLMAgent(provider="qwen", model="qwen3-vl-flash")

        # 2. 初始化 Flux T2L Pipeline
        print("Loading Flux Pipeline...")
        self.flux_pipeline, _ = load_pipeline_with_lora(
            model_config['t2l_base_model'], 
            model_config['t2l_checkpoint']
        )

        # 3. 初始化 Diffusion Inpainting Pipeline
        print("Loading Diffusion Pipeline...")
        self.diffusion_pipeline = CustomDualEncoderInpaintPipeline.from_pretrained_custom(
            style_model_path=model_config['style_model'],
            unet_path=model_config['unet'],
            vae_path=os.path.join(model_config['style_model'], "vae"),
            scheduler_path=os.path.join(model_config['style_model'], "scheduler"),
            conditioning_channels=320,
            torch_dtype=torch.float32,
            controltextnet_path=model_config['controltextnet'],
            device = self.device
        )
        print("✅ 模型加载完成，服务就绪。")
    def _create_gaussian_noise(self, h: int, w: int, save_dir: str = None, base_name: str = "noise") -> torch.Tensor:
        """
        创建高斯噪声 Tensor。
        特性:
        1. 保持 float32 精度 (不转 uint8)
        2. 归一化 (/255.0)
        3. 输出格式 (3, H, W)
        """
        mean = 128.0
        std = 40.0
        
        print(f"🎨 创建高斯噪声 Tensor: {w}x{h} (mean={mean}, std={std})")
        
        # 1. 生成高斯噪声 (保持 float64/float32)
        #    Shape: (H, W, 3)
        noise_np = np.random.normal(loc=mean, scale=std, size=(h, w, 3))
        
        # 2. 截断到 0-255 范围 (仍然是浮点数)
        noise_np = np.clip(noise_np, 0, 255)
        
        # --- 保存预览图 (如果需要) ---
        if save_dir:
            # 只有保存图片时才需要转 uint8，这不影响我们要返回的数据
            save_path = os.path.join(save_dir, f"{base_name}_gaussian_noise.png")
            vis_noise = noise_np.astype(np.uint8)
            Image.fromarray(vis_noise).save(save_path)
            print(f"✅ 高斯噪声预览已保存: {save_path}")

        # 3. 归一化 (/255.0) -> 范围 [0.0, 1.0]
        noise_norm = noise_np / 255.0
        
        # 4. 转换为 Tensor 并调整维度 (H, W, 3) -> (3, H, W)
        #    注意: 模型通常需要 float32
        noise_tensor = torch.from_numpy(noise_norm.astype(np.float32))
        
        #    permute: (0, 1, 2) -> (2, 0, 1) 即 (Channels, Height, Width)
        noise_tensor = noise_tensor.permute(2, 0, 1)

        return noise_tensor
    def _load_image(self, path_or_url: str) -> Image.Image:
        """辅助函数：加载图像"""
        if path_or_url.startswith("http"):
            return Image.open(BytesIO(requests.get(path_or_url).content)).convert("RGB")
        if not os.path.exists(path_or_url):
            raise FileNotFoundError(f"Image not found: {path_or_url}")
        return Image.open(path_or_url).convert("RGB")
    
    def to_numpy_hwc(self,data):
        if hasattr(data, 'cpu'): data = data.cpu().numpy()
        if isinstance(data, list): data = np.array(data)
        if data.ndim == 4: data = data[0]
        if data.ndim == 3 and data.shape[0] in [1, 3]: 
            data = np.transpose(data, (1, 2, 0))
        if data.max() <= 1.05: 
            data = (data * 255).clip(0, 255)
        return data.astype(np.uint8)
            
    def to_numpy_hw(self,data):
        if hasattr(data, 'cpu'): data = data.cpu().numpy()
        if isinstance(data, list): data = np.array(data)
        if isinstance(data, np.ndarray):
            while data.ndim > 2: data = data[0]
        return data.astype(np.uint8)   
    def inference(self, 
                  image_input: Image.Image, 
                  semantic_input: Image.Image,
                  class_map_json: Dict[str, str], 
                  output_dir: str,
                  jsonl_path: Optional[str] = None,
                  dataset_name: str = "custom_dataset"):
        """
        核心推理接口 (已修复接口定义，接收 class_map_json)
        """
        
        # 0. 准备输出路径
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n{'='*60}")


        
        # 1. 初始化颜色适配器
        #    这一步非常重要：将 Hex JSON 转换为内部 ID 和 Grayscale 转换逻辑
        adapter = SemanticColorAdapter(class_map_json)
        internal_class_info = adapter.get_internal_class_info()
        
        # =========================================================
        # 🔥 [新增关键步骤] 注册数据集到 VLM
        # 这样 VLM analyze 时就会基于你传入的 json 中的类别进行思考
        # =========================================================
        print(f"📚 向 VLM 注册数据集 '{dataset_name}' 的类别信息...")
        self.agent.register_new_dataset(dataset_name, internal_class_info)
        
        # 3. 【关键转换】RGB Mask -> Gray Index Mask
        #    因为模型不认识 RGB Mask，只认识 0,1,2...
        original_gray_semantic_np = adapter.rgb_mask_to_index(semantic_input)

        # 检查json文件中是否含有non-change和background类别
        has_non_change_and_background = False
        for hex_code, class_name in class_map_json.items():
            if class_name.lower() == "non-change" or class_name.lower() == "background":
                has_non_change_and_background = True
                # 如果含有，则制造背景遮罩，并且去除internal_class_info中的背景类别
                black_mask = np.where(original_gray_semantic_np == 0, 0, 255).astype(np.uint8)  # 背景ID为0
                # 删除背景类别
                keys_to_remove = []
                for k, v in internal_class_info.items():
                    if v['name'].lower() == "non-change" or v['name'].lower() == "background":
                        keys_to_remove.append(k)
                for k in keys_to_remove:
                    internal_class_info.pop(k)
                break
        
        # 转换 Pipeline 需要的简单格式
        pipeline_class_info_single = convert_pipeline_class_info_to_t2l_format(internal_class_info)

        # 4. VLM 分析
        #    处理 VLM 输入路径 (如果是 URL 需要暂存)
        vlm_input = np.array(image_input)  

        # 🔥 现在调用 analyze，它会使用刚刚注册的类别列表
        target_classes, boxes, vlm_mask_array = self.agent.analyze(
            image_input=vlm_input,
            dataset_name=dataset_name
        )
        print(f"🤖 VLM 建议类别: {target_classes}")
        # 将vlm_mask_array与black_mask进行结合，如果有non-change和background类别的话
        if has_non_change_and_background:
            vlm_mask_array = np.where(black_mask == 0, 0, vlm_mask_array).astype(np.uint8)
        transition_plan = self.agent.suggest_transition_plan(
            image_input=vlm_input,
            instruction=None, 
            constraints="", 
            dataset_name=dataset_name
        )
        
        mask_plan = self.agent.suggest_mask_generation_plan(
            image_input=vlm_input,
            dataset_name=dataset_name
        )
        # 5. T2L 布局生成 (Flux)
        t2l_result = run_t2l_inference_no_save(
            semantic_image_path=original_gray_semantic_np, # 我们直接传入处理好的 numpy semantic
            mask=vlm_mask_array,
            dataset_name=dataset_name,
            target_class_names=target_classes,
            pipe=self.flux_pipeline,
            class_info=pipeline_class_info_single,
            jsonl_path=jsonl_path,
            black_mask=black_mask if has_non_change_and_background else None
        )
        
        t2l_mask = t2l_result['mask']
        t2l_semantic_gray = t2l_result['decoded_semantic_map'] # 结果也是灰度

        # 6. 类别替换与遮罩生成 (VLM Guided)
        self.diffusion_pipeline.class_info = internal_class_info
        self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=internal_class_info)

        modified_semantic_gray, combined_masks, _, _, action_infos = MaskgetPipeline.generate_vlm_guided_style_transfer(
            self=self.diffusion_pipeline,
            input_semantic=t2l_semantic_gray,
            input_mask=t2l_mask,
            class_info=pipeline_class_info_single, 
            transition_plan=transition_plan,
            mask_plan=mask_plan,
            min_area=300
        )
        # 将combined_masks与black_mask进行结合，如果有non-change和background类别的话
        if has_non_change_and_background:
            combined_masks = np.where(black_mask == 0, 0, combined_masks).astype(np.float32)
        # 随机 Drop (识别背景ID)
        # bg_id = 0
        # for k, v in internal_class_info.items():
        #     if "background" in v['name'].lower() or "unlabeled" in v['name'].lower():
        #         bg_id = k
        #         break

        # modified_semantic_gray, _ = random_drop_classes(
        #     modified_semantic_gray, 
        #     internal_class_info, 
        #     drop_rate=0.7, 
        #     background_id=bg_id
        # )

        # 7. 生成图像推理 (Diffusion)
        clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.diffusion_pipeline.device)
        clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut, 
            semantic_label_map=modified_semantic_gray
        )

        tensor_image = transforms.ToTensor()(image_input).unsqueeze(0)

        images = self.diffusion_pipeline(
            style_prompts=[''], category_texts=[''],
            image=tensor_image, negative_style_prompts=[" "],
            num_inference_steps=30, guidance_scale=10.0,
            controlnet_conditioning_scale=2.0, return_dict=False,
            output_type='np', clip_embeddings=clip_embeddings, mask=combined_masks, mode="inpainting"
        )

        # 8. 【逆向转换】将生成的 Gray Mask 转回 RGB Mask 以便输出
        t2l_semantic_rgb = adapter.index_mask_to_rgb(t2l_semantic_gray)
        final_semantic_rgb = adapter.index_mask_to_rgb(modified_semantic_gray)
        
        img_t2 = self.to_numpy_hwc(images)
        lbl_t1 = self.to_numpy_hw(original_gray_semantic_np)

        h, w = lbl_t1.shape
        if img_t2.shape[:2] != (h, w):
            img_t2 = cv2.resize(img_t2, (w, h), interpolation=cv2.INTER_LINEAR)

        
        # 返回符合 API 预期的结果字典
        return {
            "image_url": Image.fromarray(img_t2),
            "semantic_mask_url": final_semantic_rgb,
            "actions": action_infos
        }
            
    def inference_from_semantic(self, 
                                semantic_input: Image.Image, 
                                mask_input: Image.Image,
                                class_map_json: Dict[str, str], 
                                region_prompt: str,
                                output_dir: str,
                                jsonl_path: Optional[str] = None,
                                dataset_name: str = "custom_dataset"):
        """
        仅根据输入的 RGB 语义图生成对应航拍影像 (Semantic-to-Image)。
        使用 save_dataset_sample 统一保存结果。
        """
        # 1. 初始化
        if region_prompt and mask_input:
            prompt_class_names,result_map,update_class_map_json = assign_colors_to_prompt(region_prompt, class_map_json)
            adapter = SemanticColorAdapter(update_class_map_json)
            internal_class_info = adapter.get_internal_class_info()
            
            self.agent.register_new_dataset(dataset_name, internal_class_info)
            pipeline_class_info_single = convert_pipeline_class_info_to_t2l_format(internal_class_info)
            self.diffusion_pipeline.class_info = internal_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=internal_class_info)
            
            original_gray_semantic_np = adapter.rgb_mask_to_index(semantic_input)
            vlm_mask_array = np.array(mask_input.convert("L"))   
                     
            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=original_gray_semantic_np, # 我们直接传入处理好的 numpy semantic
                mask=vlm_mask_array,
                dataset_name=dataset_name,
                target_class_names=prompt_class_names,
                pipe=self.flux_pipeline,
                class_info=pipeline_class_info_single,
                jsonl_path=jsonl_path,
                class_color_info=None
            )
        
            t2l_mask = t2l_result['mask']
            t2l_semantic_gray = t2l_result['decoded_semantic_map'] # 结果也是灰度
            semantic_last = adapter.index_mask_to_rgb(t2l_semantic_gray)
            print(f"✅ 有提示词的 T2L 语义图已生成。")
        else:
            update_class_map_json = class_map_json    
            adapter = SemanticColorAdapter(update_class_map_json)
            internal_class_info = adapter.get_internal_class_info()
        
            self.diffusion_pipeline.class_info = internal_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=internal_class_info)
            semantic_last = semantic_input
            print(f"✅ 无提示词，直接使用输入的语义图。")
        
           
        # 2. 加载数据
        semantic_gray_np = adapter.rgb_mask_to_index(semantic_last) # (H, W)
        H, W = semantic_gray_np.shape
        
        # 3. 计算 Embeddings
        clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.diffusion_pipeline.device)
        clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut, 
            semantic_label_map=semantic_gray_np
        )

        # 4. 构造输入 (高斯噪声 + 全白 Mask)
        #    Noise: (3, H, W)
        noise_tensor = self._create_gaussian_noise(h=H, w=W, save_dir=output_dir)
        
        #    Mask: (1, H, W) -> 需要转 numpy 传给 save_dataset_sample
        #    注意：这里生成 mask 用于推理，同时也传给 save 函数做记录
        full_white_mask = np.ones((1, H, W), dtype=np.float32) * 255.0

        # 5. 执行推理
        print("🖌️ 正在执行生成 (Diffusion Only)...")
        # images 是 tuple (batch_images_np, nsfw_concept)
        images = self.diffusion_pipeline(
            style_prompts=[''], 
            category_texts=[''],
            image=noise_tensor, 
            negative_style_prompts=[" "],
            num_inference_steps=30, 
            guidance_scale=10.0,
            controlnet_conditioning_scale=1.0, 
            return_dict=False,
            output_type='np', 
            clip_embeddings=clip_embeddings,
            mask=full_white_mask,
            mode="inpainting"
        )
        img_t2 = self.to_numpy_hwc(images)
        lbl_t1 = self.to_numpy_hw(semantic_gray_np)

        h, w = lbl_t1.shape
        if img_t2.shape[:2] != (h, w):
            img_t2 = cv2.resize(img_t2, (w, h), interpolation=cv2.INTER_LINEAR)
    
        
        # 返回路径方便外部调用
        return {
            "image_url": Image.fromarray(img_t2), # 假设 save_dataset_sample 的命名规则
            "semantic_mask_url": semantic_last,
        }
        
    def inference_from_image_semantic(self, 
                                      base_image: Image.Image,
                                      semantic_input: Image.Image, 
                                      original_semantic_input:Image.Image,
                                      class_map_json: Dict[str, str], 
                                      region_prompt: str = "",
                                      mask_input: Optional[Image.Image] = None,
                                      output_dir: str = ".",
                                      jsonl_path: Optional[str] = None,
                                      dataset_name: str = "custom_dataset"):
        """
        根据原图和用户编辑后的语义图生成新的航拍影像 (Semantic Edit 模式)。
        
        与 inference 不同的是：
        - inference: VLM 自动分析图像决定如何修改
        - inference_from_image_semantic: 用户直接编辑语义图，模型根据编辑后的语义图生成
        
        Args:
            base_image: 原始遥感影像 (PIL Image, RGB)
            semantic_input: 用户编辑后的语义图 (PIL Image, RGB)
            class_map_json: Hex 颜色到类别名称的映射 {"#RRGGBB": "class_name"}
            region_prompt: 可选的文本提示，用于指定特定区域的生成内容
            mask_input: 可选的矩形区域掩膜 (PIL Image)，指定需要重点处理的区域
            output_dir: 输出目录
            jsonl_path: 数据集 JSONL 路径
            dataset_name: 数据集名称
            
        Returns:
            Dict: 包含 image_url 和 semantic_mask_url 的结果字典
        """
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n{'='*60}")
        print("🎨 正在执行语义编辑模式 (Semantic Edit)...")

        # 1. 初始化颜色适配器
        if region_prompt and mask_input:
            # 如果有 prompt，先处理新类别
            prompt_class_names, result_map, update_class_map_json = assign_colors_to_prompt(region_prompt, class_map_json)
            adapter = SemanticColorAdapter(update_class_map_json)
            internal_class_info = adapter.get_internal_class_info()
            
            self.agent.register_new_dataset(dataset_name, internal_class_info)
            pipeline_class_info_single = convert_pipeline_class_info_to_t2l_format(internal_class_info)
            self.diffusion_pipeline.class_info = internal_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=internal_class_info)
            
            # 将语义图转换为灰度索引
            original_gray_semantic_np = adapter.rgb_mask_to_index(semantic_input)
            vlm_mask_array = np.array(mask_input.convert("L"))
            
            # 使用 T2L 生成新的语义布局
            t2l_result = run_t2l_inference_no_save(
                semantic_image_path=original_gray_semantic_np,
                mask=vlm_mask_array,
                dataset_name=dataset_name,
                target_class_names=prompt_class_names,
                pipe=self.flux_pipeline,
                class_info=pipeline_class_info_single,
                jsonl_path=jsonl_path,
                class_color_info=None
            )
            
            t2l_semantic_gray = t2l_result['decoded_semantic_map']
            semantic_gray_np = t2l_semantic_gray
            final_semantic_rgb = adapter.index_mask_to_rgb(t2l_semantic_gray)
        else:
            # 无 prompt，直接使用用户编辑的语义图
            adapter = SemanticColorAdapter(class_map_json)
            internal_class_info = adapter.get_internal_class_info()
            
            self.diffusion_pipeline.class_info = internal_class_info
            self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=internal_class_info)
            
            # 将 RGB 语义图转换为灰度索引
            semantic_gray_np = adapter.rgb_mask_to_index(semantic_input)
            final_semantic_rgb = semantic_input

        H, W = semantic_gray_np.shape
        print(f"📐 图像尺寸: {W}x{H}")

        # 2. 计算原始语义图与编辑后语义图的差异，生成 mask
        original_semantic_gray = adapter.rgb_mask_to_index(original_semantic_input)
        
        # 如果有用户指定的 mask，使用它；否则生成一个基于语义差异的 mask
        # if mask_input is not None:
        #     combined_mask = np.array(mask_input.convert("L"))
        #     # 归一化到 0-255
        #     combined_mask = (combined_mask > 127).astype(np.float32) * 255.0
        #     combined_mask = combined_mask.reshape(1, H, W)
        # else:
        #     # 创建全白 mask（全部区域都需要重新生成）
        #     combined_mask = np.ones((1, H, W), dtype=np.float32) * 255.0
        
        combined_mask = np.where(semantic_gray_np != original_semantic_gray, 255, 0).astype(np.float32)
        combined_mask = combined_mask.reshape(1, H, W)
        print(f"🛠️ 生成的编辑区域 Mask 形状: {combined_mask.shape}")
        # 保存 Mask 预览
        mask_preview_path = os.path.join(output_dir, "semantic_edit_mask.png")
        Image.fromarray(combined_mask[0].astype(np.uint8)).save(mask_preview_path)
        print(f"✅ 编辑区域 Mask 预览已保存: {mask_preview_path}")
        # 3. 计算 CLIP Embeddings
        clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.diffusion_pipeline.device)
        clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut, 
            semantic_label_map=semantic_gray_np
        )

        # 4. 执行 Diffusion 推理
        print("🖌️ 正在执行语义编辑生成...")
        tensor_image = transforms.ToTensor()(base_image).unsqueeze(0)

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
            mask=combined_mask,
            mode="inpainting"
        )

        # 5. 后处理输出
        img_t2 = self.to_numpy_hwc(images)
        
        if img_t2.shape[:2] != (H, W):
            img_t2 = cv2.resize(img_t2, (W, H), interpolation=cv2.INTER_LINEAR)

        print("✅ 语义编辑完成！")
        
        return {
            "image_url": Image.fromarray(img_t2),
            "semantic_mask_url": final_semantic_rgb,
        }
# ==========================================
# 🧪 测试函数
# ==========================================
def run_test():
    # 1. 输入配置
    IMG_PATH = "/home/xujiakun/wellbeing/Gen_Model/Gen_backup/API_Test/Origin_RSIMG.png"
    MASK_PATH = "/home/xujiakun/wellbeing/Gen_Model/Gen_backup/API_Test/RGB_RSLABEL.png"
    JSON_PATH = "/home/xujiakun/wellbeing/Gen_Model/Gen_backup/API_Test/legend.json"
    OUTPUT_DIR = "/home/xujiakun/wellbeing/Gen_Model/Gen_backup/API_Test/Output"
    
    MODEL_CONFIG = {
        "unet": "/home/xujiakun/wellbeing/checkpoint-full fine-tuning-step-72800-Controltextnet-third_unet",
        "controltextnet": "/home/xujiakun/wellbeing/checkpoint-full fine-tuning-step-72800-Controltextnet-third_controltextnet",
        "style_model": "/home/xujiakun/wellbeing/Gen_Model/HySCDG_Inpainting",
        "t2l_base_model": "/home/xujiakun/wellbeing/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/xujiakun/wellbeing/Gen_Model/checkpoint-270000"
    }

    # 2. 预检查
    if not all(os.path.exists(p) for p in [IMG_PATH, MASK_PATH, JSON_PATH]):
        print("❌ 文件路径检查失败，请确认文件存在。")
        return

    # 3. 读取 JSON
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        class_map_json = json.load(f)
    print(f"✅ Loaded JSON with {len(class_map_json)} classes.")

    # 4. 初始化与推理
    # try:
    service = RemoteSensingInpaintingAPI(model_config=MODEL_CONFIG)
        
        # 现在这里的调用接口和类定义匹配了
    try:
        result = service.inference(
            image_path=IMG_PATH,
            mask_path=MASK_PATH,
            class_map_json=class_map_json, # 传入 JSON 字典
            output_dir=OUTPUT_DIR,
            dataset_name="api_test_dataset"
        )
        
        print("\n🎉 测试成功！")
        print(f"   生成图像: {result['image_url']}")
        print(f"   生成Mask: {result['semantic_mask_url']}")
        
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()
    # try:
    #     result_sem = service.inference_from_semantic(
    #         semantic_path=MASK_PATH, # 注意：这里把 RGB Label 当作输入
    #         class_map_json=class_map_json,
    #         output_dir=os.path.join(OUTPUT_DIR, "Task2_SemanticOnly")
    #     )
    #     print(f"Task 2 完成: {result_sem['image_url']}")
    # except Exception as e:
    #     print(f"Task 2 失败: {e}")
    #     import traceback
    #     traceback.print_exc()
if __name__ == "__main__":
    run_test()
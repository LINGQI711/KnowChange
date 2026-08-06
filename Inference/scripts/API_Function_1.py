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

    def inference(self, 
                  image_path: str, 
                  mask_path: str, 
                  class_map_json: Dict[str, str], 
                  output_dir: str,
                  dataset_name: str = "custom_dataset"):
        """
        核心推理接口 (已修复接口定义，接收 class_map_json)
        """
        
        # 0. 准备输出路径
        filename = os.path.basename(image_path) if not image_path.startswith("http") else "url_input.png"
        base_name = os.path.splitext(filename)[0]
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"🖼️ 处理任务: {filename}")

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

        # 2. 加载数据
        pil_image = self._load_image(image_path)
        pil_mask_rgb = self._load_image(mask_path) # 这里读进来是 RGB
        
        # 3. 【关键转换】RGB Mask -> Gray Index Mask
        #    因为模型不认识 RGB Mask，只认识 0,1,2...
        original_gray_mask_np = adapter.rgb_mask_to_index(pil_mask_rgb)

        # 转换 Pipeline 需要的简单格式
        pipeline_class_info_single = convert_pipeline_class_info_to_t2l_format(internal_class_info)

        # 4. VLM 分析
        #    处理 VLM 输入路径 (如果是 URL 需要暂存)
        if image_path.startswith("http"):
            temp_path = os.path.join(output_dir, "temp_vlm_input.png")
            pil_image.save(temp_path)
            vlm_input_path = temp_path
        else:
            vlm_input_path = image_path

        # 🔥 现在调用 analyze，它会使用刚刚注册的类别列表
        target_classes, boxes, vlm_mask_array = self.agent.analyze(
            image_input=vlm_input_path,
            dataset_name=dataset_name
        )
        print(f"🤖 VLM 建议类别: {target_classes}")

        transition_plan = self.agent.suggest_transition_plan(
            image_input=vlm_input_path,
            instruction=None, 
            constraints="", 
            dataset_name=dataset_name
        )
        
        mask_plan = self.agent.suggest_mask_generation_plan(
            image_input=vlm_input_path,
            dataset_name=dataset_name
        )

        # 5. T2L 布局生成 (Flux)
        t2l_result = run_t2l_inference_no_save(
            semantic_image_path=original_gray_mask_np, # 我们直接传入处理好的 numpy mask
            mask=vlm_mask_array,
            dataset_name=dataset_name,
            target_class_names=target_classes,
            pipe=self.flux_pipeline,
            class_info=pipeline_class_info_single,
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
        
        # 随机 Drop (识别背景ID)
        bg_id = 0
        for k, v in internal_class_info.items():
            if "background" in v['name'].lower() or "unlabeled" in v['name'].lower():
                bg_id = k
                break

        modified_semantic_gray, _ = random_drop_classes(
            modified_semantic_gray, 
            internal_class_info, 
            drop_rate=0.7, 
            background_id=bg_id
        )

        # 7. 生成图像推理 (Diffusion)
        clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.diffusion_pipeline.device)
        clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut, 
            semantic_label_map=modified_semantic_gray
        )

        tensor_image = transforms.ToTensor()(pil_image).unsqueeze(0)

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
        
        # 保存 RGB 版本的语义图到磁盘
        final_rgb_path = os.path.join(output_dir, f"{base_name}_semantic_gen.png")
        final_semantic_rgb.save(final_rgb_path)

        # 9. 保存完整日志 (调用 utils 的 save 方法)
        log_data = {
            "image_name": filename,
            "dataset": dataset_name,
            "vlm_target_classes": target_classes,
            "vlm_transition_plan": transition_plan,
            "action_infos": action_infos
        }
        
        save_dataset_sample(
            save_dir=output_dir,
            base_name=base_name,
            original_img_path=image_path,
            generated_img_np=images,
            original_semantic=original_gray_mask_np, 
            t2l_semantic=t2l_semantic_gray, 
            final_semantic=modified_semantic_gray, 
            combined_masks=combined_masks,
            class_info=internal_class_info,
            log_data=log_data
        )

        print(f"✅ 处理完成，结果已保存至: {output_dir}")
        
        # 返回符合 API 预期的结果字典
        return {
            "image_url": os.path.join(output_dir, f"{base_name}_gen.png"),
            "semantic_mask_url": final_rgb_path,
            "actions": action_infos
        }
    def inference_from_semantic(self, 
                                semantic_path: str, 
                                class_map_json: Dict[str, str], 
                                output_dir: str):
        """
        仅根据输入的 RGB 语义图生成对应航拍影像 (Semantic-to-Image)。
        使用 save_dataset_sample 统一保存结果。
        """
        # 0. 准备路径
        filename = os.path.basename(semantic_path) if not semantic_path.startswith("http") else "semantic_input.png"
        base_name = os.path.splitext(filename)[0]
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n{'='*60}")
        print(f"🎨 纯语义生成任务: {filename}")

        # 1. 初始化
        adapter = SemanticColorAdapter(class_map_json)
        internal_class_info = adapter.get_internal_class_info()
        
        self.diffusion_pipeline.class_info = internal_class_info
        self.diffusion_pipeline.maskgetpipeline = MaskgetPipeline(class_info=internal_class_info)
        
        # 2. 加载数据
        pil_semantic_rgb = self._load_image(semantic_path)
        semantic_gray_np = adapter.rgb_mask_to_index(pil_semantic_rgb) # (H, W)
        H, W = semantic_gray_np.shape
        
        # 3. 计算 Embeddings
        clip_embeddings_lut = self.diffusion_pipeline._precompute_class_embeddings(device=self.diffusion_pipeline.device)
        clip_embeddings = self.diffusion_pipeline.generate_clip_embeddings_from_labels_out(
            class_clip_embeddings_np=clip_embeddings_lut, 
            semantic_label_map=semantic_gray_np
        )

        # 4. 构造输入 (高斯噪声 + 全白 Mask)
        #    Noise: (3, H, W)
        noise_tensor = self._create_gaussian_noise(h=H, w=W, save_dir=output_dir, base_name=base_name)
        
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
        
        # 6. 🔥 使用 save_dataset_sample 统一保存 🔥
        
        # 构造日志信息
        log_data = {
            "image_name": filename,
            "dataset": "Semantic2Image_Mode",
            "task_type": "Direct Generation (Gaussian Noise Input)",
            "actions": ["Generated directly from Semantic Map"],
            "vlm_target_classes": [], #此模式无 VLM
            "vlm_transition_plan": "N/A"
        }

        save_dataset_sample(
            save_dir=output_dir,
            base_name=base_name,
            # 因为没有原图，这里我们传入 mask 路径作为 "原图" 占位，或者传 None (取决于 utils 内部实现)
            # 建议传入 semantic_path 以便在对比图中知道来源
            original_img_path=semantic_path, 
            
            # 传入生成结果 (Batch Array)
            generated_img_np=images, 
            
            # 语义图状态：原始、T2L(跳过)、最终 都是同一个
            original_semantic=semantic_gray_np, 
            t2l_semantic=semantic_gray_np, # 这一步跳过了，用原语义占位
            final_semantic=semantic_gray_np, 
            
            # 遮罩
            combined_masks=full_white_mask, # 记录这是一次全图重绘
            
            # 类别信息
            class_info=internal_class_info,
            log_data=log_data
        )

        print(f"✅ 处理完成，结果已通过 save_dataset_sample 保存至: {output_dir}")
        
        # 返回路径方便外部调用
        return {
            "image_url": os.path.join(output_dir, f"{base_name}_gen.png"), # 假设 save_dataset_sample 的命名规则
            "semantic_mask_url": semantic_path,
            "actions": log_data["actions"]
        }
# ==========================================
# 🧪 测试函数
# ==========================================
def run_test():
    # 1. 输入配置
    IMG_PATH = "/home/user/Gen/API_Test/Origin_RSIMG.png"
    MASK_PATH = "/home/user/Gen/API_Test/RGB_RSLABEL.png"
    JSON_PATH = "/home/user/Gen/API_Test/legend.json"
    OUTPUT_DIR = "/home/user/Gen/API_Test/Output"
    
    MODEL_CONFIG = {
        "unet": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-3000-Controltextnet-third_unet",
        "controltextnet": "/home/user/KnowChange/checkpoints_01_10/checkpoint-full fine-tuning-step-3000-Controltextnet-third_controltextnet",
        "style_model": "/home/user/datasets/local/HySCDG_Inpainting",
        "t2l_base_model": "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
        "t2l_checkpoint": "/home/user/KnowChange/T2L_Model/checkpoint_10_29/checkpoint-270000"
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
        
    #     # 现在这里的调用接口和类定义匹配了
    #     result = service.inference(
    #         image_path=IMG_PATH,
    #         mask_path=MASK_PATH,
    #         class_map_json=class_map_json, # 传入 JSON 字典
    #         output_dir=OUTPUT_DIR,
    #         dataset_name="api_test_dataset"
    #     )
        
    #     print("\n🎉 测试成功！")
    #     print(f"   生成图像: {result['image_url']}")
    #     print(f"   生成Mask: {result['semantic_mask_url']}")
        
    # except Exception as e:
    #     print(f"❌ 运行出错: {e}")
    #     import traceback
    #     traceback.print_exc()
    try:
        result_sem = service.inference_from_semantic(
            semantic_path=MASK_PATH, # 注意：这里把 RGB Label 当作输入
            class_map_json=class_map_json,
            output_dir=os.path.join(OUTPUT_DIR, "Task2_SemanticOnly")
        )
        print(f"Task 2 完成: {result_sem['image_url']}")
    except Exception as e:
        print(f"Task 2 失败: {e}")
        import traceback
        traceback.print_exc()
if __name__ == "__main__":
    run_test()
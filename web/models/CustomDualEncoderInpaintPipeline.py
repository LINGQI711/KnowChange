# CustomDualEncoderInpaintPipeline.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Union, List, Optional, Dict, Any, Callable, Tuple
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tqdm import tqdm
try:
    from .MaskgetPipeline import MaskgetPipeline
except:
    from models import MaskgetPipeline
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers import ControlTextNetModel
from diffusers.models.controlnets.controlnet_textCov import CLIPTextControlNetConditioningEmbedding
import rasterio
from transformers import CLIPModel, CLIPProcessor
from pathlib import Path
import matplotlib.pyplot as plt
class_names_openearthmap = {
    1: 'Bareland',
    2: 'Rangeland', 
    3: 'Developedspace',
    4: 'Road',
    5: 'Tree',
    6: 'Water',
    7: 'Agricultureland',
    8: 'Building',
    9: 'Unknown'
}
vaihingen_colors = {
    0: '#ffffff',  # ImSurf     - 白色
    1: '#0000ff',  # Building   - 蓝色
    2: '#00ffff',  # LowVeg     - 青色
    3: '#00ff00',  # Tree       - 绿色
    4: '#ffcc00',  # Car        - 橙黄色
    5: '#ff0000'   # Clutter    - 红色
}
def round_to_multiple_of_8(value):
    return round(value / 8) * 8


class CustomDualEncoderInpaintPipeline:
    """
    🎨 基于ControlTextNetModel的双编码器图像修复Pipeline

    架构：
    - 🎨 风格编码器：HySCDG_Inpainting -> encoder_hidden_states
    - 📂 类别编码器：CLIPTextControlNetConditioningEmbedding -> spatial_features
    - 🔧 自定义ControlNet：ControlTextNetModel
    """
    
    def __init__(
        self,
        # 🎨 核心组件
        vae: AutoencoderKL,
        unet: UNet2DConditionModel,
        scheduler: DDIMScheduler,
        
        # 🎨 风格编码器 (HySCDG_Inpainting)
        style_text_encoder: CLIPTextModel,
        style_tokenizer: CLIPTokenizer,
        
        # 📂 类别编码器 (CLIPTextControlNetConditioningEmbedding)
        category_encoder: CLIPTextControlNetConditioningEmbedding,
        
        # 🔧 自定义ControlNet
        controlnet: ControlTextNetModel,
        
        # ⚙️ 配置
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        maskgetpipeline: MaskgetPipeline = None,
        class_info = None
    ):
        """初始化Pipeline"""
        
        self.device = device
        self.torch_dtype = torch_dtype
        self.maskgetPipeline = maskgetpipeline
        # 🎨 注册核心组件
        self.vae = vae.to(device, dtype=torch_dtype)
        self.unet = unet.to(device, dtype=torch_dtype)
        self.scheduler = scheduler
        self.clip_path = "/home/data03/pc/qyy/model/clip-vit-base-patch32"
        # 🎨 注册风格编码器
        self.style_text_encoder = style_text_encoder.to(device, dtype=torch_dtype)
        self.style_tokenizer = style_tokenizer
        self.category_encoder = category_encoder.to(device, dtype=torch_dtype)
        self.controlnet = controlnet.to(device, dtype=torch_dtype)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.mask_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor,
            do_normalize=False,
            do_binarize=True,
            do_convert_grayscale=True
        )
        model = CLIPModel.from_pretrained(self.clip_path)
        processor = CLIPProcessor.from_pretrained(self.clip_path)
        model = model.to(self.device)
        self.clip_model = model
        self.clip_processor = processor
        self.class_info_openearthmap = {
            0: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'},  # 黑色表示未知区域
            1: {'name': 'Bareland', 'color': [128, 0, 0], 'hex': '#800000'},
            2: {'name': 'Rangeland', 'color': [0, 255, 36], 'hex': '#00FF24'},
            3: {'name': 'Developedspace', 'color': [148, 148, 148], 'hex': '#949494'},
            4: {'name': 'Road', 'color': [255, 255, 255], 'hex': '#FFFFFF'},
            5: {'name': 'Tree', 'color': [34, 97, 38], 'hex': '#226126'},
            6: {'name': 'Water', 'color': [0, 69, 255], 'hex': '#0045FF'},
            7: {'name': 'Agricultureland', 'color': [75, 181, 73], 'hex': '#4BB549'},
            8: {'name': 'Building', 'color': [222, 31, 7], 'hex': '#DE1F07'},
            9: {'name': 'Unknown', 'color': [0, 0, 0], 'hex': '#000000'}  # 黑色表示未知区域
        }
        self.class_info_vaihingen = {
            0: {'name': 'impermeable surface',     'color': [255, 255, 255], 'hex': '#FFFFFF'},  # 白色
            1: {'name': 'building',   'color': [0, 0, 255],     'hex': '#0000FF'},  # 蓝色
            2: {'name': 'low vegetation, grass, shrub, lawn',     'color': [0, 255, 255],   'hex': '#00FFFF'},  # 青色
            3: {'name': 'tree',       'color': [0, 255, 0],     'hex': '#00FF00'},  # 绿色
            4: {'name': 'car, vehicle, automobile, parking',        'color': [255, 204, 0],   'hex': '#FFCC00'},  # 橙黄
            5: {'name': 'clutter',    'color': [255, 0, 0],     'hex': '#FF0000'}   # 红色
        }
        self.class_info = class_info
        print("✅ 基于ControlTextNetModel的双编码器Pipeline初始化完成")

    def encode_style_prompt(
        self,
        style_prompts: Union[str, List[str]],
        negative_style_prompts: Optional[Union[str, List[str]]] = None,
        do_classifier_free_guidance: bool = False,
    ) -> torch.Tensor:
        """🎨 编码风格提示 -> encoder_hidden_states"""
        
        # 处理批次大小
        if isinstance(style_prompts, str):
            batch_size = 1
            style_prompts = [style_prompts]
        else:
            batch_size = len(style_prompts)
        
        # 🎨 编码正面风格提示
        style_tokens = self.style_tokenizer(
            style_prompts,
            padding="max_length",
            max_length=77,  # 标准CLIP长度
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            encoder_hidden_states = self.style_text_encoder(
                style_tokens.input_ids
            ).last_hidden_state  
        if do_classifier_free_guidance:
            if negative_style_prompts is None:
                negative_style_prompts = [""] * batch_size
            elif isinstance(negative_style_prompts, str):
                negative_style_prompts = [negative_style_prompts]
            
            neg_style_tokens = self.style_tokenizer(
                negative_style_prompts,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                negative_encoder_hidden_states = self.style_text_encoder(
                    neg_style_tokens.input_ids
                ).last_hidden_state
            
            encoder_hidden_states = torch.cat([
                negative_encoder_hidden_states, 
                encoder_hidden_states
            ])
        
        return encoder_hidden_states

    def encode_category_features(
        self,
        category_features: Union[torch.Tensor, np.ndarray, str],
        do_classifier_free_guidance: bool = False,
    ) -> torch.Tensor:
        """📂 编码类别特征 -> spatial_features
        
        Args:
            category_features: 可以是:
                - torch.Tensor: [H, W, 512] 或 [B, H, W, 512]
                - np.ndarray: [H, W, 512] 或 [B, H, W, 512]
                - str: .npz 文件路径
        """
        # 🔧 处理不同输入类型
        if isinstance(category_features, str):
            # 从 .npz 文件加载
            print(f"📂 从 .npz 文件加载类别特征: {category_features}")
            category_features = self.category_encoder.load_from_npz(category_features)
        elif isinstance(category_features, np.ndarray):
            # numpy 数组转换为 tensor
            category_features = torch.from_numpy(category_features).float()
        elif isinstance(category_features, torch.Tensor):
            # 已经是 tensor，直接使用
            pass
        else:
            raise TypeError(f"不支持的类别特征类型: {type(category_features)}")

        category_features = category_features.to(device=self.device, dtype=self.torch_dtype)
        return category_features
    

    def prepare_image_latents(
            self,
            image: Union[Image.Image, torch.Tensor, List],
            height: int,
            width: int,
            generator: Optional[torch.Generator] = None,
        ) -> torch.Tensor:
        
        print(f"🔍 输入图像类型: {type(image)}")
        
        # 🔧 处理列表输入
        if isinstance(image, list):
            print(f"   图像是列表，长度: {len(image)}")
            if len(image) > 0:
                image = image[0]
                print(f"   取第一个图像元素类型: {type(image)}")
            else:
                raise ValueError("图像列表为空")
        
        if isinstance(image, Image.Image):
            # 🔧 关键修复：确保图像预处理正确
            print(f"   PIL图像尺寸: {image.size}, 模式: {image.mode}")
            processed_image = self.image_processor.preprocess(
                image, 
                height=height, 
                width=width,
                resize_mode='default'
            )
            if isinstance(processed_image, list):
                image = processed_image[0]
            else:
                image = processed_image   
            print(f"   预处理后图像类型: {type(image)}")
            print(f"   预处理后图像形状: {image.shape}")
            print(f"   预处理后数值范围: [{image.min():.4f}, {image.max():.4f}]")

            # 🔧 确保图像在正确的范围内 [-1, 1]
            if image.max() > 1.1 or image.min() < -1.1:
                print("⚠️ 图像范围异常，进行修正...")
                if image.max() > 1.0:
                    # 如果在[0,1]范围，转换到[-1,1]
                    if image.min() >= 0:
                        image = image * 2.0 - 1.0
                    else:
                        # 如果超出范围，进行clip
                        image = torch.clamp(image, -1.0, 1.0)
                print(f"   修正后数值范围: [{image.min():.4f}, {image.max():.4f}]")        
        elif isinstance(image, torch.Tensor):
            print(f"   图像张量形状: {image.shape}")
            print(f"   原始数值范围: [{image.min():.4f}, {image.max():.4f}]")
            
            if image.dim() == 3:
                image = image.unsqueeze(0)
                print(f"   图像扩展后形状: {image.shape}")
            if image.max() > 1.1 or image.min() < -1.1:
                print("⚠️ 张量范围异常，进行修正...")
                if image.max() <= 1.0 and image.min() >= 0.0:
                    # [0,1] -> [-1,1]
                    image = image * 2.0 - 1.0
                else:
                    # 直接clip到[-1,1]
                    image = torch.clamp(image, -1.0, 1.0)
                print(f"   修正后数值范围: [{image.min():.4f}, {image.max():.4f}]")
            
            image = image.to(device=self.device, dtype=self.torch_dtype)
        else:
            raise TypeError(f"图像类型不支持: {type(image)}")

        # 🔧 VAE编码 - 关键修复
        with torch.no_grad():
            print("🔄 VAE编码中...")
            print(f"   编码前图像范围: [{image.min():.4f}, {image.max():.4f}]")
            
            encoder_output = self.vae.encode(image)
            image_latents = self.retrieve_latents(
                encoder_output, 
                generator=generator, 
                sample_mode="sample"  # 🔧 使用sample而不是mode减少确定性
            )
            
            # 🔧 关键修复：正确应用scaling factor
            scaling_factor = getattr(self.vae.config, 'scaling_factor', 0.18215)
            image_latents = image_latents * scaling_factor  # 注意这里是乘法，不是除法
            
            print(f"   编码后latents形状: {image_latents.shape}")
            print(f"   编码后latents范围: [{image_latents.min():.4f}, {image_latents.max():.4f}]")
            print(f"   使用的scaling_factor: {scaling_factor}")
        
        return image_latents


    def prepare_mask_latents(
        self,
        mask: Union[torch.Tensor, List, np.ndarray],  # 添加numpy数组支持
        image: Union[torch.Tensor, List, np.ndarray],  # 添加numpy数组支持
        height: int,
        width: int,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """🎭 准备遮罩潜在变量 - 处理预处理过的张量、列表或numpy数组"""
        
        print(f"🔍 目标生成尺寸: {height}x{width}")
        print(f"🔍 输入mask类型: {type(mask)}")
        print(f"🔍 输入image类型: {type(image)}")
        
        # 🔧 处理列表输入
        if isinstance(mask, list):
            print(f"   mask是列表，长度: {len(mask)}")
            if len(mask) > 0:
                mask = mask[0]  # 取第一个元素
                print(f"   取mask列表第一个元素，类型: {type(mask)}")
            else:
                raise ValueError("mask列表为空")
        
        if isinstance(image, list):
            print(f"   image是列表，长度: {len(image)}")
            if len(image) > 0:
                image = image[0]  # 取第一个元素
                print(f"   取image列表第一个元素，类型: {type(image)}")
            else:
                raise ValueError("image")
        
        # 🔧 转换numpy数组为torch张量
        if isinstance(mask, np.ndarray):
            print(f"   转换mask从numpy数组到torch张量，形状: {mask.shape}")
            mask = torch.from_numpy(mask)
            print(f"   转换后mask类型: {type(mask)}")
        
        if isinstance(image, np.ndarray):
            print(f"   转换image从numpy数组到torch张量，形状: {image.shape}")
            image = torch.from_numpy(image)
            print(f"   转换后image类型: {type(image)}")
        
        # 现在应该都是张量了
        if not isinstance(mask, torch.Tensor):
            raise ValueError(f"处理后mask应该是torch.Tensor，但得到了{type(mask)}")
        if not isinstance(image, torch.Tensor):
            raise ValueError(f"处理后image应该是torch.Tensor，但得到了{type(masked_image)}")
        
        
        # 确保张量在正确的设备和数据类型上
        mask = mask.to(device=self.device, dtype=self.torch_dtype)
        image = image.to(device=self.device, dtype=self.torch_dtype)
        
        # 🔧 处理被遮罩图像 - 确保在[-1, 1]范围内用于VAE编码
        if image.max() <= 1.0 and image.min() >= 0.0:
            # 如果在[0,1]范围，转换到[-1,1]
            print("   转换masked_image从[0,1]到[-1,1]范围")
            image = image * 2.0 - 1.0
        else:
            # 假设已经在[-1,1]范围
            image = image
        
        print(f"   VAE编码用masked_image范围: [{image.min():.4f}, {image.max():.4f}]")
        init_image  = self.image_processor.preprocess(
            image, 
            height=height, 
            width=width,
            resize_mode='default'
        ) 
        mask = self.mask_processor.preprocess(
            mask, height=height, width=width,resize_mode='default'
        )
        
        masked_image = init_image * (mask < 0.5)
        _, _, height, width = init_image.shape

        mask = torch.nn.functional.interpolate(
            mask, size=(height // self.vae_scale_factor, width // self.vae_scale_factor)
        )
        mask = mask.to(device=self.device)

        masked_image = masked_image.to(device=self.device)

        if masked_image.shape[1] == 4:
            masked_image_latents = masked_image
        else:
            masked_image_latents = self._encode_vae_image(masked_image, generator=generator)
        masked_image_latents = masked_image_latents.to(device=self.device)

        return mask, masked_image_latents

    def prepare_latents(
        self, 
        batch_size: int, 
        height: int, 
        width: int, 
        generator: Optional[torch.Generator] = None,
        latents: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """🎲 准备噪声潜在变量"""
        
        # 计算潜在空间尺寸
        latent_height = height // self.vae_scale_factor
        latent_width = width // self.vae_scale_factor
        
        print(f"🎲 准备潜在变量:")
        print(f"   批次大小: {batch_size}")
        print(f"   目标尺寸: {height}x{width}")
        print(f"   潜在空间尺寸: {latent_height}x{latent_width}")
        shape = (batch_size, 4, latent_height, latent_width)  # 只有4通道，不是9通道
        
        if latents is None:
            latents = torch.randn(shape, generator=generator, device=self.device, dtype=self.torch_dtype)
            print(f"   生成新的随机潜在变量: {latents.shape}")
        else:
            if latents.shape != shape:
                print(f"   调整提供的潜在变量尺寸: {latents.shape} -> {shape}")
                # 如果提供的latents尺寸不匹配，调整它
                if latents.shape[1] != 4:
                    # 如果通道数不是4，只取前4个通道
                    latents = latents[:, :4, :, :]
                    print(f"   截取前4通道: {latents.shape}")

                    print(f"   调整空间尺寸: {latents.shape}")
            
            latents = latents.to(device=self.device, dtype=self.torch_dtype)
            print(f"   使用提供的潜在变量: {latents.shape}")
        
        # 🔧 确保最终输出是4通道
        if latents.shape[1] != 4:
            raise ValueError(f"潜在变量必须是4通道,当前是{latents.shape[1]}通道")
        
        print(f"✅ 最终潜在变量形状: {latents.shape}")
        return latents

    def __call__(
        self,
        # 🎯 双提示输入
        style_prompts: Union[str, List[str]],
        # 🖼️ 图像输入
        image: Union[Image.Image, torch.Tensor],
        mask: Union[Image.Image, torch.Tensor] = None,
        # 🔄 负面提示
        negative_style_prompts: Optional[Union[str, List[str]]] = None,
        # ⚙️ 生成参数
        height: int = None,
        width: int = None,
        num_inference_steps: int = 100,
        guidance_scale: float = 7.5,
        controlnet_conditioning_scale: float = 1.6,
        num_images_per_prompt: int = 1,
        generator: Optional[torch.Generator] = None,
        latents: Optional[torch.Tensor] = None,
        clip_embeddings: Optional[Union[Image.Image, torch.Tensor]] = None,
        output_type: str = "np",
        return_dict: bool = False,
        mode: str = "inpainting",  # "inpainting" 或 "text2image"
        **kwargs
    ):
        print(f"✅ 替换后语义图CLIP嵌入计算完成:")
        print(f"   嵌入形状: {clip_embeddings.shape}")

        do_classifier_free_guidance = guidance_scale > 1.0
        original_image = image[0] if isinstance(image, list) else image
        original_mask = mask[0] if isinstance(mask, list) and mask is not None else mask
        if isinstance(original_image, Image.Image):
            original_height,original_width= original_image.size  # (width, height)
        elif isinstance(original_image, torch.Tensor):
            h_dim = 2 if original_image.dim() == 4 else 1
            w_dim = 3 if original_image.dim() == 4 else 2
            original_height, original_width = original_image.shape[h_dim], original_image.shape[w_dim]
        else:
            raise TypeError(f"不支持的图像类型: {type(original_image)}")

        print(f"🖼️ 原始输入尺寸: {original_height}x{original_width}")
        if height is None:
            height = int(original_height)
        if width is None:
            width = int(original_width)
        original_height_rounded = round_to_multiple_of_8(height)
        original_width_rounded = round_to_multiple_of_8(width)

        if original_height_rounded != height or original_width_rounded != width:
            print(f"📏 调整尺寸到8的倍数: {height}x{width} -> {original_height_rounded}x{original_width_rounded}")
            height = original_height_rounded
            width = original_width_rounded
        if isinstance(original_image, Image.Image):
            original_image = original_image.resize((width, height), Image.Resampling.LANCZOS)
        elif isinstance(original_image, torch.Tensor):
            if original_image.dim() == 3:
                original_image = F.interpolate(original_image.unsqueeze(0), size=(height, width), mode='bilinear', align_corners=False).squeeze(0)
            elif original_image.dim() == 4:
                original_image = F.interpolate(original_image, size=(height, width), mode='bilinear', align_corners=False)
        if original_mask is not None:
            if isinstance(original_mask, Image.Image):
                original_mask = original_mask.resize((width, height), Image.Resampling.NEAREST)
            elif isinstance(original_mask, torch.Tensor):
                if original_mask.dim() == 3:
                    if original_mask.shape[0] == 1 or original_mask.shape[0] == 3:  # [C, H, W]
                        original_mask = F.interpolate(original_mask.unsqueeze(0), size=(height, width), mode='nearest').squeeze(0)
                        original_mask = F.interpolate(original_mask.unsqueeze(0).unsqueeze(0), size=(height, width), mode='nearest').squeeze(0).squeeze(0)
                elif original_mask.dim() == 4:
                    original_mask = F.interpolate(original_mask, size=(height, width), mode='nearest')

        if clip_embeddings is not None and isinstance(clip_embeddings, torch.Tensor):
            # clip_embedding格式为 [H, W, 512]，需要调整H, W维度
            clip_embeddings = clip_embeddings.permute(2, 0, 1).unsqueeze(0)  # [1, 512, H, W]
            clip_embeddings = F.interpolate(clip_embeddings, size=(height, width), mode='bilinear', align_corners=False)
            clip_embeddings = clip_embeddings.squeeze(0).permute(1, 2, 0)  # [H, W, 512]
        with torch.no_grad():
            encoder_hidden_states = self.encode_style_prompt(
                style_prompts=style_prompts,
                negative_style_prompts=negative_style_prompts,
                do_classifier_free_guidance=do_classifier_free_guidance,
            )

            spatial_features = self.encode_category_features(
                category_features=clip_embeddings,
                do_classifier_free_guidance=do_classifier_free_guidance,
            )
        
            image_latents = self.prepare_image_latents(image, height, width, generator)
            print(f"image_latents的shape为{image_latents.shape}")
            batch_size = 1 if isinstance(style_prompts, str) else len(style_prompts)
            batch_size = batch_size * num_images_per_prompt
            latents = self.prepare_latents(
                batch_size, height, width, generator, latents
            )
            # 🔧 根据模式处理mask和masked_image_latents
            if mode == "inpainting": # mask:(1,H,w)
                # 图生图模式：使用提供的mask
                if mask is None:
                    raise ValueError("inpainting模式下必须提供mask")
                mask, masked_image_latents = self.prepare_mask_latents(
                    mask, image, height, width, generator
                )
            elif mode == "text2image":
                # 文生图模式：创建空的mask和masked_image_latents
                print("🔧 文生图模式:创建空的mask和masked_image_latents")
                latent_height = height // self.vae_scale_factor
                latent_width = width // self.vae_scale_factor
                mask = torch.ones(
                    1,height, width,
                    device=self.device, dtype=self.torch_dtype
                )
                mask, masked_image_latents = self.prepare_mask_latents(
                    mask, image, height, width, generator
                )
                
                print(f"   创建的mask形状: {mask.shape}")
                print(f"   创建的masked_image_latents形状: {masked_image_latents.shape}")
            else:
                raise ValueError(f"不支持的模式: {mode}，请使用 'inpainting' 或 'text2image'")


            self.scheduler.set_timesteps(num_inference_steps, device=self.device)
            timesteps = self.scheduler.timesteps
            if do_classifier_free_guidance:
                mask_cfg = torch.cat([mask] * 2)
                masked_latents_cfg = torch.cat([masked_image_latents] * 2)
            else:
                mask_cfg = mask
                masked_latents_cfg = masked_image_latents
            
            with tqdm(total=num_inference_steps, desc="生成进度") as pbar:
                for i, t in enumerate(timesteps):

                    latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                    latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
                    
                    if i == 0:  # 只在第一步打印调试信息
                        print(f"🔍 步骤 {i} 调试信息:")
                        print(f"   latent_model_input形状: {latent_model_input.shape}")
                        print(f"   mask_cfg形状: {mask_cfg.shape}")
                        print(f"   masked_image_latents形状: {masked_image_latents.shape}")
                    
                    # 🔧 为inpainting连接输入
                    unet_input = torch.cat([
                        latent_model_input,    # [batch*2, 4, H, W]
                        mask_cfg,              # [batch*2, 1, H, W] 
                        masked_latents_cfg     # [batch*2, 4, H, W]
                    ], dim=1)  # 结果: [batch*2, 9, H, W]
                    
                    control_input = latent_model_input
                    down_block_res_samples, mid_block_res_sample = self.controlnet(
                        control_input,
                        t,
                        encoder_hidden_states=encoder_hidden_states,
                        controlnet_cond=spatial_features,
                        conditioning_scale=controlnet_conditioning_scale,
                        return_dict=False,
                    )
                    
                    noise_pred = self.unet(
                        unet_input,  # 9通道输入 [latent + mask + masked_latent]
                        t,
                        encoder_hidden_states=encoder_hidden_states,
                        down_block_additional_residuals=down_block_res_samples,
                        mid_block_additional_residual=mid_block_res_sample,
                        return_dict=False,
                    )[0]
                    
                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                    del latent_model_input, unet_input, control_input
                    del down_block_res_samples, mid_block_res_sample, noise_pred
                    if do_classifier_free_guidance:
                        del noise_pred_uncond, noise_pred_text
                    
                    # 🔧 每隔几步清理一次CUDA缓存
                    if i % 10 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    pbar.update(1)
                    if i == 0:
                        print(f"✅ 第一步完成，后续步骤将正常进行...")
            
            # 🔧 循环结束后清理预先创建的张量
            del mask_cfg, masked_latents_cfg
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        print("🎨 解码生成图像...")
        if output_type == "latent":
            return {"images": latents}
        with torch.no_grad():
            scaled_latents = latents / self.vae.config.scaling_factor
            decoded = self.vae.decode(scaled_latents, return_dict=False)[0]
        generated_pil_images = self.image_processor.postprocess(decoded, output_type="pil")

        if output_type == "np":
            final_images = [np.array(img) for img in generated_pil_images]
        elif output_type == "pt":
            final_images = [torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 for img in generated_pil_images]
        else:  # output_type == "pil"
            final_images = generated_pil_images

        if return_dict:
            return {"images": final_images}
        else:
            return final_images
 

    def retrieve_latents(self,encoder_output, generator=None, sample_mode="argmax"):
        """官方的latents提取函数"""
        if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
            return encoder_output.latent_dist.sample(generator)
        elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
            return encoder_output.latent_dist.mode()  # 减少随机性
        elif hasattr(encoder_output, "latents"):
            return encoder_output.latents
        else:
            raise AttributeError("Could not access latents of provided encoder_output")

    def _encode_vae_image(self, image: torch.Tensor, generator: torch.Generator):
        """官方的VAE编码方法"""
        if isinstance(generator, list):
            image_latents = [
                self.retrieve_latents(self.vae.encode(image[i : i + 1]), generator=generator[i])
                for i in range(image.shape[0])
            ]
            image_latents = torch.cat(image_latents, dim=0)
        else:
            image_latents = self.retrieve_latents(self.vae.encode(image), generator=generator)

        image_latents = self.vae.config.scaling_factor * image_latents
        return image_latents
    

    @classmethod
    def from_pretrained_custom(
        cls,
        style_model_path: str,
        unet_path: str,
        vae_path: str,
        scheduler_path: str,
        controlnet_path: str = None,
        controltextnet_path: Optional[str] = None,
        conditioning_channels: int = 320,  # 修改为320，匹配ControlNet输出
        cross_attention_dim: Optional[int] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float32,
        maskgetpipeline: MaskgetPipeline = None,
        class_info = None
    ):
        """🚀 从预训练模型加载自定义Pipeline"""
        
        print("🚀 加载基于ControlTextNetModel的双编码器Pipeline...")
        
        print("🎨 加载风格编码器...")
        style_tokenizer = CLIPTokenizer.from_pretrained(f"{style_model_path}/tokenizer")
        style_text_encoder = CLIPTextModel.from_pretrained(
            f"{style_model_path}/text_encoder", 
            torch_dtype=torch_dtype
        )    
        print("🖼️ 加载VAE和UNet...")
        vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch_dtype)
        unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=torch_dtype)
        scheduler = DDIMScheduler.from_pretrained(scheduler_path)
        
        print("🔧 创建ControlTextNetModel...")
        if cross_attention_dim is None:
            cross_attention_dim = style_text_encoder.config.hidden_size
        
        if controlnet_path is not None:
            controlnet = ControlTextNetModel.from_pretrained_controlnet(
                pretrained_controlnet_path=controlnet_path,
                conditioning_channels=conditioning_channels,
                cross_attention_dim=cross_attention_dim,
                load_weights=True,  # 加载兼容的预训练权重
                device=device,
                torch_dtype=torch_dtype,
            )
        elif controltextnet_path is not None:
            controlnet = ControlTextNetModel.from_pretrained(
                    controltextnet_path, 
                    torch_dtype=torch_dtype
            )
        else:
            controlnet = ControlTextNetModel(
                conditioning_channels=conditioning_channels,
                cross_attention_dim=cross_attention_dim
            )

        category_encoder = CLIPTextControlNetConditioningEmbedding(
            conditioning_embedding_channels=conditioning_channels,  # 320
        )

        pipeline = cls(
            vae=vae,
            unet=unet,
            scheduler=scheduler,
            style_text_encoder=style_text_encoder,
            style_tokenizer=style_tokenizer,
            controlnet=controlnet,
            device=device,
            torch_dtype=torch_dtype,
            category_encoder=category_encoder,
            maskgetpipeline=maskgetpipeline,
            class_info = class_info

        )

        print("✅ 自定义Pipeline加载完成!")
        return pipeline
    
    def _precompute_class_embeddings(self, device='cpu'):
        """
        预计算所有类别的CLIP文本嵌入，并返回一个张量查找表 (LUT)。
        
        Args:
            device: 计算设备
        
        Returns:
            torch.Tensor: 一个形状为 [N, 512] 的嵌入查找表，
                        其中 N 是最大的类别ID + 1。缺失的索引将由零向量填充。
        """
        print("预计算所有类别的CLIP嵌入...")
        
        # 定义需要忽略的类别名称（转换为小写进行匹配）
        INVALID_CLASSES = {
            'unknown', 'background', 'clutter', 
            'unlabeled', 'unlabelled', 'void', 
            'ignore', 'other', 'misc', 'miscellaneous',
            'undefined', 'none', 'null', 'empty'
        }
        
        def is_invalid_class(class_name):
            """
            判断类别名称是否为无效类别
            
            Args:
                class_name: 类别名称字符串
                
            Returns:
                bool: 如果是无效类别返回True，否则返回False
            """
            if not class_name or not isinstance(class_name, str):
                return True
            
            # 转换为小写并去除首尾空格
            normalized_name = class_name.lower().strip()
            
            # 检查是否在无效类别集合中
            if normalized_name in INVALID_CLASSES:
                return True
            
            # 检查是否包含无效关键词
            for invalid_keyword in INVALID_CLASSES:
                if invalid_keyword in normalized_name:
                    return True
            
            return False
        
        class_embeddings_dict = {}
        valid_count = 0
        invalid_count = 0
        
        # 步骤 1: 计算每个类别的嵌入并存入字典
        for class_id, class_info in self.class_info.items():
            class_name = class_info['name']
            
            # 检查是否为无效类别
            if is_invalid_class(class_name):
                class_embeddings_dict[class_id] = torch.zeros(512, device=device)
                print(f"  类别 {class_id} ({class_name}): 识别为无效类别，使用零向量")
                invalid_count += 1
                continue
            
            # 为有效类别计算嵌入
            text_variants = [class_name]
            embeddings = []
            
            with torch.no_grad():
                for text in text_variants:
                    inputs = self.clip_processor(
                        text=[text], 
                        return_tensors="pt", 
                        padding=True, 
                        truncation=True
                    )
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    text_features = self.clip_model.get_text_features(**inputs)
                    # text_features = F.normalize(text_features, p=2, dim=1)  # L2归一化
                    embeddings.append(text_features.squeeze(0))  # [512]
            
            if embeddings:
                class_embeddings_dict[class_id] = embeddings[0]
                print(f"  类别 {class_id} ({class_name}): 嵌入计算成功")
                valid_count += 1
            else:
                class_embeddings_dict[class_id] = torch.zeros(512, device=device)
                print(f"  类别 {class_id} ({class_name}): 使用零向量（计算失败）")
                invalid_count += 1
        
        print(f"\n预计算完成:")
        print(f"  - 有效类别: {valid_count} 个")
        print(f"  - 无效/失败类别: {invalid_count} 个")
        print(f"  - 总计: {len(class_embeddings_dict)} 个类别嵌入")
        print("\n现在将字典转换为张量查找表 (LUT)...")

        # 步骤 2: 处理空字典的边界情况
        if not class_embeddings_dict:
            print("警告：未计算出任何类别嵌入，返回一个空的张量。")
            return torch.empty(0, 512, device=device)

        # 步骤 3: 确定输出张量的维度
        max_index = max(class_embeddings_dict.keys())
        embedding_dim = 512  # 从代码逻辑中可知维度是512
        num_classes = max_index + 1
        
        # 步骤 4: 创建一个用零填充的目标张量 (查找表)
        embedding_lut = torch.zeros(num_classes, embedding_dim, device=device)
        print(f"根据最大索引 {max_index}，创建了形状为 {embedding_lut.shape} 的张量查找表。")

        # 步骤 5: 遍历字典，将向量填充到张量的对应位置
        for class_id, vector in class_embeddings_dict.items():
            embedding_lut[class_id] = vector

        print("✅ 嵌入查找表 (LUT) 创建成功。")
        
        # 统计零向量的数量
        zero_vectors = (embedding_lut.sum(dim=1) == 0).sum().item()
        print(f"📊 统计信息:")
        print(f"  - 查找表形状: {embedding_lut.shape}")
        print(f"  - 零向量数量: {zero_vectors}/{num_classes}")
        print(f"  - 有效向量数量: {num_classes - zero_vectors}/{num_classes}")
        
        # 步骤 6: 返回最终的张量，而不是字典
        return embedding_lut

    def generate_embedding_map_from_lut(
        self,
        class_embedding_lut: torch.Tensor,
        semantic_map: torch.Tensor
    ) -> torch.Tensor:
        """
        根据预计算的类嵌入查找表（LUT）和语义图，生成一个嵌入特征图。

        该函数通过索引操作，将语义图中每个像素的类别ID映射到其对应的嵌入向量。

        参数:
            class_embedding_lut (torch.Tensor): 类别嵌入的查找表。
                                                形状应为 [N, 512]，其中 N 是类别总数，
                                                512 是嵌入向量的维度。
            semantic_map (torch.Tensor): 包含类别ID的语义图。
                                        形状可以是 (H, W) 或 (1, H, W)。
                                        张量中的值应该是整数类型的类别ID。

        返回:
            torch.Tensor: 生成的嵌入特征图，形状为 (H, W, 512)。
        """
        # 1. 输入校验
        if not (class_embedding_lut.dim() == 2 and class_embedding_lut.shape[1] == 512):
            raise ValueError(
                f"输入 `class_embedding_lut` 的形状应为 [N, 512], 但得到的是 {class_embedding_lut.shape}"
            )
        if not (semantic_map.dim() == 2 or (semantic_map.dim() == 3 and semantic_map.shape[0] == 1)):
            raise ValueError(
                f"输入 `semantic_map` 的形状应为 (H, W) 或 (1, H, W), 但得到的是 {semantic_map.shape}"
            )
        if semantic_map.dim() == 3:
            semantic_map = semantic_map.squeeze(0)

        # 确保语义图的数据类型为 long，以便作为索引使用
        semantic_map_indices = semantic_map.long()

        # 3. 核心操作：查表索引
        # PyTorch的高级索引功能允许我们直接使用一个张量（semantic_map_indices）
        # 来索引另一个张量（class_embedding_lut）。
        # 对于 `semantic_map_indices` 中的每个位置 (h, w) 的值 `idx`，
        # 它会从 `class_embedding_lut` 中取出第 `idx` 行的向量，
        # 并将该向量放置在输出张量的 (h, w) 位置。
        embedding_map = class_embedding_lut[semantic_map_indices]
        return embedding_map

    def load_precomputed_clip_embeddings(self, semantic_path):
        """根据语义图路径加载预计算的CLIP嵌入"""
            # 获取语义图文件名
        semantic_filename = os.path.basename(semantic_path)
        # print(semantic_filename)
        # 构造对应的npz文件名
        npz_filename = semantic_filename.replace('.tif', '.npz').replace('.tiff', '.npz')
        
        # 构造npz文件的完整路径
        npz_path = os.path.join(self.clip_embeddings_cache_dir, npz_filename)
        # print(f"尝试加载预计算的CLIP嵌入: {npz_path}")
        # 检查文件是否存在
        if not os.path.exists(npz_path):
            print(f"警告: 未找到预计算的CLIP嵌入文件: {npz_path}")
            return None
            
        # 加载npz文件
        data = np.load(npz_path)
        return {
            'clip_embeddings': torch.from_numpy(data['clip_embeddings'])
        }
    

    def generate_clip_embeddings_from_labels_out(self, class_clip_embeddings_np, semantic_label_map):
        # 1. 确定计算设备
        if isinstance(semantic_label_map, torch.Tensor):
            input_device = semantic_label_map.device
        else:
            # 如果输入是 numpy, 多线程使用CPU
            input_device = torch.device("cpu")
        
        # 2. 加载预计算的类别CLIP嵌入

        if isinstance(class_clip_embeddings_np, np.ndarray):
            # 如果输入是 NumPy 数组，则转换为 Tensor
            class_clip_embeddings = torch.from_numpy(class_clip_embeddings_np).to(device=input_device, dtype=torch.float32)
        elif isinstance(class_clip_embeddings_np, torch.Tensor):
            # 如果已经是 Tensor，只需确保它在正确的设备上
            class_clip_embeddings = class_clip_embeddings_np.to(device=input_device, dtype=torch.float32)
        else:
            # 对不支持的类型抛出错误
            raise TypeError(f"不支持的查找表类型: {type(class_clip_embeddings_np)}")
        original_shape = semantic_label_map.shape if hasattr(semantic_label_map, 'shape') else np.array(semantic_label_map).shape
        
        if isinstance(semantic_label_map, torch.Tensor):
            # 确保在正确的设备上
            semantic_labels_tensor = semantic_label_map.to(device=input_device, dtype=torch.long)
        else:
            # 将numpy转换为tensor并放到设备上
            semantic_labels_tensor = torch.from_numpy(semantic_label_map).to(device=input_device, dtype=torch.long)
        # 确保是 [H, W] 形状
        if semantic_labels_tensor.ndim == 3:
            if semantic_labels_tensor.shape[0] == 1:
                semantic_labels_tensor = semantic_labels_tensor.squeeze(0) # [1, H, W] -> [H, W
            else:
                # 如果是多通道，可能需要特殊处理，这里假设是单通道标签
                raise ValueError(f"不支持的语义图形状: {semantic_labels_tensor.shape}, 期望 [H, W] 或 [1, H, W]")
        elif semantic_labels_tensor.ndim != 2:
            raise ValueError(f"不支持的语义图形状: {semantic_labels_tensor.shape}, 期望 [H, W] 或 [1, H, W]")

        H, W = semantic_labels_tensor.shape
        
        # 5. 使用高级索引生成 [H, W, 512] 的嵌入
        # semantic_labels_tensor 是 [H, W] 的长整型张量，值为类别索引 (0-9)
        # class_clip_embeddings 是 [10, 512] 的张量
        
        # 将 [H, W] 的标签图展平为 [H*W]
        flat_labels = semantic_labels_tensor.view(-1) # Shape: [H*W]
        # 使用展平后的标签索引类别嵌入，得到 [H*W, 512]
        # torch indexing automatically handles device placement if both tensors are on the same device
        flat_embeddings = class_clip_embeddings[flat_labels] # Shape: [H*W, 512]

        # 将展平后的嵌入重塑回 [H, W, 512]
        clip_embeddings_3d = flat_embeddings.view(H, W, 512) # Shape: [H, W, 512]
        
        return clip_embeddings_3d
    def process_single_image_inference_pipeline(self, img_path, ctrl, prompt_text, 
                                            save_dir, replacement_specs=None, replace_params=None,
                                            apply_mask_blur=False, mask_blur_proportion=1.0,
                                            save_semantic=True, dataset=None, CN_type='ControlNet', 
                                            conditioning_scale=1.8,
                                            category_prompt=None, maskgetPipeline=None, 
                                            class_info=None, ctrl_mode="modify",style_transfer_mode = False,
                                            # 新增参数：用于 T2L 模式
                                            t2l_semantic=None, t2l_mask=None,enable_global_style = False,enable_class_transition = False):
        """
        处理单张图像的推理流程
        
        新增参数:
            t2l_semantic: T2L模型生成的语义图 (H, W) 或 (1, H, W)
            t2l_mask: T2L模型生成的mask (H, W)，值为 0-1 的浮点数或布尔值
        """
        inference_steps = 50
        image_channels = 3
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dataset = dataset
        
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"IMG文件不存在: {img_path}")
        image_id = Path(img_path).stem
        raster = rasterio.open(img_path)
        instance_image = raster.read()[:image_channels]
        
        print(f"成功加载图片，形状: {instance_image.shape}")
        print(f"成功加载标签，形状: {ctrl.shape}")
        
        unique_classes = np.unique(ctrl[0] if ctrl.ndim == 3 else ctrl)
        print(f"原始语义图中的类别: {unique_classes}")
        
        ctrl_original = ctrl.copy()
        masks = None 
        ctrl1 = None
        replacement_infos = []
        
        # ============ 新增：T2L 模式分支 ============
        if ctrl_mode == "t2l":
            print("\n" + "="*60)
            print("🎯 使用 T2L 模式：直接使用预生成的语义图和mask")
            print("="*60)
            
            # 验证 T2L 输入
            if t2l_semantic is None or t2l_mask is None:
                raise ValueError("在 't2l' 模式下，t2l_semantic 和 t2l_mask 不能为空")
            
            # 处理 T2L 语义图
            if t2l_semantic.ndim == 2:
                ctrl1 = t2l_semantic[np.newaxis, :, :]  # (1, H, W)
            elif t2l_semantic.ndim == 3:
                if t2l_semantic.shape[0] == 1:
                    ctrl1 = t2l_semantic
                else:
                    ctrl1 = t2l_semantic[np.newaxis, :, :]
            else:
                raise ValueError(f"t2l_semantic 的形状不正确: {t2l_semantic.shape}")
            
            # 处理 T2L mask
            if t2l_mask.ndim == 2:
                mask = t2l_mask.astype(np.float32)  # (H, W)
            else:
                mask = t2l_mask[0].astype(np.float32) # 假设是 (1, H, W)
            
            # 确保 mask 的值在 [0, 1] 范围内
            if mask.dtype == bool:
                mask = mask.astype(np.float32)
            else:
                mask = np.clip(mask, 0.0, 1.0)
            
            masks = [mask[np.newaxis, :, :]]  # [(1, H, W)]
            
            # 创建 replacement_infos
            t2l_changed_pixels = int(mask.sum())
            total_pixels = mask.size
            replacement_infos = [{
                'source_class': 'T2L_original',
                'target_class': 'T2L_generated',
                'total_replaced_pixels': t2l_changed_pixels,
                'total_source_pixels': total_pixels,
                'replacement_ratio_actual': t2l_changed_pixels / total_pixels,
                'num_selected_regions': 1,
                'num_valid_regions': 1,
                'method': 'T2L_inference'
            }]
            if style_transfer_mode == True:
                print(f"🎨 [T2L] 增强模式启动 | 全局重绘: {enable_global_style} | 类别变换: {enable_class_transition}")
                ctrl1, masks, infos = maskgetPipeline.generate_global_style_transfer_with_transitions(
                    input_ctrl=ctrl1,
                    input_masks=masks,
                    enable_global_style=enable_global_style,         # 控制参数 1
                    enable_class_transition=enable_class_transition, # 控制参数 2
                )
        # ============ 原有的其他模式 ============
        elif ctrl_mode == "label_enhancement_all":
            ctrl1 = ctrl.copy()
            if len(ctrl.shape) == 3:
                h, w = ctrl.shape[-2], ctrl.shape[-1]
            else:
                h, w = ctrl.shape
            base_value = np.random.uniform(1.0, 1.0)
            change_mask = np.full((h, w), base_value, dtype=np.float32)
            if np.random.rand() < 0.8:
                y = np.random.randint(0, h)
                x = np.random.randint(0, w)
                pad = 20
                y0, y1 = max(0, y - pad), min(h, y + pad + 1)
                x0, x1 = max(0, x - pad), min(w, x + pad + 1)
                change_mask[y0:y1, x0:x1] = 0.0
            masks = [change_mask[None, :, :]]
            replacement_infos = []
            mean_val = change_mask.mean()
            print(f"✓ 标签增强模式：浅白掩码（均值={mean_val:.3f}），非二值")

        elif ctrl_mode == "modify":
            if replace_params is None:
                raise ValueError("在 'modify' 模式下，replace_params 不能为空")

            # ========================================================
            # 1. 第一步：先执行标准的语义修改
            # ========================================================
            print("🔄 [Step 1] 执行标准语义修改 (Semantic Modification)...")
            
            ctrl1, masks1, replacement_infos1 = maskgetPipeline.replace_from_shape_params(
                ctrl, custom_params=replace_params,
            )

            ctrl2, masks2, replacement_infos2 = maskgetPipeline.replace_specific_connected_components(
                input_mask=ctrl1,
                target_classes=replace_params.get('target_classes', []),
                new_class_ids=replace_params.get('new_class_ids', []),
                component_indices=replace_params.get('component_indices', []),
                erode_iterations_list=replace_params.get('erode_iterations_list', []),
                dilate_iterations_list=replace_params.get('dilate_iterations_list', []),
                save_file=False
            )
            ctrl1, masks, replacement_infos = maskgetPipeline.merge_replacement_results(
                ctrl1, masks1, replacement_infos1,
                ctrl2, masks2, replacement_infos2
            )
            if style_transfer_mode == True:
                print(f"🎨 [T2L] 增强模式启动 | 全局重绘: {enable_global_style} | 类别变换: {enable_class_transition}")
                ctrl1, masks, infos = maskgetPipeline.generate_global_style_transfer_with_transitions(
                    input_ctrl=ctrl1,
                    input_masks=masks,
                    enable_global_style=enable_global_style,
                    enable_class_transition=enable_class_transition, 
                )
            try:
                debug_temp_dir = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/data_4/temp"
                os.makedirs(debug_temp_dir, exist_ok=True)
                if 'img_path' in locals():
                    debug_basename = os.path.splitext(os.path.basename(img_path))[0]
                else:
                    import time
                    debug_basename = f"debug_mask_{int(time.time())}"

                if masks and len(masks) > 0:
                    h, w = masks[0].shape[-2:]
                    combined_debug_mask = np.zeros((h, w), dtype=bool)
                    
                    for m in masks:
                        m_sq = m.squeeze() > 0.5
                        combined_debug_mask = np.logical_or(combined_debug_mask, m_sq)
                    final_debug_img = (combined_debug_mask.astype(np.uint8) * 255)
                    
                    debug_save_path = os.path.join(debug_temp_dir, f"{debug_basename}_debug_combined_mask.png")
                    Image.fromarray(final_debug_img).save(debug_save_path)
                    print(f"💾 [Debug] 已保存合并后的 Mask 到: {debug_save_path}")
                else:
                    print("⚠️ [Debug] masks 列表为空，未保存图片")
                    
            except Exception as e:
                print(f"⚠️ [Debug] 保存 Mask 失败: {str(e)}")
                
        elif ctrl_mode == "label_enhancement_targeted":
            if replace_params is None:
                raise ValueError("在 'label_enhancement_targeted' 模式下,replace_params 不能为空")
            ctrl1, masks, replacement_infos = maskgetPipeline.extract_target_class_masks_by_area(
                input_mask=ctrl,
                target_classes=[47, 48],
                enhancement_value=1.0,
                min_area=0,
                max_area=100000,
            )
            print(f"✓ 针对类别增强完成，生成 soft 掩码")
        else:
            raise ValueError(f"不支持的 ctrl_mode: {ctrl_mode}")

        # ============ 后续处理（所有模式通用）============
        
        # 获取最终的类别
        if ctrl1 is not None:
            final_unique_classes = np.unique(ctrl1[0] if ctrl1.ndim == 3 else ctrl1)
        else:
            final_unique_classes = np.unique(ctrl[0] if ctrl.ndim == 3 else ctrl)

        prompt_classes = []
        
        # 处理 mask
        if masks is None or len(masks) == 0:
            if len(ctrl.shape) == 3:
                h, w = ctrl.shape[-2], ctrl.shape[-1]
            else:
                h, w = ctrl.shape
            mask = np.zeros((h, w), dtype=np.float32)
            prompt_classes = []
            print("⚠️ 未生成任何掩码，使用全零 soft mask")
        else:
            # 1. 获取尺寸
            # 假设所有 mask 尺寸一致，取第一个参考
            ref_mask = masks[0]
            if ref_mask.ndim == 3:
                h, w = ref_mask.shape[-2:]
            else:
                h, w = ref_mask.shape
            
            # 2. 初始化全黑画布
            combined_mask = np.zeros((h, w), dtype=bool)
            
            # 3. 遍历列表，取并集 (Logical OR)
            # 这样无论是建筑、树木还是其他修改区域，只要有一个是白色，结果就是白色
            for m in masks:
                # 统一压缩为 2D (H, W)
                if m.ndim == 3:
                    m_2d = m[0] > 0.5 # 假设是 (1, H, W)
                else:
                    m_2d = m > 0.5
                
                combined_mask = np.logical_or(combined_mask, m_2d)
            
            # 4. 转换回 float32 (0.0 - 1.0)
            mask = combined_mask.astype(np.float32)
            print(f"✅ 已合并 {len(masks)} 个掩码区域 (Union)")
        
        # 创建变化图可视化
        if len(masks) > 0:
            change_mask_vis = masks[0][0] if masks[0].ndim == 3 else masks[0]
            change_mask_uint8 = (np.clip(change_mask_vis, 0, 1) * 255).astype(np.uint8)
            
            # 确保维度一致用于拼接
            c_vis = ctrl[0] if ctrl.ndim == 3 else ctrl
            c1_vis = ctrl1[0] if (ctrl1 is not None and ctrl1.ndim == 3) else (ctrl1 if ctrl1 is not None else c_vis)
            
            chg_map = np.concatenate((change_mask_uint8[None, :, :], c_vis[None,:,:], c1_vis[None,:,:]))
        else:
            c_vis = ctrl[0] if ctrl.ndim == 3 else ctrl
            chg_map = np.concatenate((np.zeros_like(c_vis)[None,:,:], c_vis[None,:,:], c_vis[None,:,:]))
        
        final_mask = mask.astype(np.float32)
        
        try:
            debug_temp_dir = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/data_4/temp"
            os.makedirs(debug_temp_dir, exist_ok=True)
            
            # 使用 image_id (文件名stem)
            final_mask_save_path = os.path.join(debug_temp_dir, f"{image_id}_final_result_mask.png")
            
            # 转换为 uint8 (0-255)
            final_mask_uint8 = (np.clip(final_mask, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(final_mask_uint8).save(final_mask_save_path)
            print(f"💾 [Debug] 已保存最终 Result Mask 到: {final_mask_save_path}")
        except Exception as e:
            print(f"⚠️ [Debug] 保存最终 Result Mask 失败: {str(e)}")
        # ========================================================

        # 转换为彩色图像
        # 确保传入 convert_to_color_by_class_info 的是 2D 数组
        ctrl_for_color = ctrl1[0] if (ctrl1 is not None and ctrl1.ndim == 3) else (ctrl1 if ctrl1 is not None else (ctrl[0] if ctrl.ndim==3 else ctrl))
        
        instance_label = np.moveaxis(
            self.convert_to_color_by_class_info(ctrl_for_color, class_info), 2, 0
        )
        instance_labels = torch.Tensor(instance_label / 255.0)
        
        instance_image = instance_image[:image_channels] 
        instance_image_tensor = torch.Tensor((instance_image / 255.))
        
        prompt_starts = ["An aerial view of ", "A satellite image showing "]
        full_prompt = ""
        
        # 返回处理后的数据
        result = {
            'instance_image_tensor': instance_image_tensor,
            'instance_labels': instance_labels,
            'full_prompt': full_prompt,
            'category_prompt': category_prompt,
            'CN_type': CN_type,
            'conditioning_scale': conditioning_scale,
            'inference_steps': inference_steps,
            'ctrl1': ctrl1[0] if (ctrl1 is not None and ctrl1.ndim == 3) else ctrl1,
            'original_image': np.moveaxis(instance_image, 0, 2),
            'modified_semantic': ctrl1,
            'mask': final_mask,
            'change_map': chg_map,
            'transform': raster.transform,
            'crs': raster.crs,
            'image_id': image_id,
            'replacement_infos': replacement_infos,
            'original_semantic': ctrl_original,
            'ctrl_mode': ctrl_mode  # 记录使用的模式
        }
        
        return result


    def clip_embedding_from_change_feature(self, original_control_image, replaced_control_image, source_dataset, target_dataset, mask):
        """
        根据语义图(NumPy数组)生成CLIP嵌入特征图，并根据mask替换指定区域的特征。

        该函数接收Numpy数组作为输入，执行以下操作：
        1. 将输入的NumPy数组转换为PyTorch张量。
        2. 根据`source_dataset`和`target_dataset`的名称，动态选择对应的数据集信息，并为每个数据集生成一个嵌入查找表(LUT)。
        3. 首先从`original_control_image`生成一个完整的基准嵌入特征图。
        4. 然后，精确地在`mask`指定的区域，将基准特征替换为`replaced_control_image`对应的新特征。
        5. 返回最终的[H, W, 512]特征图（PyTorch Tensor）。

        Args:
            original_control_image (np.ndarray): 原始语义控制图 (类别ID)。形状: [1, H, W], 类型: uint8。
            replaced_control_image (np.ndarray): 用于替换区域的新语义控制图。形状: [1, H, W], 类型: uint8。
            source_dataset (str): 原始数据集的名称 ("openearthmap" 或 "vaihingen")。
            target_dataset (str): 目标数据集的名称 ("openearthmap" 或 "vaihingen")。
            mask (np.ndarray): 指定替换区域的掩码 (1表示替换)。形状: [1, H, W], 类型: uint8。

        Returns:
            torch.Tensor: 最终生成的嵌入特征图。形状: [H, W, 512]。
        """
        device = self.device
        embedding_dim = 512

        original_ids = torch.from_numpy(original_control_image).long().to(device).squeeze(0)
        replaced_ids = torch.from_numpy(replaced_control_image).long().to(device).squeeze(0)
        mask_tensor = torch.from_numpy(mask).bool().to(device).squeeze(0)

        def get_class_embeddings_lut(dataset_name):
            if dataset_name == "openearthmap":
                class_info = self.class_info_openearthmap
            elif dataset_name == "vaihingen":
                class_info = self.class_info_vaihingen
            else:
                raise ValueError(f"未知的数据集名称: '{dataset_name}'. 请提供 'openearthmap' 或 'vaihingen'.")

            max_id = max([int(k) for k in class_info.keys()]) if class_info else -1
            lut = torch.zeros(max_id + 1, embedding_dim, device=device)

            print(f"正在为数据集 '{dataset_name}' 计算CLIP嵌入...")
            with torch.no_grad():
                for class_id_str, info in class_info.items():
                    class_id = int(class_id_str)
                    class_name = info['name']

                    inputs = self.clip_processor(text=[class_name.lower()], return_tensors="pt", padding=True, truncation=True)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    text_features = self.clip_model.get_text_features(**inputs)
                    text_features = F.normalize(text_features, p=2, dim=1)
                    lut[class_id] = text_features.squeeze(0)
            return lut

        # 1. 为源数据集和目标数据集获取嵌入查找表
        source_embedding_lut = get_class_embeddings_lut(source_dataset)
        target_embedding_lut = get_class_embeddings_lut(target_dataset)
        print(source_embedding_lut.shape)
        print(f"Unique values in mask_tensor: {torch.unique(mask_tensor)}")
        # 2. 生成基础嵌入图
        # 首先，根据原始语义图和源数据集的LUT，创建完整的嵌入特征图
        final_embedding_map = source_embedding_lut[original_ids]
        print(final_embedding_map.shape)
        # 提取出在掩码区域内，需要被替换成的新类别ID
        replacement_ids_in_mask = replaced_ids[mask_tensor]
        num_elements_to_replace = mask_tensor.sum().item()
        print(f"1. Number of pixels to replace (True values in mask): {num_elements_to_replace}")
        print(f"2. Shape of selected replacement IDs: {replacement_ids_in_mask.shape}")
        # 使用目标数据集的LUT，查找这些新类别ID对应的嵌入向量
        replacement_embeddings = target_embedding_lut[replacement_ids_in_mask]

        # 将计算出的新嵌入向量，直接赋值到最终特征图中被掩码标记的位置
        final_embedding_map[mask_tensor] = replacement_embeddings
        print("重构结束")
        return final_embedding_map

    def convert_to_color_by_class_info(self,arr_2d: np.ndarray, class_info: dict) -> np.ndarray:
        """
        将2D标签数组根据提供的 class_info 字典转换为3D RGB彩色数组。
        
        Args:
            arr_2d: 2D标签数组 (H, W)，其值代表类别索引。
            class_info: 类别信息字典。
                        结构为: {class_id: {'color': [R, G, B]}, ...}
            
        Returns:
            3D RGB数组 (H, W, 3)，数据类型为 np.uint8。
        """
        # 初始化一个全黑的3D数组用于存放彩色图像
        arr_3d = np.zeros((arr_2d.shape[0], arr_2d.shape[1], 3), dtype=np.uint8)
        
        # 遍历类别信息字典，为每个类别上色
        for class_index, info in class_info.items():
            # 检查 'color' 键是否存在
            if 'color' in info:
                # 找到所有等于当前类别索引的像素位置
                mask = arr_2d == class_index
                # 将这些位置的像素染上对应的颜色
                arr_3d[mask] = info['color']
                
        return arr_3d
    def generate_legend_from_combined_info(self,class_info, output_dir, filename=None, columns=2):
        """
        接收一个包含所有类别信息的字典，自动提取名称和颜色，并生成图例。

        这是一个对 save_classification_legend 的包装函数，简化了调用过程。

        参数:
        - class_info (dict): 一个字典，键是类别ID，值是包含'name'和'hex'键的另一个字典。
        - output_dir (str): 保存图例图片的文件夹路径。
        - filename (str, optional): 图片的文件名。默认为None，将自动生成。
        - columns (int): 图例显示的列数。
        """
        print("正在从组合信息中提取 class_names 和 lut_colors...")
        # 使用字典推导式快速、优雅地从 class_info 中提取所需数据
        class_names = {k: v['name'] for k, v in class_info.items()}
        lut_colors = {k: v['hex'] for k, v in class_info.items()}
        print("提取完成，调用 save_classification_legend 函数...")
        save_classification_legend(
            class_names=class_names,
            lut_colors=lut_colors,
            output_dir=output_dir,
            filename=filename,
            columns=columns
        )

def get_clip_features_path(msk_path: str, clip_features_dir: str) -> str:
    """
    根据遮罩文件路径获取对应的CLIP特征文件路径
    
    Args:
        msk_path: 遮罩文件路径，如 "/path/to/masks/image_001.tif"
        clip_features_dir: CLIP特征文件目录，如 "/home/qiyaoyi/qyy/qyy/dataset/clip_embeddings_cache"
    
    Returns:
        clip_features_path: CLIP特征文件路径，如 "/home/qiyaoyi/qyy/qyy/dataset/clip_embeddings_cache/image_001.npz"
    """
    # 获取遮罩文件的基本名称（不含扩展名）
    msk_basename = os.path.splitext(os.path.basename(msk_path))[0]
    
    # 构建CLIP特征文件路径
    clip_features_path = os.path.join(clip_features_dir, f"{msk_basename}.npz")
    
    return clip_features_path

lut_colors_openearthmap = {
    1: '#800000',  # Bareland - 深红色
    2: '#00FF24',  # Rangeland - 绿色
    3: '#949494',  # Developedspace - 灰色
    4: '#FFFFFF',  # Road - 白色
    5: '#226126',  # Tree - 深绿色
    6: '#0045FF',  # Water - 蓝色
    7: '#4BB549',  # Agricultureland - 浅绿色
    8: '#DE1F07',  # Building - 红色
    9: '#000000'   # Unknown - 黑色
}

# 🧪 使用示例

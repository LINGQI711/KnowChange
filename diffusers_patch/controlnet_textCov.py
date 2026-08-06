# Copyright 2024 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F
import os
from ...configuration_utils import ConfigMixin, register_to_config
from ...loaders.single_file_model import FromOriginalModelMixin
from ...utils import BaseOutput, logging
from ..attention_processor import (
    ADDED_KV_ATTENTION_PROCESSORS,
    CROSS_ATTENTION_PROCESSORS,
    AttentionProcessor,
    AttnAddedKVProcessor,
    AttnProcessor,
)
from ..embeddings import TextImageProjection, TextImageTimeEmbedding, TextTimeEmbedding, TimestepEmbedding, Timesteps
from ..modeling_utils import ModelMixin
from ..unets.unet_2d_blocks import (
    UNetMidBlock2D,
    UNetMidBlock2DCrossAttn,
    get_down_block,
)
from ..unets.unet_2d_condition import UNet2DConditionModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


@dataclass
class ControlNetOutput(BaseOutput):
    """
    [`ControlNetModel`] 的输出。
    参数:
        down_block_res_samples (`tuple[torch.Tensor]`):
            不同分辨率下采样激活的元组，对应每个下采样块。每个张量的形状应为
            `(batch_size, channel * resolution, height //resolution, width // resolution)`。
            输出可用于条件化原始 UNet 的下采样激活。
        mid_block_res_sample (`torch.Tensor`):
            中间块的激活（最低采样分辨率）。张量的形状应为
            `(batch_size, channel * lowest_resolution, height // lowest_resolution, width // lowest_resolution)`。
            输出可用于条件化原始 UNet 的中间块激活。
    """

    down_block_res_samples: Tuple[torch.Tensor]
    mid_block_res_sample: torch.Tensor



# class CLIPTextControlNetConditioningEmbedding(nn.Module):
#     """
#     处理 CLIP 文本编码的掩码特征
#     输入: [B, H, W, 512] - 每个像素位置对应类别的 CLIP 文本编码
#     输出: [B, 320, target_H, target_W] - ControlNet 所需的条件特征
#     """

#     def __init__(
#         self,
#         conditioning_embedding_channels: int = 320,  # 输出通道数 (匹配 ControlNet)
#         clip_text_dim: int = 512,                   # 输入 CLIP 维度
#         conv_layers_config=None,                   # 卷积层配置
#         final_conv_channels: int = 320             # 最终通道数
#     ):
#         super().__init__()
        
#         self.clip_text_dim = clip_text_dim
#         self.conditioning_embedding_channels = conditioning_embedding_channels
        
#         if conv_layers_config is None:
#             conv_layers_config = [
#                 (256, 3, 2),  # -> [B, 256, 256, 256]
#                 (128, 3, 2),  # -> [B, 128, 128, 128]
#                 (64, 3, 2),   # -> [B, 64, 64, 64]
#             ]
        
#         self.conv_layers = nn.ModuleList()
#         in_channels = clip_text_dim
        
#         # 构建卷积层
#         for idx, (out_channels, kernel_size, stride) in enumerate(conv_layers_config):
#             layer = nn.Sequential(
#                 nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
#                          stride=stride, padding=kernel_size//2),
#                 nn.BatchNorm2d(out_channels),
#                 nn.SiLU()
#             )
#             self.conv_layers.append(layer)
#             print(f"[Init] Layer {idx}: Conv({in_channels} -> {out_channels}), "
#                   f"kernel={kernel_size}, stride={stride}")
#             in_channels = out_channels

#         # 最终 1x1 卷积，将通道映射到目标数
#         self.final_conv = nn.Conv2d(in_channels, final_conv_channels, kernel_size=1)
#         # 初始化为 0（类似 Zero-Conv）
#         nn.init.zeros_(self.final_conv.weight)
#         nn.init.zeros_(self.final_conv.bias)
#         print(f"[Init] Final Conv: Conv({in_channels} -> {final_conv_channels}), kernel=1x1 (zero-initialized)")

#     def ensure_batch_dim(self, x):
#         """确保输入有 batch 维度"""
#         if x.dim() == 3:
#             return x.unsqueeze(0)  # [H, W, C] -> [1, H, W, C]
#         elif x.dim() == 4:
#             return x
#         else:
#             raise ValueError(f"Expected 3D or 4D input, got {x.dim()}D")

#     def forward(self, conditioning):
#         """
#         Args:
#             conditioning: [B, H, W, 512] 或 [H, W, 512] - CLIP 文本编码特征
#         Returns:
#             embedding: [B, 320, 64, 64] - 条件嵌入特征
#         """
#         print("\n" + "="*50)
#         print("Forward Pass Started")
#         print("="*50)

#         # 1. 确保 batch 维度存在
#         conditioning = self.ensure_batch_dim(conditioning)
#         print(f"after ensure_batch_dim: {conditioning.shape}")

#         batch_size, current_height, current_width, clip_dim = conditioning.shape
#         print(f"Original shape: [B={batch_size}, H={current_height}, W={current_width}, C={clip_dim}]")

#         # 2. 检查 CLIP 维度
#         if clip_dim != self.clip_text_dim:
#             raise ValueError(f"Expected last dim {self.clip_text_dim}, got {clip_dim}")

#         # 3. 如果尺寸不是 512x512，进行插值
#         expected_height, expected_width = 512, 512
#         if current_height != expected_height or current_width != expected_width:
#             print(f"Resizing from {current_height}x{current_width} to {expected_height}x{expected_width}")
#             # 转为 [B, C, H, W]
#             conditioning = conditioning.permute(0, 3, 1, 2).contiguous()
#             conditioning = F.interpolate(
#                 conditioning,
#                 size=(expected_height, expected_width),
#                 mode='bilinear',
#                 align_corners=False
#             )
#             print(f"after interpolate: {conditioning.shape} [B, C, H, W]")
#         else:
#             conditioning = conditioning.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
#             print(f"after permute to NCHW: {conditioning.shape}")

#         x = conditioning
#         print(f"Starting conv_layers...")

#         # 4. 逐层卷积
#         for i, layer in enumerate(self.conv_layers):
#             x_prev = x.shape
#             x = layer(x)
#             print(f"after conv_layer {i}: {x_prev} -> {x.shape}")

#         # 5. 最终 1x1 卷积
#         x_prev = x.shape
#         x = self.final_conv(x)
#         print(f"after final_conv: {x_prev} -> {x.shape}")

#         print(f"Final output shape: {x.shape}")
#         print("="*50)
#         print("Forward Pass Ended")
#         print("="*50)

#         return x


class CLIPTextControlNetConditioningEmbedding(nn.Module):
    def __init__(self, conditioning_embedding_channels=320, clip_text_dim=512):
        super().__init__()
        self.channel_reducer = nn.Sequential(
            nn.Conv2d(clip_text_dim, conditioning_embedding_channels, kernel_size=1),
            nn.BatchNorm2d(conditioning_embedding_channels),
            nn.SiLU()
        )
        self.spatial_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(conditioning_embedding_channels, conditioning_embedding_channels, 
                         kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(conditioning_embedding_channels),
                nn.SiLU()
            ) for _ in range(3)  # 3次下采样
        ])
        self.final_conv = nn.Conv2d(conditioning_embedding_channels, 
                                   conditioning_embedding_channels, 
                                   kernel_size=1)
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

    def forward(self, conditioning): # 输入是[B,H,W,512]
        if conditioning.dim() == 3:
            conditioning = conditioning.unsqueeze(0)     
        conditioning = conditioning.permute(0, 3, 1, 2)# B,H,W,512 -> B,512,H,W
        # if conditioning.shape[2:] != (512, 512):
        #     conditioning = F.interpolate(conditioning, size=(512, 512), mode='bilinear')
        x = self.channel_reducer(conditioning)  # [B, 320, 512, 512]
        for layer in self.spatial_layers:
            x = layer(x)
        x = self.final_conv(x)
        return x




class ControlTextNetModel(ModelMixin, ConfigMixin, FromOriginalModelMixin):
    """
    A ControlNet model.

    Args:
        in_channels (`int`, defaults to 4):
            The number of channels in the input sample.
        flip_sin_to_cos (`bool`, defaults to `True`):
            Whether to flip the sin to cos in the time embedding.
        freq_shift (`int`, defaults to 0):
            The frequency shift to apply to the time embedding.
        down_block_types (`tuple[str]`, defaults to `("CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D")`):
            The tuple of downsample blocks to use.
        only_cross_attention (`Union[bool, Tuple[bool]]`, defaults to `False`):
        block_out_channels (`tuple[int]`, defaults to `(320, 640, 1280, 1280)`):
            The tuple of output channels for each block.
        layers_per_block (`int`, defaults to 2):
            The number of layers per block.
        downsample_padding (`int`, defaults to 1):
            The padding to use for the downsampling convolution.
        mid_block_scale_factor (`float`, defaults to 1):
            The scale factor to use for the mid block.
        act_fn (`str`, defaults to "silu"):
            The activation function to use.
        norm_num_groups (`int`, *optional*, defaults to 32):
            The number of groups to use for the normalization. If None, normalization and activation layers is skipped
            in post-processing.
        norm_eps (`float`, defaults to 1e-5):
            The epsilon to use for the normalization.
        cross_attention_dim (`int`, defaults to 1280):
            The dimension of the cross attention features.
        transformer_layers_per_block (`int` or `Tuple[int]`, *optional*, defaults to 1):
            The number of transformer blocks of type [`~models.attention.BasicTransformerBlock`]. Only relevant for
            [`~models.unet_2d_blocks.CrossAttnDownBlock2D`], [`~models.unet_2d_blocks.CrossAttnUpBlock2D`],
            [`~models.unet_2d_blocks.UNetMidBlock2DCrossAttn`].
        encoder_hid_dim (`int`, *optional*, defaults to None):
            If `encoder_hid_dim_type` is defined, `encoder_hidden_states` will be projected from `encoder_hid_dim`
            dimension to `cross_attention_dim`.
        encoder_hid_dim_type (`str`, *optional*, defaults to `None`):
            If given, the `encoder_hidden_states` and potentially other embeddings are down-projected to text
            embeddings of dimension `cross_attention` according to `encoder_hid_dim_type`.
        attention_head_dim (`Union[int, Tuple[int]]`, defaults to 8):
            The dimension of the attention heads.
        use_linear_projection (`bool`, defaults to `False`):
        class_embed_type (`str`, *optional*, defaults to `None`):
            The type of class embedding to use which is ultimately summed with the time embeddings. Choose from None,
            `"timestep"`, `"identity"`, `"projection"`, or `"simple_projection"`.
        addition_embed_type (`str`, *optional*, defaults to `None`):
            Configures an optional embedding which will be summed with the time embeddings. Choose from `None` or
            "text". "text" will use the `TextTimeEmbedding` layer.
        num_class_embeds (`int`, *optional*, defaults to 0):
            Input dimension of the learnable embedding matrix to be projected to `time_embed_dim`, when performing
            class conditioning with `class_embed_type` equal to `None`.
        upcast_attention (`bool`, defaults to `False`):
        resnet_time_scale_shift (`str`, defaults to `"default"`):
            Time scale shift config for ResNet blocks (see `ResnetBlock2D`). Choose from `default` or `scale_shift`.
        projection_class_embeddings_input_dim (`int`, *optional*, defaults to `None`):
            The dimension of the `class_labels` input when `class_embed_type="projection"`. Required when
            `class_embed_type="projection"`.
        controlnet_conditioning_channel_order (`str`, defaults to `"rgb"`):
            The channel order of conditional image. Will convert to `rgb` if it's `bgr`.
        conditioning_embedding_out_channels (`tuple[int]`, *optional*, defaults to `(16, 32, 96, 256)`):
            The tuple of output channel for each block in the `conditioning_embedding` layer.
        global_pool_conditions (`bool`, defaults to `False`):
            TODO(Patrick) - unused parameter.
        addition_embed_type_num_heads (`int`, defaults to 64):
            The number of heads to use for the `TextTimeEmbedding` layer.
    """

    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        in_channels: int = 4,
        conditioning_channels: int = 512,  # 改为512通道文本输入,
        flip_sin_to_cos: bool = True,
        freq_shift: int = 0,
        down_block_types: Tuple[str, ...] = (
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        mid_block_type: Optional[str] = "UNetMidBlock2DCrossAttn",
        only_cross_attention: Union[bool, Tuple[bool]] = False,
        block_out_channels: Tuple[int, ...] = (320, 640, 1280, 1280),
        layers_per_block: int = 2,
        downsample_padding: int = 1,
        mid_block_scale_factor: float = 1,
        act_fn: str = "silu",
        norm_num_groups: Optional[int] = 32,
        norm_eps: float = 1e-5,
        cross_attention_dim: int = 1280,
        transformer_layers_per_block: Union[int, Tuple[int, ...]] = 1,
        encoder_hid_dim: Optional[int] = None,
        encoder_hid_dim_type: Optional[str] = None,
        attention_head_dim: Union[int, Tuple[int, ...]] = 8,
        num_attention_heads: Optional[Union[int, Tuple[int, ...]]] = None,
        use_linear_projection: bool = False,
        class_embed_type: Optional[str] = None,
        addition_embed_type: Optional[str] = None,
        addition_time_embed_dim: Optional[int] = None,
        num_class_embeds: Optional[int] = None,
        upcast_attention: bool = False,
        resnet_time_scale_shift: str = "default",
        projection_class_embeddings_input_dim: Optional[int] = None,
        controlnet_conditioning_channel_order: str = "text",
        conditioning_embedding_out_channels: Optional[Tuple[int, ...]] = (16, 32, 96, 256),
        global_pool_conditions: bool = False,
        addition_embed_type_num_heads: int = 64,
    ):
        super().__init__()

        # If `num_attention_heads` is not defined (which is the case for most models)
        # it will default to `attention_head_dim`. This looks weird upon first reading it and it is.
        # The reason for this behavior is to correct for incorrectly named variables that were introduced
        # when this library was created. The incorrect naming was only discovered much later in https://github.com/huggingface/diffusers/issues/2011#issuecomment-1547958131
        # Changing `attention_head_dim` to `num_attention_heads` for 40,000+ configurations is too backwards breaking
        # which is why we correct for the naming here.
        num_attention_heads = num_attention_heads or attention_head_dim

        # Check inputs
        if len(block_out_channels) != len(down_block_types):
            raise ValueError(
                f"Must provide the same number of `block_out_channels` as `down_block_types`. `block_out_channels`: {block_out_channels}. `down_block_types`: {down_block_types}."
            )

        if not isinstance(only_cross_attention, bool) and len(only_cross_attention) != len(down_block_types):
            raise ValueError(
                f"Must provide the same number of `only_cross_attention` as `down_block_types`. `only_cross_attention`: {only_cross_attention}. `down_block_types`: {down_block_types}."
            )

        if not isinstance(num_attention_heads, int) and len(num_attention_heads) != len(down_block_types):
            raise ValueError(
                f"Must provide the same number of `num_attention_heads` as `down_block_types`. `num_attention_heads`: {num_attention_heads}. `down_block_types`: {down_block_types}."
            )

        if isinstance(transformer_layers_per_block, int):
            transformer_layers_per_block = [transformer_layers_per_block] * len(down_block_types)

        # input
        conv_in_kernel = 3
        conv_in_padding = (conv_in_kernel - 1) // 2
        self.conv_in = nn.Conv2d(
            in_channels, block_out_channels[0], kernel_size=conv_in_kernel, padding=conv_in_padding
        )
        time_embed_dim = block_out_channels[0] * 4
        self.time_proj = Timesteps(block_out_channels[0], flip_sin_to_cos, freq_shift)
        timestep_input_dim = block_out_channels[0]
        self.time_embedding = TimestepEmbedding(
            timestep_input_dim,
            time_embed_dim,
            act_fn=act_fn,
        )

        if encoder_hid_dim_type is None and encoder_hid_dim is not None:
            encoder_hid_dim_type = "text_proj"
            self.register_to_config(encoder_hid_dim_type=encoder_hid_dim_type)
            logger.info("encoder_hid_dim_type defaults to 'text_proj' as `encoder_hid_dim` is defined.")

        if encoder_hid_dim is None and encoder_hid_dim_type is not None:
            raise ValueError(
                f"`encoder_hid_dim` has to be defined when `encoder_hid_dim_type` is set to {encoder_hid_dim_type}."
            )

        if encoder_hid_dim_type == "text_proj":
            self.encoder_hid_proj = nn.Linear(encoder_hid_dim, cross_attention_dim)
        elif encoder_hid_dim_type == "text_image_proj":
            # image_embed_dim DOESN'T have to be `cross_attention_dim`. To not clutter the __init__ too much
            # they are set to `cross_attention_dim` here as this is exactly the required dimension for the currently only use
            # case when `addition_embed_type == "text_image_proj"` (Kandinsky 2.1)`
            self.encoder_hid_proj = TextImageProjection(
                text_embed_dim=encoder_hid_dim,
                image_embed_dim=cross_attention_dim,
                cross_attention_dim=cross_attention_dim,
            )

        elif encoder_hid_dim_type is not None:
            raise ValueError(
                f"encoder_hid_dim_type: {encoder_hid_dim_type} must be None, 'text_proj' or 'text_image_proj'."
            )
        else:
            self.encoder_hid_proj = None

        # class embedding
        if class_embed_type is None and num_class_embeds is not None:
            self.class_embedding = nn.Embedding(num_class_embeds, time_embed_dim)
        elif class_embed_type == "timestep":
            self.class_embedding = TimestepEmbedding(timestep_input_dim, time_embed_dim)
        elif class_embed_type == "identity":
            self.class_embedding = nn.Identity(time_embed_dim, time_embed_dim)
        elif class_embed_type == "projection":
            if projection_class_embeddings_input_dim is None:
                raise ValueError(
                    "`class_embed_type`: 'projection' requires `projection_class_embeddings_input_dim` be set"
                )
            # The projection `class_embed_type` is the same as the timestep `class_embed_type` except
            # 1. the `class_labels` inputs are not first converted to sinusoidal embeddings
            # 2. it projects from an arbitrary input dimension.
            #
            # Note that `TimestepEmbedding` is quite general, being mainly linear layers and activations.
            # When used for embedding actual timesteps, the timesteps are first converted to sinusoidal embeddings.
            # As a result, `TimestepEmbedding` can be passed arbitrary vectors.
            self.class_embedding = TimestepEmbedding(projection_class_embeddings_input_dim, time_embed_dim)
        else:
            self.class_embedding = None

        if addition_embed_type == "text":
            if encoder_hid_dim is not None:
                text_time_embedding_from_dim = encoder_hid_dim
            else:
                text_time_embedding_from_dim = cross_attention_dim

            self.add_embedding = TextTimeEmbedding(
                text_time_embedding_from_dim, time_embed_dim, num_heads=addition_embed_type_num_heads
            )
        elif addition_embed_type == "text_image":
            # text_embed_dim and image_embed_dim DON'T have to be `cross_attention_dim`. To not clutter the __init__ too much
            # they are set to `cross_attention_dim` here as this is exactly the required dimension for the currently only use
            # case when `addition_embed_type == "text_image"` (Kandinsky 2.1)`
            self.add_embedding = TextImageTimeEmbedding(
                text_embed_dim=cross_attention_dim, image_embed_dim=cross_attention_dim, time_embed_dim=time_embed_dim
            )
        elif addition_embed_type == "text_time":
            self.add_time_proj = Timesteps(addition_time_embed_dim, flip_sin_to_cos, freq_shift)
            self.add_embedding = TimestepEmbedding(projection_class_embeddings_input_dim, time_embed_dim)

        elif addition_embed_type is not None:
            raise ValueError(f"addition_embed_type: {addition_embed_type} must be None, 'text' or 'text_image'.")

        # 在初始化 ControlNetConditioningEmbedding 时
        self.controlnet_cond_embedding = CLIPTextControlNetConditioningEmbedding(
            conditioning_embedding_channels=block_out_channels[0],  # 320
        )
        self.down_blocks = nn.ModuleList([])
        self.controlnet_down_blocks = nn.ModuleList([])

        if isinstance(only_cross_attention, bool):
            only_cross_attention = [only_cross_attention] * len(down_block_types)

        if isinstance(attention_head_dim, int):
            attention_head_dim = (attention_head_dim,) * len(down_block_types)

        if isinstance(num_attention_heads, int):
            num_attention_heads = (num_attention_heads,) * len(down_block_types)

        # down
        output_channel = block_out_channels[0]

        controlnet_block = nn.Conv2d(output_channel, output_channel, kernel_size=1)
        controlnet_block = zero_module(controlnet_block)
        self.controlnet_down_blocks.append(controlnet_block)

        for i, down_block_type in enumerate(down_block_types):
            input_channel = output_channel
            output_channel = block_out_channels[i]
            is_final_block = i == len(block_out_channels) - 1

            down_block = get_down_block(
                down_block_type,
                num_layers=layers_per_block,
                transformer_layers_per_block=transformer_layers_per_block[i],
                in_channels=input_channel,
                out_channels=output_channel,
                temb_channels=time_embed_dim,
                add_downsample=not is_final_block,
                resnet_eps=norm_eps,
                resnet_act_fn=act_fn,
                resnet_groups=norm_num_groups,
                cross_attention_dim=cross_attention_dim,
                num_attention_heads=num_attention_heads[i],
                attention_head_dim=attention_head_dim[i] if attention_head_dim[i] is not None else output_channel,
                downsample_padding=downsample_padding,
                use_linear_projection=use_linear_projection,
                only_cross_attention=only_cross_attention[i],
                upcast_attention=upcast_attention,
                resnet_time_scale_shift=resnet_time_scale_shift,
            )
            self.down_blocks.append(down_block)

            for _ in range(layers_per_block):
                controlnet_block = nn.Conv2d(output_channel, output_channel, kernel_size=1)
                controlnet_block = zero_module(controlnet_block)
                self.controlnet_down_blocks.append(controlnet_block)

            if not is_final_block:
                controlnet_block = nn.Conv2d(output_channel, output_channel, kernel_size=1)
                controlnet_block = zero_module(controlnet_block)
                self.controlnet_down_blocks.append(controlnet_block)

        # mid
        mid_block_channel = block_out_channels[-1]

        controlnet_block = nn.Conv2d(mid_block_channel, mid_block_channel, kernel_size=1)
        controlnet_block = zero_module(controlnet_block)
        self.controlnet_mid_block = controlnet_block

        if mid_block_type == "UNetMidBlock2DCrossAttn":
            self.mid_block = UNetMidBlock2DCrossAttn(
                transformer_layers_per_block=transformer_layers_per_block[-1],
                in_channels=mid_block_channel,
                temb_channels=time_embed_dim,
                resnet_eps=norm_eps,
                resnet_act_fn=act_fn,
                output_scale_factor=mid_block_scale_factor,
                resnet_time_scale_shift=resnet_time_scale_shift,
                cross_attention_dim=cross_attention_dim,
                num_attention_heads=num_attention_heads[-1],
                resnet_groups=norm_num_groups,
                use_linear_projection=use_linear_projection,
                upcast_attention=upcast_attention,
            )
        elif mid_block_type == "UNetMidBlock2D":
            self.mid_block = UNetMidBlock2D(
                in_channels=block_out_channels[-1],
                temb_channels=time_embed_dim,
                num_layers=0,
                resnet_eps=norm_eps,
                resnet_act_fn=act_fn,
                output_scale_factor=mid_block_scale_factor,
                resnet_groups=norm_num_groups,
                resnet_time_scale_shift=resnet_time_scale_shift,
                add_attention=False,
            )
        else:
            raise ValueError(f"unknown mid_block_type : {mid_block_type}")

    @classmethod
    def from_unet(
        cls,
        unet: UNet2DConditionModel,
        controlnet_conditioning_channel_order: str = "rgb",
        conditioning_embedding_out_channels: Optional[Tuple[int, ...]] = (16, 32, 96, 256),
        load_weights_from_unet: bool = True,
        conditioning_channels: int = 3,
    ):
        r"""
        Instantiate a [`ControlNetModel`] from [`UNet2DConditionModel`].

        Parameters:
            unet (`UNet2DConditionModel`):
                The UNet model weights to copy to the [`ControlNetModel`]. All configuration options are also copied
                where applicable.
        """
        transformer_layers_per_block = (
            unet.config.transformer_layers_per_block if "transformer_layers_per_block" in unet.config else 1
        )
        encoder_hid_dim = unet.config.encoder_hid_dim if "encoder_hid_dim" in unet.config else None
        encoder_hid_dim_type = unet.config.encoder_hid_dim_type if "encoder_hid_dim_type" in unet.config else None
        addition_embed_type = unet.config.addition_embed_type if "addition_embed_type" in unet.config else None
        addition_time_embed_dim = (
            unet.config.addition_time_embed_dim if "addition_time_embed_dim" in unet.config else None
        )

        controlnet = cls(
            encoder_hid_dim=encoder_hid_dim,
            encoder_hid_dim_type=encoder_hid_dim_type,
            addition_embed_type=addition_embed_type,
            addition_time_embed_dim=addition_time_embed_dim,
            transformer_layers_per_block=transformer_layers_per_block,
            in_channels=unet.config.in_channels,
            flip_sin_to_cos=unet.config.flip_sin_to_cos,
            freq_shift=unet.config.freq_shift,
            down_block_types=unet.config.down_block_types,
            only_cross_attention=unet.config.only_cross_attention,
            block_out_channels=unet.config.block_out_channels,
            layers_per_block=unet.config.layers_per_block,
            downsample_padding=unet.config.downsample_padding,
            mid_block_scale_factor=unet.config.mid_block_scale_factor,
            act_fn=unet.config.act_fn,
            norm_num_groups=unet.config.norm_num_groups,
            norm_eps=unet.config.norm_eps,
            cross_attention_dim=unet.config.cross_attention_dim,
            attention_head_dim=unet.config.attention_head_dim,
            num_attention_heads=unet.config.num_attention_heads,
            use_linear_projection=unet.config.use_linear_projection,
            class_embed_type=unet.config.class_embed_type,
            num_class_embeds=unet.config.num_class_embeds,
            upcast_attention=unet.config.upcast_attention,
            resnet_time_scale_shift=unet.config.resnet_time_scale_shift,
            projection_class_embeddings_input_dim=unet.config.projection_class_embeddings_input_dim,
            mid_block_type=unet.config.mid_block_type,
            controlnet_conditioning_channel_order=controlnet_conditioning_channel_order,
            conditioning_embedding_out_channels=conditioning_embedding_out_channels,
            conditioning_channels=conditioning_channels,
        )

        if load_weights_from_unet:
            controlnet.conv_in.load_state_dict(unet.conv_in.state_dict())
            controlnet.time_proj.load_state_dict(unet.time_proj.state_dict())
            controlnet.time_embedding.load_state_dict(unet.time_embedding.state_dict())

            if controlnet.class_embedding:
                controlnet.class_embedding.load_state_dict(unet.class_embedding.state_dict())

            if hasattr(controlnet, "add_embedding"):
                controlnet.add_embedding.load_state_dict(unet.add_embedding.state_dict())

            controlnet.down_blocks.load_state_dict(unet.down_blocks.state_dict())
            controlnet.mid_block.load_state_dict(unet.mid_block.state_dict())

        return controlnet

    @property
    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.attn_processors
    def attn_processors(self) -> Dict[str, AttentionProcessor]:
        r"""
        Returns:
            `dict` of attention processors: A dictionary containing all attention processors used in the model with
            indexed by its weight name.
        """
        # set recursively
        processors = {}

        def fn_recursive_add_processors(name: str, module: torch.nn.Module, processors: Dict[str, AttentionProcessor]):
            if hasattr(module, "get_processor"):
                processors[f"{name}.processor"] = module.get_processor()

            for sub_name, child in module.named_children():
                fn_recursive_add_processors(f"{name}.{sub_name}", child, processors)

            return processors

        for name, module in self.named_children():
            fn_recursive_add_processors(name, module, processors)

        return processors

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.set_attn_processor
    def set_attn_processor(self, processor: Union[AttentionProcessor, Dict[str, AttentionProcessor]]):
        r"""
        Sets the attention processor to use to compute attention.

        Parameters:
            processor (`dict` of `AttentionProcessor` or only `AttentionProcessor`):
                The instantiated processor class or a dictionary of processor classes that will be set as the processor
                for **all** `Attention` layers.

                If `processor` is a dict, the key needs to define the path to the corresponding cross attention
                processor. This is strongly recommended when setting trainable attention processors.

        """
        count = len(self.attn_processors.keys())

        if isinstance(processor, dict) and len(processor) != count:
            raise ValueError(
                f"A dict of processors was passed, but the number of processors {len(processor)} does not match the"
                f" number of attention layers: {count}. Please make sure to pass {count} processor classes."
            )

        def fn_recursive_attn_processor(name: str, module: torch.nn.Module, processor):
            if hasattr(module, "set_processor"):
                if not isinstance(processor, dict):
                    module.set_processor(processor)
                else:
                    module.set_processor(processor.pop(f"{name}.processor"))

            for sub_name, child in module.named_children():
                fn_recursive_attn_processor(f"{name}.{sub_name}", child, processor)

        for name, module in self.named_children():
            fn_recursive_attn_processor(name, module, processor)

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.set_default_attn_processor
    def set_default_attn_processor(self):
        """
        Disables custom attention processors and sets the default attention implementation.
        """
        if all(proc.__class__ in ADDED_KV_ATTENTION_PROCESSORS for proc in self.attn_processors.values()):
            processor = AttnAddedKVProcessor()
        elif all(proc.__class__ in CROSS_ATTENTION_PROCESSORS for proc in self.attn_processors.values()):
            processor = AttnProcessor()
        else:
            raise ValueError(
                f"Cannot call `set_default_attn_processor` when attention processors are of type {next(iter(self.attn_processors.values()))}"
            )

        self.set_attn_processor(processor)

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.set_attention_slice
    def set_attention_slice(self, slice_size: Union[str, int, List[int]]) -> None:
        r"""
        Enable sliced attention computation.

        When this option is enabled, the attention module splits the input tensor in slices to compute attention in
        several steps. This is useful for saving some memory in exchange for a small decrease in speed.

        Args:
            slice_size (`str` or `int` or `list(int)`, *optional*, defaults to `"auto"`):
                When `"auto"`, input to the attention heads is halved, so attention is computed in two steps. If
                `"max"`, maximum amount of memory is saved by running only one slice at a time. If a number is
                provided, uses as many slices as `attention_head_dim // slice_size`. In this case, `attention_head_dim`
                must be a multiple of `slice_size`.
        """
        sliceable_head_dims = []

        def fn_recursive_retrieve_sliceable_dims(module: torch.nn.Module):
            if hasattr(module, "set_attention_slice"):
                sliceable_head_dims.append(module.sliceable_head_dim)

            for child in module.children():
                fn_recursive_retrieve_sliceable_dims(child)

        # retrieve number of attention layers
        for module in self.children():
            fn_recursive_retrieve_sliceable_dims(module)

        num_sliceable_layers = len(sliceable_head_dims)

        if slice_size == "auto":
            # half the attention head size is usually a good trade-off between
            # speed and memory
            slice_size = [dim // 2 for dim in sliceable_head_dims]
        elif slice_size == "max":
            # make smallest slice possible
            slice_size = num_sliceable_layers * [1]

        slice_size = num_sliceable_layers * [slice_size] if not isinstance(slice_size, list) else slice_size

        if len(slice_size) != len(sliceable_head_dims):
            raise ValueError(
                f"You have provided {len(slice_size)}, but {self.config} has {len(sliceable_head_dims)} different"
                f" attention layers. Make sure to match `len(slice_size)` to be {len(sliceable_head_dims)}."
            )

        for i in range(len(slice_size)):
            size = slice_size[i]
            dim = sliceable_head_dims[i]
            if size is not None and size > dim:
                raise ValueError(f"size {size} has to be smaller or equal to {dim}.")

        # Recursively walk through all the children.
        # Any children which exposes the set_attention_slice method
        # gets the message
        def fn_recursive_set_attention_slice(module: torch.nn.Module, slice_size: List[int]):
            if hasattr(module, "set_attention_slice"):
                module.set_attention_slice(slice_size.pop())

            for child in module.children():
                fn_recursive_set_attention_slice(child, slice_size)

        reversed_slice_size = list(reversed(slice_size))
        for module in self.children():
            fn_recursive_set_attention_slice(module, reversed_slice_size)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: torch.Tensor,
        controlnet_cond: torch.Tensor,
        conditioning_scale: float = 1.0,
        class_labels: Optional[torch.Tensor] = None,
        timestep_cond: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        guess_mode: bool = False,
        return_dict: bool = True,
    ) -> Union[ControlNetOutput, Tuple[Tuple[torch.Tensor, ...], torch.Tensor]]:
        """
        The [`ControlNetModel`] forward method.

        Args:
            sample (`torch.Tensor`):
                The noisy input tensor.
            timestep (`Union[torch.Tensor, float, int]`):
                The number of timesteps to denoise an input.
            encoder_hidden_states (`torch.Tensor`):
                The encoder hidden states.
            controlnet_cond (`torch.Tensor`):
                The conditional input tensor of shape `(batch_size, sequence_length, hidden_size)`.
            conditioning_scale (`float`, defaults to `1.0`):
                The scale factor for ControlNet outputs.
            class_labels (`torch.Tensor`, *optional*, defaults to `None`):
                Optional class labels for conditioning. Their embeddings will be summed with the timestep embeddings.
            timestep_cond (`torch.Tensor`, *optional*, defaults to `None`):
                Additional conditional embeddings for timestep. If provided, the embeddings will be summed with the
                timestep_embedding passed through the `self.time_embedding` layer to obtain the final timestep
                embeddings.
            attention_mask (`torch.Tensor`, *optional*, defaults to `None`):
                An attention mask of shape `(batch, key_tokens)` is applied to `encoder_hidden_states`. If `1` the mask
                is kept, otherwise if `0` it is discarded. Mask will be converted into a bias, which adds large
                negative values to the attention scores corresponding to "discard" tokens.
            added_cond_kwargs (`dict`):
                Additional conditions for the Stable Diffusion XL UNet.
            cross_attention_kwargs (`dict[str]`, *optional*, defaults to `None`):
                A kwargs dictionary that if specified is passed along to the `AttnProcessor`.
            guess_mode (`bool`, defaults to `False`):
                In this mode, the ControlNet encoder tries its best to recognize the input content of the input even if
                you remove all prompts. A `guidance_scale` between 3.0 and 5.0 is recommended.
            return_dict (`bool`, defaults to `True`):
                Whether or not to return a [`~models.controlnets.controlnet.ControlNetOutput`] instead of a plain
                tuple.

        Returns:
            [`~models.controlnets.controlnet.ControlNetOutput`] **or** `tuple`:
                If `return_dict` is `True`, a [`~models.controlnets.controlnet.ControlNetOutput`] is returned,
                otherwise a tuple is returned where the first element is the sample tensor.
        """
        # check channel order
        channel_order = self.config.controlnet_conditioning_channel_order

        if channel_order == "rgb":
            # in rgb order by default
            ...
        elif channel_order == "bgr":
            controlnet_cond = torch.flip(controlnet_cond, dims=[1])
        else:
           pass

        # prepare attention_mask
        if attention_mask is not None:
            attention_mask = (1 - attention_mask.to(sample.dtype)) * -10000.0
            attention_mask = attention_mask.unsqueeze(1)

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            # This would be a good case for the `match` statement (Python 3.10+)
            is_mps = sample.device.type == "mps"
            is_npu = sample.device.type == "npu"
            if isinstance(timestep, float):
                dtype = torch.float32 if (is_mps or is_npu) else torch.float64
            else:
                dtype = torch.int32 if (is_mps or is_npu) else torch.int64
            timesteps = torch.tensor([timesteps], dtype=dtype, device=sample.device)
        elif len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)

        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        t_emb = self.time_proj(timesteps)

        # timesteps does not contain any weights and will always return f32 tensors
        # but time_embedding might actually be running in fp16. so we need to cast here.
        # there might be better ways to encapsulate this.
        t_emb = t_emb.to(dtype=sample.dtype)

        emb = self.time_embedding(t_emb, timestep_cond)
        aug_emb = None

        if self.class_embedding is not None:
            if class_labels is None:
                raise ValueError("class_labels should be provided when num_class_embeds > 0")

            if self.config.class_embed_type == "timestep":
                class_labels = self.time_proj(class_labels)

            class_emb = self.class_embedding(class_labels).to(dtype=self.dtype)
            emb = emb + class_emb

        if self.config.addition_embed_type is not None:
            if self.config.addition_embed_type == "text":
                aug_emb = self.add_embedding(encoder_hidden_states)

            elif self.config.addition_embed_type == "text_time":
                if "text_embeds" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `addition_embed_type` set to 'text_time' which requires the keyword argument `text_embeds` to be passed in `added_cond_kwargs`"
                    )
                text_embeds = added_cond_kwargs.get("text_embeds")
                if "time_ids" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `addition_embed_type` set to 'text_time' which requires the keyword argument `time_ids` to be passed in `added_cond_kwargs`"
                    )
                time_ids = added_cond_kwargs.get("time_ids")
                time_embeds = self.add_time_proj(time_ids.flatten())
                time_embeds = time_embeds.reshape((text_embeds.shape[0], -1))

                add_embeds = torch.concat([text_embeds, time_embeds], dim=-1)
                add_embeds = add_embeds.to(emb.dtype)
                aug_emb = self.add_embedding(add_embeds)

        emb = emb + aug_emb if aug_emb is not None else emb
        sample = self.conv_in(sample)  # ✅ 直接处理4通道latent sample
        controlnet_cond = self.controlnet_cond_embedding(controlnet_cond)
        sample = sample + controlnet_cond
        # 3. down
        down_block_res_samples = (sample,)
        for downsample_block in self.down_blocks:
            if hasattr(downsample_block, "has_cross_attention") and downsample_block.has_cross_attention:
                sample, res_samples = downsample_block(
                    hidden_states=sample,
                    temb=emb,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    cross_attention_kwargs=cross_attention_kwargs,
                )
            else:
                sample, res_samples = downsample_block(hidden_states=sample, temb=emb)

            down_block_res_samples += res_samples

        # 4. mid
        if self.mid_block is not None:
            if hasattr(self.mid_block, "has_cross_attention") and self.mid_block.has_cross_attention:
                sample = self.mid_block(
                    sample,
                    emb,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    cross_attention_kwargs=cross_attention_kwargs,
                )
            else:
                sample = self.mid_block(sample, emb)

        # 5. Control net blocks

        controlnet_down_block_res_samples = ()

        for down_block_res_sample, controlnet_block in zip(down_block_res_samples, self.controlnet_down_blocks):
            down_block_res_sample = controlnet_block(down_block_res_sample)
            controlnet_down_block_res_samples = controlnet_down_block_res_samples + (down_block_res_sample,)

        down_block_res_samples = controlnet_down_block_res_samples

        mid_block_res_sample = self.controlnet_mid_block(sample)

        # 6. scaling
        if guess_mode and not self.config.global_pool_conditions:
            scales = torch.logspace(-1, 0, len(down_block_res_samples) + 1, device=sample.device)  # 0.1 to 1.0
            scales = scales * conditioning_scale
            down_block_res_samples = [sample * scale for sample, scale in zip(down_block_res_samples, scales)]
            mid_block_res_sample = mid_block_res_sample * scales[-1]  # last one
        else:
            down_block_res_samples = [sample * conditioning_scale for sample in down_block_res_samples]
            mid_block_res_sample = mid_block_res_sample * conditioning_scale

        if self.config.global_pool_conditions:
            down_block_res_samples = [
                torch.mean(sample, dim=(2, 3), keepdim=True) for sample in down_block_res_samples
            ]
            mid_block_res_sample = torch.mean(mid_block_res_sample, dim=(2, 3), keepdim=True)

        if not return_dict:
            return (down_block_res_samples, mid_block_res_sample)

        return ControlNetOutput(
            down_block_res_samples=down_block_res_samples, mid_block_res_sample=mid_block_res_sample
        )
    @classmethod
    def from_pretrained_controlnet(
        cls,
        pretrained_controlnet_path: str,
        conditioning_channels: int = 512,
        cross_attention_dim: int = 1280,
        load_weights: bool = True,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
    ):
        """
        🔧 从预训练ControlNet创建ControlTextNet，支持部分权重加载
        
        Args:
            pretrained_controlnet_path: 预训练ControlNet路径
            conditioning_channels: 新的条件通道数(512)
            load_weights: 是否加载预训练权重
        """
        
        print("🔧 从预训练ControlNet创建ControlTextNet...")
        
        # 1. 🎯 加载预训练ControlNet配置
        from diffusers import ControlNetModel
        pretrained_controlnet = ControlNetModel.from_pretrained(
            pretrained_controlnet_path,
            torch_dtype=torch_dtype
        )
        
        print(f"✅ 加载预训练ControlNet: {pretrained_controlnet_path}")
        
        # 2. 🏗️ 创建新的ControlTextNet（使用预训练配置）
        controltext_net = cls(
            in_channels=pretrained_controlnet.config.in_channels,
            conditioning_channels=conditioning_channels,  # 🔧 新的条件通道
            flip_sin_to_cos=pretrained_controlnet.config.flip_sin_to_cos,
            freq_shift=pretrained_controlnet.config.freq_shift,
            down_block_types=pretrained_controlnet.config.down_block_types,
            mid_block_type=getattr(pretrained_controlnet.config, 'mid_block_type', 'UNetMidBlock2DCrossAttn'),
            only_cross_attention=pretrained_controlnet.config.only_cross_attention,
            block_out_channels=pretrained_controlnet.config.block_out_channels,
            layers_per_block=pretrained_controlnet.config.layers_per_block,
            downsample_padding=pretrained_controlnet.config.downsample_padding,
            mid_block_scale_factor=pretrained_controlnet.config.mid_block_scale_factor,
            act_fn=pretrained_controlnet.config.act_fn,
            norm_num_groups=pretrained_controlnet.config.norm_num_groups,
            norm_eps=pretrained_controlnet.config.norm_eps,
            cross_attention_dim=cross_attention_dim,
            transformer_layers_per_block=getattr(pretrained_controlnet.config, 'transformer_layers_per_block', 1),
            encoder_hid_dim=getattr(pretrained_controlnet.config, 'encoder_hid_dim', None),
            encoder_hid_dim_type=getattr(pretrained_controlnet.config, 'encoder_hid_dim_type', None),
            attention_head_dim=pretrained_controlnet.config.attention_head_dim,
            num_attention_heads=getattr(pretrained_controlnet.config, 'num_attention_heads', None),
            use_linear_projection=pretrained_controlnet.config.use_linear_projection,
            class_embed_type=getattr(pretrained_controlnet.config, 'class_embed_type', None),
            addition_embed_type=getattr(pretrained_controlnet.config, 'addition_embed_type', None),
            addition_time_embed_dim=getattr(pretrained_controlnet.config, 'addition_time_embed_dim', None),
            num_class_embeds=getattr(pretrained_controlnet.config, 'num_class_embeds', None),
            upcast_attention=pretrained_controlnet.config.upcast_attention,
            resnet_time_scale_shift=pretrained_controlnet.config.resnet_time_scale_shift,
            projection_class_embeddings_input_dim=getattr(pretrained_controlnet.config, 'projection_class_embeddings_input_dim', None),
        )
        
        # 3. 🔄 选择性加载预训练权重
        if load_weights:
            print("🔄 开始选择性加载预训练权重...")
            
            # ✅ 可以直接加载的组件
            compatible_components = [
                'conv_in',           # 输入卷积层
                'time_proj',         # 时间投影
                'time_embedding',    # 时间嵌入
                'down_blocks',       # 下采样块
                'mid_block',         # 中间块
                'controlnet_down_blocks',  # ControlNet下采样块
                'controlnet_mid_block',    # ControlNet中间块
            ]
            
            for component_name in compatible_components:
                if hasattr(pretrained_controlnet, component_name) and hasattr(controltext_net, component_name):
                    try:
                        source_component = getattr(pretrained_controlnet, component_name)
                        target_component = getattr(controltext_net, component_name)
                        
                        # 检查状态字典兼容性
                        source_state = source_component.state_dict()
                        target_state = target_component.state_dict()
                        
                        # 只加载匹配的权重
                        compatible_state = {}
                        for key in target_state.keys():
                            if key in source_state and source_state[key].shape == target_state[key].shape:
                                compatible_state[key] = source_state[key]
                                print(f"   ✅ 加载权重: {component_name}.{key}")
                            else:
                                print(f"   ⚠️  跳过权重: {component_name}.{key} (形状不匹配)")
                        
                        # 加载兼容的权重
                        target_component.load_state_dict(compatible_state, strict=False)
                        
                    except Exception as e:
                        print(f"   ❌ 加载 {component_name} 失败: {e}")
            
            # ✅ 处理可选组件
            optional_components = ['class_embedding', 'add_embedding', 'encoder_hid_proj']
            
            for component_name in optional_components:
                if (hasattr(pretrained_controlnet, component_name) and 
                    hasattr(controltext_net, component_name) and
                    getattr(pretrained_controlnet, component_name) is not None and
                    getattr(controltext_net, component_name) is not None):
                    
                    try:
                        source_component = getattr(pretrained_controlnet, component_name)
                        target_component = getattr(controltext_net, component_name)
                        target_component.load_state_dict(source_component.state_dict())
                        print(f"   ✅ 加载可选组件: {component_name}")
                    except Exception as e:
                        print(f"   ⚠️  跳过可选组件 {component_name}: {e}")
            
            # ❌ 不兼容的组件（需要重新训练）
            incompatible_components = [
                'controlnet_cond_embedding',  # 条件嵌入层 (3->512通道)
                'clip_feature_adapter',       # 新增的CLIP特征适配器
            ]
            
            print("❌ 以下组件需要重新训练:")
            for component_name in incompatible_components:
                if hasattr(controltext_net, component_name):
                    print(f"   🔧 {component_name}: 使用随机初始化权重")
        
        print("✅ ControlTextNet创建完成!")
        print("🎯 建议: 对不兼容组件进行微调训练以获得最佳性能")
        
        return controltext_net.to(device, dtype=torch_dtype)
    
    def get_trainable_parameters(self):
        """🎯 获取需要训练的参数（不兼容组件）"""
        trainable_components = [
            'controlnet_cond_embedding',
            'clip_feature_adapter',
        ]
        
        trainable_params = []
        for name, param in self.named_parameters():
            for component in trainable_components:
                if component in name:
                    trainable_params.append(param)
                    break
        
        return trainable_params
    
    def freeze_pretrained_components(self):
        """❄️ 冻结预训练组件，只训练新增部分"""
        frozen_components = [
            'conv_in', 'time_proj', 'time_embedding', 
            'down_blocks', 'mid_block', 
            'controlnet_down_blocks', 'controlnet_mid_block'
        ]
        
        for name, param in self.named_parameters():
            should_freeze = any(component in name for component in frozen_components)
            if should_freeze:
                param.requires_grad = False
                print(f"❄️ 冻结参数: {name}")

    def freeze_clip_conditioning_embedding(self):
        """
        🔒 冻结CLIP条件嵌入层 - 用于预训练完成后的微调
        """
        print("🔒 冻结CLIP条件嵌入层...")
        for param in self.controlnet_cond_embedding.parameters():
            param.requires_grad = False
        print("✅ CLIP条件嵌入层已冻结")
        
    def unfreeze_clip_conditioning_embedding(self):
        """
        🔓 解冻CLIP条件嵌入层 - 用于单独训练CLIP部分
        """
        print("🔓 解冻CLIP条件嵌入层...")
        for param in self.controlnet_cond_embedding.parameters():
            param.requires_grad = True
        print("✅ CLIP条件嵌入层已解冻")
    
    def freeze_controlnet_backbone(self):
        """
        🔒 冻结ControlNet主干网络 - 用于只训练CLIP部分
        """
        print("🔒 冻结ControlNet主干网络...")
        
        # 冻结核心组件
        backbone_components = [
            'conv_in', 'time_proj', 'time_embedding', 
            'down_blocks', 'mid_block', 
            'controlnet_down_blocks', 'controlnet_mid_block'
        ]
        
        for component_name in backbone_components:
            if hasattr(self, component_name):
                component = getattr(self, component_name)
                for param in component.parameters():
                    param.requires_grad = False
                print(f"   ❄️ 已冻结: {component_name}")
        
        # 冻结可选组件
        optional_components = ['class_embedding', 'add_embedding', 'encoder_hid_proj']
        for component_name in optional_components:
            if hasattr(self, component_name) and getattr(self, component_name) is not None:
                component = getattr(self, component_name)
                for param in component.parameters():
                    param.requires_grad = False
                print(f"   ❄️ 已冻结可选组件: {component_name}")
                
        print("✅ ControlNet主干网络已冻结")
    
    def unfreeze_controlnet_backbone(self):
        """
        🔓 解冻ControlNet主干网络 - 用于端到端训练
        """
        print("🔓 解冻ControlNet主干网络...")
        
        backbone_components = [
            'conv_in', 'time_proj', 'time_embedding', 
            'down_blocks', 'mid_block', 
            'controlnet_down_blocks', 'controlnet_mid_block'
        ]
        
        for component_name in backbone_components:
            if hasattr(self, component_name):
                component = getattr(self, component_name)
                for param in component.parameters():
                    param.requires_grad = True
                print(f"   🔥 已解冻: {component_name}")
                
        print("✅ ControlNet主干网络已解冻")
    
    def set_training_mode(self, mode: str = "full"):
        """
        🎯 设置训练模式
        
        Args:
            mode (str): 训练模式选择
                - "clip_only": 只训练CLIP条件嵌入层
                - "controlnet_only": 只训练ControlNet主干网络  
                - "full": 端到端训练所有组件
                - "freeze_all": 冻结所有参数（推理模式）
        """
        print(f"🎯 设置训练模式: {mode}")
        
        if mode == "clip_only":
            # 冻结ControlNet，解冻CLIP
            self.freeze_controlnet_backbone()
            self.unfreeze_clip_conditioning_embedding()
            print("📌 模式: 只训练CLIP条件嵌入层")
            
        elif mode == "controlnet_only":
            # 冻结CLIP，解冻ControlNet
            self.freeze_clip_conditioning_embedding()
            self.unfreeze_controlnet_backbone()
            print("📌 模式: 只训练ControlNet主干网络")
            
        elif mode == "full":
            # 解冻所有组件
            self.unfreeze_clip_conditioning_embedding()
            self.unfreeze_controlnet_backbone()
            print("📌 模式: 端到端训练所有组件")
            
        elif mode == "freeze_all":
            # 冻结所有组件
            self.freeze_clip_conditioning_embedding()
            self.freeze_controlnet_backbone()
            print("📌 模式: 冻结所有参数（推理模式）")
            
        else:
            raise ValueError(f"不支持的训练模式: {mode}")
    
    def get_trainable_parameters(self, mode: str = "full"):
        """
        📊 获取可训练参数 - 用于优化器初始化
        
        Args:
            mode (str): 与set_training_mode相同的模式选择
            
        Returns:
            List[torch.nn.Parameter]: 可训练参数列表
        """
        # 先设置训练模式
        self.set_training_mode(mode)
        
        # 收集需要梯度的参数
        trainable_params = []
        total_params = 0
        trainable_count = 0
        
        for name, param in self.named_parameters():
            total_params += 1
            if param.requires_grad:
                trainable_params.append(param)
                trainable_count += 1
                
        print(f"📊 参数统计: {trainable_count}/{total_params} 个参数可训练")
        return trainable_params
    
    def print_training_status(self):
        """
        📋 打印当前训练状态
        """
        print("\n" + "="*60)
        print("📋 当前训练状态:")
        print("="*60)
        
        # 检查CLIP条件嵌入层状态
        clip_trainable = any(p.requires_grad for p in self.controlnet_cond_embedding.parameters())
        clip_status = "🔓 可训练" if clip_trainable else "🔒 已冻结"
        print(f"CLIP条件嵌入层: {clip_status}")
        
        # 检查ControlNet主干网络状态
        backbone_components = ['conv_in', 'down_blocks', 'mid_block']
        backbone_trainable = False
        for comp_name in backbone_components:
            if hasattr(self, comp_name):
                comp = getattr(self, comp_name)
                if any(p.requires_grad for p in comp.parameters()):
                    backbone_trainable = True
                    break
        
        backbone_status = "🔓 可训练" if backbone_trainable else "🔒 已冻结"
        print(f"ControlNet主干网络: {backbone_status}")
        
        # 统计可训练参数数量
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"参数统计: {trainable_params:,}/{total_params:,} ({trainable_params/total_params*100:.1f}%)")
        print("="*60 + "\n")
def zero_module(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module

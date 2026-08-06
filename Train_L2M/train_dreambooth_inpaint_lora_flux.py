#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import argparse
import copy
import itertools
import logging
import math
import os
import random
import shutil
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from huggingface_hub.utils import insecure_hashlib
from peft import LoraConfig, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from PIL import Image, ImageDraw
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import crop
from tqdm.auto import tqdm
from transformers import CLIPTokenizer, PretrainedConfig, T5TokenizerFast

import diffusers
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxFillPipeline,
    FluxTransformer2DModel,
)
from diffusers.utils import load_image
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    _set_state_dict_into_text_encoder,
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    free_memory,
)
from diffusers.utils import (
    check_min_version,
    convert_unet_state_dict_to_peft,
    is_wandb_available,
)
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.torch_utils import is_compiled_module


if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.32.0.dev0")

logger = get_logger(__name__)


def save_model_card(
    repo_id: str,
    images=None,
    base_model: str = None,
    train_text_encoder=False,
    instance_prompt=None,
    validation_prompt=None,
    repo_folder=None,
):
    widget_dict = []
    if images is not None:
        for i, image in enumerate(images):
            image.save(os.path.join(repo_folder, f"image_{i}.png"))
            widget_dict.append(
                {"text": validation_prompt if validation_prompt else " ", "output": {"url": f"image_{i}.png"}}
            )

    model_description = f"""
# Flux-Fill DreamBooth LoRA - {repo_id}

<Gallery />

## Model description

These are {repo_id} DreamBooth LoRA weights for {base_model}.

The weights were trained using [DreamBooth](https://dreambooth.github.io/) with a custom [Flux diffusers trainer](https://github.com/Sebastian-Zok/FLUX-Fill-LoRa-Training).

Was LoRA for the text encoder enabled? {train_text_encoder}.

## Trigger words

You should use `{instance_prompt}` to trigger the image generation.

## Download model

[Download the *.safetensors LoRA]({repo_id}/tree/main) in the Files & versions tab.

## Use it with the [ðŸ§¨ diffusers library](https://github.com/huggingface/diffusers)

```py
from diffusers import AutoPipelineForText2Image
import torch
pipeline = AutoPipelineForText2Image.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16).to('cuda')
pipeline.load_lora_weights('{repo_id}', weight_name='pytorch_lora_weights.safetensors')
image = pipeline('{validation_prompt if validation_prompt else instance_prompt}').images[0]
```

For more details, including weighting, merging and fusing LoRAs, check the [documentation on loading LoRAs in diffusers](https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters)

## License

Please adhere to the licensing terms as described [here](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md).
"""
    model_card = load_or_create_model_card(
        repo_id_or_path=repo_id,
        from_training=True,
        license="other",
        base_model=base_model,
        prompt=instance_prompt,
        model_description=model_description,
        widget=widget_dict,
    )
    tags = [
        "text-to-image",
        "diffusers-training",
        "diffusers",
        "lora",
        "flux",
        "flux-diffusers",
        "template:sd-lora",
    ]

    model_card = populate_model_card(model_card, tags=tags)
    model_card.save(os.path.join(repo_folder, "README.md"))


def prepare_mask_and_masked_image(image, mask):
    image = np.array(image.convert("RGB"))
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image).to(dtype=torch.float32) / 127.5 - 1.0

    mask = np.array(mask.convert("L"))
    mask = mask.astype(np.float32) / 255.0
    mask = mask[None, None]
    mask[mask < 0.5] = 0
    mask[mask >= 0.5] = 1
    mask = torch.from_numpy(mask)

    masked_image = image * (mask < 0.5)
    
    return mask, masked_image
    
def get_mask(im_shape, original_image_path, mask_data_path):
    # Extract only the file name from the original path
    _, filename = os.path.split(original_image_path)

    # Construct the mask path (adjust as needed)
    mask_path = os.path.join(mask_data_path, filename)
    # Load and ensure single-channel
    mask = Image.open(mask_path).convert("L")
    
    # Resize the mask to match your desired final image size if needed
    # Note: im_shape is typically (width, height)
    mask = mask.resize(im_shape, Image.NEAREST)

    return mask


def load_text_encoders(class_one, class_two):
    text_encoder_one = class_one.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant
    )
    text_encoder_two = class_two.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder_2", revision=args.revision, variant=args.variant
    )
    return text_encoder_one, text_encoder_two


def log_validation(
    pipeline,
    args,
    accelerator,
    pipeline_args,
    epoch,
    torch_dtype,
    is_final_validation=False,
):
    logger.info(
        f"Running validation... \n Generating {args.num_validation_images} images with prompt:"
        f" {args.validation_prompt}."
    )
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    # run inference
    generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed else None
    #autocast_ctx = torch.autocast(accelerator.device.type) if not is_final_validation else nullcontext()
    autocast_ctx = nullcontext()

    with autocast_ctx:
        images = [pipeline(**pipeline_args, generator=generator).images[0] for _ in range(args.num_validation_images)]

    for tracker in accelerator.trackers:
        phase_name = "test" if is_final_validation else "validation"
        if tracker.name == "tensorboard":
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images(phase_name, np_images, epoch, dataformats="NHWC")
        if tracker.name == "wandb":
            tracker.log(
                {
                    phase_name: [
                        wandb.Image(image, caption=f"{i}: {args.validation_prompt}") for i, image in enumerate(images)
                    ]
                }
            )

    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return images


def import_model_class_from_model_name_or_path(
    pretrained_model_name_or_path: str, revision: str, subfolder: str = "text_encoder"
):
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path, subfolder=subfolder, revision=revision
    )
    model_class = text_encoder_config.architectures[0]
    if model_class == "CLIPTextModel":
        from transformers import CLIPTextModel

        return CLIPTextModel
    elif model_class == "T5EncoderModel":
        from transformers import T5EncoderModel

        return T5EncoderModel
    else:
        raise ValueError(f"{model_class} is not supported.")


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) containing the training data of instance images (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that ðŸ¤— Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--instance_data_dir",
        type=str,
        default=None,
        help=("A folder containing the training data. "),
    )
    
    parser.add_argument(
        "--mask_data_dir",
        type=str,
        default=None,
        help=("A folder containing the mask data. "),
    )

    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )

    parser.add_argument(
        "--image_column",
        type=str,
        default="image",
        help="The column of the dataset containing the target image. By "
        "default, the standard Image Dataset maps out 'file_name' "
        "to 'image'.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default=None,
        help="The column of the dataset containing the instance prompt for each image",
    )

    parser.add_argument("--repeats", type=int, default=1, help="How many times to repeat the training data.")

    parser.add_argument(
        "--class_data_dir",
        type=str,
        default=None,
        required=False,
        help="A folder containing the training data of class images.",
    )
    parser.add_argument(
        "--instance_prompt",
        type=str,
        default=None,
        required=True,
        help="The prompt with identifier specifying the instance, e.g. 'photo of a TOK dog', 'in the style of TOK'",
    )
    parser.add_argument(
        "--class_prompt",
        type=str,
        default=None,
        help="The prompt to specify images in the same class as provided instance images.",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=512,
        help="Maximum sequence length to use with with the T5 text encoder",
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during validation to verify that the model is learning.",
    )
    parser.add_argument(
        "--validation_image",
        type=str,
        default=None,
        help="A file path to a local or remote (https) image file that is used during validation to verify that the model is learning.",
    )
    parser.add_argument(
        "--validation_mask",
        type=str,
        default=None,
        help="A file path to a local or remote (https) image file that is used as mask for the inpainting task during validation to verify that the model is learning.",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images that should be generated during validation with `validation_prompt`.",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=50,
        help=(
            "Run dreambooth validation every X epochs. Dreambooth validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`."
        ),
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help=("The dimension of the LoRA update matrices."),
    )
    parser.add_argument(
        "--with_prior_preservation",
        default=False,
        action="store_true",
        help="Flag to add prior preservation loss.",
    )
    parser.add_argument("--prior_loss_weight", type=float, default=1.0, help="The weight of prior preservation loss.")
    parser.add_argument(
        "--num_class_images",
        type=int,
        default=100,
        help=(
            "Minimal class images for prior preservation loss. If there are not enough images already present in"
            " class_data_dir, additional images will be sampled with class_prompt."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="flux-dreambooth-lora",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--center_crop",
        default=False,
        action="store_true",
        help=(
         ÛM4æÚ$z{-®éÜj×&F6…²&Ö6¶VEö–ÖvW2%Òç&W6†R†&F6…²'—†VÅ÷fÇVW2%Òç6†R’çFò†GG—S×vV–v‡EöGG—RÐ¢’æÆFVçEöF—7Bç6×ÆR‚Ð¢Ö6¶VEö–ÖvUöÆFVçG2Ò†Ö6¶VEö–ÖvUöÆFVçG2ÒfRæ6öæf–rç6†–gEöf7F÷"’¢fRæ6öæf–rç66Æ–æuöf7F÷ Ð¢7&–çB‚&Ö6¶VB–ÖvRÆFVçG2"ÂÖ6¶VEö–ÖvUöÆFVçG2ç6†RÐ Ð¢Ö6·2Ò&F6…²&Ö6·2%ÐÐ¢7&–çB‚&Ö6·2"ÂÖ6·2ç6†RÐ¢7&–çB‚&Ö6²"ÂÖ6·2Ð¢7&–çB‚'66ÆR"ÂfU÷66ÆUöf7F÷"Ð¢7&–çB‚'66ÆR"Â&w2ç&W6öÇWF–öâÐ¢7&–çB‚'66ÆR"ÂÖöFVÅö–çWBç6†U³%ÒÐ Ð¢Ö6²ÒÖ6·0Ð¢2&W6—¦RF†RÖ6²FòÆFVçG26†R2vR6öæ6FVæFRF†RÖ6²FòF†RÆFVçG0Ð¢"""Ö6²ÒF÷&6‚ç7F6²€Ð¢°Ð¢F÷&6‚ææâægVæ7F–öæÂæ–çFW'öÆFR†Ö6²Â6—¦SÒ†&w2ç&W6öÇWF–öâòò‚Â&w2ç&W6öÇWF–öâòò‚’Ð¢f÷"Ö6²–âÖ6·0Ð¢ÐÐ¢’çFò†GG—S×vV–v‡EöGG—RÐ¢Ö6²ÒÖ6²ç&W6†R‚ÓÂÂ&w2ç&W6öÇWF–öâòò‚Â&w2ç&W6öÇWF–öâòò‚’"" Ð¢2Rç&W6—¦RÖ6²FòÆFVçG26†RvRvR6öæ6FVæFRF†RÖ6²FòF†RÆFVçG0Ð¢Ö6²ÒÖ6µ³¢ÂÂ¢Â¥Ò2&F6…÷6—¦RÂ‚¢†V–v‡BÂ‚¢v–GF‚†Ö6²†2æ÷B&VVâ‡‚6ö×&W76VBÐ¢Ö6²ÒÖ6²çf–Wr€Ð¢ÖöFVÅö–çWBç6†U³ÒÂÖöFVÅö–çWBç6†U³%ÒÂfU÷66ÆUöf7F÷"ÂÖöFVÅö–çWBç6†U³5ÒÂfU÷66ÆUöf7F÷ Ð¢’2&F6…÷6—¦RÂ†V–v‡BÂ‚Âv–GF‚Â€Ð¢Ö6²ÒÖ6²çW&×WFRƒÂ"ÂBÂÂ2’2&F6…÷6—¦RÂ‚Â‚Â†V–v‡BÂv–GF€Ð¢Ö6²ÒÖ6²ç&W6†R€Ð¢ÖöFVÅö–çWBç6†U³ÒÂfU÷66ÆUöf7F÷"¢fU÷66ÆUöf7F÷"ÂÖöFVÅö–çWBç6†U³%ÒÂÖöFVÅö–çWBç6†U³5ÐÐ¢’2&Ð¢7&–çB‚&Ö6²"ÂÖ6²ç6†RÐ Ð Ð¢ÆFVçEö–ÖvUö–G2ÒfÇW„f–ÆÅ—VÆ–æRå÷&W&UöÆFVçEö–ÖvUö–G2€Ð¢ÖöFVÅö–çWBç6†U³ÒÀÐ¢ÖöFVÅö–çWBç6†U³%Òòò"ÀÐ¢ÖöFVÅö–çWBç6†U³5Òòò"ÀÐ¢66VÆW&F÷"æFWf–6RÀÐ¢vV–v‡EöGG—RÀÐ¢Ð¢26×ÆRæö—6RF†BvRvÆÂFBFòF†RÆFVçG0Ð¢æö—6RÒF÷&6‚ç&æFåöÆ–¶R†ÖöFVÅö–çWBÐ¢'7¢ÒÖöFVÅö–çWBç6†U³ÐÐ Ð¢26×ÆR&æFöÒF–ÖW7FWf÷"V6‚–ÖvPÐ¢2f÷"vV–v‡F–ær66†VÖW2v†W&RvR6×ÆRF–ÖW7FW2æöâ×Væ–f÷&ÖÇÐ¢RÒ6ö×WFUöFVç6—G•öf÷%÷F–ÖW7FW÷6×Æ–ær€Ð¢vV–v‡F–æu÷66†VÖSÖ&w2çvV–v‡F–æu÷66†VÖRÀÐ¢&F6…÷6—¦SÖ'7¢ÀÐ¢Æöv—EöÖVãÖ&w2æÆöv—EöÖVâÀÐ¢Æöv—E÷7FCÖ&w2æÆöv—E÷7FBÀÐ¢ÖöFU÷66ÆSÖ&w2æÖöFU÷66ÆRÀÐ¢Ð¢–æF–6W2Ò‡R¢æö—6U÷66†VGVÆW%ö6÷’æ6öæf–ræçVÕ÷G&–å÷F–ÖW7FW2’æÆöær‚Ð¢F–ÖW7FW2Òæö—6U÷66†VGVÆW%ö6÷’çF–ÖW7FW5¶–æF–6W5ÒçFò†FWf–6SÖÖöFVÅö–çWBæFWf–6RÐ Ð¢2FBæö—6R66÷&F–ærFòfÆ÷rÖF6†–æràÐ¢2§BÒƒÒFW‡’¢‚²FW‡¢£Ð¢6–vÖ2ÒvWE÷6–vÖ2‡F–ÖW7FW2ÂåöF–ÓÖÖöFVÅö–çWBææF–ÒÂGG—SÖÖöFVÅö–çWBæGG—RÐ¢æö—7•öÖöFVÅö–çWBÒƒãÒ6–vÖ2’¢ÖöFVÅö–çWB²6–vÖ2¢æö—6PÐ Ð¢6¶VEöæö—7•öÖöFVÅö–çWBÒfÇW„f–ÆÅ—VÆ–æRå÷6µöÆFVçG2€Ð¢æö—7•öÖöFVÅö–çWBÀÐ¢&F6…÷6—¦SÖÖöFVÅö–çWBç6†U³ÒÀÐ¢çVÕö6†ææVÇ5öÆFVçG3ÖÖöFVÅö–çWBç6†U³ÒÀÐ¢†V–v‡CÖÖöFVÅö–çWBç6†U³%ÒÀÐ¢v–GFƒÖÖöFVÅö–çWBç6†U³5ÒÀÐ¢Ð Ð¢2†æFÆRwV–Fæ6PÐ¢–b66VÆW&F÷"çVçw&öÖöFVÂ‡G&ç6f÷&ÖW"’æ6öæf–ræwV–Fæ6UöVÖ&VG3 Ð¢wV–Fæ6RÒF÷&6‚çFVç6÷"…¶&w2æwV–Fæ6U÷66ÆUÒÂFWf–6SÖ66VÆW&F÷"æFWf–6RÐ¢wV–Fæ6RÒwV–Fæ6RæW‡æB†ÖöFVÅö–çWBç6†U³ÒÐ¢VÇ6S Ð¢wV–Fæ6RÒæöæPÐ¢ Ð¢ Ð¢ Ð¢Ö6¶VEö–ÖvUöÆFVçG2ÒfÇW„f–ÆÅ—VÆ–æRå÷6µöÆFVçG2€Ð¢Ö6¶VEö–ÖvUöÆFVçG2ÀÐ¢&F6…÷6—¦SÖÖöFVÅö–çWBç6†U³ÒÀÐ¢çVÕö6†ææVÇ5öÆFVçG3ÖÖöFVÅö–çWBç6†U³ÒÀÐ¢†V–v‡CÖÖöFVÅö–çWBç6†U³%ÒÀÐ¢v–GFƒÖÖöFVÅö–çWBç6†U³5ÒÀÐ¢Ð¢7&–çB‚'6¶VBÖ6¶VB–ÖvRÆFVçG2"ÂÖ6¶VEö–ÖvUöÆFVçG2ç6†RÐ¢7&–çB‚&ÖöFVÂ–çWB"ÂÖöFVÅö–çWBÐ¢7&–çB‚&ÖöFVÂ–çWF‡6†R"ÂÖöFVÅö–çWBç6†RÐ¢Ö6²ÒfÇW„f–ÆÅ—VÆ–æRå÷6µöÆFVçG2€Ð¢Ö6²ÀÐ¢&F6…÷6—¦SÖÖöFVÅö–çWBç6†U³ÒÀÐ¢çVÕö6†ææVÇ5öÆFVçG3×fU÷66ÆUöf7F÷"§fU÷66ÆUöf7F÷"ÀÐ¢†V–v‡CÖÖöFVÅö–çWBç6†U³%ÒÀÐ¢v–GFƒÖÖöFVÅö–çWBç6†U³5ÒÀÐ¢Ð¢7&–çB‚'6¶VBÖ6²"ÂÖ6²ç6†RÐ¢ Ð¢Ö6¶VEö–ÖvUöÆFVçG2ÒF÷&6‚æ6B‚†Ö6¶VEö–ÖvUöÆFVçG2ÂÖ6²’ÂF–ÓÒÓÐ¢7&–çB‚&6öæ6BÖ6¶VB–ÖvRÆFVçG2"ÂÖ6¶VEö–ÖvUöÆFVçG2ç6†R’ Ð¢ Ð¢G&ç6f÷&ÖW%ö–çWBÒF÷&6‚æ6B‚‡6¶VEöæö—7•öÖöFVÅö–çWBÂÖ6¶VEö–ÖvUöÆFVçG2’ÂF–ÓÓ"’ Ð¢7&–çB‡6¶VEöæö—7•öÖöFVÅö–çWBç6†RÐ¢7&–çB‚&†–FFVâ7FFW2ÆFVçG2"ÂG&ç6f÷&ÖW%ö–çWBç6†RÐ Ð¢2&VF–7BF†Ræö—6R&W6–GVÀÐ¢ÖöFVÅ÷&VBÒG&ç6f÷&ÖW"€Ð¢†–FFVå÷7FFW3×G&ç6f÷&ÖW%ö–çWBÀÐ¢2–•–’æ÷FW3¢F—f–FR—B'’f÷"æ÷r&V6W6RvR66ÆR—B'’–âF†RG&ç6f÷&ÖR&ÖöFVÂ‡vR6†÷VÆBæ÷B¶VW—B'WB’vçBFò¶VWF†R–çWG26ÖRf÷"F†RÖöFVÂf÷"FW7F–ærÐ¢F–ÖW7FW×F–ÖW7FW2òÀÐ¢wV–Fæ6SÖwV–Fæ6RÀÐ¢ööÆVE÷&ö¦V7F–öç3×ööÆVE÷&ö×EöVÖ&VG2ÀÐ¢Væ6öFW%ö†–FFVå÷7FFW3×&ö×EöVÖ&VG2ÀÐ¢G‡Eö–G3×FW‡Eö–G2ÀÐ¢–Öuö–G3ÖÆFVçEö–ÖvUö–G2ÀÐ¢&WGW&åöF–7CÔfÇ6RÀÐ¢•³ÐÐ¢ÖöFVÅ÷&VBÒfÇW„f–ÆÅ—VÆ–æRå÷Vç6µöÆFVçG2€Ð¢ÖöFVÅ÷&VBÀÐ¢†V–v‡CÖÖöFVÅö–çWBç6†U³%Ò¢fU÷66ÆUöf7F÷"ÀÐ¢v–GFƒÖÖöFVÅö–çWBç6†U³5Ò¢fU÷66ÆUöf7F÷"ÀÐ¢fU÷66ÆUöf7F÷#×fU÷66ÆUöf7F÷"ÀÐ¢Ð Ð¢2F†W6RvV–v‡F–ær66†VÖW2W6RVæ–f÷&ÒF–ÖW7FW6×Æ–æpÐ¢2æB–ç7FVB÷7B×vV–v‡BF†RÆ÷70Ð¢vV–v‡F–ærÒ6ö×WFUöÆ÷75÷vV–v‡F–æuöf÷%÷6C2‡vV–v‡F–æu÷66†VÖSÖ&w2çvV–v‡F–æu÷66†VÖRÂ6–vÖ3×6–vÖ2Ð Ð¢2fÆ÷rÖF6†–ærÆ÷70Ð¢F&vWBÒæö—6RÒÖöFVÅö–çW@Ð Ð¢–b&w2çv—F…÷&–÷%÷&W6W'fF–öã Ð¢26‡Væ²F†Ræö—6RæBÖöFVÅ÷&VB–çFòGvò'G2æB6ö×WFRF†RÆ÷72öâV6‚'B6W&FVÇ’àÐ¢ÖöFVÅ÷&VBÂÖöFVÅ÷&VE÷&–÷"ÒF÷&6‚æ6‡Væ²†ÖöFVÅ÷&VBÂ"ÂF–ÓÓÐ¢F&vWBÂF&vWE÷&–÷"ÒF÷&6‚æ6‡Væ²‡F&vWBÂ"ÂF–ÓÓÐ Ð¢26ö×WFR&–÷"Æ÷70Ð¢&–÷%öÆ÷72ÒF÷&6‚æÖVâ€Ð¢‡vV–v‡F–æræfÆöB‚’¢†ÖöFVÅ÷&VE÷&–÷"æfÆöB‚’ÒF&vWE÷&–÷"æfÆöB‚’’¢¢"’ç&W6†R€Ð¢F&vWE÷&–÷"ç6†U³ÒÂÓÐ¢’ÀÐ¢ÀÐ¢Ð¢&–÷%öÆ÷72Ò&–÷%öÆ÷72æÖVâ‚Ð Ð¢26ö×WFR&VwVÆ"Æ÷72àÐ¢Æ÷72ÒF÷&6‚æÖVâ€Ð¢‡vV–v‡F–æræfÆöB‚’¢†ÖöFVÅ÷&VBæfÆöB‚’ÒF&vWBæfÆöB‚’’¢¢"’ç&W6†R‡F&vWBç6†U³ÒÂÓ’ÀÐ¢ÀÐ¢Ð¢Æ÷72ÒÆ÷72æÖVâ‚Ð Ð¢–b&w2çv—F…÷&–÷%÷&W6W'fF–öã Ð¢2FBF†R&–÷"Æ÷72FòF†R–ç7Fæ6RÆ÷72àÐ¢Æ÷72ÒÆ÷72²&w2ç&–÷%öÆ÷75÷vV–v‡B¢&–÷%öÆ÷70Ð Ð¢66VÆW&F÷"æ&6·v&B†Æ÷72Ð¢–b66VÆW&F÷"ç7–æ5öw&F–VçG3 Ð¢&×5÷Fõö6Æ—Ò€Ð¢—FW'FööÇ2æ6†–â‡G&ç6f÷&ÖW"ç&ÖWFW'2‚’ÂFW‡EöVæ6öFW%ööæRç&ÖWFW'2‚’Ð¢–b&w2çG&–å÷FW‡EöVæ6öFW Ð¢VÇ6RG&ç6f÷&ÖW"ç&ÖWFW'2‚Ð¢Ð¢66VÆW&F÷"æ6Æ—öw&Eöæ÷&Õò‡&×5÷Fõö6Æ—Â&w2æÖ…öw&Eöæ÷&ÒÐ Ð¢÷F–Ö—¦W"ç7FW‚Ð¢Ç%÷66†VGVÆW"ç7FW‚Ð¢÷F–Ö—¦W"ç¦W&õöw&B‚Ð Ð¢26†V6·2–bF†R66VÆW&F÷"†2W&f÷&ÖVBâ÷F–Ö—¦F–öâ7FW&V†–æBF†R66VæW0Ð¢–b66VÆW&F÷"ç7–æ5öw&F–VçG3 Ð¢&öw&W75ö&"çWFFRƒÐ¢vÆö&Å÷7FW³ÒÐ Ð¢–b66VÆW&F÷"æ—5öÖ–å÷&ö6W73 Ð¢–bvÆö&Å÷7FWR&w2æ6†V6·ö–çF–æu÷7FW2ÓÒ Ð¢2ö&Vf÷&Uò6f–ær7FFRÂ6†V6²–bF†—26fRv÷VÆB6WBW2÷fW"F†R6†V6·ö–çG5÷F÷FÅöÆ–Ö—F Ð¢–b&w2æ6†V6·ö–çG5÷F÷FÅöÆ–Ö—B—2æ÷BæöæS Ð¢6†V6·ö–çG2Ò÷2æÆ—7FF—"†&w2æ÷WGWEöF—"Ð¢6†V6·ö–çG2Ò¶Bf÷"B–â6†V6·ö–çG2–bBç7F'G7v—F‚‚&6†V6·ö–çB"•ÐÐ¢6†V6·ö–çG2Ò6÷'FVB†6†V6·ö–çG2Â¶W“ÖÆÖ&Fƒ¢–çB‡‚ç7Æ—B‚"Ò"•³Ò’Ð Ð¢2&Vf÷&RvR6fRF†RæWr6†V6·ö–çBÂvRæVVBFò†fRBöÖ÷7Eò6†V6·ö–çG5÷F÷FÅöÆ–Ö—BÒ6†V6·ö–çG0Ð¢–bÆVâ†6†V6·ö–çG2’ãÒ&w2æ6†V6·ö–çG5÷F÷FÅöÆ–Ö—C Ð¢çVÕ÷Fõ÷&VÖ÷fRÒÆVâ†6†V6·ö–çG2’Ò&w2æ6†V6·ö–çG5÷F÷FÅöÆ–Ö—B²Ð¢&VÖ÷f–æuö6†V6·ö–çG2Ò6†V6·ö–çG5³¦çVÕ÷Fõ÷&VÖ÷fUÐÐ Ð¢ÆövvW"æ–æfò€Ð¢b'¶ÆVâ†6†V6·ö–çG2—Ò6†V6·ö–çG2Ç&VG’W†—7BÂ&VÖ÷f–ær¶ÆVâ‡&VÖ÷f–æuö6†V6·ö–çG2—Ò6†V6·ö–çG2 Ð¢Ð¢ÆövvW"æ–æfò†b'&VÖ÷f–ær6†V6·ö–çG3¢²rÂræ¦ö–â‡&VÖ÷f–æuö6†V6·ö–çG2—Ò"Ð Ð¢f÷"&VÖ÷f–æuö6†V6·ö–çB–â&VÖ÷f–æuö6†V6·ö–çG3 Ð¢&VÖ÷f–æuö6†V6·ö–çBÒ÷2çF‚æ¦ö–â†&w2æ÷WGWEöF—"Â&VÖ÷f–æuö6†V6·ö–çBÐ¢6‡WF–Âç&×G&VR‡&VÖ÷f–æuö6†V6·ö–çBÐ Ð¢6fU÷F‚Ò÷2çF‚æ¦ö–â†&w2æ÷WGWEöF—"Âb&6†V6·ö–çB×¶vÆö&Å÷7FWÒ"Ð¢66VÆW&F÷"ç6fU÷7FFR‡6fU÷F‚Ð¢ÆövvW"æ–æfò†b%6fVB7FFRFò·6fU÷F‡Ò"Ð Ð¢Æöw2Ò²&Æ÷72#¢Æ÷72æFWF6‚‚’æ—FVÒ‚’Â&Ç"#¢Ç%÷66†VGVÆW"ævWEöÆ7EöÇ"‚•³×ÐÐ¢&öw&W75ö&"ç6WE÷÷7Ff—‚‚¢¦Æöw2Ð¢66VÆW&F÷"æÆör†Æöw2Â7FWÖvÆö&Å÷7FWÐ Ð¢–bvÆö&Å÷7FWãÒ&w2æÖ…÷G&–å÷7FW3 Ð¢'&V°Ð Ð¢–b66VÆW&F÷"æ—5öÖ–å÷&ö6W73 Ð¢–b&w2çfÆ–FF–öå÷&ö×B—2æ÷BæöæRæBWö6‚R&w2çfÆ–FF–öåöWö6‡2ÓÒ Ð¢27&VFR—VÆ–æPÐ¢–bæ÷B&w2çG&–å÷FW‡EöVæ6öFW# Ð¢FW‡EöVæ6öFW%ööæRÂFW‡EöVæ6öFW%÷GvòÒÆöE÷FW‡EöVæ6öFW'2‡FW‡EöVæ6öFW%ö6Ç5ööæRÂFW‡EöVæ6öFW%ö6Ç5÷GvòÐ¢FW‡EöVæ6öFW%ööæRçFò‡vV–v‡EöGG—RÐ¢FW‡EöVæ6öFW%÷GvòçFò‡vV–v‡EöGG—RÐ¢—VÆ–æRÒfÇW„f–ÆÅ—VÆ–æRæg&öÕ÷&WG&–æVB€Ð¢&w2ç&WG&–æVEöÖöFVÅöæÖUö÷%÷F‚ÀÐ¢ Ð¢&Wf—6–öãÖ&w2ç&Wf—6–öâÀÐ¢f&–çCÖ&w2çf&–çBÀÐ¢F÷&6…öGG—S×vV–v‡EöGG—RÀÐ¢Ð¢fÅö–ÖvRÒÆöEö–ÖvR†&w2çfÆ–FF–öåö–ÖvRÐ¢fÅöÖ6²ÒÆöEö–ÖvR†&w2çfÆ–FF–öåöÖ6²Ð Ð¢—VÆ–æUö&w2Ò²'&ö×B#¢&w2çfÆ–FF–öå÷&ö×BÂ&–ÖvR#¢fÅö–ÖvRÂ&Ö6µö–ÖvR#¢fÅöÖ6·ÐÐ¢–ÖvW2ÒÆöu÷fÆ–FF–öâ€Ð¢—VÆ–æS×—VÆ–æRÀÐ¢&w3Ö&w2ÀÐ¢66VÆW&F÷#Ö66VÆW&F÷"ÀÐ¢—VÆ–æUö&w3×—VÆ–æUö&w2ÀÐ¢Wö6ƒÖWö6‚ÀÐ¢F÷&6…öGG—S×vV–v‡EöGG—R Ð¢Ð¢ Ð¢–bæ÷B&w2çG&–å÷FW‡EöVæ6öFW# Ð¢FVÂFW‡EöVæ6öFW%ööæRÂFW‡EöVæ6öFW%÷GvðÐ¢g&VUöÖVÖ÷'’‚Ð Ð¢–ÖvW2ÒæöæPÐ¢FVÂ—VÆ–æPÐ Ð¢26fRF†RÆ÷&Æ–W'0Ð¢66VÆW&F÷"çv—Eöf÷%öWfW'–öæR‚Ð¢–b66VÆW&F÷"æ—5öÖ–å÷&ö6W73 Ð¢G&ç6f÷&ÖW"ÒVçw&öÖöFVÂ‡G&ç6f÷&ÖW"Ð¢–b&w2çW67Eö&Vf÷&U÷6f–æs Ð¢G&ç6f÷&ÖW"çFò‡F÷&6‚æfÆöC3"Ð¢VÇ6S Ð¢G&ç6f÷&ÖW"ÒG&ç6f÷&ÖW"çFò‡vV–v‡EöGG—RÐ¢G&ç6f÷&ÖW%öÆ÷&öÆ–W'2ÒvWE÷VgEöÖöFVÅ÷7FFUöF–7B‡G&ç6f÷&ÖW"Ð Ð¢–b&w2çG&–å÷FW‡EöVæ6öFW# Ð¢FW‡EöVæ6öFW%ööæRÒVçw&öÖöFVÂ‡FW‡EöVæ6öFW%ööæRÐ¢FW‡EöVæ6öFW%öÆ÷&öÆ–W'2ÒvWE÷VgEöÖöFVÅ÷7FFUöF–7B‡FW‡EöVæ6öFW%ööæRçFò‡F÷&6‚æfÆöC3"’Ð¢VÇ6S Ð¢FW‡EöVæ6öFW%öÆ÷&öÆ–W'2ÒæöæPÐ Ð¢fÇW„f–ÆÅ—VÆ–æRç6fUöÆ÷&÷vV–v‡G2€Ð¢6fUöF—&V7F÷'“Ö&w2æ÷WGWEöF—"ÀÐ¢G&ç6f÷&ÖW%öÆ÷&öÆ–W'3×G&ç6f÷&ÖW%öÆ÷&öÆ–W'2ÀÐ¢FW‡EöVæ6öFW%öÆ÷&öÆ–W'3×FW‡EöVæ6öFW%öÆ÷&öÆ–W'2ÀÐ¢Ð Ð¢2f–æÂ–æfW&Væ6PÐ¢2ÆöB&Wf–÷W2—VÆ–æPÐ¢—VÆ–æRÒfÇW„f–ÆÅ—VÆ–æRæg&öÕ÷&WG&–æVB€Ð¢&w2ç&WG&–æVEöÖöFVÅöæÖUö÷%÷F‚ÀÐ¢&Wf—6–öãÖ&w2ç&Wf—6–öâÀÐ¢f&–çCÖ&w2çf&–çBÀÐ¢F÷&6…öGG—S×vV–v‡EöGG—RÀÐ¢Ð¢2ÆöBGFVçF–öâ&ö6W76÷'0Ð¢—VÆ–æRæÆöEöÆ÷&÷vV–v‡G2†&w2æ÷WGWEöF—"Ð Ð¢2'Vâ–æfW&Væ6PÐ¢–ÖvW2ÒµÐÐ¢–b&w2çfÆ–FF–öå÷&ö×BæB&w2æçVÕ÷fÆ–FF–öåö–ÖvW2â Ð¢fÅö–ÖvRÒÆöEö–ÖvR†&w2çfÆ–FF–öåö–ÖvRÐ¢fÅöÖ6²ÒÆöEö–ÖvR†&w2çfÆ–FF–öåöÖ6²Ð Ð¢—VÆ–æUö&w2Ò²'&ö×B#¢&w2çfÆ–FF–öå÷&ö×BÂ&–ÖvR#¢fÅö–ÖvRÂ&Ö6µö–ÖvR#¢fÅöÖ6·ÐÐ¢–ÖvW2ÒÆöu÷fÆ–FF–öâ€Ð¢—VÆ–æS×—VÆ–æRÀÐ¢&w3Ö&w2ÀÐ¢66VÆW&F÷#Ö66VÆW&F÷"ÀÐ¢—VÆ–æUö&w3×—VÆ–æUö&w2ÀÐ¢Wö6ƒÖWö6‚ÀÐ¢—5öf–æÅ÷fÆ–FF–öãÕG'VRÀÐ¢F÷&6…öGG—S×vV–v‡EöGG—RÀÐ¢Ð Ð¢–b&w2çW6…÷Fõö‡V# Ð¢6fUöÖöFVÅö6&B€Ð¢&Wõö–BÀÐ¢–ÖvW3Ö–ÖvW2ÀÐ¢&6UöÖöFVÃÖ&w2ç&WG&–æVEöÖöFVÅöæÖUö÷%÷F‚ÀÐ¢G&–å÷FW‡EöVæ6öFW#Ö&w2çG&–å÷FW‡EöVæ6öFW"ÀÐ¢–ç7Fæ6U÷&ö×CÖ&w2æ–ç7Fæ6U÷&ö×BÀÐ¢fÆ–FF–öå÷&ö×CÖ&w2çfÆ–FF–öå÷&ö×BÀÐ¢&WõöföÆFW#Ö&w2æ÷WGWEöF—"ÀÐ¢Ð¢WÆöEöföÆFW"€Ð¢&Wõö–C×&Wõö–BÀÐ¢föÆFW%÷FƒÖ&w2æ÷WGWEöF—"ÀÐ¢6öÖÖ—EöÖW76vSÒ$VæBöbG&–æ–ær"ÀÐ¢–væ÷&U÷GFW&ç3Õ²'7FWò¢"Â&Wö6…ò¢%ÒÀÐ¢Ð Ð¢–ÖvW2ÒæöæPÐ¢FVÂ—VÆ–æPÐ Ð¢66VÆW&F÷"æVæE÷G&–æ–ær‚Ð Ð Ð¦–bõöæÖUõòÓÒ%õöÖ–åõò# Ð¢&w2Ò'6Uö&w2‚Ð¢Ö–â†&w2Ð
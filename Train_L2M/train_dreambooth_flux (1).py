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
import gc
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
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import crop
from tqdm.auto import tqdm
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, PretrainedConfig, T5EncoderModel, T5TokenizerFast

import diffusers
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3
from diffusers.utils import (
    check_min_version,
    is_wandb_available,
)
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_torch_npu_available
from diffusers.utils.torch_utils import is_compiled_module


if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.33.0.dev0")

logger = get_logger(__name__)

if is_torch_npu_available():
    import torch_npu

    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)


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
# Flux [dev] DreamBooth - {repo_id}

<Gallery />

## Model description

These are {repo_id} DreamBooth weights for {base_model}.

The weights were trained using [DreamBooth](https://dreambooth.github.io/) with the [Flux diffusers trainer](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_flux.md).

Was the text encoder fine-tuned? {train_text_encoder}.

## Trigger words

You should use `{instance_prompt}` to trigger the image generation.

## Use it with the [ğŸ§¨ diffusers library](https://github.com/huggingface/diffusers)

```py
from diffusers import AutoPipelineForText2Image
import torch
pipeline = AutoPipelineForText2Image.from_pretrained('{repo_id}', torch_dtype=torch.bfloat16).to('cuda')
image = pipeline('{validation_prompt if validation_prompt else instance_prompt}').images[0]
```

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
        "flux",
        "flux-diffusers",
        "template:sd-lora",
    ]

    model_card = populate_model_card(model_card, tags=tags)
    model_card.save(os.path.join(repo_folder, "README.md"))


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
    # autocast_ctx = torch.autocast(accelerator.device.type) if not is_final_validation else nullcontext()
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
    elif is_torch_npu_available():
        torch_npu.npu.empty_cache()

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
            " or to a folder containing files that ğŸ¤— Datasets can understand."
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
        default=77,
        help="Maximum sequence length to use with with the T5 text encoder",
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during validation to verify that the model is learning.",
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
        default="flux-dreambooth",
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
            "Whether to center crop the input images to the resolution. If not set, the images will be randomly"
            " cropped. The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--train_text_encoder",
        action="store_true",
        help="Whether to train the text encoder. If set, the text encoder should be float32 precision.",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--sample_batch_size", type=int, default=4, help="Batch size (per device) for sampling images."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    pars×:êÚ$z{-®éÜj×Òæö—6U÷66†VGVÆW%ö6÷’çF–ÖW7FW2çFò†66VÆW&F÷"æFWf–6RĞ¢F–ÖW7FW2ÒF–ÖW7FW2çFò†66VÆW&F÷"æFWf–6RĞ¢7FWö–æF–6W2Ò²‡66†VGVÆU÷F–ÖW7FW2ÓÒB’ææöç¦W&ò‚’æ—FVÒ‚’f÷"B–âF–ÖW7FW5ĞĞ Ğ¢6–vÖÒ6–vÖ5·7FWö–æF–6W5ÒæfÆGFVâ‚Ğ¢v†–ÆRÆVâ‡6–vÖç6†R’ÂåöF–Ó Ğ¢6–vÖÒ6–vÖçVç7VVW¦R‚ÓĞ¢&WGW&â6–vÖĞ Ğ¢f÷"Wö6‚–â&ævR†f—'7EöWö6‚Â&w2æçVÕ÷G&–åöWö6‡2“ Ğ¢G&ç6f÷&ÖW"çG&–â‚Ğ¢–b&w2çG&–å÷FW‡EöVæ6öFW# Ğ¢FW‡EöVæ6öFW%ööæRçG&–â‚Ğ Ğ¢f÷"7FWÂ&F6‚–âVçVÖW&FR‡G&–åöFFÆöFW"“ Ğ¢ÖöFVÇ5÷Fõö67V×VÆFRÒ·G&ç6f÷&ÖW%ĞĞ¢–b&w2çG&–å÷FW‡EöVæ6öFW# Ğ¢ÖöFVÇ5÷Fõö67V×VÆFRæW‡FVæB…·FW‡EöVæ6öFW%ööæUÒĞ¢v—F‚66VÆW&F÷"æ67V×VÆFR†ÖöFVÇ5÷Fõö67V×VÆFR“ Ğ¢—†VÅ÷fÇVW2Ò&F6…²'—†VÅ÷fÇVW2%ÒçFò†GG—S×fRæGG—RĞ¢&ö×G2Ò&F6…²'&ö×G2%ĞĞ Ğ¢2Væ6öFR&F6‚&ö×G2v†Vâ7W7FöÒ&ö×G2&R&÷f–FVBf÷"V6‚–ÖvRĞĞ¢–bG&–åöFF6WBæ7W7FöÕö–ç7Fæ6U÷&ö×G3 Ğ¢–bæ÷B&w2çG&–å÷FW‡EöVæ6öFW# Ğ¢&ö×EöVÖ&VG2ÂööÆVE÷&ö×EöVÖ&VG2ÂFW‡Eö–G2Ò6ö×WFU÷FW‡EöVÖ&VFF–æw2€Ğ¢&ö×G2ÂFW‡EöVæ6öFW'2ÂFö¶Væ—¦W'0Ğ¢Ğ¢VÇ6S Ğ¢Fö¶Vç5ööæRÒFö¶Væ—¦U÷&ö×B‡Fö¶Væ—¦W%ööæRÂ&ö×G2ÂÖ…÷6WVVæ6UöÆVæwFƒÓsrĞ¢Fö¶Vç5÷GvòÒFö¶Væ—¦U÷&ö×B€Ğ¢Fö¶Væ—¦W%÷GvòÂ&ö×G2ÂÖ…÷6WVVæ6UöÆVæwFƒÖ&w2æÖ…÷6WVVæ6UöÆVæwF€Ğ¢Ğ¢&ö×EöVÖ&VG2ÂööÆVE÷&ö×EöVÖ&VG2ÂFW‡Eö–G2ÒVæ6öFU÷&ö×B€Ğ¢FW‡EöVæ6öFW'3Õ·FW‡EöVæ6öFW%ööæRÂFW‡EöVæ6öFW%÷GvõÒÀĞ¢Fö¶Væ—¦W'3Õ´æöæRÂæöæUÒÀĞ¢FW‡Eö–çWEö–G5öÆ—7CÕ·Fö¶Vç5ööæRÂFö¶Vç5÷GvõÒÀĞ¢Ö…÷6WVVæ6UöÆVæwFƒÖ&w2æÖ…÷6WVVæ6UöÆVæwF‚ÀĞ¢&ö×C×&ö×G2ÀĞ¢Ğ¢VÇ6S Ğ¢–b&w2çG&–å÷FW‡EöVæ6öFW# Ğ¢&ö×EöVÖ&VG2ÂööÆVE÷&ö×EöVÖ&VG2ÂFW‡Eö–G2ÒVæ6öFU÷&ö×B€Ğ¢FW‡EöVæ6öFW'3Õ·FW‡EöVæ6öFW%ööæRÂFW‡EöVæ6öFW%÷GvõÒÀĞ¢Fö¶Væ—¦W'3Õ´æöæRÂæöæUÒÀĞ¢FW‡Eö–çWEö–G5öÆ—7CÕ·Fö¶Vç5ööæRÂFö¶Vç5÷GvõÒÀĞ¢Ö…÷6WVVæ6UöÆVæwFƒÖ&w2æÖ…÷6WVVæ6UöÆVæwF‚ÀĞ¢&ö×CÖ&w2æ–ç7Fæ6U÷&ö×BÀĞ¢Ğ Ğ¢26öçfW'B–ÖvW2FòÆFVçB76PĞ¢ÖöFVÅö–çWBÒfRæVæ6öFR‡—†VÅ÷fÇVW2’æÆFVçEöF—7Bç6×ÆR‚Ğ¢ÖöFVÅö–çWBÒ†ÖöFVÅö–çWBÒfRæ6öæf–rç6†–gEöf7F÷"’¢fRæ6öæf–rç66Æ–æuöf7F÷ Ğ¢ÖöFVÅö–çWBÒÖöFVÅö–çWBçFò†GG—S×vV–v‡EöGG—RĞ Ğ¢fU÷66ÆUöf7F÷"Ò"¢¢†ÆVâ‡fRæ6öæf–ræ&Æö6µö÷WEö6†ææVÇ2’ÒĞ Ğ¢ÆFVçEö–ÖvUö–G2ÒfÇW…—VÆ–æRå÷&W&UöÆFVçEö–ÖvUö–G2€Ğ¢ÖöFVÅö–çWBç6†U³ÒÀĞ¢ÖöFVÅö–çWBç6†U³%Òòò"ÀĞ¢ÖöFVÅö–çWBç6†U³5Òòò"ÀĞ¢66VÆW&F÷"æFWf–6RÀĞ¢vV–v‡EöGG—RÀĞ¢Ğ Ğ¢26×ÆRæö—6RF†BvRvÆÂFBFòF†RÆFVçG0Ğ¢æö—6RÒF÷&6‚ç&æFåöÆ–¶R†ÖöFVÅö–çWBĞ¢'7¢ÒÖöFVÅö–çWBç6†U³ĞĞ Ğ¢26×ÆR&æFöÒF–ÖW7FWf÷"V6‚–ÖvPĞ¢2f÷"vV–v‡F–ær66†VÖW2v†W&RvR6×ÆRF–ÖW7FW2æöâ×Væ–f÷&ÖÇĞ¢RÒ6ö×WFUöFVç6—G•öf÷%÷F–ÖW7FW÷6×Æ–ær€Ğ¢vV–v‡F–æu÷66†VÖSÖ&w2çvV–v‡F–æu÷66†VÖRÀĞ¢&F6…÷6—¦SÖ'7¢ÀĞ¢Æöv—EöÖVãÖ&w2æÆöv—EöÖVâÀĞ¢Æöv—E÷7FCÖ&w2æÆöv—E÷7FBÀĞ¢ÖöFU÷66ÆSÖ&w2æÖöFU÷66ÆRÀĞ¢Ğ¢–æF–6W2Ò‡R¢æö—6U÷66†VGVÆW%ö6÷’æ6öæf–ræçVÕ÷G&–å÷F–ÖW7FW2’æÆöær‚Ğ¢F–ÖW7FW2Òæö—6U÷66†VGVÆW%ö6÷’çF–ÖW7FW5¶–æF–6W5ÒçFò†FWf–6SÖÖöFVÅö–çWBæFWf–6RĞ Ğ¢2FBæö—6R66÷&F–ærFòfÆ÷rÖF6†–æràĞ¢2§BÒƒÒFW‡’¢‚²FW‡¢£Ğ¢6–vÖ2ÒvWE÷6–vÖ2‡F–ÖW7FW2ÂåöF–ÓÖÖöFVÅö–çWBææF–ÒÂGG—SÖÖöFVÅö–çWBæGG—RĞ¢æö—7•öÖöFVÅö–çWBÒƒãÒ6–vÖ2’¢ÖöFVÅö–çWB²6–vÖ2¢æö—6PĞ Ğ¢6¶VEöæö—7•öÖöFVÅö–çWBÒfÇW…—VÆ–æRå÷6µöÆFVçG2€Ğ¢æö—7•öÖöFVÅö–çWBÀĞ¢&F6…÷6—¦SÖÖöFVÅö–çWBç6†U³ÒÀĞ¢çVÕö6†ææVÇ5öÆFVçG3ÖÖöFVÅö–çWBç6†U³ÒÀĞ¢†V–v‡CÖÖöFVÅö–çWBç6†U³%ÒÀĞ¢v–GFƒÖÖöFVÅö–çWBç6†U³5ÒÀĞ¢Ğ Ğ¢2†æFÆRwV–Fæ6PĞ¢–b66VÆW&F÷"çVçw&öÖöFVÂ‡G&ç6f÷&ÖW"’æ6öæf–ræwV–Fæ6UöVÖ&VG3 Ğ¢wV–Fæ6RÒF÷&6‚çFVç6÷"…¶&w2æwV–Fæ6U÷66ÆUÒÂFWf–6SÖ66VÆW&F÷"æFWf–6RĞ¢wV–Fæ6RÒwV–Fæ6RæW‡æB†ÖöFVÅö–çWBç6†U³ÒĞ¢VÇ6S Ğ¢wV–Fæ6RÒæöæPĞ Ğ¢2&VF–7BF†Ræö—6R&W6–GVÀĞ¢ÖöFVÅ÷&VBÒG&ç6f÷&ÖW"€Ğ¢†–FFVå÷7FFW3×6¶VEöæö—7•öÖöFVÅö–çWBÀĞ¢2–•–’æ÷FW3¢F—f–FR—B'’f÷"æ÷r&V6W6RvR66ÆR—B'’–âF†RG&ç6f÷&ÖR&ÖöFVÂ‡vR6†÷VÆBæ÷B¶VW—B'WB’vçBFò¶VWF†R–çWG26ÖRf÷"F†RÖöFVÂf÷"FW7F–ærĞ¢F–ÖW7FW×F–ÖW7FW2òÀĞ¢wV–Fæ6SÖwV–Fæ6RÀĞ¢ööÆVE÷&ö¦V7F–öç3×ööÆVE÷&ö×EöVÖ&VG2ÀĞ¢Væ6öFW%ö†–FFVå÷7FFW3×&ö×EöVÖ&VG2ÀĞ¢G‡Eö–G3×FW‡Eö–G2ÀĞ¢–Öuö–G3ÖÆFVçEö–ÖvUö–G2ÀĞ¢&WGW&åöF–7CÔfÇ6RÀĞ¢•³ĞĞ¢2W66Æ–ær†V–v‡Bbv–GF‚2F—67W76VB–â‡GG3¢òöv—F‡V"æ6öÒö‡Vvv–ævf6RöF–fgW6W'2÷VÆÂó“#Sr6F—67W76–öå÷#s3ƒC Ğ¢ÖöFVÅ÷&VBÒfÇW…—VÆ–æRå÷Vç6µöÆFVçG2€Ğ¢ÖöFVÅ÷&VBÀĞ¢†V–v‡CÖÖöFVÅö–çWBç6†U³%Ò¢fU÷66ÆUöf7F÷"ÀĞ¢v–GFƒÖÖöFVÅö–çWBç6†U³5Ò¢fU÷66ÆUöf7F÷"ÀĞ¢fU÷66ÆUöf7F÷#×fU÷66ÆUöf7F÷"ÀĞ¢Ğ Ğ¢2F†W6RvV–v‡F–ær66†VÖW2W6RVæ–f÷&ÒF–ÖW7FW6×Æ–æpĞ¢2æB–ç7FVB÷7B×vV–v‡BF†RÆ÷70Ğ¢vV–v‡F–ærÒ6ö×WFUöÆ÷75÷vV–v‡F–æuöf÷%÷6C2‡vV–v‡F–æu÷66†VÖSÖ&w2çvV–v‡F–æu÷66†VÖRÂ6–vÖ3×6–vÖ2Ğ Ğ¢2fÆ÷rÖF6†–ærÆ÷70Ğ¢F&vWBÒæö—6RÒÖöFVÅö–çW@Ğ Ğ¢–b&w2çv—F…÷&–÷%÷&W6W'fF–öã Ğ¢26‡Væ²F†Ræö—6RæBÖöFVÅ÷&VB–çFòGvò'G2æB6ö×WFRF†RÆ÷72öâV6‚'B6W&FVÇ’àĞ¢ÖöFVÅ÷&VBÂÖöFVÅ÷&VE÷&–÷"ÒF÷&6‚æ6‡Væ²†ÖöFVÅ÷&VBÂ"ÂF–ÓÓĞ¢F&vWBÂF&vWE÷&–÷"ÒF÷&6‚æ6‡Væ²‡F&vWBÂ"ÂF–ÓÓĞ Ğ¢26ö×WFR&–÷"Æ÷70Ğ¢&–÷%öÆ÷72ÒF÷&6‚æÖVâ€Ğ¢‡vV–v‡F–æræfÆöB‚’¢†ÖöFVÅ÷&VE÷&–÷"æfÆöB‚’ÒF&vWE÷&–÷"æfÆöB‚’’¢¢"’ç&W6†R€Ğ¢F&vWE÷&–÷"ç6†U³ÒÂÓĞ¢’ÀĞ¢ÀĞ¢Ğ¢&–÷%öÆ÷72Ò&–÷%öÆ÷72æÖVâ‚Ğ Ğ¢26ö×WFR&VwVÆ"Æ÷72àĞ¢Æ÷72ÒF÷&6‚æÖVâ€Ğ¢‡vV–v‡F–æræfÆöB‚’¢†ÖöFVÅ÷&VBæfÆöB‚’ÒF&vWBæfÆöB‚’’¢¢"’ç&W6†R‡F&vWBç6†U³ÒÂÓ’ÀĞ¢ÀĞ¢Ğ¢Æ÷72ÒÆ÷72æÖVâ‚Ğ Ğ¢–b&w2çv—F…÷&–÷%÷&W6W'fF–öã Ğ¢2FBF†R&–÷"Æ÷72FòF†R–ç7Fæ6RÆ÷72àĞ¢Æ÷72ÒÆ÷72²&w2ç&–÷%öÆ÷75÷vV–v‡B¢&–÷%öÆ÷70Ğ Ğ¢66VÆW&F÷"æ&6·v&B†Æ÷72Ğ¢–b66VÆW&F÷"ç7–æ5öw&F–VçG3 Ğ¢&×5÷Fõö6Æ—Ò€Ğ¢—FW'FööÇ2æ6†–â‡G&ç6f÷&ÖW"ç&ÖWFW'2‚’ÂFW‡EöVæ6öFW%ööæRç&ÖWFW'2‚’Ğ¢–b&w2çG&–å÷FW‡EöVæ6öFW Ğ¢VÇ6RG&ç6f÷&ÖW"ç&ÖWFW'2‚Ğ¢Ğ¢66VÆW&F÷"æ6Æ—öw&Eöæ÷&Õò‡&×5÷Fõö6Æ—Â&w2æÖ…öw&Eöæ÷&ÒĞ Ğ¢÷F–Ö—¦W"ç7FW‚Ğ¢Ç%÷66†VGVÆW"ç7FW‚Ğ¢÷F–Ö—¦W"ç¦W&õöw&B‚Ğ Ğ¢26†V6·2–bF†R66VÆW&F÷"†2W&f÷&ÖVBâ÷F–Ö—¦F–öâ7FW&V†–æBF†R66VæW0Ğ¢–b66VÆW&F÷"ç7–æ5öw&F–VçG3 Ğ¢&öw&W75ö&"çWFFRƒĞ¢vÆö&Å÷7FW³ÒĞ Ğ¢–b66VÆW&F÷"æ—5öÖ–å÷&ö6W73 Ğ¢–bvÆö&Å÷7FWR&w2æ6†V6·ö–çF–æu÷7FW2ÓÒ Ğ¢2ö&Vf÷&Uò6f–ær7FFRÂ6†V6²–bF†—26fRv÷VÆB6WBW2÷fW"F†R6†V6·ö–çG5÷F÷FÅöÆ–Ö—F Ğ¢–b&w2æ6†V6·ö–çG5÷F÷FÅöÆ–Ö—B—2æ÷BæöæS Ğ¢6†V6·ö–çG2Ò÷2æÆ—7FF—"†&w2æ÷WGWEöF—"Ğ¢6†V6·ö–çG2Ò¶Bf÷"B–â6†V6·ö–çG2–bBç7F'G7v—F‚‚&6†V6·ö–çB"•ĞĞ¢6†V6·ö–çG2Ò6÷'FVB†6†V6·ö–çG2Â¶W“ÖÆÖ&Fƒ¢–çB‡‚ç7Æ—B‚"Ò"•³Ò’Ğ Ğ¢2&Vf÷&RvR6fRF†RæWr6†V6·ö–çBÂvRæVVBFò†fRBöÖ÷7Eò6†V6·ö–çG5÷F÷FÅöÆ–Ö—BÒ6†V6·ö–çG0Ğ¢–bÆVâ†6†V6·ö–çG2’ãÒ&w2æ6†V6·ö–çG5÷F÷FÅöÆ–Ö—C Ğ¢çVÕ÷Fõ÷&VÖ÷fRÒÆVâ†6†V6·ö–çG2’Ò&w2æ6†V6·ö–çG5÷F÷FÅöÆ–Ö—B²Ğ¢&VÖ÷f–æuö6†V6·ö–çG2Ò6†V6·ö–çG5³¦çVÕ÷Fõ÷&VÖ÷fUĞĞ Ğ¢ÆövvW"æ–æfò€Ğ¢b'¶ÆVâ†6†V6·ö–çG2—Ò6†V6·ö–çG2Ç&VG’W†—7BÂ&VÖ÷f–ær¶ÆVâ‡&VÖ÷f–æuö6†V6·ö–çG2—Ò6†V6·ö–çG2 Ğ¢Ğ¢ÆövvW"æ–æfò†b'&VÖ÷f–ær6†V6·ö–çG3¢²rÂræ¦ö–â‡&VÖ÷f–æuö6†V6·ö–çG2—Ò"Ğ Ğ¢f÷"&VÖ÷f–æuö6†V6·ö–çB–â&VÖ÷f–æuö6†V6·ö–çG3 Ğ¢&VÖ÷f–æuö6†V6·ö–çBÒ÷2çF‚æ¦ö–â†&w2æ÷WGWEöF—"Â&VÖ÷f–æuö6†V6·ö–çBĞ¢6‡WF–Âç&×G&VR‡&VÖ÷f–æuö6†V6·ö–çBĞ Ğ¢6fU÷F‚Ò÷2çF‚æ¦ö–â†&w2æ÷WGWEöF—"Âb&6†V6·ö–çB×¶vÆö&Å÷7FWÒ"Ğ¢66VÆW&F÷"ç6fU÷7FFR‡6fU÷F‚Ğ¢ÆövvW"æ–æfò†b%6fVB7FFRFò·6fU÷F‡Ò"Ğ Ğ¢Æöw2Ò²&Æ÷72#¢Æ÷72æFWF6‚‚’æ—FVÒ‚’Â&Ç"#¢Ç%÷66†VGVÆW"ævWEöÆ7EöÇ"‚•³×ĞĞ¢&öw&W75ö&"ç6WE÷÷7Ff—‚‚¢¦Æöw2Ğ¢66VÆW&F÷"æÆör†Æöw2Â7FWÖvÆö&Å÷7FWĞ Ğ¢–bvÆö&Å÷7FWãÒ&w2æÖ…÷G&–å÷7FW3 Ğ¢'&V°Ğ Ğ¢–b66VÆW&F÷"æ—5öÖ–å÷&ö6W73 Ğ¢–b&w2çfÆ–FF–öå÷&ö×B—2æ÷BæöæRæBWö6‚R&w2çfÆ–FF–öåöWö6‡2ÓÒ Ğ¢27&VFR—VÆ–æPĞ¢–bæ÷B&w2çG&–å÷FW‡EöVæ6öFW# Ğ¢FW‡EöVæ6öFW%ööæRÂFW‡EöVæ6öFW%÷GvòÒÆöE÷FW‡EöVæ6öFW'2‡FW‡EöVæ6öFW%ö6Ç5ööæRÂFW‡EöVæ6öFW%ö6Ç5÷GvòĞ¢FW‡EöVæ6öFW%ööæRçFò‡vV–v‡EöGG—RĞ¢FW‡EöVæ6öFW%÷GvòçFò‡vV–v‡EöGG—RĞ¢VÇ6S¢2WfVâv†VâG&–æ–ærF†RFW‡BVæ6öFW"vRw&RöæÇ’G&–æ–ærFW‡BVæ6öFW"öæPĞ¢FW‡EöVæ6öFW%÷GvòÒFW‡EöVæ6öFW%ö6Ç5÷Gvòæg&öÕ÷&WG&–æVB€Ğ¢&w2ç&WG&–æVEöÖöFVÅöæÖUö÷%÷F‚ÀĞ¢7V&föÆFW#Ò'FW‡EöVæ6öFW%ó""ÀĞ¢&Wf—6–öãÖ&w2ç&Wf—6–öâÀĞ¢f&–çCÖ&w2çf&–çBÀĞ¢Ğ¢—VÆ–æRÒfÇW…—VÆ–æRæg&öÕ÷&WG&–æVB€Ğ¢&w2ç&WG&–æVEöÖöFVÅöæÖUö÷%÷F‚ÀĞ¢fS×fRÀĞ¢FW‡EöVæ6öFW#Ö66VÆW&F÷"çVçw&öÖöFVÂ‡FW‡EöVæ6öFW%ööæR’ÀĞ¢FW‡EöVæ6öFW%ó#Ö66VÆW&F÷"çVçw&öÖöFVÂ‡FW‡EöVæ6öFW%÷Gvò’ÀĞ¢G&ç6f÷&ÖW#Ö66VÆW&F÷"çVçw&öÖöFVÂ‡G&ç6f÷&ÖW"’ÀĞ¢&Wf—6–öãÖ&w2ç&Wf—6–öâÀĞ¢f&–çCÖ&w2çf&–çBÀĞ¢F÷&6…öGG—S×vV–v‡EöGG—RÀĞ¢Ğ¢—VÆ–æUö&w2Ò²'&ö×B#¢&w2çfÆ–FF–öå÷&ö×GĞĞ¢–ÖvW2ÒÆöu÷fÆ–FF–öâ€Ğ¢—VÆ–æS×—VÆ–æRÀĞ¢&w3Ö&w2ÀĞ¢66VÆW&F÷#Ö66VÆW&F÷"ÀĞ¢—VÆ–æUö&w3×—VÆ–æUö&w2ÀĞ¢Wö6ƒÖWö6‚ÀĞ¢F÷&6…öGG—S×vV–v‡EöGG—RÀĞ¢Ğ¢–bæ÷B&w2çG&–å÷FW‡EöVæ6öFW# Ğ¢FVÂFW‡EöVæ6öFW%ööæRÂFW‡EöVæ6öFW%÷GvğĞ¢–bF÷&6‚æ7VFæ—5öf–Æ&ÆR‚“ Ğ¢F÷&6‚æ7VFæV×G•ö66†R‚Ğ¢VÆ–b—5÷F÷&6…öçUöf–Æ&ÆR‚“ Ğ¢F÷&6…öçRæçRæV×G•ö66†R‚Ğ¢v2æ6öÆÆV7B‚Ğ Ğ¢–ÖvW2ÒæöæPĞ¢FVÂ—VÆ–æPĞ Ğ¢26fRF†RÆ÷&Æ–W'0Ğ¢66VÆW&F÷"çv—Eöf÷%öWfW'–öæR‚Ğ¢–b66VÆW&F÷"æ—5öÖ–å÷&ö6W73 Ğ¢G&ç6f÷&ÖW"ÒVçw&öÖöFVÂ‡G&ç6f÷&ÖW"Ğ Ğ¢–b&w2çG&–å÷FW‡EöVæ6öFW# Ğ¢FW‡EöVæ6öFW%ööæRÒVçw&öÖöFVÂ‡FW‡EöVæ6öFW%ööæRĞ¢—VÆ–æRÒfÇW…—VÆ–æRæg&öÕ÷&WG&–æVB€Ğ¢&w2ç&WG&–æVEöÖöFVÅöæÖUö÷%÷F‚ÀĞ¢G&ç6f÷&ÖW#×G&ç6f÷&ÖW"ÀĞ¢FW‡EöVæ6öFW#×FW‡EöVæ6öFW%ööæRÀĞ¢Ğ¢VÇ6S Ğ¢—VÆ–æRÒfÇW…—VÆ–æRæg&öÕ÷&WG&–æVB†&w2ç&WG&–æVEöÖöFVÅöæÖUö÷%÷F‚ÂG&ç6f÷&ÖW#×G&ç6f÷&ÖW"Ğ Ğ¢26fRF†R—VÆ–æPĞ¢—VÆ–æRç6fU÷&WG&–æVB†&w2æ÷WGWEöF—"Ğ Ğ¢2f–æÂ–æfW&Væ6PĞ¢2ÆöB&Wf–÷W2—VÆ–æPĞ¢—VÆ–æRÒfÇW…—VÆ–æRæg&öÕ÷&WG&–æVB€Ğ¢&w2æ÷WGWEöF—"ÀĞ¢&Wf—6–öãÖ&w2ç&Wf—6–öâÀĞ¢f&–çCÖ&w2çf&–çBÀĞ¢F÷&6…öGG—S×vV–v‡EöGG—RÀĞ¢Ğ Ğ¢2'Vâ–æfW&Væ6PĞ¢–ÖvW2ÒµĞĞ¢–b&w2çfÆ–FF–öå÷&ö×BæB&w2æçVÕ÷fÆ–FF–öåö–ÖvW2â Ğ¢—VÆ–æUö&w2Ò²'&ö×B#¢&w2çfÆ–FF–öå÷&ö×GĞĞ¢–ÖvW2ÒÆöu÷fÆ–FF–öâ€Ğ¢—VÆ–æS×—VÆ–æRÀĞ¢&w3Ö&w2ÀĞ¢66VÆW&F÷#Ö66VÆW&F÷"ÀĞ¢—VÆ–æUö&w3×—VÆ–æUö&w2ÀĞ¢Wö6ƒÖWö6‚ÀĞ¢—5öf–æÅ÷fÆ–FF–öãÕG'VRÀĞ¢F÷&6…öGG—S×vV–v‡EöGG—RÀĞ¢Ğ Ğ¢–b&w2çW6…÷Fõö‡V# Ğ¢6fUöÖöFVÅö6&B€Ğ¢&Wõö–BÀĞ¢–ÖvW3Ö–ÖvW2ÀĞ¢&6UöÖöFVÃÖ&w2ç&WG&–æVEöÖöFVÅöæÖUö÷%÷F‚ÀĞ¢G&–å÷FW‡EöVæ6öFW#Ö&w2çG&–å÷FW‡EöVæ6öFW"ÀĞ¢–ç7Fæ6U÷&ö×CÖ&w2æ–ç7Fæ6U÷&ö×BÀĞ¢fÆ–FF–öå÷&ö×CÖ&w2çfÆ–FF–öå÷&ö×BÀĞ¢&WõöföÆFW#Ö&w2æ÷WGWEöF—"ÀĞ¢Ğ¢WÆöEöföÆFW"€Ğ¢&Wõö–C×&Wõö–BÀĞ¢föÆFW%÷FƒÖ&w2æ÷WGWEöF—"ÀĞ¢6öÖÖ—EöÖW76vSÒ$VæBöbG&–æ–ær"ÀĞ¢–væ÷&U÷GFW&ç3Õ²'7FWò¢"Â&Wö6…ò¢%ÒÀĞ¢Ğ Ğ¢–ÖvW2ÒæöæPĞ¢FVÂ—VÆ–æPĞ Ğ¢66VÆW&F÷"æVæE÷G&–æ–ær‚Ğ Ğ Ğ¦–bõöæÖUõòÓÒ%õöÖ–åõò# Ğ¢&w2Ò'6Uö&w2‚Ğ¢Ö–â†&w2Ğ 
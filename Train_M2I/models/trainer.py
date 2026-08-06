import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from peft import PeftModel
import os
from typing import Dict, Any, List, Optional
from .model_utils import apply_lora_to_model, count_trainable_parameters, freeze_model_components
import torch
from diffusers import ControlNetModel
from diffusers import StableDiffusionInpaintPipeline, StableDiffusionControlNetInpaintPipeline
from diffusers import ControlNetModel
from torch.amp import autocast, GradScaler
from tqdm.auto import tqdm
from diffusers import DDPMScheduler, LMSDiscreteScheduler
import torchvision.utils as vutils
from torchvision.utils import save_image
import numpy as np
from PIL import Image
from diffusers import ControlTextNetModel,CLIPTextControlNetConditioningEmbedding
from accelerate import Accelerator
from accelerate.utils import set_seed
from accelerate.logging import get_logger
from diffusers.image_processor import VaeImageProcessor
logger = get_logger(__name__)
# def loadControlNet(ControlNet_path="/home/user/checkpoints/ControlNet_V2_2024_01_16/controlnet", device="cuda"):
#     controlnet = ControlNetModel.from_pretrained(ControlNet_path).to(device)
#     return controlnet

# def loadPipeline(model_path="/home/user/models/Inpainting_12000/", controlnet=None, device="cuda"):
#     if controlnet is None:
#         pipe = StableDiffusionInpaintPipeline.from_pretrained(model_path, torch_dtype=torch.float32, use_safetensors=True)
#     else:
#         pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(model_path, controlnet=controlnet, torch_dtype=torch.float32,use_safetensors=True)
#     pipe.to(device)
#     return pipe


class RemoteSensingTrainer:
    def __init__(self, config: Dict[str, Any], accelerator: Accelerator):
        """
        åˆå§‹åŒ–è®­ç»ƒå™¨
        
        Args:
            config: å®Œæ•´é…ç½®å­—å…¸
        """
        self.config = config
        self.accelerator = accelerator
        self.device = self.accelerator.device
        self.noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
        self.batch_size = config.get('training.batch_size', 2)
        self.precision = config.get_precision_config()  # è·å–ç²¾åº¦é…ç½®
        self.model_path = config.get_base_model_path()  # ä½¿ç”¨ä¾¿æ·æ–¹æ³•è·å–æ¨¡å‹è·¯å¾„
        if os.path.exists(os.path.join(self.model_path, "scheduler")):
            self.noise_scheduler = DDPMScheduler.from_pretrained(os.path.join(self.model_path, "scheduler"))
        else:
            self.noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
        self.unet_path = config.get_unet_path()
        self.controltextnet_path = config.get_controltextnet_path()
        self.pipe = None
        self.controlnet = None
        self.unet = None
        self.vae = None
        self.text_encoder = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.param_tracker = {}  # å­˜å‚¨å‚æ•°å˜åŒ–
        self.current_step = 0    # å½“å‰æ­¥æ•°
        self.controlnet_path = config.get_controlnet_path()
        self.category_encoder = None
        self.device = self.accelerator.device
        self.torch_dtype = self._get_torch_dtype()
        self.controlnet_kind = config.get_controlnet_kind()
        if config.get('training.seed'):
            set_seed(config.get('training.seed'))
    def _get_torch_dtype(self):
        if self.precision.get('use_mixed_precision', False):
            self.torch_dtype = torch.float16
        elif self.precision.get('use_bf16', False):
            self.torch_dtype = torch.bfloat16
        else:
            self.torch_dtype = torch.float32
    def load_models(self,
                    conditioning_channels: int = 320,
                    cross_attention_dim: Optional[int] = None,
                    device: str = "cuda",
                    torch_dtype: torch.dtype = torch.float32):
        vae_path=os.path.join(self.model_path, "vae")
        text_encoder_path=os.path.join(self.model_path, "text_encoder")
        tokenizer_path=os.path.join(self.model_path, "tokenizer")
        unet_path=self.unet_path
        controltextnet_path= self.controltextnet_path
        controlnet_path = self.controlnet_path
        scheduler_path=os.path.join(self.model_path, "scheduler")
        feature_extractor_path=os.path.join(self.model_path, "feature_extractor")
        from diffusers import (
            AutoencoderKL, 
            UNet2DConditionModel, 
            ControlNetModel,
            DDIMScheduler,
            StableDiffusionControlNetInpaintPipeline
        )
        from transformers import CLIPTextModel, CLIPTokenizer,CLIPImageProcessor
        
        self.vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32,allow_pickle=True,use_safetensors=False)
        self.text_encoder = CLIPTextModel.from_pretrained(text_encoder_path, torch_dtype=torch.float32)
        self.tokenizer = CLIPTokenizer.from_pretrained(tokenizer_path)
        self.unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=torch.float32)
        # self.controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.float32)
        self.scheduler = DDIMScheduler.from_pretrained(scheduler_path)
        self.feature_extractor = CLIPImageProcessor.from_pretrained(feature_extractor_path)
        if cross_attention_dim is None:
            cross_attention_dim = self.text_encoder.config.hidden_size
        if self.controlnet_kind:
            print("ç°åœ¨åŸºäºcontroltextnetè¿›è¡Œè®­ç»ƒ")
            self.controlnet_text = ControlTextNetModel.from_pretrained(
                    controltextnet_path, 
                    torch_dtype=torch_dtype,
                    cross_attention_dim = cross_attention_dim
            )
        else:
            self.controlnet_text = ControlTextNetModel.from_pretrained_controlnet(
                pretrained_controlnet_path=controlnet_path,
                conditioning_channels=conditioning_channels,
                load_weights=True,  # åŠ è½½å…¼å®¹çš„é¢„è®­ç»ƒæƒé‡
                torch_dtype=torch_dtype,
                cross_attention_dim = cross_attention_dim
            )

        self.category_encoder = CLIPTextControlNetConditioningEmbedding(
            conditioning_embedding_channels=conditioning_channels,  # 320
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.mask_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor,
            do_normalize=True,
            do_binarize=True,
            do_convert_grayscale=True
        )
        print(f"VAE è·¯å¾„: {vae_path}")
        print(f"Text Encoder è·¯å¾„: {text_encoder_path}")
        print(f"Tokenizer è·¯å¾„: {tokenizer_path}")
        print(f"UNet è·¯å¾„: {unet_path}")
        print(f"ControlTextNet è·¯å¾„: {controltextnet_path}")
        print(f"Scheduler è·¯å¾„: {scheduler_path}")
        print(f"Feature Extractor è·¯å¾„: {feature_extractor_path}")
    # def load_models(self):
    #     """åŠ è½½åŸºç¡€æ¨¡å‹å¹¶åº”ç”¨ç²¾åº¦è®¾ç½®"""
    #     model_path = self.config.get_base_model_path()  # ä½¿ç”¨ä¾¿æ·æ–¹æ³•
    #     controlnet_path = self.config.get_controlnet_path()  # ä½¿ç”¨ä¾¿æ·æ–¹æ³•

    #     # æ ¹æ® precision é…ç½®é€‰æ‹©ç²¾åº¦ç±»å‹
    #     if self.precision.get("use_mixed_precision", False):
    #         self.torch_dtype = torch.float16
    #     elif self.precision.get("use_bf16", False):
    #         self.torch_dtype = torch.bfloat16
    #     else:
    #         self.torch_dtype = torch.float32

        # print(f"Loading models with dtype: {self.torch_dtype}")

        # # åŠ è½½ ControlNet
        # if controlnet_path and os.path.exists(controlnet_path):
        #     controlnet = ControlNetModel.from_pretrained(
        #         controlnet_path,
        #         use_safetensors=True,
        #         torch_dtype=self.torch_dtype
        #     )
        # else:
        #     controlnet = None
        #     print("ControlNet path not provided or does not exist. Skipping ControlNet.")

        # # åŠ è½½ Stable Diffusion Pipeline
        # pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        #     model_path,
        #     controlnet=controlnet,
        #     torch_dtype=self.torch_dtype,
        #     allow_pickle=True
        # ).to(self.device)

        # # å¯ç”¨ xFormersï¼ˆå¦‚æœå¯ç”¨ï¼‰
     
        # pipe.enable_xformers_memory_efficient_attention()

        # # æå– UNetã€VAEã€Text Encoder ç­‰ç»„ä»¶
        # self.pipe = pipe
        # self.controlnet = pipe.controlnet if controlnet is not None else None
        # self.unet = pipe.unet
        # self.vae = pipe.vae
        # self.text_encoder = pipe.text_encoder
        # self.tokenizer = pipe.tokenizer

        # print(f"Models loaded successfully with dtype: {self.torch_dtype}!")
        # return pipe, controlnet
     
    def setup_lora_training(self):
        """è®¾ç½®LoRAè®­ç»ƒ"""
        print("Setting up LoRA training...")
        
        # è·å–LoRAé…ç½®
        lora_config = self.config.get_lora_config()
        
        # åº”ç”¨LoRAåˆ°UNetå’ŒControlNet
        self.unet = apply_lora_to_model(self.unet, lora_config, "unet")
        if self.controlnet is not None:
            self.controlnet = apply_lora_to_model(self.controlnet, lora_config, "controlnet")
        freeze_model_components(self.vae, self.text_encoder)
        self.unet.train()
        if self.controlnet is not None:
            self.controlnet.train()
        
        unet_trainable = count_trainable_parameters(self.unet)
        controlnet_trainable = count_trainable_parameters(self.controlnet) if self.controlnet else 0
        # print(f"UNet trainable parameters: {unet_trainable:,}")
        # print(f"ControlNet trainable parameters: {controlnet_trainable:,}")
        # print("LoRA setup completed!")
        
    def setup_full_training(self):
        """è®¾ç½®å…¨é‡å¾®è°ƒè®­ç»ƒ"""
        print("Setting up full fine-tuning...")
        full_config = self.config.get_full_finetune_config()
        if full_config.get('train_unet', True):
            self.unet.train()
            print("UNet: Training enabled")
        else:
            self.unet.eval()
            for param in self.unet.parameters():
                param.requires_grad = False
            print("UNet: Frozen")
            
        if full_config.get('train_controlnet', True) and self.controlnet is not None:
            self.controlnet.train()
            print("ControlNet: Training enabled")
        elif self.controlnet is not None:
            self.controlnet.eval()
            for param in self.controlnet.parameters():
                param.requires_grad = False
            print("ControlNet: Frozen")
            
        if full_config.get('train_text_encoder', False):
            self.text_encoder.train()
            print("Text Encoder: Training enabled")
        else:
            self.text_encoder.eval()
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            print("Text Encoder: Frozen")    
        if full_config.get('train_vae', False):
            self.vae.train()
            print("VAE: Training enabled")
        else:
            self.vae.eval()
            for param in self.vae.parameters():
                param.requires_grad = False
            print("VAE: Frozen")
        if full_config.get('train_controlnet_text', True):
            self.controlnet_text.train()
            if full_config.get("Only_train_TextConditioningEmbedding",True):
               self.controlnet_text.freeze_pretrained_components()
               print("Only_train_TextConditioningEmbedding is True")
            elif full_config.get("Only_train_Cov",False):
                self.controlnet_text.freeze_clip_conditioning_embedding()
                print("Only_train_Cov is True")
            print("ControlTextNet: Training enabled")
        else:
            self.controlnet_text.eval()
            for param in self.controlnet_text.parameters():
                param.requires_grad = False
            print("Full fine-tuning setup completed!")
        print("Full fine-tuning setup completed!")
    
    def setup_lora(self):
        print("Setting up LoRA...")
        self.unet = apply_lora_to_model(self.unet, self.lora_config, "unet")
        self.controlnet = apply_lora_to_model(self.controlnet, self.lora_config, "controlnet")
        freeze_model_components(self.vae, self.text_encoder)
        self.unet.train()
        self.controlnet.train()
        
        # æ‰“å°å¯è®­ç»ƒå‚æ•°æ•°é‡
        unet_trainable = count_trainable_parameters(self.unet)
        controlnet_trainable = count_trainable_parameters(self.controlnet)
        
        print(f"UNet trainable parameters: {unet_trainable:,}")
        print(f"ControlNet trainable parameters: {controlnet_trainable:,}")
        print("LoRA setup completed!")
    
    def encode_prompt(self, prompts: List[str]):
        """ç¼–ç æ–‡æœ¬æç¤º"""
        text_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        ).to(self.accelerator.device)
        with torch.no_grad():
            text_embeddings = self.text_encoder(text_inputs.input_ids)[0]
        return text_embeddings

    def setup_optimizer_and_scheduler(self):
        """è®¾ç½®ä¼˜åŒ–å™¨å’Œå­¦ä¹ ç‡è°ƒåº¦å™¨"""
        training_config = self.config.get_training_config()
        
        if self.config.is_lora_training():
            # LoRAè®­ç»ƒä¼˜åŒ–å™¨
            trainable_params = list(self.unet.parameters())
            if self.controlnet is not None:
                trainable_params.extend(list(self.controlnet.parameters()))
                
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr=float(training_config.get('learning_rate', 5e-5)),  # è½¬æ¢ä¸ºfloat
                betas=(0.9, 0.999),
                weight_decay=float(training_config.get('weight_decay', 0.01)),  # è½¬æ¢ä¸ºfloat
                eps=1e-08
            )
        else:
            # å…¨é‡å¾®è°ƒä¼˜åŒ–å™¨
            full_config = self.config.get_full_finetune_config()
            param_groups = []
            
            # UNetå‚æ•°ç»„
            if full_config.get('train_unet', True):
                param_groups.append({
                    'params': self.unet.parameters(),
 ó­7¶‰Ëkºwµçv»¦'š.§¢º·îš¢‡–ò<ˆˆˆ4(€€€€€€€¥˜Í•±˜¹½¹™¥œ¹¥Í}±½É…}ÑÉ…¥¹¥¹œ ¤è4(€€€€€€€€€€€Í•±˜¹ÑÉ…¥¹}±½É„¡‘…Ñ…±½…‘•È¤4(€€€€€€€•±Í”è4(€€€€€€€€€€€Í•±˜¹ÑÉ…¥¹}™Õ±°¡‘…Ñ…±½…‘•È¤4(€€€€4(€€€‘•˜Í…Ù•}¡•­Á½¥¹Ğ¡Í•±˜°¡•­Á½¥¹Ñ}¹…µ”èÍÑÈ¤è4(€€€€€€€€ˆˆ‹’şw–¶cšš~—
äˆˆˆ4(€€€€€€€¡•­Á½¥¹Ñ}‘¥È€ôÍ•±˜¹½¹™¥œ¹•Ñ}¡•­Á½¥¹Ñ}‘¥È ¤4(€€€€€€€½Ì¹µ…­•‘¥ÉÌ¡¡•­Á½¥¹Ñ}‘¥È°•á¥ÍÑ}½¬õQÉÕ”¤4(€€€€€€€Í…Ù•}Á…Ñ €ô½Ì¹Á…Ñ ¹©½¥¸¡¡•­Á½¥¹Ñ}‘¥È°¡•­Á½¥¹Ñ}¹…µ”¤4(€€€€€€€€4(€€€€€€€ÁÉ¥¹Ğ¡˜‰M…Ù¥¹œ¡•­Á½¥¹ĞÑ¼íÍ…Ù•}Á…Ñ¡ô¸¸¸ˆ¤4(€€€€€€€€4(€€€€€€€‘•˜•Ñ}µ½‘•±}Ñ½}Í…Ù”¡µ½‘•°¤è4(€€€€€€€€€€€€ˆˆ‹¢:ß–>[¢š’şw–¶cjš¢‡–z/¾ò#–’BC–2¢¾ò$ˆˆˆ4(€€€€€€€€€€€É•ÑÕÉ¸•Ñ…ÑÑÈ¡µ½‘•°°€µ½‘Õ±”œ°µ½‘•°¤4(€€€€€€€€4(€€€€€€€¥˜Í•±˜¹½¹™¥œ¹¥Í}±½É…}ÑÉ…¥¹¥¹œ ¤è4(€€€€€€€€€€€€Œƒ’şw–¶a1½Išv¦44(€€€€€€€€€€€Õ¹•Ñ}Á…Ñ €ô˜‰íÍ…Ù•}Á…Ñ¡õ}Õ¹•Ñ}±½É„ˆ4(€€€€€€€€€€€•Ñ}µ½‘•±}Ñ½}Í…Ù”¡Í•±˜¹Õ¹•Ğ¤¹Í…Ù•}ÁÉ•ÑÉ…¥¹•¡Õ¹•Ñ}Á…Ñ ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€¥˜Í•±˜¹½¹ÑÉ½±¹•Ğ¥Ì¹½Ğ9½¹”è4(€€€€€€€€€€€€€€€½¹ÑÉ½±¹•Ñ}Á…Ñ €ô˜‰íÍ…Ù•}Á…Ñ¡õ}½¹ÑÉ½±¹•Ñ}±½É„ˆ4(€€€€€€€€€€€€€€€•Ñ}µ½‘•±}Ñ½}Í…Ù”¡Í•±˜¹½¹ÑÉ½±¹•Ğ¤¹Í…Ù•}ÁÉ•ÑÉ…¥¹•¡½¹ÑÉ½±¹•Ñ}Á…Ñ ¤4(€€€€€€€•±Í”è4(€€€€€€€€€€€€Œƒ’şw–¶c–£¦?š¢‡–z,4(€€€€€€€€€€€™Õ±±}½ÕÑÁÕÑ}½¹™¥œ€ôÍ•±˜¹½¹™¥œ¹•Ñ}™Õ±±}™¥¹•ÑÕ¹•}½ÕÑÁÕÑ}½¹™¥œ ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€¥˜™Õ±±}½ÕÑÁÕÑ}½¹™¥œ¹•Ğ Í…Ù•}™Õ±±}µ½‘•°œ°QÉÕ”¤è4(€€€€€€€€€€€€€€€€Œƒ’şw–¶c–º3šVÑÁ¥Á•±¥¹”€´ƒšÎ£š=Á¥Á—–>¿¢÷’æ¦r¢š–’B4(€€€€€€€€€€€€€€€Á¥Á•}Ñ½}Í…Ù”€ô•Ñ}µ½‘•±}Ñ½}Í…Ù”¡Í•±˜¹Á¥Á”¤¥˜¡…Í…ÑÑÈ¡Í•±˜¹Á¥Á”°€µ½‘Õ±”œ¤•±Í”Í•±˜¹Á¥Á”4(€€€€€€€€€€€€€€€Á¥Á•}Ñ½}Í…Ù”¹Í…Ù•}ÁÉ•ÑÉ…¥¹• 4(€€€€€€€€€€€€€€€€€€€Í…Ù•}Á…Ñ °4(€€€€€€€€€€€€€€€€€€€Í…™•}Í•É¥…±¥é…Ñ¥½¸õ™Õ±±}½ÕÑÁÕÑ}½¹™¥œ¹•Ğ Í…Ù•}Í…™•Ñ•¹Í½ÉÌœ°QÉÕ”¤4(€€€€€€€€€€€€€€€€¤4(€€€€€€€€€€€•±Í”è4(€€€€€€€€€€€€€€€™Õ±±}½¹™¥œ€ôÍ•±˜¹½¹™¥œ¹•Ñ}™Õ±±}™¥¹•ÑÕ¹•}½¹™¥œ ¤4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Õ¹•Ğœ°QÉÕ”¤è4(€€€€€€€€€€€€€€€€€€€Õ¹•Ñ}Á…Ñ €ô˜‰íÍ…Ù•}Á…Ñ¡õ}Õ¹•Ğˆ4(€€€€€€€€€€€€€€€€€€€•Ñ}µ½‘•±}Ñ½}Í…Ù”¡Í•±˜¹Õ¹•Ğ¤¹Í…Ù•}ÁÉ•ÑÉ…¥¹•¡Õ¹•Ñ}Á…Ñ ¤4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}½¹ÑÉ½±¹•Ğœ°QÉÕ”¤…¹Í•±˜¹½¹ÑÉ½±¹•Ğ¥Ì¹½Ğ9½¹”è4(€€€€€€€€€€€€€€€€€€€½¹ÑÉ½±¹•Ñ}Á…Ñ €ô˜‰íÍ…Ù•}Á…Ñ¡õ}½¹ÑÉ½±¹•Ğˆ4(€€€€€€€€€€€€€€€€€€€•Ñ}µ½‘•±}Ñ½}Í…Ù”¡Í•±˜¹½¹ÑÉ½±¹•Ğ¤¹Í…Ù•}ÁÉ•ÑÉ…¥¹•¡½¹ÑÉ½±¹•Ñ}Á…Ñ ¤4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Ñ•áÑ}•¹½‘•Èœ°…±Í”¤è4(€€€€€€€€€€€€€€€€€€€Ñ•áÑ}•¹½‘•É}Á…Ñ €ô˜‰íÍ…Ù•}Á…Ñ¡õ}Ñ•áÑ}•¹½‘•Èˆ4(€€€€€€€€€€€€€€€€€€€•Ñ}µ½‘•±}Ñ½}Í…Ù”¡Í•±˜¹Ñ•áÑ}•¹½‘•È¤¹Í…Ù•}ÁÉ•ÑÉ…¥¹•¡Ñ•áÑ}•¹½‘•É}Á…Ñ ¤4(4(€€€€€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}½¹ÑÉ½±¹•Ñ}Ñ•áĞœ°…±Í”¤…¹Í•±˜¹½¹ÑÉ½±¹•Ñ}Ñ•áĞ¥Ì¹½Ğ9½¹”è4(€€€€€€€€€€€€€€€€€€€½¹ÑÉ½±Ñ•áÑ¹•Ñ}Á…Ñ €ô˜‰íÍ…Ù•}Á…Ñ¡õ}½¹ÑÉ½±Ñ•áÑ¹•Ğˆ4(€€€€€€€€€€€€€€€€€€€•Ñ}µ½‘•±}Ñ½}Í…Ù”¡Í•±˜¹½¹ÑÉ½±¹•Ñ}Ñ•áĞ¤¹Í…Ù•}ÁÉ•ÑÉ…¥¹•¡½¹ÑÉ½±Ñ•áÑ¹•Ñ}Á…Ñ ¤4(€€€€€€€€€€€€€€€€€€€ÁÉ¥¹Ğ¡˜‹Šr½¹ÑÉ½±Q•áÑ9•Ğƒ–ŞË’şw–¶c–"Àí½¹ÑÉ½±Ñ•áÑ¹•Ñ}Á…Ñ¡ôˆ¤4(€€€€€€€€4(€€€€€€€ÁÉ¥¹Ğ¡˜‰¡•­Á½¥¹ĞÍ…Ù•„ˆ¤4(€€€€€€€€4(€€€‘•˜±½…‘}±½É…}İ•¥¡ÑÌ¡Í•±˜°Õ¹•Ñ}±½É…}Á…Ñ èÍÑÈ°½¹ÑÉ½±¹•Ñ}±½É…}Á…Ñ èÍÑÈ€ô9½¹”¤è4(€€€€€€€€ˆˆ‹–*ƒ¢öõ1½Išv¦4ˆˆˆ4(€€€€€€€ÁÉ¥¹Ğ ‰1½…‘¥¹œ1½Iİ•¥¡ÑÌ¸¸¸ˆ¤4(€€€€€€€€4(€€€€€€€Í•±˜¹Õ¹•Ğ€ôA•™Ñ5½‘•°¹™É½µ}ÁÉ•ÑÉ…¥¹•¡Í•±˜¹Õ¹•Ğ°Õ¹•Ñ}±½É…}Á…Ñ ¤4(€€€€€€€€4(€€€€€€€¥˜½¹ÑÉ½±¹•Ñ}±½É…}Á…Ñ …¹Í•±˜¹½¹ÑÉ½±¹•Ğ¥Ì¹½Ğ9½¹”è4(€€€€€€€€€€€Í•±˜¹½¹ÑÉ½±¹•Ğ€ôA•™Ñ5½‘•°¹™É½µ}ÁÉ•ÑÉ…¥¹•¡Í•±˜¹½¹ÑÉ½±¹•Ğ°½¹ÑÉ½±¹•Ñ}±½É…}Á…Ñ ¤4(€€€€€€€€4(€€€€€€€ÁÉ¥¹Ğ ‰1½Iİ•¥¡ÑÌ±½…‘•„ˆ¤4(€€€‘•˜Í…Ù•}‘•‰Õ}¥µ…•Ì¡Í•±˜°¥µ…•Ì°½¹ÑÉ½±}¥µ…•Ì°µ…Í­Ì°ÁÉ½µÁÑÌ°µ…Í­•‘}¥µ…”¤è4(€€€€€€€€ˆˆ‹’şw–¶c¢Â¢¾W–nû&ˆˆˆ4(€€€€€€€‘•‰Õ}‘¥È€ô€ˆ½¡½µ”½ÕÍ•È½-¹½İ¡…¹”½‘•‰Õ}¥µ…•Ìˆ4(€€€€€€€½Ì¹µ…­•‘¥ÉÌ¡‘•‰Õ}‘¥È°•á¥ÍÑ}½¬õQÉÕ”¤4(€€€€€€€€4(€€€€€€€‰…Ñ¡}¥‘à€ô€À4(€€€€€€€ÍÑ•À€ô•Ñ…ÑÑÈ¡Í•±˜°€ÕÉÉ•¹Ñ}ÍÑ•Àœ°€À¤4(€€€€€€€€4(€€€€€€€€ŒƒÂ~R4ƒ¢Â¢¾W’ş‡š¼4(€€€€€€€ÁÉ¥¹Ğ ‹Â~R4	U%9<èˆ¤4(€€€€€€€ÁÉ¥¹Ğ¡˜‰%µ…•ÌÉ…¹”èmí¥µ…•Ì¹µ¥¸ ¤è¸Í™ô°í¥µ…•Ì¹µ…à ¤è¸Í™õtˆ¤4(€€€€€€€ÁÉ¥¹Ğ¡˜‰5…Í­ÌÉ…¹”èmíµ…Í­Ì¹µ¥¸ ¤è¸Í™ô°íµ…Í­Ì¹µ…à ¤è¸Í™õtˆ¤4(€€€€€€€ÁÉ¥¹Ğ¡˜‰5…Í­•‘}¥µ…”É…¹”èmíµ…Í­•‘}¥µ…”¹µ¥¸ ¤è¸Í™ô°íµ…Í­•‘}¥µ…”¹µ…à ¤è¸Í™õtˆ¤4(€€€€€€€€4(€€€€€€€€Œƒšš~•µ…Í¯j–R¿’â–ğ4(€€€€€€€µ…Í­}Õ¹¥ÅÕ”€ôÑ½É ¹Õ¹¥ÅÕ”¡µ…Í­Ì¤4(€€€€€€€ÁÉ¥¹Ğ¡˜‰5…Í¬Õ¹¥ÅÕ”Ù…±Õ•Ìèíµ…Í­}Õ¹¥ÅÕ•ôˆ¤4(€€€€€€€€4(€€€€€€€‘•˜Ñ•¹Í½É}Ñ½}Á¥°¡Ñ•¹Í½È°¥Í}µ…Í­•õ…±Í”¤è4(€€€€€€€€€€€¥˜Ñ•¹Í½È¹‘¥´ ¤€ôô€Ğè4(€€€€€€€€€€€€€€€Ñ•¹Í½È€ôÑ•¹Í½Ém‰…Ñ¡}¥‘át4(€€€€€€€€€€€€4(€€€€€€€€€€€Ñ•¹Í½È€ôÑ•¹Í½È¹ÁÔ ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€€Œƒ–’Bµ…Í¬€£–6W¦k¦L¤4(€€€€€€€€€€€¥˜Ñ•¹Í½È¹Í¡…Á•lÁt€ôô€Äè4(€€€€€€€€€€€€€€€…ÉÉ…ä€ôÑ•¹Í½ÉlÁt¹¹ÕµÁä ¤4(€€€€€€€€€€€€€€€…ÉÉ…ä€ô€¡…ÉÉ…ä€¨€ÈÔÔ¤¹…ÍÑåÁ”¡¹À¹Õ¥¹Ğà¤4(€€€€€€€€€€€€€€€É•ÑÕÉ¸%µ…”¹™É½µ…ÉÉ…ä¡…ÉÉ…ä°µ½‘”ô0œ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€€Œƒ–’BI–nû–<4(€€€€€€€€€€€¥˜¥Í}µ…Í­•è4(€€€€€€€€€€€€€€€€Œƒ–¾ç’ê9µ…Í­•“–nû–?¾ò3’â7–k¢2–nÓ¢ö³š6‹¾ò3nÓš:•±…µÃ–"ÁlÀ°Åt4(€€€€€€€€€€€€€€€Ñ•¹Í½È€ôÑ½É ¹±…µÀ¡Ñ•¹Í½È°€´Ä°€Ä¤€€Œƒ’şwš2–:–/¢2–nĞ4(€€€€€€€€€€€€€€€€Œƒ–>«–¾ç¦v{¦nÛ¦£–"¢şo¢†3¢2–nÓ¢ö³š6ˆ4(€€€€€€€€€€€€€€€Ñ•¹Í½È€ô€¡Ñ•¹Í½È€¬€Ä¤€¼€È4(€€€€€€€€€€€•±Í”è4(€€€€€€€€€€€€€€€€Œƒ–¾ç’ê;šf»¦k–nû–<4(€€€€€€€€€€€€€€€Ñ•¹Í½È€ô€¡Ñ•¹Í½È€¬€Ä¤€¼€È4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€Ñ•¹Í½È€ôÑ½É ¹±…µÀ¡Ñ•¹Í½È°€À°€Ä¤4(€€€€€€€€€€€…ÉÉ…ä€ôÑ•¹Í½È¹Á•ÉµÕÑ” Ä°€È°€À¤¹¹ÕµÁä ¤4(€€€€€€€€€€€…ÉÉ…ä€ô€¡…ÉÉ…ä€¨€ÈÔÔ¤¹…ÍÑåÁ”¡¹À¹Õ¥¹Ğà¤4(€€€€€€€€€€€É•ÑÕÉ¸%µ…”¹™É½µ…ÉÉ…ä¡…ÉÉ…ä°µ½‘”ôIœ¤4(€€€€€€€€4(€€€€€€€ÑÉäè4(€€€€€€€€€€€€Œƒ’şw–¶c–no–òƒ–nû&4(€€€€€€€€€€€½É¥¥¹…±}¥µœ€ôÑ•¹Í½É}Ñ½}Á¥°¡¥µ…•Ì¤4(€€€€€€€€€€€½É¥¥¹…±}¥µœ¹Í…Ù”¡½Ì¹Á…Ñ ¹©½¥¸¡‘•‰Õ}‘¥È°˜‰ÍÑ•Á}íÍÑ•ÀèÀÑ‘õ}½É¥¥¹…°¹Á¹œˆ¤¤4(€€€€€€€€€€€€4(€€€€€€€€€€€½¹ÑÉ½±}¥µœ€ôÑ•¹Í½É}Ñ½}Á¥°¡½¹ÑÉ½±}¥µ…•Ì¤4(€€€€€€€€€€€½¹ÑÉ½±}¥µœ¹Í…Ù”¡½Ì¹Á…Ñ ¹©½¥¸¡‘•‰Õ}‘¥È°˜‰ÍÑ•Á}íÍÑ•ÀèÀÑ‘õ}½¹ÑÉ½°¹Á¹œˆ¤¤4(€€€€€€€€€€€€4(€€€€€€€€€€€µ…Í­}¥µœ€ôÑ•¹Í½É}Ñ½}Á¥°¡µ…Í­Ì¤4(€€€€€€€€€€€µ…Í­}¥µœ¹Í…Ù”¡½Ì¹Á…Ñ ¹©½¥¸¡‘•‰Õ}‘¥È°˜‰ÍÑ•Á}íÍÑ•ÀèÀÑ‘õ}µ…Í¬¹Á¹œˆ¤¤4(€€€€€€€€€€€€4(€€€€€€€€€€€µ…Í­•‘}¥µœ€ôÑ•¹Í½É}Ñ½}Á¥°¡µ…Í­•‘}¥µ…”°¥Í}µ…Í­•õQÉÕ”¤4(€€€€€€€€€€€µ…Í­•‘}¥µœ¹Í…Ù”¡½Ì¹Á…Ñ ¹©½¥¸¡‘•‰Õ}‘¥È°˜‰ÍÑ•Á}íÍÑ•ÀèÀÑ‘õ}µ…Í­•¹Á¹œˆ¤¤4(€€€€€€€€€€€€4(€€€€€€€€€€€ÁÉ¥¹Ğ¡˜‹Â~Jø•‰Õœ¥µ…•ÌÍ…Ù•Ñ¼í‘•‰Õ}‘¥Éôˆ¤4(€€€€€€€€€€€€4(€€€€€€€•á•ÁĞá•ÁÑ¥½¸…Ì”è4(€€€€€€€€€€€ÁÉ¥¹Ğ¡˜‹Šv0ÉÉ½ÈÍ…Ù¥¹œ‘•‰Õœ¥µ…•Ìèí•ôˆ¤4(€€€‘•˜}É•½É‘}¥¹¥Ñ¥…±}Á…É…µÌ¡Í•±˜¤è4(€€€€€€€€ˆˆ‹¢ºÃ–öW–"w–/–>šVÃ*Ûšˆˆˆ4(€€€€€€€ÁÉ¥¹Ğ ‹Â~NtI•½É‘¥¹œ¥¹¥Ñ¥…°Á…É…µ•Ñ•ÉÌ¸¸¸ˆ¤4(€€€€€€€€4(€€€€€€€¥˜Í•±˜¹½¹™¥œ¹¥Í}±½É…}ÑÉ…¥¹¥¹œ ¤è4(€€€€€€€€€€€€Œ1½I¢º·î–>«¢ºÃ–öU1½I–>šVÀ4(€€€€€€€€€€€™½È¹…µ”°Á…É…´¥¸Í•±˜¹Õ¹•Ğ¹¹…µ•‘}Á…É…µ•Ñ•ÉÌ ¤è4(€€€€€€€€€€€€€€€¥˜Á…É…´¹É•ÅÕ¥É•Í}É……¹€±½É„œ¥¸¹…µ”¹±½İ•È ¤è4(€€€€€€€€€€€€€€€€€€€Í•±˜¹Á…É…µ}ÑÉ…­•Ém˜‰Õ¹•Ğ¹í¹…µ•ô‰t€ôÁ…É…´¹‘…Ñ„¹±½¹” ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€¥˜Í•±˜¹½¹ÑÉ½±¹•Ğ¥Ì¹½Ğ9½¹”è4(€€€€€€€€€€€€€€€™½È¹…µ”°Á…É…´¥¸Í•±˜¹½¹ÑÉ½±¹•Ğ¹¹…µ•‘}Á…É…µ•Ñ•ÉÌ ¤è4(€€€€€€€€€€€€€€€€€€€¥˜Á…É…´¹É•ÅÕ¥É•Í}É……¹€±½É„œ¥¸¹…µ”¹±½İ•È ¤è4(€€€€€€€€€€€€€€€€€€€€€€€Í•±˜¹Á…É…µ}ÑÉ…­•Ém˜‰½¹ÑÉ½±¹•Ğ¹í¹…µ•ô‰t€ôÁ…É…´¹‘…Ñ„¹±½¹” ¤4(€€€€€€€•±Í”è4(€€€€€€€€€€€€Œƒ–£¦?¢º·î¢ºÃ–öW¦£–"–>šVÃ¾ò#¦ÿ–7¢ş–’k¾ò$4(€€€€€€€€€€€™Õ±±}½¹™¥œ€ôÍ•±˜¹½¹™¥œ¹•Ñ}™Õ±±}™¥¹•ÑÕ¹•}½¹™¥œ ¤4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Õ¹•Ğœ°QÉÕ”¤è4(€€€€€€€€€€€€€€€Õ¹•Ñ}Á…É…µÌ€ô±¥ÍĞ¡Í•±˜¹Õ¹•Ğ¹¹…µ•‘}Á…É…µ•Ñ•ÉÌ ¤¤4(€€€€€€€€€€€€€€€€Œƒš¾<ÔÃ’â«–>šVÃ¢ºÃ–öW’â’â«¾ò3¦ÿ–7¢ş–’h4(€€€€€€€€€€€€€€€™½È¤°€¡¹…µ”°Á…É…´¤¥¸•¹Õµ•É…Ñ”¡Õ¹•Ñ}Á…É…µÌ¤è4(€€€€€€€€€€€€€€€€€€€¥˜Á…É…´¹É•ÅÕ¥É•Í}É……¹¤€”€ÔÀ€ôô€Àè4(€€€€€€€€€€€€€€€€€€€€€€€Í•±˜¹Á…É…µ}ÑÉ…­•Ém˜‰Õ¹•Ğ¹í¹…µ•ô‰t€ôÁ…É…´¹‘…Ñ„¹±½¹” ¤4(€€€€€€€€4(€€€€€€€ÁÉ¥¹Ğ¡˜‹ŠrI•½É‘•í±•¸¡Í•±˜¹Á…É…µ}ÑÉ…­•È¥ôÁ…É…µ•Ñ•ÉÌ™½ÈÑÉ…­¥¹œˆ¤4(4(€€€‘•˜ÑÉ…­}Á…É…µ•Ñ•É}¡…¹•Ì¡Í•±˜°ÍÑ•Àè¥¹Ğ°±½•Èõ9½¹”¤è4(€€€€€€€€ˆˆ‹¢Ş¢â«–æÛ¢ºÃ–öW–>šVÃ–>c–2X€´ƒº–2[&#šr°ˆˆˆ4(€€€€€€€¥˜ÍÑ•À€ôô€Àè4(€€€€€€€€€€€Í•±˜¹}É•½É‘}¥¹¥Ñ¥…±}Á…É…µÌ ¤4(€€€€€€€€€€€¥˜±½•Èè4(€€€€€€€€€€€€€€€±½•È¹±½}¥¹™¼¡˜‰I•½É‘•í±•¸¡Í•±˜¹Á…É…µ}ÑÉ…­•È¥ô¥¹¥Ñ¥…°Á…É…µ•Ñ•ÉÌ™½ÈÑÉ…­¥¹œˆ¤4(€€€€€€€€€€€É•ÑÕÉ¸4(€€€€€€€€4(€€€€€€€ÕÉÉ•¹Ñ}Á…É…µÌ€ôíô4(€€€€€€€Á…É…µ}¡…¹•Ì€ôíô4(€€€€€€€€4(€€€€€€€€ŒƒšRÛ¦n–öO–&7–>šVÀ4(€€€€€€€¥˜Í•±˜¹½¹™¥œ¹¥Í}±½É…}ÑÉ…¥¹¥¹œ ¤è4(€€€€€€€€€€€€Œ1½I¢º·î–>«nGš:1½I–>šVÀ4(€€€€€€€€€€€™½È¹…µ”°Á…É…´¥¸Í•±˜¹Õ¹•Ğ¹¹…µ•‘}Á…É…µ•Ñ•ÉÌ ¤è4(€€€€€€€€€€€€€€€¥˜Á…É…´¹É•ÅÕ¥É•Í}É……¹€±½É„œ¥¸¹…µ”¹±½İ•È ¤è4(€€€€€€€€€€€€€€€€€€€ÕÉÉ•¹Ñ}Á…É…µÍm˜‰Õ¹•Ğ¹í¹…µ•ô‰t€ôÁ…É…´¹‘…Ñ„¹±½¹” ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€¥˜Í•±˜¹½¹ÑÉ½±¹•Ğ¥Ì¹½Ğ9½¹”è4(€€€€€€€€€€€€€€€™½È¹…µ”°Á…É…´¥¸Í•±˜¹½¹ÑÉ½±¹•Ğ¹¹…µ•‘}Á…É…µ•Ñ•ÉÌ ¤è4(€€€€€€€€€€€€€€€€€€€¥˜Á…É…´¹É•ÅÕ¥É•Í}É……¹€±½É„œ¥¸¹…µ”¹±½İ•È ¤è4(€€€€€€€€€€€€€€€€€€€€€€€ÕÉÉ•¹Ñ}Á…É…µÍm˜‰½¹ÑÉ½±¹•Ğ¹í¹…µ•ô‰t€ôÁ…É…´¹‘…Ñ„¹±½¹” ¤4(€€€€€€€•±Í”è4(€€€€€€€€€€€€Œƒ–£¦?¢º·înGš:Ÿ¦£–"–>šVÀ4(€€€€€€€€€€€ÑÉäè4(€€€€€€€€€€€€€€€™Õ±±}½¹™¥œ€ôÍ•±˜¹½¹™¥œ¹•Ñ}™Õ±±}™¥¹•ÑÕ¹•}½¹™¥œ ¤4(€€€€€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Õ¹•Ğœ°QÉÕ”¤è4(€€€€€€€€€€€€€€€€€€€Õ¹•Ñ}Á…É…µÌ€ô±¥ÍĞ¡Í•±˜¹Õ¹•Ğ¹¹…µ•‘}Á…É…µ•Ñ•ÉÌ ¤¤4(€€€€€€€€€€€€€€€€€€€™½È¤°€¡¹…µ”°Á…É…´¤¥¸•¹Õµ•É…Ñ”¡Õ¹•Ñ}Á…É…µÌ¤è4(€€€€€€€€€€€€€€€€€€€€€€€¥˜Á…É…´¹É•ÅÕ¥É•Í}É……¹¤€”€ÔÀ€ôô€Àè4(€€€€€€€€€€€€€€€€€€€€€€€€€€€ÕÉÉ•¹Ñ}Á…É…µÍm˜‰Õ¹•Ğ¹í¹…µ•ô‰t€ôÁ…É…´¹‘…Ñ„¹±½¹” ¤4(€€€€€€€€€€€•á•ÁĞè4(€€€€€€€€€€€€€€€€Œƒ–ššzsšÊ‡šr%™Õ±±}™¥¹•ÑÕ¹•}½¹™¥ŸšZçšÎW¾ò3–ÂÇnGš:Ÿš&šr'–>¿¢º·î–>šVÃj’â¦£–"4(€€€€€€€€€€€€€€€Õ¹•Ñ}Á…É…µÌ€ô±¥ÍĞ¡Í•±˜¹Õ¹•Ğ¹¹…µ•‘}Á…É…µ•Ñ•ÉÌ ¤¤4(€€€€€€€€€€€€€€€™½È¤°€¡¹…µ”°Á…É…´¤¥¸•¹Õµ•É…Ñ”¡Õ¹•Ñ}Á…É…µÌ¤è4(€€€€€€€€€€€€€€€€€€€¥˜Á…É…´¹É•ÅÕ¥É•Í}É……¹¤€”€ÄÀÀ€ôô€Àè€€ŒƒšnÓ¢Z?j¦š‚Ü4(€€€€€€€€€€€€€€€€€€€€€€€ÕÉÉ•¹Ñ}Á…É…µÍm˜‰Õ¹•Ğ¹í¹…µ•ô‰t€ôÁ…É…´¹‘…Ñ„¹±½¹” ¤4(€€€€€€€€4(€€€€€€€€Œƒ¢º‡º_–>šVÃ–>c–2X4(€€€€€€€™½ÈÁ…É…µ}¹…µ”°ÕÉÉ•¹Ñ}Ù…±Õ”¥¸ÕÉÉ•¹Ñ}Á…É…µÌ¹¥Ñ•µÌ ¤è4(€€€€€€€€€€€¥˜Á…É…µ}¹…µ”¥¸Í•±˜¹Á…É…µ}ÑÉ…­•Èè4(€€€€€€€€€€€€€€€½±‘}Ù…±Õ”€ôÍ•±˜¹Á…É…µ}ÑÉ…­•ÉmÁ…É…µ}¹…µ•t4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€€Œƒ¢º‡º]0Ë¢2šVÃ–>c–2X4(€€€€€€€€€€€€€€€Á…É…µ}‘¥™˜€ôÑ½É ¹¹½É´¡ÕÉÉ•¹Ñ}Ù…±Õ”€´½±‘}Ù…±Õ”¤¹¥Ñ•´ ¤4(€€€€€€€€€€€€€€€Á…É…µ}¹½É´€ôÑ½É ¹¹½É´¡ÕÉÉ•¹Ñ}Ù…±Õ”¤¹¥Ñ•´ ¤4(€€€€€€€€€€€€€€€É•±…Ñ¥Ù•}¡…¹”€ôÁ…É…µ}‘¥™˜€¼€¡Á…É…µ}¹½É´€¬€Å”´à¤4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€Á…É…µ}¡…¹•ÍmÁ…É…µ}¹…µ•t€ôì4(€€€€€€€€€€€€€€€€€€€€…‰Í}¡…¹”œèÁ…É…µ}‘¥™˜°4(€€€€€€€€€€€€€€€€€€€€É•±…Ñ¥Ù•}¡…¹”œèÉ•±…Ñ¥Ù•}¡…¹”°4(€€€€€€€€€€€€€€€€€€€€ÕÉÉ•¹Ñ}¹½É´œèÁ…É…µ}¹½É´4(€€€€€€€€€€€€€€€ô4(€€€€€€€€4(€€€€€€€€ŒƒšnÓšZÃ–>šVÃ¢Ş¢â«–f 4(€€€€€€€Í•±˜¹Á…É…µ}ÑÉ…­•È¹ÕÁ‘…Ñ”¡ÕÉÉ•¹Ñ}Á…É…µÌ¤4(€€€€€€€€4(€€€€€€€€Œƒ’öÿR¡±½•Ë¢ºÃ–öW¾ò#–ššzsš>C’úo¾ò$4(€€€€€€€¥˜±½•È…¹Á…É…µ}¡…¹•Ìè4(€€€€€€€€€€€ÑÉ…¥¹¥¹}µ½‘”€ô€‰1½Iˆ¥˜Í•±˜¹½¹™¥œ¹¥Í}±½É…}ÑÉ…¥¹¥¹œ ¤•±Í”€‰Õ±°ˆ4(€€€€€€€€€€€±½•È¹±½}Á…É…µ•Ñ•É}¡…¹•Ì¡ÍÑ•À°Á…É…µ}¡…¹•Ì°ÑÉ…¥¹¥¹}µ½‘”¤4(€€€€€€€€€€€€4(€€€€€€€€€€€€Œƒ¢ºÃ–öWšFc¢š’ş‡š¼4(€€€€€€€€€€€Ñ½Ñ…±}Á…É…µÌ€ôÍÕ´¡À¹¹Õµ•° ¤™½ÈÀ¥¸ÕÉÉ•¹Ñ}Á…É…µÌ¹Ù…±Õ•Ì ¤¤4(€€€€€€€€€€€¡…¹•‘}Á…É…µÌ€ô±•¸¡Á…É…µ}¡…¹•Ì¤4(€€€€€€€€€€€µ…á}¡…¹”€ôµ…à¡¡…¹•lÉ•±…Ñ¥Ù•}¡…¹”t™½È¡…¹”¥¸Á…É…µ}¡…¹•Ì¹Ù…±Õ•Ì ¤¤¥˜Á…É…µ}¡…¹•Ì•±Í”€À4(€€€€€€€€€€€€4(€€€€€€€€€€€±½•È¹±½}Á…É…µ•Ñ•É}ÍÕµµ…Éä¡ÍÑ•À°Ñ½Ñ…±}Á…É…µÌ°±•¸¡ÕÉÉ•¹Ñ}Á…É…µÌ¤°¡…¹•‘}Á…É…µÌ°µ…á}¡…¹”¤4(€€€€€€€€4(€€€€€€€€Œƒš:Ÿ–"Û–>Ã¢úO–ë¾ò#šbû’ë–>c–2[šr–’Ÿj–&4×’â«–>šVÃ¾ò$4(€€€€€€€¥˜Á…É…µ}¡…¹•Ìè4(€€€€€€€€€€€Í½ÉÑ•‘}¡…¹•Ì€ôÍ½ÉÑ•¡Á…É…µ}¡…¹•Ì¹¥Ñ•µÌ ¤°€4(€€€€€€€€€€€€€€€€€€€€€€€€€€€€€€€­•äõ±…µ‰‘„àèálÅulÉ•±…Ñ¥Ù•}¡…¹”t°€4(€€€€€€€€€€€€€€€€€€€€€€€€€€€€€€€É•Ù•ÉÍ”õQÉÕ”¥lèÕt4(€€€€€€€€€€€€4(€€€€€€€€€€€ÁÉ¥¹Ğ ˆôˆ€¨€ØÀ¤4(€€€€€€€€€€€ÁÉ¥¹Ğ¡˜‹Â~N(AI5QH!9L€´MÑ•ÀíÍÑ•Áôˆ¤4(€€€€€€€€€€€ÁÉ¥¹Ğ ˆôˆ€¨€ØÀ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€™½ÈÁ…É…µ}¹…µ”°¡…¹•}¥¹™¼¥¸Í½ÉÑ•‘}¡…¹•Ìè4(€€€€€€€€€€€€€€€€Œƒº–2[–>šVÃ–B7šbû’è4(€€€€€€€€€€€€€€€Í¡½ÉÑ}¹…µ”€ôÁ…É…µ}¹…µ”¹ÍÁ±¥Ğ œ¸œ¥l´Èét¥˜€œ¸œ¥¸Á…É…µ}¹…µ”•±Í”mÁ…É…µ}¹…µ•t4(€€€€€€€€€€€€€€€Í¡½ÉÑ}¹…µ”€ô€œ¸œ¹©½¥¸¡Í¡½ÉÑ}¹…µ”¤4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€ÁÉ¥¹Ğ¡˜‹Â~RíÍ¡½ÉÑ}¹…µ”èğÌÁôğ€ˆ4(€€€€€€€€€€€€€€€€€€€˜‰I•°èí¡…¹•}¥¹™½lÉ•±…Ñ¥Ù•}¡…¹”tè¸É•ôğ€ˆ4(€€€€€€€€€€€€€€€€€€€˜‰‰Ìèí¡…¹•}¥¹™½l…‰Í}¡…¹”tè¸É•ôğ€ˆ4(€€€€€€€€€€€€€€€€€€€˜‰9½É´èí¡…¹•}¥¹™½lÕÉÉ•¹Ñ}¹½É´tè¸É•ôˆ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€ÁÉ¥¹Ğ ˆôˆ€¨€ØÀ¤4(4(€€€‘•˜ÑÉ…¥¹}ÍÑ•Á}µ½‘¥™¥•‘}8¡Í•±˜¤è4(€€€€€€€€ˆˆ‹’ş»šRç–B;j¢º·îš¶—¦ª“¾ò3–2–B¯šVÃš6»¢2–nÓšš~”ˆˆˆ4(€€€€€€€€Œƒ¢:ß–>[¢úO–—šVÃš6¸4(€€€€€€€¥µ…•Ì€ôÍ•±˜¹‰…Ñ¡l‰¥µ…•Ì‰t¹Ñ¼¡Í•±˜¹‘•Ù¥”¤4(€€€€€€€½¹ÑÉ½±}¥µ…•Ì€ôÍ•±˜¹‰…Ñ¡l‰½¹ÑÉ½±}¥µ…•Ì‰t¹Ñ¼¡Í•±˜¹‘•Ù¥”¤4(€€€€€€€µ…Í­Ì€ôÍ•±˜¹‰…Ñ¡l‰µ…Í­Ì‰t¹Ñ¼¡Í•±˜¹‘•Ù¥”¤4(€€€€€€€ÁÉ½µÁÑÌ€ôÍ•±˜¹‰…Ñ¡l‰ÁÉ½µÁÑÌ‰t4(€€€€€€€Ñ•áÑ}•µ‰•‘‘¥¹Ì€ôÍ•±˜¹•¹½‘•}ÁÉ½µÁĞ¡ÁÉ½µÁÑÌ¤4(4(4(€€€‘•˜ÁÉ•Á…É•}™½É}ÑÉ…¥¹¥¹œ¡Í•±˜°‘…Ñ…±½…‘•È¤è4(€€€€€€€€ˆˆ‹’öÿR¡•±•É…Ñ½Ë––’¢º·îî’îØˆˆˆ4(€€€€€€€€4(€€€€€€€€Œƒ––’š¢‡–z/’òc–2[–f£¢Â–ê›–f£–J3šVÃš6»–*ƒ¢ö÷–f 4(€€€€€€€¥˜Í•±˜¹½¹™¥œ¹¥Í}±½É…}ÑÉ…¥¹¥¹œ ¤è4(€€€€€€€€€€€€Œ1½I¢º·îš¢‡–ò<4(€€€€€€€€€€€Í•±˜¹Õ¹•Ğ°Í•±˜¹½¹ÑÉ½±¹•Ğ°Í•±˜¹½ÁÑ¥µ¥é•È°Í•±˜¹Í¡•‘Õ±•È°‘…Ñ…±½…‘•È€ôÍ•±˜¹…•±•É…Ñ½È¹ÁÉ•Á…É” 4(€€€€€€€€€€€€€€€Í•±˜¹Õ¹•Ğ°Í•±˜¹½¹ÑÉ½±¹•Ğ°Í•±˜¹½ÁÑ¥µ¥é•È°Í•±˜¹Í¡•‘Õ±•È°‘…Ñ…±½…‘•È4(€€€€€€€€€€€€¤4(€€€€€€€€€€€€ŒY–J1Ñ•áÑ}•¹½‘•Ë’â7¦r¢ššŠ¿–ê›¾ò3’ö¦r¢š–r£š¶†»¢ºû–’’â(4(€€€€€€€€€€€Í•±˜¹Ù…”€ôÍ•±˜¹…•±•É…Ñ½È¹ÁÉ•Á…É”¡Í•±˜¹Ù…”¤4(€€€€€€€€€€€Í•±˜¹Ñ•áÑ}•¹½‘•È€ôÍ•±˜¹…•±•É…Ñ½È¹ÁÉ•Á…É”¡Í•±˜¹Ñ•áÑ}•¹½‘•È¤4(€€€€€€€•±Í”è4(€€€€€€€€€€€€Œƒ–£¦?–ú»¢Âš¢‡–ò<4(€€€€€€€€€€€™Õ±±}½¹™¥œ€ôÍ•±˜¹½¹™¥œ¹•Ñ}™Õ±±}™¥¹•ÑÕ¹•}½¹™¥œ ¤4(€€€€€€€€€€€µ½‘•±Í}Ñ½}ÁÉ•Á…É”€ômt4(€€€€€€€€€€€€4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Õ¹•Ğœ°QÉÕ”¤è4(€€€€€€€€€€€€€€€µ½‘•±Í}Ñ½}ÁÉ•Á…É”¹…ÁÁ•¹¡Í•±˜¹Õ¹•Ğ¤4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}½¹ÑÉ½±¹•Ğœ°QÉÕ”¤…¹Í•±˜¹½¹ÑÉ½±¹•Ğ¥Ì¹½Ğ9½¹”è4(€€€€€€€€€€€€€€€µ½‘•±Í}Ñ½}ÁÉ•Á…É”¹…ÁÁ•¹¡Í•±˜¹½¹ÑÉ½±¹•Ğ¤4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Ñ•áÑ}•¹½‘•Èœ°…±Í”¤è4(€€€€€€€€€€€€€€€µ½‘•±Í}Ñ½}ÁÉ•Á…É”¹…ÁÁ•¹¡Í•±˜¹Ñ•áÑ}•¹½‘•È¤4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Ù…”œ°…±Í”¤è4(€€€€€€€€€€€€€€€µ½‘•±Í}Ñ½}ÁÉ•Á…É”¹…ÁÁ•¹¡Í•±˜¹Ù…”¤4(€€€€€€€€€€€€4(€€€€€€€€€€€€Œƒ––’š&šr'î’îØ4(€€€€€€€€€€€ÁÉ•Á…É•€ôÍ•±˜¹…•±•É…Ñ½È¹ÁÉ•Á…É” 4(€€€€€€€€€€€€€€€€©µ½‘•±Í}Ñ½}ÁÉ•Á…É”°Í•±˜¹½ÁÑ¥µ¥é•È°Í•±˜¹Í¡•‘Õ±•È°‘…Ñ…±½…‘•È4(€€€€€€€€€€€€¤4(€€€€€€€€€€€€4(€€€€€€€€€€€€Œƒ¦7šZÃ–"¦7š¢‡–z,4(€€€€€€€€€€€µ½‘•±}¥‘à€ô€À4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Õ¹•Ğœ°QÉÕ”¤è4(€€€€€€€€€€€€€€€Í•±˜¹Õ¹•Ğ€ôÁÉ•Á…É•‘mµ½‘•±}¥‘át4(€€€€€€€€€€€€€€€µ½‘•±}¥‘à€¬ô€Ä4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}½¹ÑÉ½±¹•Ğœ°QÉÕ”¤…¹Í•±˜¹½¹ÑÉ½±¹•Ğ¥Ì¹½Ğ9½¹”è4(€€€€€€€€€€€€€€€Í•±˜¹½¹ÑÉ½±¹•Ğ€ôÁÉ•Á…É•‘mµ½‘•±}¥‘át4(€€€€€€€€€€€€€€€µ½‘•±}¥‘à€¬ô€Ä4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Ñ•áÑ}•¹½‘•Èœ°…±Í”¤è4(€€€€€€€€€€€€€€€Í•±˜¹Ñ•áÑ}•¹½‘•È€ôÁÉ•Á…É•‘mµ½‘•±}¥‘át4(€€€€€€€€€€€€€€€µ½‘•±}¥‘à€¬ô€Ä4(€€€€€€€€€€€¥˜™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Ù…”œ°…±Í”¤è4(€€€€€€€€€€€€€€€Í•±˜¹Ù…”€ôÁÉ•Á…É•‘mµ½‘•±}¥‘át4(€€€€€€€€€€€€€€€µ½‘•±}¥‘à€¬ô€Ä4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€Í•±˜¹½ÁÑ¥µ¥é•È€ôÁÉ•Á…É•‘mµ½‘•±}¥‘át4(€€€€€€€€€€€Í•±˜¹Í¡•‘Õ±•È€ôÁÉ•Á…É•‘mµ½‘•±}¥‘à€¬€Åt4(€€€€€€€€€€€‘…Ñ…±½…‘•È€ôÁÉ•Á…É•‘mµ½‘•±}¥‘à€¬€Ét4(€€€€€€€€€€€€4(€€€€€€€€€€€€Œƒ–¾ç’ê;’â7¢º·îjî’îÛ¾ò3’æ¢šï–*£–"Ãš¶†»¢ºû–’4(€€€€€€€€€€€¥˜¹½Ğ™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Ù…”œ°…±Í”¤è4(€€€€€€€€€€€€€€€Í•±˜¹Ù…”€ôÍ•±˜¹…•±•É…Ñ½È¹ÁÉ•Á…É”¡Í•±˜¹Ù…”¤4(€€€€€€€€€€€¥˜¹½Ğ™Õ±±}½¹™¥œ¹•Ğ ÑÉ…¥¹}Ñ•áÑ}•¹½‘•Èœ°…±Í”¤è4(€€€€€€€€€€€€€€€Í•±˜¹Ñ•áÑ}•¹½‘•È€ôÍ•±˜¹…•±•É…Ñ½È¹ÁÉ•Á…É”¡Í•±˜¹Ñ•áÑ}•¹½‘•È¤4(€€€€4(€€€€€€€€4(€€€€€€€É•ÑÕÉ¸‘…Ñ…±½…‘•È4(4(4(4(4(4(4(
import copy
import itertools
import json
import math
import os
import sys
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxTransformer2DModel,
    FluxFillPipeline,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from transformers import CLIPTokenizer, T5TokenizerFast, PretrainedConfig
import sys
import os

# å°† config ç›®å½•åŠ å…¥è·¯å¾„ï¼ˆä»…ç”¨äºŽæœ¬æ¨¡å—ï¼‰
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_config
from dataloader import create_dataloader
from tqdm.auto import tqdm


class TrainingConfig:
    """è®­ç»ƒé…ç½®ç±»ï¼Œç”¨äºŽå°è£…æ‰€æœ‰è®­ç»ƒå‚æ•°"""
    def __init__(self, config_dict):
        training_config = config_dict.get('t2l', {}).get('training', {})
        dataloader_config = config_dict.get('t2l', {}).get('dataloader', {})
        print("Loaded training configuration:", training_config)

        # === æ¨¡åž‹ç›¸å…³ ===
        self.pretrained_model_name_or_path = training_config.get('pretrained_model_name_or_path', 'AI-ModelScope/FLUX.1-Fill-dev')
        self.revision = training_config.get('revision', None)
        self.variant = training_config.get('variant', None)

        # === è¾“å‡ºè·¯å¾„ ===
        self.output_dir = training_config.get('output_dir', '/home/user/KnowChange/T2L_Model/checkpoint')
        self.logging_dir = training_config.get('logging_dir', '/home/user/KnowChange/T2L_Model/logs')

        # === è®­ç»ƒè¶…å‚æ•° ===
        self.num_epochs = self._convert_to_number(training_config.get('num_epochs', 100))
        self.learning_rate = self._convert_to_number(training_config.get('learning_rate', 1e-4))
        self.weight_decay = self._convert_to_number(training_config.get('weight_decay', 0.01))
        self.batch_size = self._convert_to_number(dataloader_config.get('batch_size', 8))
        self.gradient_accumulation_steps = self._convert_to_number(training_config.get('gradient_accumulation_steps', 1))
        self.max_grad_norm = self._convert_to_number(training_config.get('max_grad_norm', 1.0))

        # === ä¼˜åŒ–å™¨å’Œå­¦ä¹ çŽ‡è°ƒåº¦å™¨ ===
        self.optimizer_type = training_config.get('optimizer_type', 'adamw')
        self.lr_scheduler = training_config.get('lr_scheduler', 'cosine')
        self.lr_warmup_steps = self._convert_to_number(training_config.get('lr_warmup_steps', 500))
        self.lr_num_cycles = self._convert_to_number(training_config.get('lr_num_cycles', 1))

        # === æ··åˆç²¾åº¦è®­ç»ƒ ===
        self.mixed_precision = training_config.get('mixed_precision', 'fp16')
        self.lora_dropout = self._convert_to_number(training_config.get('lora_dropout', 0.0))

        # === LoRA é…ç½® ===
        self.rank = self._convert_to_number(training_config.get('rank', 4))
        self.lora_layers = training_config.get('lora_layers', None)
        self.train_text_encoder = training_config.get('train_text_encoder', False)
        self.lora_alpha = self._convert_to_number(training_config.get('lora_alpha', self.rank))

        # === å…¶ä»–è®­ç»ƒé…ç½® ===
        self.gradient_checkpointing = training_config.get('gradient_checkpointing', False)
        self.report_to = training_config.get('report_to', 'tensorboard')
        self.save_steps = self._convert_to_number(training_config.get('save_steps', 3000))
        self.validation_steps = self._convert_to_number(training_config.get('validation_steps', 1000))
        self.epoch_save_interval = self._convert_to_number(training_config.get('epoch_save_interval', 10))

        # === å›¾åƒå¤„ç† ===
        self.target_size = self._convert_to_number(training_config.get('target_size', 512))
        self.resize_mode = training_config.get('resize_mode', 'resize')

        # === Dataloader é…ç½® ===
        self.num_workers = self._convert_to_number(dataloader_config.get('num_workers', 4))
        self.pin_memory = dataloader_config.get('pin_memory', True)
        self.shuffle = dataloader_config.get('shuffle', True)

        # === æ•°æ®é›†é…ç½® ===
        self.use_openearthmap = dataloader_config.get('use_openearthmap', True)
        self.use_flair = dataloader_config.get('use_flair', True)
        self.use_vaihingen = dataloader_config.get('use_vaihingen', True)
        self.use_postdam = dataloader_config.get('use_postdam', True)
        self.use_gid = dataloader_config.get('use_gid', True)
        self.use_skysa = dataloader_config.get('use_skysa', False)
        self.skysa_jsonl_path = dataloader_config.get('skysa_jsonl_path', '')

        # === Mask é…ç½® ===
        self.enable_mask = dataloader_config.get('enable_mask', True)
        self.mask_ratio_range = dataloader_config.get('mask_ratio_range', [0.1, 0.5])
        self.mask_strategies = dataloader_config.get('mask_strategies', ['class', 'square', 'rectangle'])

        # === Flow Matching ç›¸å…³ ===
        self.weighting_scheme = "none"
        self.logit_mean = 0.0
        self.logit_std = 1.0
        self.mode_scale = 1.29
        self.guidance_scale = 3.5

        # === æ–‡æœ¬ç¼–ç å™¨é…ç½® ===
        self.max_sequence_length = 512
        self.lora_checkpoint_path = training_config.get('lora_checkpoint_path', None)


    def _convert_to_number(self, value):
        """å°†å€¼è½¬æ¢ä¸ºæ•°å­—ç±»åž‹ï¼Œå¦‚æžœæ˜¯å­—ç¬¦ä¸²åˆ™å°è¯•è½¬æ¢"""
        if isinstance(value, (int, float)):
            return value
        elif isinstance(value, str):
            try:
                # å°è¯•è½¬æ¢ä¸ºæµ®ç‚¹æ•°
                float_value = float(value)
                # å¦‚æžœæ˜¯æ•´æ•°å½¢å¼ï¼Œåˆ™è¿”å›žæ•´æ•°
                if float_value.is_integer():
                    return int(float_value)
                return float_value
            except ValueError:
                # å¦‚æžœè½¬æ¢å¤±è´¥ï¼Œè¿”å›žåŽŸå€¼
                return value
        else:
            return value
    
    def __repr__(self):
        config_str = "Training Configuration:\n" + "=" * 50 + "\n"
        for key, value in self.__dict__.items():
            config_str += f"{key}: {value}\n"
        config_str += "=" * 50
        return config_str


class FluxLoRATrainer:
    def __init__(self, config):
        self.args = TrainingConfig(config)
        print(self.args)

        self.vae: AutoencoderKL = None
        self.transformer: FluxTransformer2DModel = None
        self.text_encoder_one = None
        self.text_encoder_two = None
        self.tokenizer_one: CLIPTokenizer = None
        self.tokenizer_two: T5TokenizerFast = None
        self.noise_scheduler: FlowMatchEulerDiscreteScheduler = None
        self.noise_scheduler_copy: FlowMatchEulerDiscreteScheduler = None
        self.accelerator: Accelerator = None
        self.weight_dtype: torch.dtype = torch.float32
        self.optimizer = None
        self.lr_scheduler = None
        self.vae_shift: float = 0.0
        self.vae_scale: float = 1.0
        self.vae_block_out: list = []

        self._setup_accelerator()
        self._setup_dtype()
        self._load_models() 
        self._freeze_models()
        self._move_models_to_device()
        self._setup_lora()
        if self.args.lora_checkpoint_path:
            self._load_lora_checkpoint()
        self.noise_scheduler_copy = copy.deepcopy(self.noise_scheduler)
        self.vae_shift = self.vae.config.shift_factor
        self.vae_scale = self.vae.config.scaling_factor
        self.vae_block_out = self.vae.config.block_out_channels
    def _load_lora_checkpoint(self):
        """åŠ è½½ LoRA checkpoint"""
        checkpoint_path = self.args.lora_checkpoint_path
        
        if not os.path.exists(checkpoint_path):
            raise ValueError(f"LoRA checkpoint path does not exist: {checkpoint_path}")
        
        print(f"Loading LoRA checkpoint from: {checkpoint_path}")
        
        try:

            from diffusers.loaders import LoraLoaderMixin
            
            transformer_lora_path = os.path.join(checkpoint_path, "pytorch_lora_weights.safetensors")
            if os.path.exists(transformer_lora_path):
                print("Loading transformer LoRA weights...")
                # ç›´æŽ¥åŠ è½½åˆ° transformer
                LoraLoaderMixin.load_lora_into_transformer(
                    state_dict=LoraLoaderMixin.lora_state_dict(transformer_lora_path),
                    transformer=self.transformer
                )
            else:
                transformer_lora_path = os.path.join(checkpoint_path, "transformer")
                if os.path.exists(transformer_lora_path):
                    print("Loading transformer LoRA weights from transformer subfolder...")
                    self.transformer.load_adapter(checkpoint_path, subfolder="transformer")
            if self.args.train_text_encoder:
                text_encoder_lora_path = os.path.join(checkpoint_path, "text_encoder")
                if os.path.exists(text_encoder_lora_path):
                    print("Loading text encoder LoRA weights...")
                    self.text_encoder_one.load_adapter(checkpoint_path, subfolder="text_encoder")
                else:
                    print("Warning: text_encoder training is enabled but no text_encoder LoRA weights found in checkpoint")
            metadata_path = os.path.join(checkpoint_path, "metadata.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                print(f"Loaded checkpoint metadata: {metadata}")
                # å¯ä»¥ä»Žè¿™é‡ŒèŽ·å–ä¹‹å‰çš„è®­ç»ƒæ­¥æ•°ç­‰ä¿¡æ¯
                self.checkpoint_step = metadata.get("step", 0)
                self.checkpoint_epoch = metadata.get("epoch", 0)
            else:
                self.checkpoint_step = 0
                self.checkpoint_epoch = 0
            print("LoRA checkpoint loaded successfully!")
            
        except Exception as e:
            print(f"Error loading LoRA checkpoint: {e}")
            print("Continuing with fresh LoRA initialization...")
            self.checkpoint_step = 0
            self.checkpoint_epoch = 0
    def _config_to_dict(self, config_obj):
        if hasattr(config_obj, 'to_dict') and callable(getattr(config_obj, 'to_dict')):
            return config_obj.to_dict()
        config_dict = {}
        if hasattr(config_obj, 't2l'):
            config_dict['t2l'] = {}
            if hasattr(config_obj.t2l, 'dataloader'):
                config_dict['t2l']['dataloader'] = self._extract_attributes(config_obj.t2l.dataloader)
            if hasattr(config_obj.t2l, 'training'):
                config_dict['t2l']['training'] = self._extract_attributes(config_obj.t2l.training)
        else:
            config_dict = self._extract_attributes(config_obj)
        return config_dict
    
    def _extract_attributes(self, obj):
        result = {}
        for key, value in obj.__dict__.items():
            if key.startswith('_'):
                continue
            if hasattr(value, '__dict__') and not isinstance(value, (str, int, float, bool, list, dict, tuple)):
                result[key] = self._extract_attributes(value)
            else:
                result[key] = value
        return result

    def _setup_accelerator(self):
        accelerator_project_config = ProjectConfiguration(project_dir=self.args.output_dir, logging_dir=self.args.logging_dir)
        kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            mixed_precision=self.args.mixed_precision,
            log_with=self.args.report_to,
            project_config=accelerator_project_config,
            kwargs_handlers=[kwargs],
        )
        # if self.accelerator.is_main_process:
        #     self.accelerator.init_trackers(project_name="flux-lora-training", config=vars(self.args))
    
    def _setup_dtype(self):
        if self.accelerator.mixed_precision == "fp16":
            self.weight_dtype = torch.float16
        elif self.accelerator.mixed_precision == "bf16":
            self.weight_dtype = torch.bfloat16
        else:
            self.weight_dtype = torch.float32
        print(f"Using weight dtype: {self.weight_dtype}")

    def _load_models(self):
        model_id = self.args.pretrained_model_name_or_path
        revision = self.args.revision
        variant = self.args.variant
        local_cache_path = "/home/user/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev"
        if os.path.isdir(local_cache_path):
            model_base = local_cache_path
            print(f"Found local cache. Using model path: {model_base}")
        else:
            model_base = model_id
            print(f"Local cache not found. Loading models from: {model_base}")
        print("Loading VAE...")
        self.vae = AutoencoderKL.from_pretrained(model_base, subfolder="vae", revision=revision, variant=variant)
        print("Loading Transformer...")
        self.transformer = FluxTransformer2DModel.from_pretrained(model_base, subfolder="transformer", revision=revision, variant=variant)
        print("Loading Scheduler...")
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_base, subfolder="scheduler")
        print("Loading Tokenizers...")
        self.tokenizer_one = CLIPTokenizer.from_pretrained(model_base, subfolder="tokenizer")
        self.tokenizer_two = T5TokenizerFast.from_pretrained(model_base, subfolder="tokenizer_2")
        print("Loading Text Encoders...")
        text_encoder_cls_one = self._import_model_class(model_base, revision, "text_encoder")
        text_encoder_cls_two = self._import_model_class(model_base, revision, "text_encoder_2")
        self.text_encoder_one = text_encoder_cls_one.from_pretrained(model_base, subfolder="text_encoder", revision=revision, variant=variant)
        self.text_encoder_two = text_encoder_cls_two.from_pretrained(model_base, subfolder="text_encoder_2", revision=revision, variant=variant)
        print("All models loaded successfully!")

    def _import_model_class(self, model_id, revision, subfolder):
        config = PretrainedConfig.from_pretrained(model_id, subfolder=subfolder, revision=revision)
        arch = config.architectures[0]
        if arch == "CLIPTextModel":
   ç^»¶‰žËkºwµçAµ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ4(€€€€ŒÍÑ…Ñ¥µ•Ñ¡½4(€€€€Œ‘•˜}ÁÉ•Á…É•}±…Ñ•¹Ñ}¥µ…•}¥‘Ì¡‰…Ñ¡}Í¥é”°¡•¥¡Ð°Ý¥‘Ñ °‘•Ù¥”°‘ÑåÁ”¤è4(€€€€Œ€€€€¥µ…•}¥‘Ì€ôÑ½É ¹é•É½Ì¡‰…Ñ¡}Í¥é”°¡•¥¡Ð°Ý¥‘Ñ °€Ì°‘•Ù¥”õ‘•Ù¥”°‘ÑåÁ”õ‘ÑåÁ”¤4(€€€€Œ€€€€¥µ…•}¥‘Ílè°€è°€è°€Át€ô¡•¥¡Ð€¨€à4(€€€€Œ€€€€¥µ…•}¥‘Ílè°€è°€è°€Åt€ôÝ¥‘Ñ €¨€à4(€€€€Œ€€€€É•ÑÕÉ¸¥µ…•}¥‘Ì4(4(€€€€ŒÍÑ…Ñ¥µ•Ñ¡½4(€€€€Œ‘•˜}Á…­}±…Ñ•¹ÑÌ¡±…Ñ•¹ÑÌ°‰…Ñ¡}Í¥é”°¹Õµ}¡…¹¹•±Ì°¡•¥¡Ð°Ý¥‘Ñ ¤è4(€€€€Œ€€€€±…Ñ•¹ÑÌ€ô±…Ñ•¹ÑÌ¹Ù¥•Ü¡‰…Ñ¡}Í¥é”°¹Õµ}¡…¹¹•±Ì°¡•¥¡Ð€¼¼€È°€È°Ý¥‘Ñ €¼¼€È°€È¤4(€€€€Œ€€€€±…Ñ•¹ÑÌ€ô±…Ñ•¹ÑÌ¹Á•ÉµÕÑ” À°€È°€Ð°€Ä°€Ì°€Ô¤4(€€€€Œ€€€€±…Ñ•¹ÑÌ€ô±…Ñ•¹ÑÌ¹É•Í¡…Á”¡‰…Ñ¡}Í¥é”°€¡¡•¥¡Ð€¼¼€È¤€¨€¡Ý¥‘Ñ €¼¼€È¤°¹Õµ}¡…¹¹•±Ì€¨€Ð¤4(€€€€Œ€€€€É•ÑÕÉ¸±…Ñ•¹ÑÌ4(4(€€€€ŒÍÑ…Ñ¥µ•Ñ¡½4(€€€€Œ‘•˜}Õ¹Á…­}±…Ñ•¹ÑÌ¡±…Ñ•¹ÑÌ°¡•¥¡Ð°Ý¥‘Ñ °Ù…•}Í…±•}™…Ñ½È¤è4(€€€€Œ€€€€‰…Ñ¡}Í¥é”°|°¡…¹¹•±Ì€ô±…Ñ•¹ÑÌ¹Í¡…Á”4(€€€€Œ€€€€¡•¥¡Ð€ô¡•¥¡Ð€¼¼Ù…•}Í…±•}™…Ñ½È4(€€€€Œ€€€€Ý¥‘Ñ €ôÝ¥‘Ñ €¼¼Ù…•}Í…±•}™…Ñ½È4(€€€€Œ€€€€¹Õµ}¡…¹¹•±Ì€ô¡…¹¹•±Ì€¼¼€Ð4(€€€€Œ€€€€±…Ñ•¹ÑÌ€ô±…Ñ•¹ÑÌ¹Ù¥•Ü¡‰…Ñ¡}Í¥é”°¡•¥¡Ð°Ý¥‘Ñ °¹Õµ}¡…¹¹•±Ì°€È°€È¤4(€€€€Œ€€€€±…Ñ•¹ÑÌ€ô±…Ñ•¹ÑÌ¹Á•ÉµÕÑ” À°€Ì°€Ä°€Ð°€È°€Ô¤4(€€€€Œ€€€€±…Ñ•¹ÑÌ€ô±…Ñ•¹ÑÌ¹É•Í¡…Á”¡‰…Ñ¡}Í¥é”°¹Õµ}¡…¹¹•±Ì°¡•¥¡Ð€¨€È°Ý¥‘Ñ €¨€È¤4(€€€€Œ€€€€É•ÑÕÉ¸±…Ñ•¹ÑÌ4(4(€€€‘•˜¥¹ÍÁ•Ñ}‰…Ñ¡}Í¡…Á•Ì¡Í•±˜°‰…Ñ °Ñ¥Ñ±”ô‰%¹ÍÁ•Ñ¥¹œ	…Ñ ˆ¤è4(€€€€€€€€ˆˆˆ4(€€€€€€€ƒšŽš~—–æÛš&O–6Ãš&çš²‡’â·š&šr'¦†çžj–ö‹ž*Û–J3žÆï–z/Ž4(€€€€€€€€ˆˆˆ4(€€€€€€€ÁÉ¥¹Ð¡˜‰q¹ìœôœ¨ÈÕôíÑ¥Ñ±•ôìœôœ¨ÈÕôˆ¤4(€€€€€€€™½È­•ä°Ù…±Õ”¥¸‰…Ñ ¹¥Ñ•µÌ ¤è4(€€€€€€€€€€€¥˜¥Í¥¹ÍÑ…¹”¡Ù…±Õ”°Ñ½É ¹Q•¹Í½È¤è4(€€€€€€€€€€€€€€€ÁÉ¥¹Ð¡˜ˆ€€´-•äè€í­•åôœ°M¡…Á”èíÙ…±Õ”¹Í¡…Á•ô°ÑåÁ”èíÙ…±Õ”¹‘ÑåÁ•ô°•Ù¥”èíÙ…±Õ”¹‘•Ù¥•ôˆ¤4(€€€€€€€€€€€•±¥˜¥Í¥¹ÍÑ…¹”¡Ù…±Õ”°±¥ÍÐ¤è4(€€€€€€€€€€€€€€€ÁÉ¥¹Ð¡˜ˆ€€´-•äè€í­•åôœ°QåÁ”è±¥ÍÐ°1•¹Ñ èí±•¸¡Ù…±Õ”¥ôˆ¤4(€€€€€€€€€€€€€€€¥˜±•¸¡Ù…±Õ”¤€ø€Àè4(€€€€€€€€€€€€€€€€€€€ÁÉ¥¹Ð¡˜ˆ€€€€´á…µÁ±”¥Ñ•´ÑåÁ”èíÑåÁ”¡Ù…±Õ•lÁt¥ôˆ¤4(€€€€€€€€€€€€€€€€€€€ÁÉ¥¹Ð¡˜ˆ€€€€´á…µÁ±”¥Ñ•´Ù…±Õ”è€íÍÑÈ¡Ù…±Õ•lÁt¥lèÄÀÁuô¸¸¸œˆ¤4(€€€€€€€€€€€•±Í”è4(€€€€€€€€€€€€€€€ÁÉ¥¹Ð¡˜ˆ€€´-•äè€í­•åôœ°QåÁ”èíÑåÁ”¡Ù…±Õ”¥ôˆ¤4(€€€€€€€ÁÉ¥¹Ð ˆôˆ¨ ÔÈ€¬±•¸¡Ñ¥Ñ±”¤¤€¬€‰q¸ˆ¤4(4(€€€‘•˜}ÁÉ•ÁÉ½•ÍÍ}‰…Ñ ¡Í•±˜°‰…Ñ ¤è4(€€€€€€€€ˆˆˆ4(€€€€€€€ƒ–r£¢þo–•ÑÉ…¥¹}ÍÑ•Ã’æ/–&7¾ò3¦Š–’žBš&çš²‡šVÃš6»’î—ž†»’þwš¶ž†»žj–òƒ¦?–ö‹ž*Û–J3šVÃš6»žÆï–z/Ž4(€€€€€€€ƒš¶“–÷šVÃšb¿–—–Ž»žj¾òk–º’òkšŽš~—žîÓ–ê›¾ò3–>«–r£¦r¢šš^ÛšÞï–*ƒ¦k¦OžîÓ–ê›Ž4(€€€€€€€€ˆˆˆ4(€€€€€€€€Œƒ¢þg’â«–÷šVÃž:Ã–r£–>«–’žBµ…Í¯¾ò3–nƒ’âèÍ•µ…¹Ñ¥}µ…Àƒžj–’žB¦ï¢úG–ÞËžî?žžï–"ÀÑÉ…¥¹}ÍÑ•Àƒ’â´4(€€€€€€€­•åÍ}Ñ½}ÁÉ½•ÍÌ€ôlµ…Í¬t4(€€€€€€€™½È­•ä¥¸­•åÍ}Ñ½}ÁÉ½•ÍÌè4(€€€€€€€€€€€¥˜­•ä¹½Ð¥¸‰…Ñ ½È¹½Ð¥Í¥¹ÍÑ…¹”¡‰…Ñ¡m­•åt°Ñ½É ¹Q•¹Í½È¤è4(€€€€€€€€€€€€€€€É…¥Í”Y…±Õ•ÉÉ½È¡˜‰	…Ñ ¥Ìµ¥ÍÍ¥¹œÉ•ÅÕ¥É•Ñ•¹Í½È­•ä€í­•åôœ½ÈÑ¡”Ù…±Õ”¥Ì¹½Ð„Ñ•¹Í½È¸ˆ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€Ñ•¹Í½È€ô‰…Ñ¡m­•åt4(€€€€€€€€€€€€4(€€€€€€€€€€€¥˜Ñ•¹Í½È¹¹‘¥´€ôô€Ìè4(€€€€€€€€€€€€€€€Ñ•¹Í½È€ôÑ•¹Í½È¹Õ¹ÍÅÕ••é” Ä¤4(€€€€€€€€€€€•±¥˜Ñ•¹Í½È¹¹‘¥´€„ô€Ðè4(€€€€€€€€€€€€€€€É…¥Í”Y…±Õ•ÉÉ½È 4(€€€€€€€€€€€€€€€€€€€˜‰Q•¹Í½È€í­•åôœ¡…Ì…¸Õ¹ÍÕÁÁ½ÉÑ•¹Õµ‰•È½˜‘¥µ•¹Í¥½¹ÌèíÑ•¹Í½È¹¹‘¥µô¸€ˆ4(€€€€€€€€€€€€€€€€€€€˜‰áÁ•Ñ•€Ì€¡° °\¤½È€Ð€¡°° °\¤¸ˆ4(€€€€€€€€€€€€€€€€¤4(€€€€€€€€€€€€4(€€€€€€€€€€€€Œƒž†»’þwšVÃš6»žÆï–z/š¶ž†¸€£–¾ç’ê9µ…Í¯¾ò3¦k–âãšb½™±½…ÓžÆï–z/’î—’úÿ¢þo¢†3’æcšÎWšN7’öp¤4(€€€€€€€€€€€Ñ•¹Í½È€ôÑ•¹Í½È¹Ñ¼¡‘•Ù¥”õÍ•±˜¹…•±•É…Ñ½È¹‘•Ù¥”°‘ÑåÁ”õÍ•±˜¹Ù…”¹‘ÑåÁ”¤4(€€€€€€€€€€€€4(€€€€€€€€€€€‰…Ñ¡m­•åt€ôÑ•¹Í½È4(€€€€€€€€€€€€4(€€€€€€€É•ÑÕÉ¸‰…Ñ 4(4(€€€‘•˜ÑÉ…¥¹}ÍÑ•À¡Í•±˜°‰…Ñ ¤è4(€€€€€€€€ˆˆ‹š&Ÿ¢†3–6Wš¶—¢º·žîˆˆˆ4(€€€€€€€µ½‘•±Í}Ñ½}…ÕµÕ±…Ñ”€ômÍ•±˜¹ÑÉ…¹Í™½Éµ•Ét4(€€€€€€€¥˜Í•±˜¹…ÉÌ¹ÑÉ…¥¹}Ñ•áÑ}•¹½‘•Èè4(€€€€€€€€€€€µ½‘•±Í}Ñ½}…ÕµÕ±…Ñ”¹…ÁÁ•¹¡Í•±˜¹Ñ•áÑ}•¹½‘•É}½¹”¤4(4(€€€€€€€Ý¥Ñ Í•±˜¹…•±•É…Ñ½È¹…ÕµÕ±…Ñ”¡µ½‘•±Í}Ñ½}…ÕµÕ±…Ñ”¤è4(€€€€€€€€€€€€Œ€Ä¸ƒ––’šZšr³–Ö3–”€£’öÿžR£’â7–B3žjÁÉ½µÁÐ¤4(€€€€€€€€€€€±¥Á}ÁÉ½µÁÑÌ€ô‰…Ñ¡l…‘‘}±…ÍÍ•Í}ÁÉ½µÁÐt4(€€€€€€€€€€€ÐÕ}ÁÉ½µÁÑÌ€ô‰…Ñ¡l½±½É}ÁÉ½µÁÐt4(€€€€€€€€€€€€4(€€€€€€€€€€€ÁÉ½µÁÑ}•µ‰•‘Ì°Á½½±•‘}ÁÉ½µÁÑ}•µ‰•‘Ì°Ñ•áÑ}¥‘Ì€ôÍ•±˜¹•¹½‘•}ÁÉ½µÁÑÌ 4(€€€€€€€€€€€€€€€Ñ•áÑ}•¹½‘•ÉÌõmÍ•±˜¹Ñ•áÑ}•¹½‘•É}½¹”°Í•±˜¹Ñ•áÑ}•¹½‘•É}ÑÝ½t°4(€€€€€€€€€€€€€€€Ñ½­•¹¥é•ÉÌõmÍ•±˜¹Ñ½­•¹¥é•É}½¹”°Í•±˜¹Ñ½­•¹¥é•É}ÑÝ½t°4(€€€€€€€€€€€€€€€±¥Á}ÁÉ½µÁÐõ±¥Á}ÁÉ½µÁÑÌ°4(€€€€€€€€€€€€€€€ÐÕ}ÁÉ½µÁÐõÐÕ}ÁÉ½µÁÑÌ°4(€€€€€€€€€€€€€€€µ…á}Í•ÅÕ•¹•}±•¹Ñ õÍ•±˜¹…ÉÌ¹µ…á}Í•ÅÕ•¹•}±•¹Ñ °4(€€€€€€€€€€€€€€€‘•Ù¥”õÍ•±˜¹…•±•É…Ñ½È¹‘•Ù¥”4(€€€€€€€€€€€€¤4(4(€€€€€€€€€€€€Œ€È¸ƒ––’–nû–<1…Ñ•¹ÑÌ4(€€€€€€€€€€€Ý¥Ñ Ñ½É ¹¹½}É… ¤è4(€€€€€€€€€€€€€€€€Œƒ’öÿžR €½±½É•‘}Í•µ…¹Ñ¥}µ…Àœƒ¢3’â7šb¼€Í•µ…¹Ñ¥}µ…Àœ4(€€€€€€€€€€€€€€€Á¥á•±}Ù…±Õ•Ì€ô‰…Ñ¡l‰½±½É•‘}Í•µ…¹Ñ¥}µ…À‰t4(€€€€€€€€€€€€€€€Á¥á•±}Ù…±Õ•Ì€ôÁ¥á•±}Ù…±Õ•Ì¹Ñ¼¡‘•Ù¥”õÍ•±˜¹…•±•É…Ñ½È¹‘•Ù¥”°‘ÑåÁ”õÑ½É ¹™±½…ÐÌÈ¤€¼€ÈÔÔ¸À4(€€€€€€€€€€€€€€€Á¥á•±}Ù…±Õ•Ì€ôÁ¥á•±}Ù…±Õ•Ì¹Á•ÉµÕÑ” À°€Ì°€Ä°€È¤4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€€Œƒž:Ã–r Á¥á•±}Ù…±Õ•Ìƒšb¼m°€Ì° °]tƒžj™±½…ÐÌÈƒ–òƒ¦?¾ò3ž²›–B Yƒ¢úO–—¢ššÆ4(€€€€€€€€€€€€€€€µ½‘•±}¥¹ÁÕÐ€ôÍ•±˜¹Ù…”¹•¹½‘”¡Á¥á•±}Ù…±Õ•Ì¤¹±…Ñ•¹Ñ}‘¥ÍÐ¹Í…µÁ±” ¤4(€€€€€€€€€€€€€€€µ½‘•±}¥¹ÁÕÐ€ô€¡µ½‘•±}¥¹ÁÕÐ€´Í•±˜¹Ù…•}Í¡¥™Ð¤€¨Í•±˜¹Ù…•}Í…±”4(€€€€€€€€€€€€€€€µ½‘•±}¥¹ÁÕÐ€ôµ½‘•±}¥¹ÁÕÐ¹Ñ¼¡‘ÑåÁ”õÍ•±˜¹Ý•¥¡Ñ}‘ÑåÁ”¤4(4(€€€€€€€€€€€€€€€€Œµ…Í¬ƒ–ÞËžî?–r }ÁÉ•ÁÉ½•ÍÍ}‰…Ñ ƒ’â·–’žB¢þ4(€€€€€€€€€€€€€€€µ…Í¬€ô‰…Ñ¡l‰µ…Í¬‰t¹Ñ¼¡‘•Ù¥”õÍ•±˜¹…•±•É…Ñ½È¹‘•Ù¥”°‘ÑåÁ”õÁ¥á•±}Ù…±Õ•Ì¹‘ÑåÁ”¤4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€€Œƒ–>«–"o–îèµ…Í­•‘}¥µ…—¾ò3’â7žò[ž‚’âè±…Ñ•¹Ð4(€€€€€€€€€€€€€€€µ…Í­•‘}¥µ…”€ôÁ¥á•±}Ù…±Õ•Ì€¨€ Ä¸À€´µ…Í¬¤4(€€€€€€€€€€€€€€€€4(€€€€€€€€€€€€€€€€Œƒ’â7–7¢þg¦3žò[ž‚µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÏ¾ò3¢º¤ÁÉ•Á…É•}µ…Í­}±…Ñ•¹ÑÌƒšZçšÎW–’žB4(€€€€€€€€€€€€€€€€Œµ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€ôÍ•±˜¹Ù…”¹•¹½‘”¡µ…Í­•‘}¥µ…”¤¹±…Ñ•¹Ñ}‘¥ÍÐ¹Í…µÁ±” ¤4(€€€€€€€€€€€€€€€€Œµ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€ô€¡µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€´Í•±˜¹Ù…•}Í¡¥™Ð¤€¨Í•±˜¹Ù…•}Í…±”4(€€€€€€€€€€€€€€€€Œµ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€ôµ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ¹Ñ¼¡‘ÑåÁ”õÍ•±˜¹Ý•¥¡Ñ}‘ÑåÁ”¤4(4(€€€€€€€€€€€‰Íè°|°±…Ñ•¹Ñ} °±…Ñ•¹Ñ}Ü€ôµ½‘•±}¥¹ÁÕÐ¹Í¡…Á”4(€€€€€€€€€€€Ù…•}Í…±•}™…Ñ½È€ô€È€¨¨€¡±•¸¡Í•±˜¹Ù…•}‰±½­}½ÕÐ¤€´€Ä¤4(€€€€€€€€€€€¹½¥Í”€ôÑ½É ¹É…¹‘¹}±¥­”¡µ½‘•±}¥¹ÁÕÐ¤4(€€€€€€€€€€€µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€ôÍ•±˜¹Ù…”¹•¹½‘”¡µ…Í­•‘}¥µ…”¹É•Í¡…Á”¡Á¥á•±}Ù…±Õ•Ì¹Í¡…Á”¤¤¹±…Ñ•¹Ñ}‘¥ÍÐ¹Í…µÁ±” ¤4(€€€€€€€€€€€µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€ô€¡µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€´Í•±˜¹Ù…•}Í¡¥™Ð¤€¨Í•±˜¹Ù…•}Í…±”4(€€€€€€€€€€€µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€ôµ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ¹Ñ¼¡‘ÑåÁ”õÍ•±˜¹Ý•¥¡Ñ}‘ÑåÁ”¤4(€€€€€€€€€€€µ…Í¬€ôµ…Í­lè°€À°€è°€ét€€Œ‰…Ñ¡}Í¥é”°€à€¨¡•¥¡Ð°€à€¨Ý¥‘Ñ €¡µ…Í¬¡…Ì¹½Ð‰••¸€áà½µÁÉ•ÍÍ•¤4(€€€€€€€€€€€µ…Í¬€ôµ…Í¬¹Ù¥•Ü 4(€€€€€€€€€€€€€€€µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÁt°µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÉt°Ù…•}Í…±•}™…Ñ½È°µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÍt°Ù…•}Í…±•}™…Ñ½È4(€€€€€€€€€€€€¤€€Œ‰…Ñ¡}Í¥é”°¡•¥¡Ð°€à°Ý¥‘Ñ °€à4(€€€€€€€€€€€µ…Í¬€ôµ…Í¬¹Á•ÉµÕÑ” À°€È°€Ð°€Ä°€Ì¤€€Œ‰…Ñ¡}Í¥é”°€à°€à°¡•¥¡Ð°Ý¥‘Ñ 4(€€€€€€€€€€€µ…Í¬€ôµ…Í¬¹É•Í¡…Á” 4(€€€€€€€€€€€€€€€µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÁt°Ù…•}Í…±•}™…Ñ½È€¨Ù…•}Í…±•}™…Ñ½È°µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÉt°µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÍt4(€€€€€€€€€€€€¤€€Œ‰…Ñ¡}Í¥é”°€ØÐ°¡•¥¡Ð°Ý¥‘Ñ 4(€€€€€€€€€€€±…Ñ•¹Ñ}¥µ…•}¥‘Ì€ô±Õá¥±±A¥Á•±¥¹”¹}ÁÉ•Á…É•}±…Ñ•¹Ñ}¥µ…•}¥‘Ì 4(€€€€€€€€€€€€€€€µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÁt°4(€€€€€€€€€€€€€€€µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÉt€¼¼€È°4(€€€€€€€€€€€€€€€µ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÍt€¼¼€È°4(€€€€€€€€€€€€€€€Í•±˜¹…•±•É…Ñ½È¹‘•Ù¥”°4(€€€€€€€€€€€€€€€Í•±˜¹Ý•¥¡Ñ}‘ÑåÁ”°4(€€€€€€€€€€€€¤4(€€€€€€€€€€€Ô€ô½µÁÕÑ•}‘•¹Í¥Ñå}™½É}Ñ¥µ•ÍÑ•Á}Í…µÁ±¥¹œ 4(€€€€€€€€€€€€€€€Ý•¥¡Ñ¥¹}Í¡•µ”õÍ•±˜¹…ÉÌ¹Ý•¥¡Ñ¥¹}Í¡•µ”°4(€€€€€€€€€€€€€€€‰…Ñ¡}Í¥é”õ‰Íè°4(€€€€€€€€€€€€€€€±½¥Ñ}µ•…¸õÍ•±˜¹…ÉÌ¹±½¥Ñ}µ•…¸°4(€€€€€€€€€€€€€€€±½¥Ñ}ÍÑõÍ•±˜¹…ÉÌ¹±½¥Ñ}ÍÑ°4(€€€€€€€€€€€€€€€µ½‘•}Í…±”õÍ•±˜¹…ÉÌ¹µ½‘•}Í…±”°4(€€€€€€€€€€€€¤4(€€€€€€€€€€€¥¹‘¥•Ì€ô€¡Ô€¨Í•±˜¹¹½¥Í•}Í¡•‘Õ±•É}½Áä¹½¹™¥œ¹¹Õµ}ÑÉ…¥¹}Ñ¥µ•ÍÑ•ÁÌ¤¹±½¹œ ¤4(€€€€€€€€€€€Ñ¥µ•ÍÑ•ÁÌ€ôÍ•±˜¹¹½¥Í•}Í¡•‘Õ±•É}½Áä¹Ñ¥µ•ÍÑ•ÁÍm¥¹‘¥•Ít¹Ñ¼¡‘•Ù¥”õµ½‘•±}¥¹ÁÕÐ¹‘•Ù¥”¤4(€€€€€€€€€€€Í¥µ…Ì€ôÍ•±˜¹}•Ñ}Í¥µ…Ì¡Ñ¥µ•ÍÑ•ÁÌ°¹}‘¥´õµ½‘•±}¥¹ÁÕÐ¹¹‘¥´°‘ÑåÁ”õµ½‘•±}¥¹ÁÕÐ¹‘ÑåÁ”¤4(€€€€€€€€€€€¹½¥Íå}µ½‘•±}¥¹ÁÕÐ€ô€ Ä¸À€´Í¥µ…Ì¤€¨µ½‘•±}¥¹ÁÕÐ€¬Í¥µ…Ì€¨¹½¥Í”4(4(€€€€€€€€€€€€Œƒ’öÿžR ±Õá¥±±A¥Á•±¥¹”ƒžjšZçšÎWš&O–2¹½¥Íå}µ½‘•±}¥¹ÁÕÐ4(€€€€€€€€€€€Á…­•‘}¹½¥Íå}µ½‘•±}¥¹ÁÕÐ€ô±Õá¥±±A¥Á•±¥¹”¹}Á…­}±…Ñ•¹ÑÌ 4(€€€€€€€€€€€€€€€¹½¥Íå}µ½‘•±}¥¹ÁÕÐ°4(€€€€€€€€€€€€€€€‰…Ñ¡}Í¥é”õ‰Íè°4(€€€€€€€€€€€€€€€¹Õµ}¡…¹¹•±Í}±…Ñ•¹ÑÌõµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÅt°4(€€€€€€€€€€€€€€€¡•¥¡Ðõµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÉt°4(€€€€€€€€€€€€€€€Ý¥‘Ñ õµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÍt°4(€€€€€€€€€€€€¤4(€€€€€€€€€€€µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€ô±Õá¥±±A¥Á•±¥¹”¹}Á…­}±…Ñ•¹ÑÌ 4(€€€€€€€€€€€€€€€µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ°4(€€€€€€€€€€€€€€€‰…Ñ¡}Í¥é”õµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÁt°4(€€€€€€€€€€€€€€€¹Õµ}¡…¹¹•±Í}±…Ñ•¹ÑÌõµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÅt°4(€€€€€€€€€€€€€€€¡•¥¡Ðõµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÉt°4(€€€€€€€€€€€€€€€Ý¥‘Ñ õµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÍt°4(€€€€€€€€€€€€¤4(€€€€€€€€€€€µ…Í¬€ô±Õá¥±±A¥Á•±¥¹”¹}Á…­}±…Ñ•¹ÑÌ 4(€€€€€€€€€€€€€€€µ…Í¬°4(€€€€€€€€€€€€€€€‰…Ñ¡}Í¥é”õµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÁt°4(€€€€€€€€€€€€€€€¹Õµ}¡…¹¹•±Í}±…Ñ•¹ÑÌõÙ…•}Í…±•}™…Ñ½È©Ù…•}Í…±•}™…Ñ½È°4(€€€€€€€€€€€€€€€¡•¥¡Ðõµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÉt°4(€€€€€€€€€€€€€€€Ý¥‘Ñ õµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÍt°4(€€€€€€€€€€€€¤4(€€€€€€€€€€€µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ€ôÑ½É ¹…Ð ¡µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ°µ…Í¬¤°‘¥´ô´Ä¤4(€€€€€€€€€€€ÑÉ…¹Í™½Éµ•É}¥¹ÁÕÐ€ôÑ½É ¹…Ð ¡Á…­•‘}¹½¥Íå}µ½‘•±}¥¹ÁÕÐ°µ…Í­•‘}¥µ…•}±…Ñ•¹ÑÌ¤°‘¥´ôÈ¤4(€€€€€€€€€€€Õ¥‘…¹”€ôÑ½É ¹Ñ•¹Í½È¡mÍ•±˜¹…ÉÌ¹Õ¥‘…¹•}Í…±•t°‘•Ù¥”õÍ•±˜¹…•±•É…Ñ½È¹‘•Ù¥”¤¹•áÁ…¹¡‰Íè¤4(€€€€€€€€€€€µ½‘•±}ÁÉ•€ôÍ•±˜¹ÑÉ…¹Í™½Éµ•È 4(€€€€€€€€€€€€€€€¡¥‘‘•¹}ÍÑ…Ñ•ÌõÑÉ…¹Í™½Éµ•É}¥¹ÁÕÐ°4(€€€€€€€€€€€€€€€Ñ¥µ•ÍÑ•ÀõÑ¥µ•ÍÑ•ÁÌ€¼€ÄÀÀÀ°4(€€€€€€€€€€€€€€€Õ¥‘…¹”õÕ¥‘…¹”°4(€€€€€€€€€€€€€€€Á½½±•‘}ÁÉ½©•Ñ¥½¹ÌõÁ½½±•‘}ÁÉ½µÁÑ}•µ‰•‘Ì°4(€€€€€€€€€€€€€€€•¹½‘•É}¡¥‘‘•¹}ÍÑ…Ñ•ÌõÁÉ½µÁÑ}•µ‰•‘Ì°4(€€€€€€€€€€€€€€€ÑáÑ}¥‘ÌõÑ•áÑ}¥‘Ì°4(€€€€€€€€€€€€€€€¥µ}¥‘Ìõ±…Ñ•¹Ñ}¥µ…•}¥‘Ì°4(€€€€€€€€€€€€€€€É•ÑÕÉ¹}‘¥Ðõ…±Í”°4(€€€€€€€€€€€€¥lÁt4(€€€€€€€€€€€µ½‘•±}ÁÉ•€ô±Õá¥±±A¥Á•±¥¹”¹}Õ¹Á…­}±…Ñ•¹ÑÌ 4(€€€€€€€€€€€€€€€µ½‘•±}ÁÉ•°4(€€€€€€€€€€€€€€€¡•¥¡Ðõµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÉt€¨Ù…•}Í…±•}™…Ñ½È°4(€€€€€€€€€€€€€€€Ý¥‘Ñ õµ½‘•±}¥¹ÁÕÐ¹Í¡…Á•lÍt€¨Ù…•}Í…±•}™…Ñ½È°4(€€€€€€€€€€€€€€€Ù…•}Í…±•}™…Ñ½ÈõÙ…•}Í…±•}™…Ñ½È°4(€€€€€€€€€€€€¤4(€€€€€€€€€€€Ý•¥¡Ñ¥¹œ€ô½µÁÕÑ•}±½ÍÍ}Ý•¥¡Ñ¥¹}™½É}ÍÌ¡Ý•¥¡Ñ¥¹}Í¡•µ”õÍ•±˜¹…ÉÌ¹Ý•¥¡Ñ¥¹}Í¡•µ”°Í¥µ…ÌõÍ¥µ…Ì¤4(€€€€€€€€€€€Ñ…É•Ð€ô¹½¥Í”€´µ½‘•±}¥¹ÁÕÐ4(€€€€€€€€€€€±½ÍÌ€ôÑ½É ¹µ•…¸ 4(€€€€€€€€€€€€€€€€¡Ý•¥¡Ñ¥¹œ¹™±½…Ð ¤€¨€¡µ½‘•±}ÁÉ•¹™±½…Ð ¤€´Ñ…É•Ð¹™±½…Ð ¤¤€¨¨€È¤¹É•Í¡…Á”¡Ñ…É•Ð¹Í¡…Á•lÁt°€´Ä¤°€Ä4(€€€€€€€€€€€€¤4(€€€€€€€€€€€±½ÍÌ€ô±½ÍÌ¹µ•…¸ ¤4(€€€€€€€€€€€Í•±˜¹…•±•É…Ñ½È¹‰…­Ý…É¡±½ÍÌ¤4(€€€€€€€€€€€¥˜Í•±˜¹…•±•É…Ñ½È¹Íå¹}É…‘¥•¹ÑÌè4(€€€€€€€€€€€€€€€Á…É…µÍ}Ñ½}±¥À€ôÍ•±˜¹ÑÉ…¹Í™½Éµ•È¹Á…É…µ•Ñ•ÉÌ ¤4(€€€€€€€€€€€€€€€¥˜Í•±˜¹…ÉÌ¹ÑÉ…¥¹}Ñ•áÑ}•¹½‘•Èè4(€€€€€€€€€€€€€€€€€€€Á…É…µÍ}Ñ½}±¥À€ô¥Ñ•ÉÑ½½±Ì¹¡…¥¸¡Á…É…µÍ}Ñ½}±¥À°Í•±˜¹Ñ•áÑ}•¹½‘•É}½¹”¹Á…É…µ•Ñ•ÉÌ ¤¤4(€€€€€€€€€€€€€€€Í•±˜¹…•±•É…Ñ½È¹±¥Á}É…‘}¹½Éµ|¡Á…É…µÍ}Ñ½}±¥À°Í•±˜¹…ÉÌ¹µ…á}É…‘}¹½É´¤4(€€€€€€€€€€€€4(€€€€€€€€€€€ÍÑ•Á}½µÁ±•Ñ•€ôÍ•±˜¹…•±•É…Ñ½È¹Íå¹}É…‘¥•¹ÑÌ4(€€€€€€€€€€€Í•±˜¹½ÁÑ¥µ¥é•È¹ÍÑ•À ¤4(€€€€€€€€€€€Í•±˜¹±É}Í¡•‘Õ±•È¹ÍÑ•À ¤4(€€€€€€€€€€€Í•±˜¹½ÁÑ¥µ¥é•È¹é•É½}É… ¤4(€€€€€€€€€€€€4(€€€€€€€€€€€É•ÑÕÉ¸±½ÍÌ¹‘•Ñ…  ¤¹¥Ñ•´ ¤°ÍÑ•Á}½µÁ±•Ñ•4(4(€€€‘•˜ÑÉ…¥¸¡Í•±˜°ÑÉ…¥¹}‘…Ñ…±½…‘•È¤è4(€€€€€€€ÑÉ…¥¹}‘…Ñ…±½…‘•È°¹Õµ}ÑÉ…¥¹¥¹}ÍÑ•ÁÌ€ôÍ•±˜¹ÁÉ•Á…É•}™½É}ÑÉ…¥¹¥¹œ¡ÑÉ…¥¹}‘…Ñ…±½…‘•È¤4(€€€€€€€Ñ½Ñ…±}‰…Ñ¡}Í¥é”€ô€ 4(€€€€€€€€€€€Í•±˜¹…ÉÌ¹‰…Ñ¡}Í¥é”€¨Í•±˜¹…•±•É…Ñ½È¹¹Õµ}ÁÉ½•ÍÍ•Ì€¨Í•±˜¹…ÉÌ¹É…‘¥•¹Ñ}…ÕµÕ±…Ñ¥½¹}ÍÑ•ÁÌ4(€€€€€€€€¤4(4(€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð ˆ¨¨¨¨¨IÕ¹¹¥¹œÑÉ…¥¹¥¹œ€¨¨¨¨¨ˆ¤4(€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð¡˜ˆ€9Õ´•Á½¡Ì€ôíÍ•±˜¹…ÉÌ¹¹Õµ}•Á½¡Íôˆ¤4(€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð¡˜ˆ€Q½Ñ…°½ÁÑ¥µ¥é…Ñ¥½¸ÍÑ•ÁÌ€ôí¹Õµ}ÑÉ…¥¹¥¹}ÍÑ•ÁÍôˆ¤4(€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð¡˜ˆ€%¹ÍÑ…¹Ñ…¹•½ÕÌ‰…Ñ Í¥é”Á•È‘•Ù¥”€ôíÍ•±˜¹…ÉÌ¹‰…Ñ¡}Í¥é•ôˆ¤4(€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð 4(€€€€€€€€€€€˜ˆ€Q½Ñ…°ÑÉ…¥¸‰…Ñ Í¥é”€¡Ü¸Á…É…±±•°°‘¥ÍÑÉ¥‰ÕÑ•€˜…ÕµÕ±…Ñ¥½¸¤€ôíÑ½Ñ…±}‰…Ñ¡}Í¥é•ôˆ4(€€€€€€€€¤4(4(€€€€€€€€Œ€ôôôƒšZÃ–Š{¾òk’î8¡•­Á½¥¹Ðƒš‹–’7¢º·žîž*Ûš€ôôô4(€€€€€€€ÍÑ…ÉÑ¥¹}•Á½ €ô•Ñ…ÑÑÈ¡Í•±˜°€¡•­Á½¥¹Ñ}•Á½ œ°€À¤4(€€€€€€€±½‰…±}ÍÑ•À€ô•Ñ…ÑÑÈ¡Í•±˜°€¡•­Á½¥¹Ñ}ÍÑ•Àœ°€À¤4(€€€€€€€€4(€€€€€€€¥˜ÍÑ…ÉÑ¥¹}•Á½ €ø€À½È±½‰…±}ÍÑ•À€ø€Àè4(€€€€€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð¡˜‰I•ÍÕµ¥¹œÑÉ…¥¹¥¹œ™É½´•Á½ íÍÑ…ÉÑ¥¹}•Á½¡ô°ÍÑ•Àí±½‰…±}ÍÑ•Áôˆ¤4(4(€€€€€€€™½È•Á½ ¥¸É…¹”¡ÍÑ…ÉÑ¥¹}•Á½ °Í•±˜¹…ÉÌ¹¹Õµ}•Á½¡Ì¤è4(€€€€€€€€€€€Í•±˜¹ÑÉ…¹Í™½Éµ•È¹ÑÉ…¥¸ ¤4(€€€€€€€€€€€¥˜Í•±˜¹…ÉÌ¹ÑÉ…¥¹}Ñ•áÑ}•¹½‘•Èè4(€€€€€€€€€€€€€€€Í•±˜¹Ñ•áÑ}•¹½‘•É}½¹”¹ÑÉ…¥¸ ¤4(€€€€€€€€€€€•±Í”è4(€€€€€€€€€€€€€€€Í•±˜¹Ñ•áÑ}•¹½‘•É}½¹”¹•Ù…° ¤4(4(€€€€€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð¡˜‰q¹Á½ í•Á½ €¬€Åô½íÍ•±˜¹…ÉÌ¹¹Õµ}•Á½¡Íôˆ¤4(€€€€€€€€€€€ÁÉ½É•ÍÍ}‰…È€ôÑÅ‘´ 4(€€€€€€€€€€€€€€€Ñ½Ñ…°õ±•¸¡ÑÉ…¥¹}‘…Ñ…±½…‘•È¤°4(€€€€€€€€€€€€€€€‘¥Í…‰±”õ¹½ÐÍ•±˜¹…•±•É…Ñ½È¹¥Í}±½…±}µ…¥¹}ÁÉ½•ÍÌ°4(€€€€€€€€€€€€€€€‘•ÍŒõ˜‰Á½ í•Á½ €¬€Åôˆ°4(€€€€€€€€€€€€€€€±•…Ù”õ…±Í”°4(€€€€€€€€€€€€¤4(4(€€€€€€€€€€€™½ÈÍÑ•À°‰…Ñ ¥¸•¹Õµ•É…Ñ”¡ÑÉ…¥¹}‘…Ñ…±½…‘•È¤è4(€€€€€€€€€€€€€€€€Œƒ–ššzsšb¿š‹–’7¢º·žî¾ò3¢ÞÏ¢þ–ÞËžî?¢º·žî¢þžjš¶—šVÀ4(€€€€€€€€€€€€€€€¥˜•Á½ €ôôÍÑ…ÉÑ¥¹}•Á½ …¹±½‰…±}ÍÑ•À€ø€Àè4(€€€€€€€€€€€€€€€€€€€ÍÑ•ÁÍ}¥¹}•Á½ €ô±½‰…±}ÍÑ•À€”±•¸¡ÑÉ…¥¹}‘…Ñ…±½…‘•È¤4(€€€€€€€€€€€€€€€€€€€¥˜ÍÑ•À€ðÍÑ•ÁÍ}¥¹}•Á½ è4(€€€€€€€€€€€€€€€€€€€€€€€ÁÉ½É•ÍÍ}‰…È¹ÕÁ‘…Ñ” Ä¤4(€€€€€€€€€€€€€€€€€€€€€€€½¹Ñ¥¹Õ”4(4(€€€€€€€€€€€€€€€ÑÉäè4(€€€€€€€€€€€€€€€€€€€‰…Ñ €ôÍ•±˜¹}ÁÉ•ÁÉ½•ÍÍ}‰…Ñ ¡‰…Ñ ¤4(€€€€€€€€€€€€€€€•á•ÁÐY…±Õ•ÉÉ½È…Ì”è4(€€€€€€€€€€€€€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð¡˜‰M­¥ÁÁ¥¹œ‰…Ñ ‘Õ”Ñ¼ÁÉ•ÁÉ½•ÍÍ¥¹œ•ÉÉ½Èèí•ôˆ¤4(€€€€€€€€€€€€€€€€€€€ÁÉ½É•ÍÍ}‰…È¹ÕÁ‘…Ñ” Ä¤4(€€€€€€€€€€€€€€€€€€€½¹Ñ¥¹Õ”4(4(€€€€€€€€€€€€€€€±½ÍÌ°ÍÑ•Á}½µÁ±•Ñ•€ôÍ•±˜¹ÑÉ…¥¹}ÍÑ•À¡‰…Ñ ¤4(€€€€€€€€€€€€€€€ÁÉ½É•ÍÍ}‰…È¹ÕÁ‘…Ñ” Ä¤4(4(€€€€€€€€€€€€€€€¥˜ÍÑ•Á}½µÁ±•Ñ•è4(€€€€€€€€€€€€€€€€€€€±½‰…±}ÍÑ•À€¬ô€Ä4(€€€€€€€€€€€€€€€€€€€¥˜Í•±˜¹…•±•É…Ñ½È¹¥Í}µ…¥¹}ÁÉ½•ÍÌè4(€€€€€€€€€€€€€€€€€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð¡˜‰Á½ í•Á½ €¬€ÅôMÑ•Àí±½‰…±}ÍÑ•Áôè±½ÍÌ€ôí±½ÍÌè¸Ñ™ôˆ¤4(€€€€€€€€€€€€€€€€€€€ÁÉ½É•ÍÍ}‰…È¹Í•Ñ}Á½ÍÑ™¥à¡±½ÍÌõ˜‰í±½ÍÌè¸Ñ™ôˆ¤4(4(€€€€€€€€€€€€€€€€€€€¥˜±½‰…±}ÍÑ•À€”Í•±˜¹…ÉÌ¹Ù…±¥‘…Ñ¥½¹}ÍÑ•ÁÌ€ôô€À½È±½‰…±}ÍÑ•À€ôô€Äè4(€€€€€€€€€€€€€€€€€€€€€€€Í•±˜¹…•±•É…Ñ½È¹±½œ¡ì‰ÑÉ…¥¹}±½ÍÌˆè±½ÍÌ°€‰•Á½ ˆè•Á½¡ô°ÍÑ•Àõ±½‰…±}ÍÑ•À¤4(4(€€€€€€€€€€€€€€€€€€€¥˜±½‰…±}ÍÑ•À€”Í•±˜¹…ÉÌ¹Í…Ù•}ÍÑ•ÁÌ€ôô€Àè4(€€€€€€€€€€€€€€€€€€€€€€€Í•±˜¹Í…Ù•}¡•­Á½¥¹Ð¡±½‰…±}ÍÑ•À¤4(4(€€€€€€€€€€€€€€€€€€€¥˜±½‰…±}ÍÑ•À€øô¹Õµ}ÑÉ…¥¹¥¹}ÍÑ•ÁÌè4(€€€€€€€€€€€€€€€€€€€€€€€‰É•…¬4(4(€€€€€€€€€€€ÁÉ½É•ÍÍ}‰…È¹±½Í” ¤4(4(€€€€€€€€€€€¥˜€¡•Á½ €¬€Ä¤€”Í•±˜¹…ÉÌ¹•Á½¡}Í…Ù•}¥¹Ñ•ÉÙ…°€ôô€Àè4(€€€€€€€€€€€€€€€Í•±˜¹Í…Ù•}¡•­Á½¥¹Ð¡˜‰•Á½ µí•Á½ €¬€Åôˆ¤4(4(€€€€€€€€€€€¥˜±½‰…±}ÍÑ•À€øô¹Õµ}ÑÉ…¥¹¥¹}ÍÑ•ÁÌè4(€€€€€€€€€€€€€€€‰É•…¬4(4(€€€€€€€Í•±˜¹…•±•É…Ñ½È¹Ý…¥Ñ}™½É}•Ù•Éå½¹” ¤4(€€€€€€€¥˜Í•±˜¹…•±•É…Ñ½È¹¥Í}µ…¥¹}ÁÉ½•ÍÌè4(€€€€€€€€€€€Í•±˜¹Í…Ù•}¡•­Á½¥¹Ð¡˜‰™¥¹…°µí±½‰…±}ÍÑ•Áôˆ¤4(€€€€€€€Í•±˜¹…•±•É…Ñ½È¹ÁÉ¥¹Ð ‰QÉ…¥¹¥¹œ½µÁ±•Ñ”¸ˆ¤4(€€€€€€€Í•±˜¹…•±•É…Ñ½È¹•¹‘}ÑÉ…¥¹¥¹œ ¤4(4(4(4(4)¥˜}}¹…µ•}|€ôô€‰}}µ…¥¹}|ˆè4(€€€½¹™¥œ€ô±½…‘}½¹™¥œ¡½Ì¹Á…Ñ ¹©½¥¸¡½Ì¹Á…Ñ ¹‘¥É¹…µ”¡½Ì¹Á…Ñ ¹…‰ÍÁ…Ñ ¡}}™¥±•}|¤¤°€‰½¹™¥œˆ°€‰½¹™¥œ¹å…µ°ˆ¤¤4(€€€ÐÉ±}½¹™¥œ€ô½¹™¥œ¹•Ð ÐÉ°œ¤4(€€€‘…Ñ…}½¹™¥œ€ôÐÉ±}½¹™¥œ¹•Ð ‘…Ñ…±½…‘•Èœ¤4(€€€ÑÉ…¥¹¥¹}½¹™¥œ€ôÐÉ±}½¹™¥œ¹•Ð ÑÉ…¥¹¥¹œœ¤4(€€€‘…Ñ…±½…‘•È°ÁÉ½•ÍÍ½È€ôÉ•…Ñ•}‘…Ñ…±½…‘•È¡‘…Ñ…}½¹™¥œ°ÑÉ…¥¹¥¹}½¹™¥œ¤4(€€€ÑÉ…¥¹•È€ô±Õá1½IQÉ…¥¹•È¡½¹™¥œ¤4(€€€ÑÉ…¥¹•È¹•Ñ}ÑÉ…¥¹…‰±•}Á…É…µÍ}½Õ¹Ð ¤4(€€€ÑÉ…¥¹•È¹ÑÉ…¥¸¡‘…Ñ…±½…‘•È¤4(4(
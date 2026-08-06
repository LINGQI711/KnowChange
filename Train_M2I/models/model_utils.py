import torch
from peft import LoraConfig, get_peft_model, TaskType
from peft import inject_adapter_in_model, LoraConfig
from typing import Dict, Any
def setup_lora_config(lora_config: Dict[str, Any], model_type: str = "unet"):
    """
    设置LoRA配置
    
    Args:
        lora_config: LoRA配置字典
        model_type: 模型类型 ("unet" 或 "controlnet")
    
    Returns:
        LoraConfig: LoRA配置对象
    """
    if model_type == "unet":
        rank = lora_config.get('unet_rank', 16)
        alpha = lora_config.get('unet_alpha', 32)
        target_modules = [
            "to_k", "to_q", "to_v", "to_out.0",
            "proj_in", "proj_out",
            "ff.net.0.proj", "ff.net.2"
        ]
    elif model_type == "controlnet":
        rank = lora_config.get('controlnet_rank', 16)
        alpha = lora_config.get('controlnet_alpha', 32)
        target_modules = [
            "to_k", "to_q", "to_v", "to_out.0",
        ]
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=lora_config.get('dropout', 0.1),
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM
    )

def apply_lora_to_model(model, lora_config: Dict[str, Any], model_type: str):
    """
    为模型应用LoRA
    
    Args:
        model: 要应用LoRA的模型
        lora_config: LoRA配置字典
        model_type: 模型类型
    
    Returns:
        应用LoRA后的模型
    """
    config = setup_lora_config(lora_config, model_type)

    return inject_adapter_in_model(config, model)

def count_trainable_parameters(model):
    """计算可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def freeze_model_components(vae, text_encoder):
    """冻结VAE和文本编码器"""
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    print("VAE and Text Encoder frozen")

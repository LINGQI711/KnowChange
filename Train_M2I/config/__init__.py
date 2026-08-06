import yaml
import os
from typing import Dict, Any

class Config:
    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
    
    def get(self, key: str, default=None):
        """获取配置值，支持嵌套键如 'model.device'"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_model_config(self) -> Dict[str, Any]:
        return self.config.get('model', {})
    
    def get_data_config(self) -> Dict[str, Any]:
        return self.config.get('data', {})
    
    def get_training_config(self) -> Dict[str, Any]:
        return self.config.get('training', {})
    
    def get_lora_config(self) -> Dict[str, Any]:
        return self.config.get('lora', {})
    
    def get_output_config(self) -> Dict[str, Any]:
        return self.config.get('output', {})
    
    def get_validation_config(self) -> Dict[str, Any]:
        return self.config.get('validation', {})
    
    def get_inference_config(self) -> Dict[str, Any]:
        return self.config.get('inference', {})
    
    def get_precision_config(self) -> Dict[str, Any]:
        return self.config.get('precision', {})
    
    def get_performance_config(self) -> Dict[str, Any]:
        return self.config.get('performance', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        return self.config.get('logging', {})
    
    # 获取训练模式相关配置
    def get_training_mode(self) -> str:
        """获取训练模式：'lora' 或 'full'"""
        return self.get('training.training_mode', 'lora')
    
    def get_full_finetune_config(self) -> Dict[str, Any]:
        """获取全量微调配置"""
        return self.config.get('training', {}).get('full_finetune', {})
    
    def get_full_finetune_output_config(self) -> Dict[str, Any]:
        """获取全量微调输出配置"""
        return self.config.get('output', {}).get('full_finetune_output', {})
    
    # 获取推理相关配置
    def get_inference_default_params(self) -> Dict[str, Any]:
        """获取默认推理参数"""
        return self.config.get('inference', {}).get('default_params', {})
    
    def get_inference_default_prompts(self) -> list:
        """获取默认提示词"""
        return self.config.get('inference', {}).get('default_prompts', [])
    
    def get_inference_single_config(self) -> Dict[str, Any]:
        """获取单张推理配置"""
        return self.config.get('inference', {}).get('single', {})
    
    def get_inference_batch_config(self) -> Dict[str, Any]:
        """获取批量推理配置"""
        return self.config.get('inference', {}).get('batch', {})
    
    # 便捷方法：判断训练模式
    def is_lora_training(self) -> bool:
        """是否为LoRA训练模式"""
        return self.get_training_mode().lower() == 'lora'
    
    def is_full_training(self) -> bool:
        """是否为全量训练模式"""
        return self.get_training_mode().lower() == 'full'
    
    # 便捷方法：获取常用路径
    def get_base_model_path(self) -> str:
        return self.get('model.base_model_path', '')
    def get_controlnet_path(self) -> str:
        return self.get('model.controlnet_path', '')
    def get_controlnet_kind(self)->bool:
        return self.get('model.IsControltextnet',True)
    def get_controltextnet_path(self)->str:
        return self.get('model.controltextnet_path')

    def get_unet_path(self) -> str:
        return self.get('model.unet_path', '')
    
    def get_device(self) -> str:
        return self.get('model.device', 'cuda')
    
    def get_data_root(self) -> str:
        return self.get('data.data_root', '')
    
    def get_images_dir(self) -> str:
        return self.get('data.images_dir', '')
    
    def get_semantic_maps_dir(self) -> str:
        return self.get('data.semantic_maps_dir', '')
    
    def get_prompts_csv(self) -> str:
        return self.get('data.prompts_csv', '')
    
    def get_checkpoint_dir(self) -> str:
        return self.get('output.checkpoint_dir', './checkpoints')
    
    def get_log_dir(self) -> str:
        return self.get('output.log_dir', './logs')
    
    def get_sample_dir(self) -> str:
        return self.get('output.sample_dir', './samples')
    
    # 便捷方法：获取完整路径
    def get_full_images_path(self) -> str:
        """获取完整的图像路径"""
        return os.path.join(self.get_data_root(), self.get_images_dir())
    
    def get_full_semantic_maps_path(self) -> str:
        """获取完整的语义图路径"""
        return os.path.join(self.get_data_root(), self.get_semantic_maps_dir())
    
    def update_paths(self, **kwargs):
        """动态更新路径配置"""
        for key, value in kwargs.items():
            if '.' in key:
                keys = key.split('.')
                config_section = self.config
                for k in keys[:-1]:
                    if k not in config_section:
                        config_section[k] = {}
                    config_section = config_section[k]
                config_section[keys[-1]] = value
            else:
                self.config[key] = value
    
    def save_config(self, save_path: str):
        """保存配置到文件"""
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
    
    def print_config(self, section: str = None):
        """打印配置信息"""
        if section:
            config_to_print = self.config.get(section, {})
            print(f"=== {section.upper()} CONFIG ===")
        else:
            config_to_print = self.config
            print("=== FULL CONFIG ===")
        
        print(yaml.dump(config_to_print, default_flow_style=False, allow_unicode=True))

def load_config(config_path: str = None) -> Config:
    """加载配置文件"""
    return Config(config_path)

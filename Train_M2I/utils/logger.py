import logging
import os
from datetime import datetime

def setup_logger(log_dir: str, name: str = "training") -> logging.Logger:
    """设置日志记录器"""
    
    # 创建日志目录
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建日志文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
    
    # 配置日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 创建文件处理器
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    # 避免重复添加处理器
    logger.propagate = False
    
    return logger

class TrainingLogger:
    """训练日志记录器"""
    
    def __init__(self, log_dir: str):
        self.logger = setup_logger(log_dir, "training")
        self.metrics = {
            'epoch_losses': [],
            'step_losses': [],
            'learning_rates': [],
            'parameter_changes': []  # 添加参数变化记录
        }
        # 添加参数变化的专用日志文件
        self.param_logger = setup_logger(log_dir, "parameter_changes")

    
    def log_epoch_start(self, epoch: int, total_epochs: int):
        """记录epoch开始"""
        self.logger.info(f"Starting Epoch {epoch}/{total_epochs}")
    
    def log_epoch_end(self, epoch: int, avg_loss: float, lr: float):
        """记录epoch结束"""
        self.logger.info(f"Epoch {epoch} completed - Avg Loss: {avg_loss:.4f}, LR: {lr:.2e}")
        self.metrics['epoch_losses'].append(avg_loss)
        self.metrics['learning_rates'].append(lr)
    
    def log_step(self, epoch: int, step: int, total_steps: int, loss: float, lr: float):
        """记录训练步骤"""
        if step % 50 == 0:
            self.logger.info(f"Epoch {epoch}, Step {step}/{total_steps} - Loss: {loss:.4f}, LR: {lr:.2e}")
        self.metrics['step_losses'].append(loss)
    
    def log_checkpoint_save(self, checkpoint_name: str):
        """记录检查点保存"""
        self.logger.info(f"Checkpoint saved: {checkpoint_name}")
    
    def log_error(self, error_msg: str):
        """记录错误"""
        self.logger.error(error_msg)
    
    def log_warning(self, warning_msg: str):
        """记录警告"""
        self.logger.warning(warning_msg)
    
    def log_info(self, info_msg: str):
        """记录信息"""
        self.logger.info(info_msg)
    
    def save_metrics(self, save_path: str):
        """保存训练指标"""
        import json
        with open(save_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        self.logger.info(f"Training metrics saved to {save_path}")
    def log_parameter_changes(self, step: int, param_changes: dict, training_mode: str = ""):
        """记录参数变化"""
        if not param_changes:
            return
        
        # 记录到主日志
        self.logger.info(f"Step {step} - Parameter changes detected ({len(param_changes)} parameters)")
        
        # 详细记录到参数专用日志
        self.param_logger.info("=" * 80)
        self.param_logger.info(f"PARAMETER CHANGES - Step {step} ({training_mode})")
        self.param_logger.info("=" * 80)
        
        # 按相对变化排序
        sorted_changes = sorted(param_changes.items(), 
                            key=lambda x: x[1]['relative_change'], 
                            reverse=True)
        
        for param_name, change_info in sorted_changes:
            # 简化参数名显示
            short_name = param_name.split('.')[-3:] if '.' in param_name else [param_name]
            short_name = '.'.join(short_name)
            
            self.param_logger.info(
                f"🔄 {short_name:<40} | "
                f"Rel: {change_info['relative_change']:.6e} | "
                f"Abs: {change_info['abs_change']:.6e} | "
                f"Norm: {change_info['current_norm']:.6e}"
            )
        
        self.param_logger.info("=" * 80)
        
        # 保存到metrics用于后续分析
        self.metrics['parameter_changes'].append({
            'step': step,
            'changes': param_changes,
            'timestamp': datetime.now().isoformat()
        })

    def log_parameter_summary(self, step: int, total_params: int, trainable_params: int, 
                            changed_params: int, max_change: float):
        """记录参数变化摘要"""
        summary_msg = (
            f"Step {step} Parameter Summary: "
            f"Total: {total_params:,} | "
            f"Trainable: {trainable_params:,} | "
            f"Changed: {changed_params} | "
            f"Max Change: {max_change:.2e}"
        )
        
        self.logger.info(summary_msg)
        self.param_logger.info(summary_msg)

    def log_gradient_info(self, step: int, grad_norm: float, param_count: int):
        """记录梯度信息"""
        grad_msg = f"Step {step} Gradients: Norm: {grad_norm:.6e}, Params: {param_count:,}"
        self.logger.info(grad_msg)
        self.param_logger.info(grad_msg)

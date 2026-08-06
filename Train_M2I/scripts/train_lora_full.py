import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import torch
from config import load_config
from data import create_dataloader, validate_data_paths, create_output_directories
from models import RemoteSensingTrainer
from utils import TrainingLogger, plot_training_curves
from tqdm import tqdm
import argparse
from accelerate import Accelerator
from accelerate.utils import set_seed
from accelerate.utils import DistributedDataParallelKwargs
import os
os.environ["NCCL_NVLS_DISABLE"] = "1"
os.environ["NCCL_P2P_DISABLE"] = "1"

class TrainingManager:
    """训练管理器"""
    def __init__(self, config, logger,accelerator = None):
        self.config = config
        self.logger = logger
        self.trainer = None
        self.accelerator = accelerator
        set_seed(config.get('training', {}).get('seed', 42))  # 设置
    def setup_trainer(self, dataloader):
        """
        修改版：解决多卡 prepare 死锁问题
        """
        self.logger.log_info("Initializing trainer...")
        self.trainer = RemoteSensingTrainer(self.config, accelerator=self.accelerator)
        self.trainer.load_models()
        
        # 1. 统一设置训练模式
        if self.config.is_lora_training():
            self.trainer.setup_lora_training()
        else:
            self.trainer.setup_full_training()
        
        self.trainer.setup_optimizer_and_scheduler()

        # 2. 【关键】处理不需要训练的模型：手动转 device，不进行 prepare
        # 这样可以极大减轻 NCCL 广播负担
        self.trainer.vae.to(self.accelerator.device)
        self.trainer.text_encoder.to(self.accelerator.device)

        # 3. 【关键】构建严格对齐的准备列表
        # 只 prepare 需要更新梯度的组件和数据流
        to_prepare = []
        
        # 必须保证所有进程添加的顺序完全一致
        to_prepare.append(self.trainer.unet)
        
        if self.trainer.controlnet is not None:
            to_prepare.append(self.trainer.controlnet)
            
        if hasattr(self.trainer, 'controlnet_text') and self.trainer.controlnet_text is not None:
            to_prepare.append(self.trainer.controlnet_text)

        # 添加优化器、调度器和数据加载器
        to_prepare.extend([self.trainer.optimizer, self.trainer.scheduler, dataloader])

        self.logger.log_info(f"Starting Accelerator.prepare with {len(to_prepare)} items...")
        
        # 执行同步准备
        prepared_items = self.accelerator.prepare(*to_prepare)

        # 4. 严格按照顺序重新解析结果
        idx = 0
        self.trainer.unet = prepared_items[idx]; idx += 1
        
        if self.trainer.controlnet is not None:
            self.trainer.controlnet = prepared_items[idx]; idx += 1
            
        if hasattr(self.trainer, 'controlnet_text') and self.trainer.controlnet_text is not None:
            self.trainer.controlnet_text = prepared_items[idx]; idx += 1
        
        self.trainer.optimizer = prepared_items[idx]; idx += 1
        self.trainer.scheduler = prepared_items[idx]; idx += 1
        dataloader = prepared_items[idx]

        if self.accelerator.is_main_process:
            print("✅ Accelerator prepare finished successfully.")

        return self.trainer, dataloader

    
    def validate_training_config(self):
        """验证训练配置"""
        training_mode = self.config.get_training_mode()
        
        if training_mode.lower() not in ['lora', 'full']:
            raise ValueError(f"Invalid training mode: {training_mode}. Must be 'lora' or 'full'")
        
        if training_mode.lower() == 'lora':
            lora_config = self.config.get_lora_config()
            if not lora_config:
                raise ValueError("LoRA training mode selected but no LoRA configuration found")
        
        if training_mode.lower() == 'full':
            full_config = self.config.get_full_finetune_config()
            if not full_config:
                raise ValueError("Full training mode selected but no full fine-tuning configuration found")
        
        self.logger.log_info(f"Training mode validated: {training_mode}")
    
    def train_with_enhanced_logging(self, dataloader):
        training_mode = "LoRA" if self.config.is_lora_training() else "Full Fine-tuning"
        total_data_time = 0.0
        total_forward_time = 0.0
        total_backward_time = 0.0
        total_optim_step_time = 0.0
        total_steps_counted = 0
        data_load_start_time = 0.0
        data_load_end_time = 0.0
        if self.accelerator.is_main_process:
            self.logger.log_info(f"Starting {training_mode} training on {self.accelerator.num_processes} GPU(s)...")
        training_config = self.config.get_training_config()
        num_epochs = training_config.get('num_epochs', 10)
        save_steps = training_config.get('save_steps', 500)
        epoch_save_interval = training_config.get('epoch_save_interval', 10)
        steps_per_epoch = len(dataloader)
        total_steps = num_epochs * steps_per_epoch
        total_progress = None
        torch.autograd.set_detect_anomaly(True)
        if self.accelerator.is_main_process:
            total_progress = tqdm(
                total=total_steps,
                desc=f"🚀 {training_mode} Training Progress",
                unit="step",
                colour="green"
            )
        global_step = 0
        global_batch_count = 0
        def enhanced_train_loop(dataloader, training_type):
            nonlocal global_step
            nonlocal global_batch_count
            nonlocal total_data_time
            nonlocal total_forward_time
            nonlocal total_backward_time
            nonlocal total_optim_step_time
            nonlocal total_steps_counted
            nonlocal data_load_start_time
            nonlocal data_load_end_time
            for epoch in range(num_epochs):
                batch_start_time = time.time()
                self.accelerator.wait_for_everyone()
                forward_start_time = time.time()
                if self.accelerator.is_main_process:
                    self.logger.log_epoch_start(epoch + 1, num_epochs)
                epoch_progress = None
                if self.accelerator.is_main_process:
                    epoch_progress = tqdm(
                        total=len(dataloader),
                        desc=f"📊 Epoch {epoch + 1}/{num_epochs}",
                        leave=False,
                        unit="batch",
                        colour="blue"
                    )
                total_loss = 0
                num_batches = 0  
                for step, batch in enumerate(dataloader):
                    with self.accelerator.accumulate(self.trainer.unet):
                        loss = self.trainer.train_step(batch)
                        forward_end_time = time.time()
                        backward_start_time = time.time()
                        self.accelerator.backward(loss)
                        if self.accelerator.sync_gradients:
                            params_to_clip = self.trainer.unet.parameters()
                            self.accelerator.clip_grad_norm_(params_to_clip, self.config.get("training.max_grad_norm", 1.0))
                        backward_end_time = time.time()
                        optim_step_start_time = time.time()
                        self.trainer.optimizer.step()
                        self.trainer.scheduler.step()
                        self.trainer.optimizer.zero_grad()
                        optim_step_end_time = time.time()
                        
                    global_step += 1
                    global_batch_count += self.accelerator.num_processes
                    gathered_loss = self.accelerator.gather(loss)
                    avg_loss_across_gpus = gathered_loss.mean().item()
                    total_loss += avg_loss_across_gpus
                    num_batches += 1
                    current_lr = self.trainer.scheduler.get_last_lr()[0] if hasattr(self.trainer.scheduler, 'get_last_lr') else training_config.get('learning_rate', 5e-5)
                    epoch_avg_loss = total_loss / num_batches
                    if self.accelerator.is_main_process:
                        if epoch_progress:
                            epoch_progress.set_postfix({
                                'Loss': f'{avg_loss_across_gpus:.4f}',
                                'Avg': f'{epoch_avg_loss:.4f}',
                                'LR': f'{current_lr:.2e}',
                                'Global Step': global_step
                            })
                            epoch_progress.update(1)

                    if total_progress is not None:
                        total_progress.update(1)
                        total_progress.set_postfix({
                            'Epoch': f'{epoch + 1}/{num_epochs}',
                            'Loss': f'{avg_loss_across_gpus:.4f}',
                            'LR': f'{current_lr:.2e}',
                            'Global Step': global_batch_count
                        })
                    
                    self.logger.log_step(epoch + 1, step, len(dataloader), avg_loss_across_gpus, current_lr)
                    self.accelerator.wait_for_everyone()
                    # 按步数保存检查点
                    if save_steps > 0 and global_batch_count  % save_steps == 0:
                        if self.accelerator.is_main_process:
                            checkpoint_name = f"checkpoint-{training_type.lower()}-step-{global_batch_count}-Controltextnet-third"
                            self.trainer.save_checkpoint(checkpoint_name)
                            self.logger.log_checkpoint_save(checkpoint_name)
                            tqdm.write(f"💾 Step checkpoint saved at global step {global_batch_count}: {checkpoint_name}")
                if self.accelerator.is_main_process and (global_batch_count  % 100 == 0 or global_batch_count  == 1):
                    self.trainer.track_parameter_changes(global_step, self.logger)
                if self.accelerator.is_main_process and epoch_progress:
                   epoch_progress.close()
                if self.accelerator.is_main_process and num_batches > 0:
                    avg_loss = total_loss / num_batches
                    current_lr = self.trainer.scheduler.get_last_lr()[0] if hasattr(self.trainer.scheduler, 'get_last_lr') else training_config.get('learning_rate', 5e-5)
                    self.logger.log_epoch_end(epoch + 1, avg_loss, current_lr)
                    tqdm.write(f"✅ Epoch {epoch + 1} completed - Avg Loss: {avg_loss:.4f}, LR: {current_lr:.2e}, Global Steps: {global_step}")
                self.accelerator.wait_for_everyone()
                if (epoch + 1) % epoch_save_interval == 0:
                    if self.accelerator.is_main_process:
                        checkpoint_name = f"checkpoint-{training_type.lower()}-step-{global_batch_count}-Controltextnet-third"
                        self.trainer.save_checkpoint(checkpoint_name)
                        self.logger.log_checkpoint_save(checkpoint_name)
                        tqdm.write(f"💾 Epoch checkpoint saved: {checkpoint_name}")
            if self.accelerator.is_main_process:
                final_checkpoint_name =  f"checkpoint-{training_type.lower()}-step-{global_batch_count}-Controltextnet-third"
                self.trainer.save_checkpoint(final_checkpoint_name)
                self.logger.log_checkpoint_save(final_checkpoint_name)
                tqdm.write(f"💾 Final checkpoint saved: {final_checkpoint_name}")
                
                if total_progress:
                    total_progress.close()
                tqdm.write(f"🎉 {training_type} 训练完成！总共训练了 {global_step} 个全局步数")
        enhanced_train_loop(dataloader, training_mode)

    
    def resume_from_checkpoint(self, checkpoint_path):
        """从检查点恢复训练"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        self.logger.log_info(f"Resuming from checkpoint: {checkpoint_path}")
        
        if self.config.is_lora_training():
            if os.path.isdir(f"{checkpoint_path}_unet_lora"):
                unet_path = f"{checkpoint_path}_unet_lora"
                controlnet_path = f"{checkpoint_path}_controlnet_lora" if os.path.exists(f"{checkpoint_path}_controlnet_lora") else None
                self.trainer.load_lora_weights(unet_path, controlnet_path)
            else:
                self.logger.log_warning("LoRA checkpoint format not recognized")
        else:
            if os.path.isdir(checkpoint_path):
                # 完整pipeline恢复
                self.logger.log_info("Loading full model checkpoint...")

            else:
                self.logger.log_warning("Full model checkpoint format not recognized")


def main():
    """主训练函数"""
    parser = argparse.ArgumentParser(description="Train Remote Sensing Model (LoRA or Full Fine-tuning)")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume from")
    parser.add_argument("--mode", type=str, choices=['lora', 'full'], help="Override training mode from config")
    args = parser.parse_args()
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=False,  # 设为 False，能解决 80% 的 prepare 阶段死锁
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=4,  # 保持你的 4 步累积
        log_with="tensorboard", 
        project_dir="./logs",
        split_batches=False,            # 设为 False 确保每个进程处理相同的 batch 大小
        kwargs_handlers=[ddp_kwargs]    # 必须把上面定义的 ddp_kwargs 传进去
    )
    if accelerator.is_main_process:
        print("🚀 Multi-GPU Training with Accelerate")
        print(f"   Device: {accelerator.device}")
        print(f"   Mixed Precision: {accelerator.mixed_precision}")
        print(f"   Num Processes: {accelerator.num_processes}")
        print(f"   Process Index: {accelerator.process_index}")
    # 加载配置
    print("Loading configuration...")
    config = load_config(args.config)
    if args.mode:
        config.update_paths(**{'training.training_mode': args.mode})
        print(f"Training mode overridden to: {args.mode}")
    print("Validating data paths...")
    data_config = config.get_data_config()
    output_config = config.get_output_config()
    create_output_directories(output_config)
    logger = TrainingLogger(output_config['log_dir'])
    training_mode = "LoRA" if config.is_lora_training() else "Full Fine-tuning"
    logger.log_info(f"Starting {training_mode} training...")
    
    try:
        training_manager = TrainingManager(config, logger,accelerator)
        logger.log_info("Creating dataloader...")
        training_config = config.get_training_config()
        dataloader, dataset = create_dataloader(data_config, training_config)
        logger.log_info(f"Dataset created - Size: {len(dataset)}, Batches: {len(dataloader)}")
        
        # =================================================================
        # 🆕 新增：打印总 Batch Size (不含梯度累积)
        # =================================================================
        if accelerator.is_main_process:
            per_device_batch_size = training_config.get('batch_size', 1)
            total_parallel_batch = per_device_batch_size * accelerator.num_processes
            print("\n" + "="*50)
            print(f"🔢 Total Batch Size (Data Parallel): {total_parallel_batch}")
            print(f"   Details: {per_device_batch_size} (per GPU) × {accelerator.num_processes} (GPUs)")
            print("="*50 + "\n")
        # =================================================================

        trainer, dataloader = training_manager.setup_trainer(dataloader)
        if args.resume:
            training_manager.resume_from_checkpoint(args.resume)
        logger.log_info("Starting training loop...")
        training_manager.train_with_enhanced_logging(dataloader)
        metrics_path = os.path.join(output_config['log_dir'], 'training_metrics.json')
        logger.save_metrics(metrics_path)
        curves_path = os.path.join(output_config['log_dir'], 'training_curves.png')
        plot_training_curves(logger.metrics, curves_path)
        logger.log_info("Training completed successfully!")
    except Exception as e:
        logger.log_error(f"Training failed: {e}")
        import traceback
        logger.log_error(f"Traceback: {traceback.format_exc()}")
        raise
if __name__ == "__main__":
    main()

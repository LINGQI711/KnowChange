import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from diffusers import AutoencoderKL, DDIMScheduler
import multiprocessing
import glob
from tqdm import tqdm
import time
import math

# ========================================================================== #
#  配置区域 (请在此处修改路径和显卡配置)
# ========================================================================== #

GPU_CONFIG = {
    1: 2,  # 示例：GPU 1 跑 2 个进程
}

LOCAL_SD_DIR = "/home/user/KnowChange/retrain_generation/stable-diffusion-2-inpainting"
LOCAL_RSDIT_WEIGHT = "/home/user/KnowChange/retrain_generation/Changen2/changen2_weights/Changen2_RSDiT-B-2-OEM-256/0500000.pt"

OEM_IMAGE_DIR = "/home/user/datasets/Changen2-S9-10K/A"
OEM_MASK_DIR = "/home/user/datasets/Changen2-S9-10K/semantic_A"

BASE_OUTPUT_DIR = "/home/user/Gen/data_Gen_Changen2_V3"

# ========================================================================== #
#  系统路径设置
# ========================================================================== #
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TORCHANGE_ROOT = os.path.join(SCRIPT_DIR, "pytorch-change-models")
if TORCHANGE_ROOT not in sys.path:
    sys.path.insert(0, TORCHANGE_ROOT)

from torchange.models.changen2 import change_event_simulation as ces
from torchange.models.changen2.rsdit import RSDiT_models, RSDiT

NUM_OEM_CLASSES = 9
OEM_PALETTE = [
    0, 0, 0, 128, 0, 0, 0, 255, 0, 128, 128, 128, 255, 255, 0,
    0, 128, 0, 0, 0, 255, 255, 165, 0, 255, 0, 0
] + [0, 0, 0] * (256 - 9)

# ========================================================================== #
#  辅助函数
# ========================================================================== #

def _round_up(value: int, divisor: int) -> int:
    return int(np.ceil(value / divisor) * divisor)

def create_rsdit_from_weights(weight_path: str, device: str = "cuda") -> tuple:
    state_dict = torch.load(weight_path, map_location=device)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    y_w = state_dict.get("y_embedder.convs.0.weight")
    label_channels = int(y_w.shape[1]) if y_w is not None else 1
    t_w = state_dict.get("t_embedder.mlp.0.weight")
    hidden_size = int(t_w.shape[0]) if t_w is not None else 768
    variant_map = {384: "RSDiT-S/2", 768: "RSDiT-B/2", 1024: "RSDiT-L/2", 1152: "RSDiT-XL/2"}
    model_key = variant_map.get(hidden_size, "RSDiT-B/2")
    model = RSDiT_models[model_key](label_channels=label_channels)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, label_channels

def preprocess_image_pil(img_pil, target_h, target_w):
    img = img_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

def resize_mask_np(mask_np, target_h, target_w):
    pil = Image.fromarray(mask_np.astype(np.uint8))
    pil = pil.resize((target_w, target_h), Image.Resampling.NEAREST)
    return np.array(pil, dtype=np.int64)

def mask_np_to_tensor(mask_np, label_channels, device="cuda"):
    if label_channels == 1:
        t = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    else:
        t = torch.from_numpy(mask_np).long()
        t = F.one_hot(t, num_classes=label_channels).permute(2, 0, 1).unsqueeze(0).float()
    return t.to(device)

def postprocess_image(tensor):
    tensor = (tensor / 2 + 0.5).clamp(0, 1)
    arr = tensor.cpu().permute(0, 2, 3, 1).numpy()[0]
    return Image.fromarray((arr * 255).astype(np.uint8))

def save_rgb_mask(mask_np, save_path):
    img = Image.fromarray(mask_np.astype(np.uint8), mode='P')
    img.putpalette(OEM_PALETTE)
    img = img.convert("RGB")
    img.save(save_path)

def get_target_filename(img_path):
    """
    统一处理文件名的逻辑，确保主进程和Worker进程对文件名的判断一致。
    """
    base_name = os.path.basename(img_path)
    pure_name = os.path.splitext(base_name)[0]
    # 处理 .tif.png 这种特殊情况，或者 .tif 后缀
    if pure_name.lower().endswith('.tif'): 
        pure_name = os.path.splitext(pure_name)[0]
    return f"{pure_name}.png"

# ========================================================================== #
#  核心 Worker 逻辑
# ========================================================================== #

def worker_process(gpu_id, file_pairs, output_dirs, progress_queue):
    try:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(device)
        print(f"[GPU {gpu_id}] 进程启动，准备加载模型...")

        vae = AutoencoderKL.from_pretrained(os.path.join(LOCAL_SD_DIR, "vae")).to(device)
        vae.eval()

        scheduler = DDIMScheduler(
            beta_start=0.0001, beta_end=0.02, beta_schedule="linear",
            num_train_timesteps=1000, prediction_type="epsilon", clip_sample=False
        )
        scheduler.set_timesteps(50)

        rsdit_model, label_channels = create_rsdit_from_weights(LOCAL_RSDIT_WEIGHT, device=device)
        
        print(f"[GPU {gpu_id}] 模型加载完毕，开始处理 {len(file_pairs)} 个任务")

        for img_path, mask_path in file_pairs:
            try:
                # 使用统一函数获取目标文件名
                target_filename = get_target_filename(img_path)

                # 双重检查：虽然主进程过滤过，但防止多进程写入冲突或手动删除
                final_check_path = os.path.join(output_dirs["t2"], target_filename)
                if os.path.exists(final_check_path):
                    progress_queue.put(1) 
                    continue

                # --- 数据加载 ---
                orig_img_pil = Image.open(img_path).convert("RGB")
                orig_w, orig_h = orig_img_pil.size
                
                orig_mask_pil = Image.open(mask_path).convert("L")
                S_t_np_full = np.array(orig_mask_pil, dtype=np.int64)

                # --- 预处理 ---
                proc_h = _round_up(orig_h, 16)
                proc_w = _round_up(orig_w, 16)

                # --- 变化事件模拟 ---
                S_t_plus_1_np_full = ces.random_transition(S_t_np_full, num_classes=NUM_OEM_CLASSES, p=0.3)
                change_mask_np_full = (S_t_np_full != S_t_plus_1_np_full)

                # --- 准备 Tensor ---
                I_t = preprocess_image_pil(orig_img_pil, proc_h, proc_w).to(device)
                S_t_plus_1_np_proc = resize_mask_np(S_t_plus_1_np_full, proc_h, proc_w)
                y_cond = mask_np_to_tensor(S_t_plus_1_np_proc, label_channels, device)
                
                change_mask_proc = resize_mask_np(change_mask_np_full.astype(np.int64), proc_h, proc_w).astype(np.float32)
                C_proc = torch.from_numpy(change_mask_proc).unsqueeze(0).unsqueeze(0).to(device)
                lambda_guidance = 0.5
                
                # --- 扩散生成 ---
                with torch.no_grad():
                    latent_dist = vae.encode(I_t).latent_dist
                    x_t_0 = latent_dist.sample() * vae.config.scaling_factor
                    
                C_latent = F.interpolate(C_proc, size=x_t_0.shape[-2:], mode="nearest")
                x_t_plus_1_i = torch.randn_like(x_t_0)
                guidance_steps = int(0.5 * 50) 
                noise_fixed = torch.randn_like(x_t_0)

                for step_idx, t_step in enumerate(scheduler.timesteps):
                    x_t_noisy = scheduler.add_noise(x_t_0, noise_fixed, t_step)
                    
                    if step_idx < guidance_steps:
                        guide_w = lambda_guidance * (1.0 - step_idx / max(guidance_steps, 1))
                        changed_part = (1 - guide_w) * x_t_plus_1_i + guide_w * x_t_noisy
                        x_t_plus_1_i = C_latent * changed_part + (1 - C_latent) * x_t_noisy
                    else:
                        x_t_plus_1_i = C_latent * x_t_plus_1_i + (1 - C_latent) * x_t_noisy
                    
                    with torch.no_grad():
                        t_tensor = t_step.unsqueeze(0).to(device)
                        model_output = rsdit_model(x_t_plus_1_i, t_tensor, y_cond)

                    if model_output.shape[1] == x_t_plus_1_i.shape[1] * 2:
                        noise_pred = model_output[:, :x_t_plus_1_i.shape[1], :, :]
                    else:
                        noise_pred = model_output

                    x_t_plus_1_i = scheduler.step(noise_pred, t_step, x_t_plus_1_i).prev_sample
                
                # Decode
                with torch.no_grad():
                    x_decoded = x_t_plus_1_i / vae.config.scaling_factor
                    I_t_plus_1 = vae.decode(x_decoded).sample

                # --- 后处理与保存 ---
                gen_img_pil = postprocess_image(I_t_plus_1)
                if (proc_h, proc_w) != (orig_h, orig_w):
                    gen_img_pil = gen_img_pil.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
                
                orig_arr = np.array(orig_img_pil)
                gen_arr = np.array(gen_img_pil)
                change_3ch = np.stack([change_mask_np_full] * 3, axis=-1)
                result_arr = np.where(change_3ch, gen_arr, orig_arr)
                result_img = Image.fromarray(result_arr.astype(np.uint8))

                # 保存文件
                orig_img_pil.save(os.path.join(output_dirs["t1"], target_filename))
                result_img.save(os.path.join(output_dirs["t2"], target_filename)) # 关键输出
                
                Image.fromarray(S_t_np_full.astype(np.uint8)).save(os.path.join(output_dirs["label1"], target_filename))
                Image.fromarray(S_t_plus_1_np_full.astype(np.uint8)).save(os.path.join(output_dirs["label2"], target_filename))
                
                save_rgb_mask(S_t_np_full, os.path.join(output_dirs["label1_rgb"], target_filename))
                save_rgb_mask(S_t_plus_1_np_full, os.path.join(output_dirs["label2_rgb"], target_filename))
                
                change_mask_img = Image.fromarray((change_mask_np_full.astype(np.uint8)) * 255, mode='L')
                change_mask_img.save(os.path.join(output_dirs["change"], target_filename))

                progress_queue.put(1)

            except Exception as e:
                print(f"\n[GPU {gpu_id}] Error processing {img_path}: {e}")
                progress_queue.put(0)

    except Exception as e:
        print(f"[GPU {gpu_id}] Critical Process Error: {e}")

# ========================================================================== #
#  主程序
# ========================================================================== #

def main():
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 2. 准备输出目录
    folders = ["t1", "t2", "label1", "label2", "label1_rgb", "label2_rgb", "change"]
    dir_map = {}
    for f in folders:
        path = os.path.join(BASE_OUTPUT_DIR, f)
        os.makedirs(path, exist_ok=True)
        dir_map[f] = path

    # 3. 扫描并配对文件
    print("📂 正在扫描输入文件...")
    img_files = sorted([f for f in os.listdir(OEM_IMAGE_DIR) if f.lower().endswith((".png", ".tif", ".tiff"))])
    
    valid_pairs = []
    for f in img_files:
        img_p = os.path.join(OEM_IMAGE_DIR, f)
        msk_p = os.path.join(OEM_MASK_DIR, f)
        if os.path.exists(msk_p):
            valid_pairs.append((img_p, msk_p))
    
    total_found = len(valid_pairs)
    print(f"✅ 找到 {total_found} 对有效影像和标签。")

    # ========================================================================== #
    #  新增：检查已生成文件，过滤任务列表
    # ========================================================================== #
    print("🔍 正在检查已生成的文件 (断点续传检测)...")
    todo_pairs = []
    skipped_count = 0
    
    # 我们以 't2' (生成的最终结果图) 目录作为检查标准
    check_dir = dir_map["t2"]

    for img_path, mask_path in valid_pairs:
        # 使用相同的逻辑生成目标文件名
        target_filename = get_target_filename(img_path)
        target_path = os.path.join(check_dir, target_filename)
        
        if os.path.exists(target_path):
            skipped_count += 1
        else:
            todo_pairs.append((img_path, mask_path))

    print(f"⏭️  已跳过: {skipped_count} 张 (文件已存在)")
    print(f"📋 剩余任务: {len(todo_pairs)} 张")

    if len(todo_pairs) == 0:
        print("🎉 所有任务已完成，无需处理！")
        return

    # 4. 计算总进程数并分配任务 (只分配 todo_pairs)
    total_processes = sum(GPU_CONFIG.values())
    chunk_size = math.ceil(len(todo_pairs) / total_processes)
    
    print(f"🚀 启动 {total_processes} 个进程处理剩余任务...")

    manager = multiprocessing.Manager()
    queue = manager.Queue()
    process_list = []
    
    current_idx = 0
    for gpu_id, num_procs in GPU_CONFIG.items():
        for _ in range(num_procs):
            end_idx = min(current_idx + chunk_size, len(todo_pairs))
            if current_idx >= len(todo_pairs):
                break 
            
            chunk = todo_pairs[current_idx : end_idx]
            current_idx = end_idx
            
            if not chunk: continue

            p = multiprocessing.Process(
                target=worker_process,
                args=(gpu_id, chunk, dir_map, queue)
            )
            p.start()
            process_list.append(p)

    # 6. 进度条监控 (总数为剩余任务数)
    pbar = tqdm(total=len(todo_pairs), unit="img", desc="Generating")
    completed_count = 0
    
    while completed_count < len(todo_pairs):
        if not any(p.is_alive() for p in process_list) and queue.empty():
            break
            
        try:
            while not queue.empty():
                queue.get_nowait()
                completed_count += 1
                pbar.update(1)
        except:
            pass
        time.sleep(0.5)

    pbar.close()

    for p in process_list:
        p.join()

    print(f"\n✨ 所有任务完成！输出目录: {BASE_OUTPUT_DIR}")

if __name__ == "__main__":
    main()

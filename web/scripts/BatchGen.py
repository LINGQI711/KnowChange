import os
import glob
import multiprocessing
import numpy as np
import torch
from tqdm import tqdm
from AutoGen import AutoInpaintingGenerator # 引用上面的文件

# ================= 配置 =================
CONFIG = {
    "model_path": "/home/qiyaoyi/qyy/qyy/dataset/qyy_dataset/local/HySCDG_Inpainting",
    "controltextnet_path": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/checkpoints_useful/L2I_model/checkpoint-full fine-tuning-step-72800-Controltextnet-third_controltextnet",
    "unet_path": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/checkpoints_useful/L2I_model/checkpoint-full fine-tuning-step-72800-Controltextnet-third_unet",
    "t2l_base_model": "/home/qiyaoyi/.cache/modelscope/hub/models/AI-ModelScope/FLUX.1-Fill-dev",
    "t2l_checkpoint": "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/T2L_Model/checkpoint_10_29/checkpoint-270000",
    "vlm_provider": "qwen",
    "vlm_model": "qwen3-vl-flash"
}

IMG_DIR = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/data/image"
ANN_DIR = "/home/qiyaoyi/qyy/qyy/FineTuning-SD-with-CN/Lab/Lab1/data/label"
SAVE_DIR = "/home/qiyaoyi/qyy/qyy/Gen/pipeline_10k_serial"

os.makedirs(SAVE_DIR, exist_ok=True)

# ================= Worker 进程 =================
def worker_process(gpu_id, proc_idx, file_subset):
    """
    Worker 进程：
    1. 绑定到指定 GPU
    2. 加载全套模型
    3. 串行处理分配到的图片列表
    """
    target_device = f"cuda:{gpu_id}"
    print(f"🚀 [Worker GPU-{gpu_id} | P-{proc_idx}] 启动... 待处理: {len(file_subset)} 张")
    
    try:
        # 初始化生成器
        generator = AutoInpaintingGenerator(CONFIG, device=target_device)
        
        # 串行循环
        # 使用 tqdm，设置 position 避免多进程进度条错乱
        pbar = tqdm(file_subset, desc=f"GPU{gpu_id}-P{proc_idx}", position=gpu_id*10 + proc_idx)
        
        for img_p, msk_p in pbar:
            generator.process_one_image(img_p, msk_p, SAVE_DIR)
            
        print(f"✅ [Worker GPU-{gpu_id} | P-{proc_idx}] 任务完成！")
        
    except Exception as e:
        print(f"❌ [Worker GPU-{gpu_id} | P-{proc_idx}] 崩溃: {e}")
        import traceback
        traceback.print_exc()

# ================= 主程序 =================
if __name__ == "__main__":
    # 必须使用 spawn 启动方式
    multiprocessing.set_start_method('spawn', force=True)
    
    # 1. 扫描文件
    print("📂 Scanning files...")
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.tif")) + glob.glob(os.path.join(IMG_DIR, "*.png")))
    msk_files = sorted(glob.glob(os.path.join(ANN_DIR, "*.tif")) + glob.glob(os.path.join(ANN_DIR, "*.png")))
    all_pairs = list(zip(img_files, msk_files))
    
    # 2. 硬件资源分配
    # -----------------------------------------------------
    GPU_IDS = [3, 5, 6]  # 您的可用显卡
    
    # 🔥 核心配置：每张 98GB 卡跑多少个进程？
    # 建议设为 3。如果还剩很多显存，可以尝试 4。如果 OOM，改为 2。
    PROCESSES_PER_CARD = 2
    # -----------------------------------------------------
    
    total_workers = len(GPU_IDS) * PROCESSES_PER_CARD
    print(f"⚙️ 资源池: {len(GPU_IDS)} GPUs x {PROCESSES_PER_CARD} Procs = {total_workers} 并行 Workers")
    
    # 3. 数据切分
    # 将 10000 张图切成 total_workers 份
    chunks = np.array_split(all_pairs, total_workers)
    
    processes = []
    chunk_ptr = 0
    
    # 4. 启动进程
    for gpu in GPU_IDS:
        for p_idx in range(PROCESSES_PER_CARD):
            subset = chunks[chunk_ptr].tolist()
            if len(subset) == 0: continue
            
            p = multiprocessing.Process(
                target=worker_process, 
                args=(gpu, p_idx, subset)
            )
            p.start()
            processes.append(p)
            chunk_ptr += 1
            
    print(f"\n🚀 已启动 {len(processes)} 个进程，开始全速生成...\n")
    
    # 5. 等待结束
    for p in processes:
        p.join()
        
    print("\n🎉🎉🎉 所有任务处理完毕！")
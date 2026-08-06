import os
import torch
import numpy as np
import rasterio
import random
import cv2
from torch.utils.data import Dataset
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor
from typing import List, Dict, Any, Optional, Union
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ==========================================
# 1. Dataset 定义 (保持不变)
# ==========================================
class xBD_dataset(Dataset):
    def __init__(self, data_config):
        self.data_root = "/home/user/datasets/xBD/data_512/train"
        self.clip_path = "/home/user/KnowChange/models/clip-vit-base-patch32"
        self.image_size = 512
        
        # 0 is background
        self.class_info = {
            1: 'no damage building',    
            2: 'minor damage building', 
            3: 'major damage building', 
            4: 'destroyed building'     
        }
        
        self.test_output_dir = "/home/user/KnowChange/data/test"
        os.makedirs(self.test_output_dir, exist_ok=True)
        
        self.clip_index_file_path = os.path.join(self.test_output_dir, "class_clip_embeddings_xBD_v4_fixed.npy")
        
        self.available_images = self._scan_xbd_dual_temporal()
        print(f"✅ Found {len(self.available_images)} valid pre/post image pairs in {self.data_root}")

    def _scan_xbd_dual_temporal(self):
        all_pairs = []
        img_dir = os.path.join(self.data_root, "images")
        tar_dir = os.path.join(self.data_root, "targets")

        if not os.path.exists(img_dir):
            return []

        post_images = [f for f in os.listdir(img_dir) if "post_disaster" in f]

        for post_img_name in post_images:
            pre_img_name = post_img_name.replace("post_disaster", "pre_disaster")
            
            def get_target_name(img_name):
                base, ext = os.path.splitext(img_name)
                if "_r" in base and "_c" in base:
                    main_part = base.split("_r")[0]
                    suffix = base.split(main_part)[1]
                    return f"{main_part}_target{suffix}{ext}"
                return f"{base}_target{ext}"

            post_tar_name = get_target_name(post_img_name)
            pre_tar_name = get_target_name(pre_img_name)

            pre_img_path = os.path.join(img_dir, pre_img_name)
            post_tar_path = os.path.join(tar_dir, post_tar_name)
            pre_tar_path = os.path.join(tar_dir, pre_tar_name)

            if os.path.exists(pre_img_path):
                disaster_type = post_img_name.split('_')[0].replace('-', ' ')
                all_pairs.append({
                    'base_id': post_img_name.split('_r')[0], 
                    'pre_img': pre_img_path,
                    'post_img': os.path.join(img_dir, post_img_name),
                    'pre_tar': pre_tar_path if os.path.exists(pre_tar_path) else None,
                    'post_tar': post_tar_path if os.path.exists(post_tar_path) else None,
                    'disaster': disaster_type
                })
        return all_pairs

    def _encode_class_descriptions_with_clip(self):
        print("🔄 Generating new CLIP embeddings for corrected classes...")
        model = CLIPModel.from_pretrained(self.clip_path)
        processor = CLIPProcessor.from_pretrained(self.clip_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        
        texts = [self.class_info[i] for i in range(1, 5)]
        inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            embeddings = model.get_text_features(**inputs)
            
        zero_embed = torch.zeros((1, 512)).to(device)
        final_embeddings = torch.cat([zero_embed, embeddings], dim=0)
        
        np.save(self.clip_index_file_path, final_embeddings.cpu().numpy())
        print(f"✅ Saved corrected embeddings to {self.clip_index_file_path}")

    def generate_pixel_clip_embeddings(self, mask_path):
        if not os.path.exists(self.clip_index_file_path):
            self._encode_class_descriptions_with_clip()
        class_embeddings = torch.from_numpy(np.load(self.clip_index_file_path)).float()
        
        if mask_path is None or not os.path.exists(mask_path):
            return torch.zeros((self.image_size, self.image_size, 512))

        with rasterio.open(mask_path) as src:
            mask = src.read(1).astype(np.uint8)
        
        flat_labels = torch.from_numpy(mask).view(-1).long()
        flat_labels = torch.clamp(flat_labels, 0, 4)
        pixel_embeddings = class_embeddings[flat_labels]
        return pixel_embeddings.view(mask.shape[0], mask.shape[1], 512)

    def generate_mask_dynamic(self, mask_data: np.ndarray, image_h: int, image_w: int) -> np.ndarray:
        prob = random.random()

        # 策略 1: 全白掩码 (全图重绘)
        # ⬇️ 降低比例: 从 40% 降到 15%
        # 目的: 减少模型完全不看原图的情况，强制利用上下文信息
        if prob < 0.15:
            return np.ones((image_h, image_w), dtype=np.float32)

        # 策略 2: 语义掩码 (只重绘建筑物区域)
        # ⬆️ 提高比例: 从 30% 提至 55% (即 0.15 ~ 0.70 的区间)
        # 目的: 这是核心策略。Mask 为 1 的地方是建筑物，模型需要根据 CLIP Embedding 重建这些像素。
        # 这样模型会集中精力学习 "如何把这个轮廓填补成受损建筑物"。
        elif prob < 0.70:
            semantic_mask = (mask_data > 0).astype(np.float32)
            
            # 边界情况检查: 如果图中几乎没有建筑物(全黑)，则回退到随机矩形策略
            if semantic_mask.sum() < 10: 
                pass # Fall through to random box
            else:
                return semantic_mask

        # 策略 3: 随机矩形掩码 (局部重绘)
        # 保持约 30% 的比例 (0.70 ~ 1.0)
        # 目的: 模拟部分遮挡或局部丢失，增加模型的泛化能力
        mask = np.zeros((image_h, image_w), dtype=np.float32)
        min_h, max_h = image_h // 4, image_h // 4 * 3
        min_w, max_w = image_w // 4, image_w // 4 * 3
        
        h_crop = random.randint(min_h, max_h)
        w_crop = random.randint(min_w, max_w)
        
        y_start = random.randint(0, image_h - h_crop)
        x_start = random.randint(0, image_w - w_crop)
        
        mask[y_start:y_start+h_crop, x_start:x_start+w_crop] = 1.0
        return mask

    def __getitem__(self, idx):
        data = self.available_images[idx]
        is_post = random.random() > 0.5
        img_path = data['post_img'] if is_post else data['pre_img']
        tar_path = data['post_tar'] if is_post else data['pre_tar']

        with rasterio.open(img_path) as src:
            img = src.read([1, 2, 3]) / 255.0
        
        full_prompt = "" 

        xbd_colors = np.array([
            [0, 0, 0],       
            [0, 255, 0],     
            [0, 0, 255],     
            [255, 165, 0],   
            [255, 0, 0]      
        ], dtype=np.uint8)

        mask_data = None
        if tar_path:
            with rasterio.open(tar_path) as src:
                mask_data = src.read(1) 
            color_ctrl = xbd_colors[np.clip(mask_data, 0, 4)] 
            color_ctrl = np.transpose(color_ctrl, (2, 0, 1)) / 255.0
            raw_mask = self.generate_mask_dynamic(mask_data, mask_data.shape[0], mask_data.shape[1])
        else:
            color_ctrl = np.zeros((3, self.image_size, self.image_size), dtype=np.float32)
            raw_mask = np.ones((self.image_size, self.image_size), dtype=np.float32)
            mask_data = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        clip_embeddings = self.generate_pixel_clip_embeddings(tar_path)

        img_tensor = F.interpolate(torch.from_numpy(img).unsqueeze(0).float(), size=(self.image_size, self.image_size), mode='bilinear').squeeze(0)
        mask_tensor = F.interpolate(torch.from_numpy(raw_mask).unsqueeze(0).unsqueeze(0), size=(self.image_size, self.image_size), mode='nearest').squeeze(0)
        control_tensor = F.interpolate(torch.from_numpy(color_ctrl).unsqueeze(0).float(), size=(self.image_size, self.image_size), mode='bilinear').squeeze(0)
        clip_embeddings = F.interpolate(clip_embeddings.unsqueeze(0).permute(0, 3, 1, 2), size=(self.image_size, self.image_size), mode='bilinear').permute(0, 2, 3, 1).squeeze(0)

        return {
            'images': img_tensor,
            'masks': mask_tensor,
            'control_images': control_tensor, 
            'prompts': full_prompt,
            'clip_embeddings': clip_embeddings,
            'img_id': data['base_id'],
            'is_post': is_post,
            'target_path': tar_path
        }

    def __len__(self):
        return len(self.available_images)

# ==========================================
# 2. 严谨的对齐检查函数 (Focus on Non-Zero Areas)
# ==========================================
def verify_embeddings_strict(dataset, num_samples=10, output_dir="test_results"):
    os.makedirs(output_dir, exist_ok=True)
    print(f"📂 Output directory: {output_dir}")

    total_len = len(dataset)
    indices = random.sample(range(total_len), min(num_samples, total_len))

    # 颜色定义
    xbd_colors = np.array([
        [0, 0, 0],       # 0: Background
        [0, 255, 0],     # 1: No Damage (Green)
        [0, 0, 255],     # 2: Minor Damage (Blue)
        [255, 165, 0],   # 3: Major Damage (Orange)
        [255, 0, 0]      # 4: Destroyed (Red)
    ]) / 255.0
    xbd_labels = ['Background', 'No Damage', 'Minor Damage', 'Major Damage', 'Destroyed']

    # 加载标准 embedding 字典
    class_emb_path = dataset.clip_index_file_path
    if not os.path.exists(class_emb_path):
        dataset._encode_class_descriptions_with_clip()
    
    # (5, 512)
    reference_embeddings = torch.from_numpy(np.load(class_emb_path)).float()

    for i, idx in enumerate(indices):
        print(f"\n[{i+1}/{num_samples}] Verifying Sample Index: {idx} ...")
        sample = dataset[idx]
        
        # 1. 获取 Dataset 输出的 Embedding (H, W, 512)
        dataset_emb_tensor = sample['clip_embeddings'] 
        
        # 2. 准备 Ground Truth
        if sample['target_path'] and os.path.exists(sample['target_path']):
            with rasterio.open(sample['target_path']) as src:
                gt_raw = src.read(1)
            # Nearest Resize 保持整数类别 ID
            gt_resized = cv2.resize(gt_raw, (512, 512), interpolation=cv2.INTER_NEAREST)
            gt_tensor = torch.from_numpy(np.clip(gt_resized, 0, 4)).long()
            
            # 生成理论 Embedding
            expected_emb_tensor = reference_embeddings[gt_tensor]
            gt_color = xbd_colors[gt_tensor.numpy()]
        else:
            # 没有 Target 文件，跳过或全黑
            gt_resized = np.zeros((512, 512), dtype=np.uint8)
            gt_tensor = torch.zeros((512, 512), dtype=torch.long)
            expected_emb_tensor = torch.zeros((512, 512, 512))
            gt_color = np.zeros((512, 512, 3))

        # 3. 计算 Cosine Similarity Map
        emb_actual = dataset_emb_tensor.permute(2, 0, 1)   # (512, H, W)
        emb_expected = expected_emb_tensor.permute(2, 0, 1) # (512, H, W)
        
        sim_map = F.cosine_similarity(emb_actual, emb_expected, dim=0, eps=1e-8) # (H, W)
        sim_map_np = sim_map.numpy()

        # === 关键修改：只关注非背景区域 (Non-Zero Mask) ===
        # 创建 Mask: 只有 GT > 0 的地方是 True
        building_mask = (gt_resized > 0)
        
        # 如果整张图没有建筑物，就不用统计了
        has_buildings = np.sum(building_mask) > 0
        
        if has_buildings:
            # 提取建筑物区域的相似度
            building_sim_scores = sim_map_np[building_mask]
            mean_building_sim = np.mean(building_sim_scores)
            min_building_sim = np.min(building_sim_scores)
            
            # 误差图：只在建筑物区域显示低相似度，背景强制为 0 (黑色)
            # 逻辑：如果 (是建筑物 AND 相似度低) -> 显示误差值；否则 -> 0
            # 为了可视化清晰，我们反转一下：显示 "不相似度" (1 - sim)
            error_vis = np.zeros_like(sim_map_np)
            error_vis[building_mask] = 1.0 - sim_map_np[building_mask]
            
            # 相似度热力图：背景设为 0 (黑色)，建筑物区域显示真实相似度
            sim_vis_masked = np.zeros_like(sim_map_np)
            sim_vis_masked[building_mask] = sim_map_np[building_mask]
            
        else:
            mean_building_sim = 1.0 # 无建筑物视为完美
            min_building_sim = 1.0
            error_vis = np.zeros((512, 512))
            sim_vis_masked = np.zeros((512, 512))

        # 4. 绘图
        fig, axes = plt.subplots(1, 4, figsize=(24, 6))
        
        # Col 1: Original
        img_vis = sample['images'].permute(1, 2, 0).cpu().numpy()
        axes[0].imshow(img_vis)
        axes[0].set_title(f"Original Image\nID: {sample['img_id']}")
        axes[0].axis('off')

        # Col 2: GT Label
        axes[1].imshow(gt_color)
        axes[1].set_title("Ground Truth (Non-Zero Areas)")
        axes[1].axis('off')
        
        # Col 3: Similarity on Buildings Only
        # 黑色 = 背景; 亮色 = 相似度高; 暗色 = 相似度低 (错位)
        im3 = axes[2].imshow(sim_vis_masked, cmap='inferno', vmin=0.8, vmax=1.0)
        axes[2].set_title("Building Similarity Only\n(Black=Background, Bright=Match)")
        axes[2].axis('off')
        plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)

        # Col 4: Error Highlight (Strict)
        # 只有在建筑物内部且相似度低时才变亮
        axes[3].imshow(error_vis, cmap='Reds', vmin=0, vmax=0.2) # vmax=0.2 表示只要相似度低于 0.8 就很红
        axes[3].set_title("Building Error Map\n(Red = Mismatch inside Building)")
        axes[3].axis('off')

        # Legend
        legend_elements = [Patch(facecolor=xbd_colors[j], label=xbd_labels[j]) for j in range(5)]
        fig.legend(handles=legend_elements, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.02))

        save_name = f"verify_strict_{i}_id_{sample['img_id']}.png"
        save_path = os.path.join(output_dir, save_name)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.15)
        plt.savefig(save_path, bbox_inches='tight', dpi=100)
        plt.close(fig)
        
        # 5. 打印分析 (只针对建筑物)
        if has_buildings:
            print(f"   📊 Building-Only Stats: Mean Sim={mean_building_sim:.4f}, Min Sim={min_building_sim:.4f}")
            if mean_building_sim > 0.92: # 稍微放宽一点，因为边缘插值会拉低平均分
                 print("   ✅ Buildings are aligned correctly.")
            else:
                 print("   ⚠️  Low similarity inside buildings! Check alignment.")
        else:
            print("   ⚪ No buildings in this sample (Skipped stats).")
            
        print(f"   💾 Saved verification to: {save_path}")

if __name__ == "__main__":
    config = {}
    print("正在初始化数据集...")
    dataset = xBD_dataset(config)
    
    output_dir = "/home/user/KnowChange/data/test/strict_check"
    # 运行严格验证
    verify_embeddings_strict(dataset, num_samples=10, output_dir=output_dir)
    print(f"\n🎉 验证完成。请检查 {output_dir}。第三列只显示建筑物的相似度，背景全黑。")

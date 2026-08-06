import os
import numpy as np
from PIL import Image
import glob

def split_image_pair_with_overlap(img_rgb, img_label, patch_size=512, overlap=50, base_name="", save_dir_rgb="./patches/rgb", save_dir_label="./patches/label"):
    """
    同步切割原图和标签图，带重叠，保存为PNG
    """
    h, w = img_label.shape
    step = patch_size - overlap
    patch_id = 0
    os.makedirs(save_dir_rgb, exist_ok=True)
    os.makedirs(save_dir_label, exist_ok=True)
    for y in range(0, h - patch_size + 1, step):
        for x in range(0, w - patch_size + 1, step):
            patch_rgb = img_rgb[y:y+patch_size, x:x+patch_size]
            patch_label = img_label[y:y+patch_size, x:x+patch_size]
            rgb_save_path = os.path.join(save_dir_rgb, f"{base_name}_{patch_id:04d}.png")
            label_save_path = os.path.join(save_dir_label, f"{base_name}_{patch_id:04d}.png")
            Image.fromarray(patch_rgb).save(rgb_save_path)
            Image.fromarray(patch_label.astype(np.uint8)).save(label_save_path)
            patch_id += 1

    print(f"✅ {base_name}: 切割完成，共 {patch_id} 个块（{patch_size}x{patch_size}, 重叠{overlap}px）")
    return patch_id


def process_dataset_folder(rgb_folder, label_folder, save_dir_rgb="./patches/rgb", save_dir_label="./patches/label", patch_size=512, overlap=50):
    """
    遍历文件夹，配对 .tif 和 _15label.png，切割并保存
    """
    # 获取所有 .tif 文件
    tif_paths = glob.glob(os.path.join(rgb_folder, "*.tif"))
    print(f"🔍 找到 {len(tif_paths)} 个 .tif 原图")

    total_patches = 0

    for tif_path in tif_paths:
        # 获取文件名（不含扩展名）
        base_name = os.path.splitext(os.path.basename(tif_path))[0]
        # 构造对应的 label 路径（添加 "_15label" 后缀）
        label_path = os.path.join(label_folder, base_name + "_15label.png")

        # 检查 label 是否存在
        if not os.path.exists(label_path):
            print(f"⚠️  跳过 {base_name}：未找到对应 Label 文件 {label_path}")
            continue

        # 加载图像
        try:
            img_rgb = np.array(Image.open(tif_path))
            img_label = np.array(Image.open(label_path))
        except Exception as e:
            print(f"❌ 加载失败 {base_name}: {e}")
            continue

        # 检查尺寸是否匹配
        if img_rgb.shape[:2] != img_label.shape:
            print(f"⚠️  尺寸不匹配 {base_name}: RGB {img_rgb.shape} vs Label {img_label.shape}")
            continue

        # 切割并保存
        n_patches = split_image_pair_with_overlap(
            img_rgb, img_label,
            patch_size=patch_size,
            overlap=overlap,
            base_name=base_name,  # 保存时使用原图名（不带_15label）
            save_dir_rgb=save_dir_rgb,
            save_dir_label=save_dir_label
        )
        total_patches += n_patches

    print(f"\n🎉 全部处理完成！共生成 {total_patches} 个图像块。")
    print(f"💾 原图块保存至: {save_dir_rgb}")
    print(f"💾 标签块保存至: {save_dir_label}")


# ========================
# 🚀 主程序入口
# ========================
if __name__ == "__main__":
    # 🔧 配置路径
    RGB_FOLDER = "/home/user/datasets/GID/GID/img_dir/train"   # 原图 .tif 文件夹
    LABEL_FOLDER = "/home/user/datasets/GID/GID/ann_dir/train" # Label .png 文件夹
    SAVE_DIR_RGB = "/home/user/datasets/gid_patches/rgb"    # 切割后原图保存路径
    SAVE_DIR_LABEL = "/home/user/datasets/gid_patches/label" # 切割后标签保存路径
    PATCH_SIZE = 512
    OVERLAP = 50

    # 开始处理
    process_dataset_folder(
        rgb_folder=RGB_FOLDER,
        label_folder=LABEL_FOLDER,
        save_dir_rgb=SAVE_DIR_RGB,
        save_dir_label=SAVE_DIR_LABEL,
        patch_size=PATCH_SIZE,
        overlap=OVERLAP
    )
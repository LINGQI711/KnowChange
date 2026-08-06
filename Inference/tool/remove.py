import os
from tqdm import tqdm

def remove_duplicates():
    # 1. 需要被清理的目录 (目标目录)
    clean_img_dir = "/home/user/Gen/Openearthmap/image"
    clean_lbl_dir = "/home/user/Gen/Openearthmap/label"  # 对应的标签目录，保持数据集一致性
    
    # 2. 参考目录 (如果这里面有，就删掉上面的)
    ref_dir = "/home/user/Gen/dataset_GenV4/img1"

    print(f"🔎 正在读取参考目录: {ref_dir}")
    if not os.path.exists(ref_dir):
        print("❌ 参考目录不存在！")
        return

    # 获取参考目录下的所有文件名
    ref_files = set(os.listdir(ref_dir))
    print(f"📋 参考目录共有 {len(ref_files)} 个文件")

    print(f"🧹 开始清理 {clean_img_dir} 中的重复项...")
    
    deleted_count = 0
    
    # 遍历参考文件名
    for fname in tqdm(ref_files, desc="去重中"):
        # 目标图片的完整路径
        target_img_path = os.path.join(clean_img_dir, fname)
        target_lbl_path = os.path.join(clean_lbl_dir, fname)
        
        # 如果目标文件夹里有这个文件
        if os.path.exists(target_img_path):
            try:
                # 1. 删除图片
                os.remove(target_img_path)
                
                # 2. 删除对应的 Label (如果有的话，保持一一对应)
                if os.path.exists(target_lbl_path):
                    os.remove(target_lbl_path)
                
                deleted_count += 1
            except Exception as e:
                print(f"⚠️ 删除失败 {fname}: {e}")

    print("\n" + "="*50)
    print(f"✅ 清理完成！")
    print(f"🗑️  共删除了 {deleted_count} 张重复图片 (及其对应标签)。")
    print(f"📂 剩余文件保留在: {clean_img_dir}")
    print("="*50)

if __name__ == "__main__":
    remove_duplicates()
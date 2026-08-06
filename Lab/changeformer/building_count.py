import os
import cv2
import numpy as np
import pandas as pd
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed


def process_one_image(args):
    file_path, file_name = args

    try:
        label = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if label is None:
            return {
                "file_name": file_name,
                "success": False,
                "error": f"无法读取图像: {file_path}"
            }

        total_pixels = int(label.size)
        change_pixels = int(np.count_nonzero(label == 255))
        unchanged_pixels = int(np.count_nonzero(label == 0))
        other_pixels = int(total_pixels - change_pixels - unchanged_pixels)
        change_ratio = float(change_pixels / total_pixels) if total_pixels > 0 else 0.0

        unique, counts = np.unique(label, return_counts=True)
        value_count_dict = dict(zip(unique.tolist(), counts.tolist()))

        return {
            "file_name": file_name,
            "success": True,
            "height": int(label.shape[0]),
            "width": int(label.shape[1]),
            "total_pixels": total_pixels,
            "change_pixels_255": change_pixels,
            "unchanged_pixels_0": unchanged_pixels,
            "other_pixels": other_pixels,
            "change_ratio": change_ratio,
            "change_ratio_percent": float(change_ratio * 100),
            "value_count_dict": value_count_dict
        }

    except Exception as e:
        return {
            "file_name": file_name,
            "success": False,
            "error": f"{file_path} -> {str(e)}"
        }


def analyze_change_labels_multiprocess(
    label_dir,
    save_dir="/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/analyse",
    num_workers=None,
    print_every=500
):
    """
    多进程分析 label 图像
    """

    os.makedirs(save_dir, exist_ok=True)

    parts = os.path.normpath(label_dir).split(os.sep)
    name_prefix = "_".join(parts[-3:]) if len(parts) >= 3 else os.path.basename(os.path.normpath(label_dir))

    csv_path = os.path.join(save_dir, f"{name_prefix}_analysis.csv")
    summary_path = os.path.join(save_dir, f"{name_prefix}_summary.txt")

    valid_ext = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

    print(f"[1/5] 正在扫描目录: {label_dir}")
    label_files = sorted([
        f for f in os.listdir(label_dir)
        if os.path.splitext(f)[1].lower() in valid_ext
    ])

    if not label_files:
        print(f"在目录 {label_dir} 中没有找到标签图像。")
        return None

    print(f"[2/5] 共找到 {len(label_files)} 张标签图")

    if num_workers is None:
        num_workers = max(1, os.cpu_count() - 1)

    print(f"[3/5] 开始多进程统计像素... 进程数: {num_workers}")

    tasks = [(os.path.join(label_dir, f), f) for f in label_files]

    results = []
    failed_files = []
    global_value_counter = Counter()

    total_pixels_dataset = 0
    total_change_pixels_dataset = 0
    total_unchanged_pixels_dataset = 0
    total_other_pixels_dataset = 0

    processed = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_one_image, task) for task in tasks]

        for future in as_completed(futures):
            result = future.result()
            processed += 1

            if result["success"]:
                results.append({
                    "file_name": result["file_name"],
                    "height": result["height"],
                    "width": result["width"],
                    "total_pixels": result["total_pixels"],
                    "change_pixels_255": result["change_pixels_255"],
                    "unchanged_pixels_0": result["unchanged_pixels_0"],
                    "other_pixels": result["other_pixels"],
                    "change_ratio": result["change_ratio"],
                    "change_ratio_percent": result["change_ratio_percent"]
                })

                global_value_counter.update(result["value_count_dict"])
                total_pixels_dataset += result["total_pixels"]
                total_change_pixels_dataset += result["change_pixels_255"]
                total_unchanged_pixels_dataset += result["unchanged_pixels_0"]
                total_other_pixels_dataset += result["other_pixels"]
            else:
                failed_files.append(result["error"])

            if processed % print_every == 0 or processed == len(label_files):
                print(f"  已处理 {processed}/{len(label_files)} 张")

    if len(results) == 0:
        print("没有成功读取任何标签图像。")
        return None

    print("[4/5] 正在保存 CSV...")
    df = pd.DataFrame(results)
    df = df.sort_values(by="file_name").reset_index(drop=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    dataset_change_ratio = total_change_pixels_dataset / total_pixels_dataset if total_pixels_dataset > 0 else 0.0
    zero_change_images = (df["change_pixels_255"] == 0).sum()

    summary_lines = [
        "=" * 60,
        "数据集标签分析结果",
        "=" * 60,
        f"输入目录: {label_dir}",
        f"标签图像数量: {len(df)}",
        f"读取失败图像数: {len(failed_files)}",
        f"总像素数: {total_pixels_dataset}",
        f"变化像素数 (255): {total_change_pixels_dataset}",
        f"未变化像素数 (0): {total_unchanged_pixels_dataset}",
        f"其他像素数: {total_other_pixels_dataset}",
        f"整体变化比例: {dataset_change_ratio:.6f} ({dataset_change_ratio * 100:.4f}%)",
        f"完全无变化图像数: {zero_change_images}",
        f"完全无变化图像占比: {zero_change_images / len(df) * 100:.4f}%",
        "-" * 60,
        f"平均单张变化像素数: {df['change_pixels_255'].mean():.2f}",
        f"最大单张变化像素数: {df['change_pixels_255'].max()}",
        f"最小单张变化像素数: {df['change_pixels_255'].min()}",
        f"平均变化比例: {df['change_ratio'].mean():.6f} ({df['change_ratio'].mean() * 100:.4f}%)",
        f"变化比例中位数: {df['change_ratio'].median():.6f} ({df['change_ratio'].median() * 100:.4f}%)",
        "-" * 60,
        "全局像素值分布:"
    ]

    for pixel_value, count in sorted(global_value_counter.items()):
        ratio = count / total_pixels_dataset if total_pixels_dataset > 0 else 0.0
        summary_lines.append(f"像素值 {pixel_value:>3}: {count:>12} ({ratio * 100:.4f}%)")

    if failed_files:
        summary_lines.append("-" * 60)
        summary_lines.append("读取失败文件:")
        summary_lines.extend(failed_files[:50])
        if len(failed_files) > 50:
            summary_lines.append(f"... 还有 {len(failed_files) - 50} 个未显示")

    summary_lines.extend([
        "-" * 60,
        f"CSV结果保存路径: {csv_path}",
        f"汇总结果保存路径: {summary_path}",
        "=" * 60
    ])

    print("[5/5] 正在保存汇总文本...")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print("\n".join(summary_lines))
    return df


if __name__ == "__main__":
    label_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SECOND/label"
    analyze_change_labels_multiprocess(label_dir, num_workers=8, print_every=500)

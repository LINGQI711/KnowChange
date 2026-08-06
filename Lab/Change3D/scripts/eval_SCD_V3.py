# Copyright (c) Duowang Zhu.
# All rights reserved.

import os
import sys
import time
import datetime
import numpy as np
import argparse
import collections
import re
import csv
import itertools
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

# -----------------------------------------------------------------------------------
# 路径设置
# -----------------------------------------------------------------------------------
sys.path.insert(0, '.')

try:
    import data.dataset as RSDataset
    import data.transforms as RSTransforms
    from model.trainer import Trainer
    from model.utils import (
        AverageMeter,
        accuracy,
        SCDD_eval_all,
        BCEDiceLoss,
        CrossEntropyLoss2d,
        ChangeSimilarity
    )
except ImportError as e:
    print("❌ 导入错误: 请确保 data 和 model 文件夹在当前目录下。")
    raise e

# -----------------------------------------------------------------------------------
# 🎨 动态类别定义与可视化工具
# -----------------------------------------------------------------------------------

# 默认 SECOND 数据集配置 (7类)
SECOND_CLASS_INFO = {
    0: {"name": "Background", "color": (255, 255, 255)},  
    1: {"name": "Low Veg",    "color": (144, 238, 144)},  
    2: {"name": "Surface",    "color": (128, 128, 128)},  
    3: {"name": "Tree",       "color": (34, 139, 34)},    
    4: {"name": "Water",      "color": (0, 191, 255)},    
    5: {"name": "Building",   "color": (255, 0, 0)},      
    6: {"name": "Playground", "color": (255, 0, 255)},    
}

# HRSCD 数据集配置 (6类)
# 0: No info, 1: Artificial, 2: Agricultural, 3: Forests, 4: Wetlands, 5: Water
HRSCD_CLASS_INFO = {
    0: {"name": "No Info",      "color": (0, 0, 0)},        # 通常 No Info 用黑色或白色
    1: {"name": "Artificial",   "color": (255, 0, 0)},      # 红色 (建筑/人工)
    2: {"name": "Agricultural", "color": (255, 255, 0)},    # 黄色 (农业)
    3: {"name": "Forests",      "color": (34, 139, 34)},    # 深绿 (森林)
    4: {"name": "Wetlands",     "color": (0, 255, 255)},    # 青色 (湿地)
    5: {"name": "Water",        "color": (0, 0, 255)},      # 蓝色 (水体)
}

# SCSCD7 数据集配置 (7类) - 新增
SCSCD7_CLASS_INFO = {
    0: {"name": "Bareland",   "color": (219, 211, 175)},   # 裸地
    1: {"name": "Water",      "color": (0, 0, 255)},       # 水体
    2: {"name": "Building",   "color": (220, 20, 60)},     # 建筑
    3: {"name": "Structure",  "color": (128, 0, 128)},     # 构筑物
    4: {"name": "Farmland",   "color": (255, 215, 0)},     # 农田
    5: {"name": "Vegetation", "color": (34, 139, 34)},     # 植被
    6: {"name": "Road",       "color": (119, 136, 153)},   # 道路
}

# 全局变量，将在 main 中根据 arguments 初始化
CURRENT_CLASS_INFO = SECOND_CLASS_INFO 

def get_class_info(dataset_name):
    """根据数据集名称返回对应的类别配置"""
    name = dataset_name.lower()
    if 'hrscd' in name:
        print("🎨 使用 HRSCD 类别配置 (6类)")
        return HRSCD_CLASS_INFO
    elif 'scscd7' in name:  # 新增 SCSCD7 识别逻辑
        print("🎨 使用 SCSCD7 类别配置 (7类)")
        return SCSCD7_CLASS_INFO
    else:
        print("🎨 使用 SECOND 类别配置 (7类)")
        return SECOND_CLASS_INFO

def get_palette():
    palette = []
    # 确保覆盖 0-255
    for i in range(256):
        if i in CURRENT_CLASS_INFO:
            palette.extend(CURRENT_CLASS_INFO[i]["color"])
        else:
            palette.extend((0, 0, 0))
    return palette

def colorize_mask(mask_np):
    mask_img = Image.fromarray(mask_np.astype(np.uint8), mode='P')
    mask_img.putpalette(get_palette())
    return mask_img.convert('RGB')

def create_legend_image():
    width, height = 300, 30 * len(CURRENT_CLASS_INFO) + 20
    img = Image.new('RGB', (width, height), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    y = 10
    for idx, info in CURRENT_CLASS_INFO.items():
        draw.rectangle([(10, y), (40, y + 20)], fill=info['color'], outline='black')
        text = f"{info['name']} ({idx})"
        draw.text((50, y), text, fill=(0, 0, 0), font=font)
        y += 30
    return img

# ===================================================================================
# 🔥 可视化辅助函数
# ===================================================================================

def denormalize_image(tensor_img):
    """将归一化的Tensor转为uint8 numpy图像 (H, W, 3)"""
    img = tensor_img.cpu().numpy().transpose(1, 2, 0) 
    img_min = img.min()
    img_max = img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    img = (img * 255).astype(np.uint8)
    return img

def generate_error_details(label_np, pred_np):
    """
    生成两张详细错误图：
    1. FN Visualization (漏检/错判的真实类别)
    2. FP Visualization (误检/错判成的类别)
    """
    error_mask = (label_np != pred_np)
    
    # 1. 漏检详情图
    fn_color = np.zeros((label_np.shape[0], label_np.shape[1], 3), dtype=np.uint8)
    for cls_id, info in CURRENT_CLASS_INFO.items():
        mask = (label_np == cls_id) & error_mask
        fn_color[mask] = info['color']
    
    # 2. 误检详情图
    fp_color = np.zeros((label_np.shape[0], label_np.shape[1], 3), dtype=np.uint8)
    for cls_id, info in CURRENT_CLASS_INFO.items():
        mask = (pred_np == cls_id) & error_mask
        fp_color[mask] = info['color']
        
    return Image.fromarray(fn_color), Image.fromarray(fp_color)

def create_legend_strip(width, font):
    """创建一个横向的图例条"""
    num_classes = len(CURRENT_CLASS_INFO)
    item_width = max(width // num_classes, 100) # 保证最小宽度
    height = 60 
    
    legend = Image.new('RGB', (width, height), (30, 30, 30))
    draw = ImageDraw.Draw(legend)
    
    for idx, (cls_id, info) in enumerate(CURRENT_CLASS_INFO.items()):
        x_start = idx * item_width
        y_center = height // 2
        
        box_size = 20
        box_x = x_start + 10
        box_y = y_center - box_size // 2
        draw.rectangle([box_x, box_y, box_x + box_size, box_y + box_size], 
                       fill=info['color'], outline='white')
        
        text = f"{info['name']} ({cls_id})"
        draw.text((box_x + box_size + 10, box_y), text, fill='white', font=font)
        
    return legend

def save_combined_strip(save_path, img1_t, img2_t, label1_np, label2_np, pred1_np, pred2_np):
    pil_img1 = Image.fromarray(denormalize_image(img1_t))
    pil_img2 = Image.fromarray(denormalize_image(img2_t))
    
    pil_lbl1 = colorize_mask(label1_np)
    pil_lbl2 = colorize_mask(label2_np)
    
    pil_pred1 = colorize_mask(pred1_np)
    pil_pred2 = colorize_mask(pred2_np)
    
    t1_missed, t1_wrong = generate_error_details(label1_np, pred1_np)
    t2_missed, t2_wrong = generate_error_details(label2_np, pred2_np)
    
    gt_change = (label1_np != label2_np).astype(np.uint8) * 255
    pil_gt_change = Image.fromarray(gt_change).convert('RGB')
    
    pred_change = (pred1_np != pred2_np).astype(np.uint8) * 255
    pil_pred_change = Image.fromarray(pred_change).convert('RGB')
    
    w, h = pil_img1.size
    gap = 10 
    text_h = 40 
    legend_h = 60 
    
    canvas_w = w * 4 + gap * 3
    canvas_h = h * 3 + gap * 2 + text_h * 3 + gap + legend_h
    
    canvas = Image.new('RGB', (canvas_w, canvas_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    
    try:
        font = ImageFont.truetype("arial.ttf", 24)
        legend_font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
        legend_font = ImageFont.load_default()

    items = [
        (pil_img1,  "T1 Image", 0, 0),
        (pil_lbl1,  "T1 Label (GT)", 1, 0),
        (pil_pred1, "T1 Pred", 2, 0),
        (t1_wrong,  "T1 Wrong Pred", 3, 0),
        
        (pil_img2,  "T2 Image", 0, 1),
        (pil_lbl2,  "T2 Label (GT)", 1, 1),
        (pil_pred2, "T2 Pred", 2, 1),
        (t2_wrong,  "T2 Wrong Pred", 3, 1),
        
        (pil_gt_change, "GT Change Mask", 0, 2),
        (pil_pred_change, "Pred Change Mask", 1, 2),
        (t1_missed, "T1 Missed GT", 2, 2),
        (t2_missed, "T2 Missed GT", 3, 2),
    ]
    
    for img_obj, title, col, row in items:
        x = col * (w + gap)
        y = row * (h + gap + text_h)
        
        lines = title.split('\n')
        for i, line in enumerate(lines):
            text_w = draw.textlength(line, font=font) if hasattr(draw, 'textlength') else draw.textsize(line, font=font)[0]
            draw.text((x + (w - text_w) / 2, y + i*25), line, fill=(255, 255, 255), font=font)
        
        canvas.paste(img_obj, (x, y + text_h))
        
    legend_img = create_legend_strip(canvas_w, legend_font)
    legend_y = canvas_h - legend_h
    canvas.paste(legend_img, (0, legend_y))

    canvas.save(save_path)

# -----------------------------------------------------------------------------------
# 辅助函数与 Metrics
# -----------------------------------------------------------------------------------
_EPSILON = 1e-15

def _compute_miou(conf):
    intersections = conf.diagonal()
    fps = conf.sum(axis=0) - intersections
    fns = conf.sum(axis=1) - intersections
    unions = intersections + fps + fns
    num_classes = np.count_nonzero(intersections + fns)
    ious = (intersections.astype(np.double) / np.maximum(unions, _EPSILON).astype(np.double))
    return np.sum(ious) / num_classes

class SCSMetric(object):
    def __init__(self, num_classes, ignore_label):
        self._num_classes = num_classes
        self._ignore_label = ignore_label
        if ignore_label >= num_classes:
            self._confusion_matrix_size = num_classes + 1
            self._include_indices = np.arange(self._num_classes)
        else:
            self._confusion_matrix_size = num_classes
            self._include_indices = np.array([i for i in range(num_classes) if i != self._ignore_label])
        self._sc_iou_confusion_matrix_per_cube = collections.OrderedDict()
        self._binary_iou_per_cube = collections.OrderedDict()
        self._cube_length = collections.OrderedDict()
        self._label_bit_shift = 32
        self._bit_mask = (2 ** self._label_bit_shift) - 1

    def update_state(self, y_true_binary, y_true_multi_class, y_pred_binary, y_pred_multi_class, cube_id=0):
        y_true_binary = y_true_binary.astype(bool)
        y_pred_binary = y_pred_binary.astype(bool)
        semantic_label = y_true_multi_class.astype(np.int64)
        semantic_prediction = y_pred_multi_class.astype(np.int64)

        if self._ignore_label > self._num_classes:
            semantic_label = np.where(semantic_label != self._ignore_label, semantic_label, self._num_classes)
            semantic_prediction = np.where(semantic_prediction != self._ignore_label, semantic_prediction, self._num_classes)

        semantic_change_label = semantic_label[y_true_binary == True]
        semantic_change_prediction = semantic_prediction[y_true_binary == True]

        if cube_id not in self._sc_iou_confusion_matrix_per_cube:
            self._sc_iou_confusion_matrix_per_cube[cube_id] = np.zeros((self._confusion_matrix_size, self._confusion_matrix_size), dtype=np.int64)
            self._binary_iou_per_cube[cube_id] = np.zeros((2, 2), dtype=np.int64)
            self._cube_length[cube_id] = 0

        if len(semantic_change_label) > 0:
            idxs = (np.reshape(semantic_change_label, [-1]) << self._label_bit_shift) + np.reshape(semantic_change_prediction, [-1])
            unique_idxs, counts = np.unique(idxs, return_counts=True)
            self._sc_iou_confusion_matrix_per_cube[cube_id][unique_idxs >> self._label_bit_shift, unique_idxs & self._bit_mask] += counts

        self._cube_length[cube_id] += 1
        idxs = np.stack([np.reshape(y_true_binary, [-1]), np.reshape(y_pred_binary, [-1])], axis=0).astype(np.int32)
        np.add.at(self._binary_iou_per_cube[cube_id], tuple(idxs), 1)

    def result(self):
        bc_per_cube = [0] * len(self._binary_iou_per_cube)
        sc_per_cube = [0] * len(self._binary_iou_per_cube)
        total_change_confusion = np.zeros((self._confusion_matrix_size, self._confusion_matrix_size), dtype=np.int64)
        total_binary_confusion = np.zeros((2, 2), np.int64)
        
        for index, cube_id in enumerate(self._sc_iou_confusion_matrix_per_cube):
            change_confusion = self._sc_iou_confusion_matrix_per_cube[cube_id]
            removal_matrix = np.zeros_like(change_confusion)
            removal_matrix[self._include_indices, :] = 1.0
            change_confusion *= removal_matrix
            total_change_confusion += change_confusion
            sc_per_cube[index] = _compute_miou(change_confusion)
            binary_confusion = self._binary_iou_per_cube[cube_id]
            total_binary_confusion += binary_confusion
            tps = binary_confusion[1, 1]
            union = binary_confusion[1, 1] + binary_confusion[0, 1] + binary_confusion[1, 0]
            bc_per_cube[index] = tps.astype(np.double) / np.maximum(union, 1e-15).astype(np.double)

        sc = _compute_miou(total_change_confusion)
        tps = total_binary_confusion[1, 1]
        union = total_binary_confusion[1, 1] + total_binary_confusion[0, 1] + total_binary_confusion[1, 0]
        bc = tps.astype(np.double) / np.maximum(union, _EPSILON).astype(np.double)
        scs = 0.5 * (bc + sc)
        return {'SCS': scs, 'BC': bc, 'SC': sc}

class PerClassMetric:
    def __init__(self, num_classes, class_names=None):
        self.num_classes = num_classes
        self.class_names = class_names if class_names else [f"Class_{i}" for i in range(num_classes)]
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, label):
        mask = (label >= 0) & (label < self.num_classes)
        label = label[mask]
        pred = pred[mask]
        count = np.bincount(
            self.num_classes * label.astype(int) + pred.astype(int),
            minlength=self.num_classes ** 2
        )
        self.confusion_matrix += count.reshape(self.num_classes, self.num_classes)

    def get_detailed_stats(self):
        stats = {}
        total_pixels = self.confusion_matrix.sum()
        if total_pixels == 0: return {}

        for i in range(self.num_classes):
            tp = self.confusion_matrix[i, i]
            col_sum = self.confusion_matrix[:, i].sum() 
            row_sum = self.confusion_matrix[i, :].sum() 
            
            fp = col_sum - tp
            fn = row_sum - tp
            tn = total_pixels - (tp + fp + fn)
            epsilon = 1e-10
            union = tp + fp + fn
            iou = tp / (union + epsilon)
            precision = tp / (tp + fp + epsilon)
            recall = tp / (tp + fn + epsilon)
            f1 = 2 * (precision * recall) / (precision + recall + epsilon)
            
            total = tp + fp + fn + tn
            p_o = (tp + tn) / total
            p_e = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (total * total)
            kappa = 0.0 if p_e >= 1.0 else (p_o - p_e) / (1 - p_e)
            
            stats[self.class_names[i]] = {
                'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                'IoU': iou, 'F1': f1, 'Kappa': kappa, 
                'Precision': precision, 'Recall': recall
            }
        return stats

# -----------------------------------------------------------------------------------
# 📊 混淆矩阵保存函数
# -----------------------------------------------------------------------------------
def plot_cm_image(cm, classes, output_path, title, normalize=False, cmap=plt.cm.Blues):
    if normalize:
        row_sums = cm.sum(axis=1)[:, np.newaxis] + 1e-10
        cm_float = cm.astype('float') / row_sums
    else:
        cm_float = cm.astype('float')

    plt.figure(figsize=(12, 10))
    plt.imshow(cm_float if normalize else cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    thresh = cm_float.max() / 2. if normalize else cm.max() / 2.

    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        if normalize:
            val = cm_float[i, j]
            text_str = f"{val*100:.1f}%" if val > 0.001 else "0"
            color_val = val
        else:
            val = cm[i, j]
            text_str = format(val, 'd')
            color_val = val

        plt.text(j, i, text_str,
                 horizontalalignment="center",
                 color="white" if color_val > thresh else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"🖼️  已保存: {output_path}")

def save_confusion_matrix(cm, class_names, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "confusion_matrix.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['True \\ Pred'] + class_names)
        for i, row in enumerate(cm):
            writer.writerow([class_names[i]] + row.tolist())
    print(f"📊 CSV 已保存: {csv_path}")

    plot_cm_image(cm, class_names, os.path.join(save_dir, "confusion_matrix.png"), 
                  title="Confusion Matrix (Pixel Counts)", normalize=False)

    plot_cm_image(cm, class_names, os.path.join(save_dir, "confusion_matrix_norm.png"), 
                  title="Confusion Matrix (Normalized Recall)", normalize=True)

# -----------------------------------------------------------------------------------
# 🚀 核心评估函数
# -----------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(args, val_loader, model, model_tag="Unknown"):
    seg_loss = CrossEntropyLoss2d(ignore_index=0).cuda()
    sim_loss = ChangeSimilarity().cuda()

    model.eval()
    val_loss = AverageMeter()
    acc_meter = AverageMeter()
    
    # --- 目录结构创建 ---
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    folder_name = f"{timestamp}_{model_tag}_{args.dataset}"
    base_save_dir = os.path.dirname(args.checkpoint_path)
    session_dir = os.path.join(base_save_dir, f'vis_results_color/{folder_name}')
    os.makedirs(session_dir, exist_ok=True)
    
    root_gray = os.path.join(session_dir, 'images', 'gray')
    root_color = os.path.join(session_dir, 'images', 'color')
    root_combined = os.path.join(session_dir, 'images', 'combined_vis')
    
    sub_dirs = {
        "pred1": (os.path.join(root_gray, "pred_t1"), os.path.join(root_color, "pred_t1")),
        "pred2": (os.path.join(root_gray, "pred_t2"), os.path.join(root_color, "pred_t2")),
        "gt1":   (os.path.join(root_gray, "gt_t1"),   os.path.join(root_color, "gt_t1")),
        "gt2":   (os.path.join(root_gray, "gt_t2"),   os.path.join(root_color, "gt_t2"))
    }

    if args.save_results:
        for (g_path, c_path) in sub_dirs.values():
            os.makedirs(g_path, exist_ok=True)
            os.makedirs(c_path, exist_ok=True)
        os.makedirs(root_combined, exist_ok=True)
        
        legend_img = create_legend_image()
        legend_img.save(os.path.join(root_color, "00_legend.png"))
        print(f"📂 灰度图 -> {root_gray}")
        print(f"📂 彩色图 -> {root_color}")
        print(f"📂 合并图 -> {root_combined}")
    
    print(f"📂 评估报告 -> {session_dir}")

    # 使用当前的类别名称
    class_names = [CURRENT_CLASS_INFO[i]["name"] for i in range(args.num_class)]
    
    preds_all = []
    labels_all = []
    scs_metric = SCSMetric(num_classes=args.num_class, ignore_label=0)
    per_class_metric = PerClassMetric(num_classes=args.num_class, class_names=class_names)

    start_time = time.time()
    print("🚀 开始评估...")

    try:
        for iter_idx, batched_inputs in enumerate(val_loader):
            if len(batched_inputs) == 3:
                imgs, labels, filenames = batched_inputs
            else:
                imgs, labels = batched_inputs
                filenames = [f"batch_{iter_idx}_{k}.png" for k in range(len(imgs))]

            pre_img = imgs[:, 0:3].cuda().float()
            post_img = imgs[:, 3:6].cuda().float()
            
            pre_label = labels[:, 0].cuda().long()
            post_label = labels[:, 1].cuda().long()
            label_change = labels[:, 2].cuda().long()
            
            pre_label = pre_label * label_change
            post_label = post_label * label_change
            
            pre_mask, post_mask, change_mask = model.update_scd(pre_img, post_img)
            
            binary_loss = BCEDiceLoss(change_mask, label_change.unsqueeze(1).float())
            segm_loss = seg_loss(pre_mask, pre_label) + seg_loss(post_mask, post_label)
            similarity_loss = sim_loss(pre_mask[:, 1:], post_mask[:, 1:], label_change.unsqueeze(1))
            loss = binary_loss + segm_loss * 0.5 + similarity_loss
            val_loss.update(loss.cpu().detach().numpy())
            
            change_mask_bin = (change_mask > 0.5).squeeze(1)
            
            pre_mask_idx = torch.argmax(pre_mask, dim=1)
            post_mask_idx = torch.argmax(post_mask, dim=1)
            
            bin_gt_np = label_change.cpu().numpy().astype(bool)
            bin_pred_np = change_mask_bin.cpu().numpy().astype(bool)
            pre_label_np = pre_label.cpu().numpy()
            post_label_np = post_label.cpu().numpy()
            
            pre_mask_final = (pre_mask_idx * change_mask_bin.long()).cpu().numpy()
            post_mask_final = (post_mask_idx * change_mask_bin.long()).cpu().numpy()

            scs_metric.update_state(bin_gt_np, pre_label_np, bin_pred_np, pre_mask_final, cube_id=0)
            scs_metric.update_state(bin_gt_np, post_label_np, bin_pred_np, post_mask_final, cube_id=0)
            per_class_metric.update(pre_mask_final, pre_label_np)
            per_class_metric.update(post_mask_final, post_label_np)

            for i in range(len(pre_label_np)):
                acc_A, _ = accuracy(pre_mask_final[i], pre_label_np[i])
                acc_B, _ = accuracy(post_mask_final[i], post_label_np[i])
                acc_meter.update((acc_A + acc_B) * 0.5)

                preds_all.append(pre_mask_final[i])
                preds_all.append(post_mask_final[i])
                labels_all.append(pre_label_np[i])
                labels_all.append(post_label_np[i])

                if args.save_results:
                    raw_name = os.path.basename(filenames[i])
                    if not raw_name.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')):
                        save_name = f"{raw_name}.png"
                    else:
                        name_no_ext = os.path.splitext(raw_name)[0]
                        save_name = f"{name_no_ext}.png"

                    items_to_save = [
                        (pre_mask_final[i], "pred1"),
                        (post_mask_final[i], "pred2"),
                        (pre_label_np[i], "gt1"),
                        (post_label_np[i], "gt2")
                    ]

                    for mask_data, key in items_to_save:
                        gray_dir, color_dir = sub_dirs[key]
                        Image.fromarray(mask_data.astype(np.uint8), mode='L').save(os.path.join(gray_dir, save_name))
                        colorize_mask(mask_data).save(os.path.join(color_dir, save_name))
                    
                    save_combined_path = os.path.join(root_combined, save_name)
                    save_combined_strip(
                        save_path=save_combined_path,
                        img1_t=pre_img[i],
                        img2_t=post_img[i],
                        label1_np=pre_label_np[i],
                        label2_np=post_label_np[i],
                        pred1_np=pre_mask_final[i],
                        pred2_np=post_mask_final[i]
                    )

            if (iter_idx + 1) % 10 == 0:
                print(f"Processing batch {iter_idx + 1}/{len(val_loader)}...")

    except Exception as e:
        print(f"❌ 评估过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    print("\n⚡ 计算最终指标...")
    if len(preds_all) > 0:
        Fscd, IoU_mean, Sek = SCDD_eval_all(preds_all, labels_all, args.num_class)
    else:
        Fscd, IoU_mean, Sek = 0.0, 0.0, 0.0

    scs_results = scs_metric.result()
    scs_score = scs_results['SCS']
    bc_score = scs_results['BC']
    sc_score = scs_results['SC']

    class_stats = per_class_metric.get_detailed_stats()
    elapsed_time = time.time() - start_time
    
    cm_dir = os.path.join(session_dir, 'confusion_matrix')
    save_confusion_matrix(per_class_metric.confusion_matrix, class_names, cm_dir)
    
    output_lines = []
    output_lines.append("=" * 80)
    output_lines.append(f"📅 Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    output_lines.append(f"🔖 Model Tag: {model_tag}")
    output_lines.append(f"📂 Dataset: {args.dataset}")
    output_lines.append(f"📦 Checkpoint: {args.checkpoint_path}")
    output_lines.append(f"📂 Report Path: {session_dir}") 
    output_lines.append("-" * 80)
    output_lines.append(f"⏱️  Evaluation Time: {elapsed_time:.1f}s")
    output_lines.append(f"📉 Val Loss: {val_loss.average():.4f}")
    output_lines.append("=" * 80)
    output_lines.append("【Global Metrics】")
    output_lines.append(f"   🏆 Fscd (Change F1): {Fscd * 100:.2f}%")
    output_lines.append(f"   🏆 mIoU (Semantic):  {IoU_mean * 100:.2f}%")
    output_lines.append(f"   🏆 Sek (Avg Kappa):  {Sek * 100:.2f}%")
    output_lines.append(f"   🌟 SCS Score:        {scs_score * 100:.2f}%")
    output_lines.append(f"   🔹 BC Score:         {bc_score * 100:.2f}%")
    output_lines.append(f"   🔹 SC Score:         {sc_score * 100:.2f}%")
    output_lines.append("=" * 80)
    output_lines.append("【Per-Class Detailed Statistics】")
    
    header = f"{'Class Name (ID)':<20} | {'IoU':<7} | {'F1':<7} | {'Kappa':<7} | {'TP':<9} | {'FP':<9} | {'FN':<9} | {'TN':<9}"
    output_lines.append(header)
    output_lines.append("-" * len(header))
    
    for idx in range(args.num_class):
        # 使用 CURRENT_CLASS_INFO 确保名称正确
        name = CURRENT_CLASS_INFO[idx]["name"]
        stats = class_stats.get(name, {})
        if not stats:
            line = f"{name} ({idx}): No data"
        else:
            line = (f"{name} ({idx}):{' '*(18-len(name)-len(str(idx)))} | "
                    f"{stats['IoU']*100:5.2f}% | "
                    f"{stats['F1']*100:5.2f}% | "
                    f"{stats['Kappa']*100:5.2f}% | "
                    f"{stats['TP']:<9} | "
                    f"{stats['FP']:<9} | "
                    f"{stats['FN']:<9} | "
                    f"{stats['TN']:<9}")
        output_lines.append(line)
    output_lines.append("=" * 80 + "\n")
    
    final_report = "\n".join(output_lines)
    print(final_report)
    
    log_file_name = f"report.txt" 
    log_file_path = os.path.join(session_dir, log_file_name)
    with open(log_file_path, "w", encoding="utf-8") as f:
        f.write(final_report)
    
    print(f"\n✅ 评估完成！")
    print(f"📝 报告位置: {log_file_path}")
    if args.save_results:
        print(f"🖼️  图片位置: {session_dir}/images/")
    
    return Fscd, IoU_mean, Sek, scs_score, bc_score, sc_score

# -----------------------------------------------------------------------------------
# 主程序
# -----------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SCD Evaluation Script")
    parser.add_argument('--dataset', type=str, required=True, help='Dataset name (e.g., SECOND, HRSCD, SCSCD7)')
    parser.add_argument('--file_root', type=str, required=True, help='Path to test data')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to .pth model file')
    parser.add_argument('--num_class', type=int, default=7)
    parser.add_argument('--in_height', type=int, default=512)
    parser.add_argument('--in_width', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--save_results', action='store_true', help='Save colored prediction masks')
    parser.add_argument('--pretrained', type=str, default=None)
    parser.add_argument('--num_perception_frame', type=int, default=3)

    args = parser.parse_args()

    # 🔥 初始化全局类别信息
    global CURRENT_CLASS_INFO
    CURRENT_CLASS_INFO = get_class_info(args.dataset)
    

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    cudnn.benchmark = True

    print(f"📦 Loading dataset from: {args.file_root}")
    _, val_transform = RSTransforms.SCDTransforms.get_transform_pipelines(args)
    test_data = RSDataset.SCDDataset(file_root=args.file_root, split="test", transform=val_transform)
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=args.batch_size, shuffle=False, 
        num_workers=args.num_workers, pin_memory=True
    )

    print("🏗️ Initializing model...")
    model = Trainer(args).cuda().float()

    if os.path.isfile(args.checkpoint_path):
        print(f"🔄 Loading checkpoint: {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location='cuda:0')
        
        model_tag = "Unknown"
        if isinstance(checkpoint, dict):
            if 'epoch' in checkpoint: model_tag = f"Epoch_{checkpoint['epoch']}"
            elif 'iter' in checkpoint: model_tag = f"Iter_{checkpoint['iter']}"
        
        if model_tag == "Unknown":
            filename = os.path.basename(args.checkpoint_path)
            match = re.search(r'(epoch|iter|step)[-_.]?(\d+)', filename, re.IGNORECASE)
            if match: model_tag = f"{match.group(1).capitalize()}_{match.group(2)}"
        
        print(f"🔖 Detected Model Tag: {model_tag}")

        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
    else:
        print(f"❌ Checkpoint not found: {args.checkpoint_path}")
        sys.exit(1)

    evaluate(args, test_loader, model, model_tag=model_tag)

if __name__ == "__main__":
    main()
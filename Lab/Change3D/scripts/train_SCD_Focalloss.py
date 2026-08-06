# Copyright (c) Duowang Zhu.
# All rights reserved.

import os
import sys
import time
import numpy as np
from os.path import join as osp
from argparse import ArgumentParser

import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

# Insert current path to sys.path for local imports
sys.path.insert(0, '.')

import data.dataset as RSDataset
import data.transforms as RSTransforms

from model.trainer import Trainer
from model.utils import (
    adjust_learning_rate,
    BCEDiceLoss,
    CrossEntropyLoss2d,
    ChangeSimilarity,
    AverageMeter,
    setup_logger,
    accuracy,
    SCDD_eval_all,
    FocalLoss
)

# -----------------------------------------------------------------------------------
# create_data_loaders 
# -----------------------------------------------------------------------------------
class CompoundSegLoss(torch.nn.Module):
    def __init__(self, ignore_index=0):
        super().__init__()
        # 基础 CE Loss：保证模型快速收敛
        self.ce = CrossEntropyLoss2d(ignore_index=ignore_index)
        # Focal Loss：专注于稀疏、难分的样本 (gamma=2.0)
        self.focal = FocalLoss(gamma=2.0, ignore_index=ignore_index)
        
    def forward(self, pred, target):
        # 将两者相加。如果觉得 Focal 作用不够大，可以改为 self.ce(...) + 2.0 * self.focal(...)
        return self.ce(pred, target) + self.focal(pred, target)
def create_data_loaders(args, train_transform, val_transform):
    train_data = RSDataset.SCDDataset(file_root=args.file_root, split="train", transform=train_transform)
    train_workers = args.num_workers if len(train_data) > 0 else 0
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=train_workers, pin_memory=True, drop_last=False)

    val_data = RSDataset.SCDDataset(file_root=args.file_root, split="val", transform=val_transform)
    val_workers = args.num_workers if len(val_data) > 0 else 0
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=val_workers, pin_memory=True)

    test_data = RSDataset.SCDDataset(file_root=args.file_root, split="test", transform=val_transform)
    test_workers = args.num_workers if len(test_data) > 0 else 0
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=test_workers, pin_memory=True)

    max_batches = len(train_loader)
    print(f"For each epoch, we have {max_batches} batches.")
    print(f"Data Loaded: Train[{len(train_data)}] Val[{len(val_data)}] Test[{len(test_data)}]")

    return train_loader, val_loader, test_loader, max_batches

# -----------------------------------------------------------------------------------
# [Modified] Val Function (适配 3 返回值)
# -----------------------------------------------------------------------------------
@torch.no_grad()
def val(args, val_loader, model, seg_loss, sim_loss):
    if val_loader is None or not hasattr(val_loader, 'dataset') or len(val_loader.dataset) == 0:
        print(f"⚠️ Warning: Validation loader is empty. Skipping validation step.")
        dummy_loss = AverageMeter()
        dummy_acc = AverageMeter()
        return 0.0, 0.0, 0.0, dummy_acc, dummy_loss

    model.eval()
    val_loss = AverageMeter()
    acc_meter = AverageMeter()
    preds_all = []
    labels_all = []
    start_time = time.time()
    
    try:
        for iter_idx, batched_inputs in enumerate(val_loader):
            # 🔥 [修改] 兼容解包逻辑：如果是 3 个值 (img, label, name)，则忽略 name
            if len(batched_inputs) == 3:
                imgs, labels, _ = batched_inputs
            else:
                imgs, labels = batched_inputs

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
            pre_label = pre_label.cpu().detach().numpy()
            post_label = post_label.cpu().detach().numpy()
            pre_mask = pre_mask.cpu().detach()
            post_mask = post_mask.cpu().detach()
            change_mask = change_mask.cpu().detach() > 0.5
            pre_mask = torch.argmax(pre_mask, dim=1)
            post_mask = torch.argmax(post_mask, dim=1)
            pre_mask = (pre_mask * change_mask.squeeze().long()).numpy()
            post_mask = (post_mask * change_mask.squeeze().long()).numpy()
            for (pred_A, pred_B, label_A, label_B) in zip(pre_mask, post_mask, pre_label, post_label):
                acc_A, _ = accuracy(pred_A, label_A)
                acc_B, _ = accuracy(pred_B, label_B)
                acc = (acc_A + acc_B) * 0.5
                acc_meter.update(acc)
                preds_all.append(pred_A)
                preds_all.append(pred_B)
                labels_all.append(label_A)
                labels_all.append(label_B)

        if len(preds_all) > 0:
            Fscd, IoU_mean, Sek = SCDD_eval_all(preds_all, labels_all, args.num_class)
        else:
            Fscd, IoU_mean, Sek = 0.0, 0.0, 0.0

        elapsed_time = time.time() - start_time
        print(f"{elapsed_time:.1f}s Val loss: {val_loss.average():.2f} Fscd: {Fscd * 100:.2f} IoU: {IoU_mean * 100:.2f} Sek: {Sek * 100:.2f} Accuracy: {acc_meter.average() * 100:.2f}")
        return Fscd, IoU_mean, Sek, acc_meter, val_loss
    except Exception as e:
        print(f"❌ Error during validation: {e}")
        return 0.0, 0.0, 0.0, acc_meter, val_loss

# -----------------------------------------------------------------------------------
# [Modified] Train Function (适配 3 返回值)
# -----------------------------------------------------------------------------------

def train(args, train_loader, val_loader, model, optimizer, epoch, max_batches, cur_iter, seg_loss, sim_loss, logger, save_path, best_record):
    model.train()
    acc_meter = AverageMeter()
    train_seg_loss = AverageMeter()
    train_bn_loss = AverageMeter()
    train_sc_loss = AverageMeter()
    train_sum_loss = AverageMeter()

    global_step = cur_iter 

    for iter_idx, batched_inputs in enumerate(train_loader):
        start_time = time.time()
        global_step = cur_iter + iter_idx + 1

        if global_step > args.max_steps:
            print(f"🛑 Reached Max Steps ({args.max_steps}). Stopping training loop.")
            break

        # 🔥 [修改] 兼容解包逻辑：如果是 3 个值 (img, label, name)，则忽略 name
        if len(batched_inputs) == 3:
            imgs, labels, _ = batched_inputs
        else:
            imgs, labels = batched_inputs
        
        # 1. 获取输入图像
        pre_img = imgs[:, 0:3].cuda().float()
        post_img = imgs[:, 3:6].cuda().float()

        # 2. 获取标签
        pre_label = labels[:, 0].cuda().long()
        post_label = labels[:, 1].cuda().long()
        label_change = labels[:, 2].cuda().long()
        
        # ==============================================================================
        # [Shuffle] 前后时相随机切换增强
        # ==============================================================================
        if args.shuffle and np.random.random() < 0.5:
            pre_img, post_img = post_img, pre_img
            pre_label, post_label = post_label, pre_label
        # ==============================================================================

        pre_label = pre_label * label_change
        post_label = post_label * label_change
        
        lr = adjust_learning_rate(args, optimizer, epoch, global_step, max_batches)

        pre_mask, post_mask, change_mask = model.update_scd(pre_img, post_img)

        segm_loss = seg_loss(pre_mask, pre_label) + seg_loss(post_mask, post_label)
        binary_loss = BCEDiceLoss(change_mask, label_change.unsqueeze(1).float())
        similarity_loss = sim_loss(pre_mask[:, 1:], post_mask[:, 1:], label_change.unsqueeze(1))
        
        loss = segm_loss * 0.5 + binary_loss + similarity_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pre_label = pre_label.cpu().detach().numpy()
        post_label = post_label.cpu().detach().numpy()
        pre_mask = pre_mask.cpu().detach()
        post_mask = post_mask.cpu().detach()
        change_mask = change_mask.cpu().detach() > 0.5
        
        pred_mask = torch.argmax(pre_mask, dim=1)
        post_mask = torch.argmax(post_mask, dim=1)
        pred_mask = (pred_mask * change_mask.squeeze().long()).numpy()
        post_mask = (post_mask * change_mask.squeeze().long()).numpy()

        acc_curr_meter = AverageMeter()
        for (pred_A, pred_B, label_A, label_B) in zip(pred_mask, post_mask, pre_label, post_label):
            acc_A, _ = accuracy(pred_A, label_A)
            acc_B, _ = accuracy(pred_B, label_B)
            acc = (acc_A + acc_B) * 0.5
            acc_curr_meter.update(acc)

        acc_meter.update(acc_curr_meter.avg)
        train_seg_loss.update(segm_loss.cpu().detach().numpy())
        train_bn_loss.update(binary_loss.cpu().detach().numpy())
        train_sc_loss.update(similarity_loss.cpu().detach().numpy())
        train_sum_loss.update(loss.cpu().detach().numpy())

        time_taken = time.time() - start_time
        remaining_time = ((args.max_steps - global_step) * time_taken / 3600)

        if global_step % 50 == 0:
            log_str = (
                f"Step: {global_step}\tEpoch: {epoch}\tLr: {lr:.6f}\t"
                f"Seg_Loss: {train_seg_loss.val:.4f}\t"
                f"Sim_Loss: {train_sc_loss.val:.4f}\t"
                f"Bn_Loss: {train_bn_loss.val:.4f}\t"
                f"Total_Loss: {train_sum_loss.val:.4f}\n"
            )
            logger.write(log_str)
            logger.flush()

        if global_step % 5 == 0:
            print(
                f"[epoch {epoch}] [iter {iter_idx + 1}/{len(train_loader)}] [Global Step {global_step}/{args.max_steps}] "
                f"[Remaining {remaining_time:.2f}h] [lr {lr:.6f}] "
                f"[train sum_loss {train_sum_loss.val:.4f} acc {acc_meter.val * 100:.2f}]"
            )

        # -----------------------------------------------------------------------
        # Validation and Step-based Saving Logic
        # -----------------------------------------------------------------------
        if global_step > 0:
            
            # 1. Validation every 2000 steps
            if global_step % 2000 == 0:
                print(f"\n>>> Starting Validation at Step {global_step}...")
                
                # Save last model (overwrites every 2000 steps)
                last_model_path = osp(save_path, 'last_model.pth')
                
                save_dict = {
                    'epoch': epoch,
                    'cur_iter': global_step,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_record': best_record
                }
                torch.save(save_dict, last_model_path)
                print(f"💾 Last model saved to {last_model_path}")

                if val_loader is not None and len(val_loader.dataset) > 0:
                    Fscd, IoU_mean, Sek, val_acc_meter, loss_val = val(
                        args, val_loader, model, seg_loss, sim_loss
                    )

                    val_log = (
                        f"\n>>> Validation Step {global_step}: "
                        f"Fscd: {Fscd:.4f}\tmIoU: {IoU_mean:.4f}\tSek: {Sek:.4f}\t"
                        f"Val_Loss: {loss_val.avg:.4f}\n\n"
                    )
                    logger.write(val_log)
                    logger.flush()

                    # Save Best Model
                    if IoU_mean > best_record['mIoU']:
                        best_record['mIoU'] = IoU_mean
                        best_record['Fscd'] = Fscd
                        best_record['step'] = global_step
                        
                        best_model_path = osp(save_path, 'best_model.pth')
                        torch.save(save_dict, best_model_path)
                        print(f"🏆 New Best Model (mIoU: {IoU_mean:.4f}) saved to {best_model_path}.")
                else:
                    print(f"⚠️ Skipping validation (Loader is empty).")

                model.train()

            # 2. Save numbered checkpoint every 10000 steps
            if global_step % 10000 == 0:
                checkpoint_name = f"checkpoint_{global_step}.pth"
                checkpoint_path = osp(save_path, checkpoint_name)
                
                save_dict = {
                    'epoch': epoch,
                    'cur_iter': global_step,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_record': best_record
                }
                torch.save(save_dict, checkpoint_path)
                print(f"🗂️  History Checkpoint saved: {checkpoint_path}")

    return train_sum_loss, acc_meter, lr, global_step

# -----------------------------------------------------------------------------------
# TrainValidate Function (No changes needed, kept for context)
# -----------------------------------------------------------------------------------

def trainValidate(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)

    # Maintain random seed
    torch.backends.cudnn.benchmark = True
    cudnn.benchmark = True
    torch.manual_seed(seed=16)
    torch.cuda.manual_seed(seed=16)

    if args.exp_name:
        dir_name = args.exp_name
    else:
        dir_name = f"{args.dataset}_lr_{args.lr}"
    
    save_path = osp(args.save_dir, dir_name)
    os.makedirs(save_path, exist_ok=True)
    
    print(f"📁 Save Directory: {save_path}")

    model = Trainer(args).cuda().float()
    train_transform, val_transform = RSTransforms.SCDTransforms.get_transform_pipelines(args)
    train_loader, val_loader, test_loader, max_batches = create_data_loaders(
        args, train_transform, val_transform
    )

    logger = setup_logger(args, save_path)
    logger.write(f"Start training... Max Steps: {args.max_steps} | Save Path: {save_path}\n")

    seg_loss = CompoundSegLoss(ignore_index=0).cuda()
    sim_loss = ChangeSimilarity().cuda()

    optimizer = torch.optim.Adam(
        model.parameters(), args.lr, (0.9, 0.99), eps=1e-08, weight_decay=1e-4
    )

    # Resume Logic
    start_epoch = 0
    cur_iter = 0
    best_record = {'mIoU': 0.0, 'Fscd': 0.0, 'step': 0}

    # Priority 1: Explicit resume
    if args.resume and os.path.isfile(args.resume):
        resume_path = args.resume
        print(f"🔄 Explicitly loading checkpoint from '{resume_path}'...")
    # Priority 2: Check for resume file in save_path (general resume)
    elif os.path.isfile(osp(save_path, 'checkpoint.pth')):
        resume_path = osp(save_path, 'checkpoint.pth')
        print(f"🔄 Auto-resuming from existing checkpoint '{resume_path}'...")
    else:
        resume_path = None

    if resume_path:
        checkpoint = torch.load(resume_path)
        start_epoch = checkpoint['epoch']
        cur_iter = checkpoint['cur_iter']
        best_record = checkpoint.get('best_record', best_record)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"✅ Resumed successfully! Start Step: {cur_iter}, Target Max Steps: {args.max_steps}")
        
        if cur_iter >= args.max_steps:
            print(f"⚠️ Warning: Loaded model has {cur_iter} steps, but max_steps is {args.max_steps}.")
            print("   If you want to continue training, please increase --max_steps.")
    else:
        print(f"🚀 Starting training from scratch.")
        if args.pretrained and os.path.isfile(args.pretrained):
            print(f"📦 Loading pretrained weights from {args.pretrained}")
            pretrained_dict = torch.load(args.pretrained)
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)

    if len(val_loader.dataset) == 0 and len(test_loader.dataset) > 0:
        eval_loader = test_loader
    else:
        eval_loader = val_loader

    epoch = start_epoch
    
    # Main Loop
    while cur_iter < args.max_steps:
        torch.cuda.empty_cache()

        loss_train, score_tr, lr, cur_iter = train(
            args, train_loader, eval_loader, model, optimizer, epoch, 
            max_batches, cur_iter, seg_loss, sim_loss, logger, save_path, best_record
        )
        
        # Save resume checkpoint (overwritten every epoch)
        if cur_iter < args.max_steps:
            save_dict = {
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'loss_train': loss_train.avg,
                'lr': lr,
                'cur_iter': cur_iter,
                'best_record': best_record
            }
            torch.save(save_dict, osp(save_path, 'checkpoint.pth'))
            print(f"💾 Epoch Checkpoint saved to checkpoint.pth (Step {cur_iter})")

        epoch += 1

    print(f"\n🏁 Training Finished at Step {cur_iter}.")
    
    # Final Test
    best_model_path = osp(save_path, 'best_model.pth')
    if os.path.exists(best_model_path):
        # Load the best model dict (handling full dict structure)
        checkpoint = torch.load(best_model_path)
        # Check if it's a full dict or just state_dict
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("✅ Loaded Best Model for final evaluation.")
    
    if len(test_loader.dataset) > 0:
        Fscd, IoU_mean, Sek, val_acc_meter, loss_val = val(args, test_loader, model, seg_loss, sim_loss)
        logger.write(f"\nFinal_Test\tFscd: {Fscd:.4f}\tmIoU: {IoU_mean:.4f}\tSek: {Sek:.4f}\tAcc: {val_acc_meter.avg:.4f}")
    
    logger.flush()
    logger.close()


if __name__ == '__main__':
    parser = ArgumentParser()
    
    parser.add_argument('--exp_name', default=None, type=str, 
                        help='Custom name for the experiment folder.')

    parser.add_argument('--dataset', default="HRSCD", help='Choose between "HRSCD" or "SECOND".')
    parser.add_argument('--file_root', default="path/to/HRSCD", help='path to the dataset directory')
    parser.add_argument('--in_height', type=int, default=256)
    parser.add_argument('--in_width', type=int, default=256)
    parser.add_argument('--num_perception_frame', type=int, default=3)
    parser.add_argument('--num_class', type=int, default=6)
    
    parser.add_argument('--max_steps', type=int, default=80000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--lr_mode', default='poly')
    parser.add_argument('--step_loss', type=int, default=100)
    parser.add_argument('--pretrained', default='model/X3D_L.pyth', type=str)
    parser.add_argument('--save_dir', default='./exp')
    parser.add_argument('--resume', default=None)
    parser.add_argument('--log_file', default='train_val_log.txt')
    parser.add_argument('--gpu_id', default=0, type=int)

    # [新增] Shuffle 参数
    parser.add_argument('--shuffle', action='store_true', help='If true, randomly swap pre and post images for augmentation.')

    args = parser.parse_args()
    trainValidate(args)
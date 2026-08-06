# Copyright (c) Duowang Zhu.
# All rights reserved.

import os
import sys
import time
import numpy as np
from os.path import join as osp
from argparse import ArgumentParser

import torch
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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# # ================= Stability Fix for Conv3D Segmentation Fault =================
# torch.backends.cudnn.enabled = False
# torch.backends.cudnn.benchmark = False
# torch.backends.cudnn.deterministic = True
# torch.backends.cuda.matmul.allow_tf32 = False
# torch.backends.cudnn.allow_tf32 = False


# -----------------------------------------------------------------------------------
# create_data_loaders
# -----------------------------------------------------------------------------------

def create_data_loaders(args, train_transform, val_transform):
    train_data = RSDataset.SCDDataset(
        file_root=args.file_root,
        split="train",
        transform=train_transform
    )
    train_workers = args.num_workers if len(train_data) > 0 else 0
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=train_workers,
        pin_memory=False,
        drop_last=False
    )

    val_data = RSDataset.SCDDataset(
        file_root=args.file_root,
        split="val",
        transform=val_transform
    )
    val_workers = args.num_workers if len(val_data) > 0 else 0
    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=False
    )

    test_data = RSDataset.SCDDataset(
        file_root=args.file_root,
        split="test",
        transform=val_transform
    )
    test_workers = args.num_workers if len(test_data) > 0 else 0
    test_loader = torch.utils.data.DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=test_workers,
        pin_memory=False
    )

    max_batches = len(train_loader)

    print(f"For each epoch, we have {max_batches} batches.")
    print(f"Data Loaded: Train[{len(train_data)}] Val[{len(val_data)}] Test[{len(test_data)}]")

    return train_loader, val_loader, test_loader, max_batches


# -----------------------------------------------------------------------------------
# Val Function
# -----------------------------------------------------------------------------------

@torch.no_grad()
def val(args, val_loader, model, seg_loss, sim_loss):
    if val_loader is None or not hasattr(val_loader, 'dataset') or len(val_loader.dataset) == 0:
        print("⚠️ Warning: Validation loader is empty. Skipping validation step.")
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

            binary_loss = BCEDiceLoss(
                change_mask,
                label_change.unsqueeze(1).float()
            )
            segm_loss = seg_loss(pre_mask, pre_label) + seg_loss(post_mask, post_label)
            similarity_loss = sim_loss(
                pre_mask[:, 1:],
                post_mask[:, 1:],
                label_change.unsqueeze(1)
            )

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

            for pred_A, pred_B, label_A, label_B in zip(pre_mask, post_mask, pre_label, post_label):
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

        print(
            f"{elapsed_time:.1f}s "
            f"Val loss: {val_loss.average():.2f} "
            f"Fscd: {Fscd * 100:.2f} "
            f"IoU: {IoU_mean * 100:.2f} "
            f"Sek: {Sek * 100:.2f} "
            f"Accuracy: {acc_meter.average() * 100:.2f}"
        )

        return Fscd, IoU_mean, Sek, acc_meter, val_loss

    except Exception as e:
        print(f"❌ Error during validation: {e}")
        return 0.0, 0.0, 0.0, acc_meter, val_loss


# -----------------------------------------------------------------------------------
# Train Function - 基于步数保存
# -----------------------------------------------------------------------------------

def train(
    args,
    train_loader,
    model,
    optimizer,
    epoch,
    max_batches,
    cur_iter,
    seg_loss,
    sim_loss,
    logger,
    save_path,
    best_record
):
    model.train()

    acc_meter = AverageMeter()
    train_seg_loss = AverageMeter()
    train_bn_loss = AverageMeter()
    train_sc_loss = AverageMeter()
    train_sum_loss = AverageMeter()

    global_step = cur_iter
    lr = optimizer.param_groups[0]["lr"]

    for iter_idx, batched_inputs in enumerate(train_loader):
        start_time = time.time()
        global_step = cur_iter + iter_idx + 1

        if global_step > args.max_steps:
            print(f"🛑 Reached Max Steps ({args.max_steps}). Stopping training loop.")
            break

        if len(batched_inputs) == 3:
            imgs, labels, _ = batched_inputs
        else:
            imgs, labels = batched_inputs

        pre_img = imgs[:, 0:3].cuda().float()
        post_img = imgs[:, 3:6].cuda().float()

        pre_label = labels[:, 0].cuda().long()
        post_label = labels[:, 1].cuda().long()
        label_change = labels[:, 2].cuda().long()

        # Shuffle Augmentation
        if args.shuffle and np.random.random() < 0.5:
            pre_img, post_img = post_img, pre_img
            pre_label, post_label = post_label, pre_label

        pre_label = pre_label * label_change
        post_label = post_label * label_change

        lr = adjust_learning_rate(args, optimizer, epoch, global_step, max_batches)

        pre_mask, post_mask, change_mask = model.update_scd(pre_img, post_img)

        segm_loss = seg_loss(pre_mask, pre_label) + seg_loss(post_mask, post_label)
        binary_loss = BCEDiceLoss(change_mask, label_change.unsqueeze(1).float())
        similarity_loss = sim_loss(
            pre_mask[:, 1:],
            post_mask[:, 1:],
            label_change.unsqueeze(1)
        )

        loss = segm_loss * 0.5 + binary_loss + similarity_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pre_label_np = pre_label.cpu().detach().numpy()
        post_label_np = post_label.cpu().detach().numpy()

        pre_mask_cpu = pre_mask.cpu().detach()
        post_mask_cpu = post_mask.cpu().detach()
        change_mask_cpu = change_mask.cpu().detach() > 0.5

        pred_mask = torch.argmax(pre_mask_cpu, dim=1)
        post_pred_mask = torch.argmax(post_mask_cpu, dim=1)

        pred_mask = (pred_mask * change_mask_cpu.squeeze().long()).numpy()
        post_pred_mask = (post_pred_mask * change_mask_cpu.squeeze().long()).numpy()

        acc_curr_meter = AverageMeter()

        for pred_A, pred_B, label_A, label_B in zip(
            pred_mask,
            post_pred_mask,
            pre_label_np,
            post_label_np
        ):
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
                f"[epoch {epoch}] "
                f"[iter {iter_idx + 1}/{len(train_loader)}] "
                f"[Global Step {global_step}/{args.max_steps}] "
                f"[Remaining {remaining_time:.2f}h] "
                f"[lr {lr:.6f}] "
                f"[train sum_loss {train_sum_loss.val:.4f} "
                f"acc {acc_meter.val * 100:.2f}]"
            )

        # 保存历史 checkpoint，例如 checkpoint_5000.pth、checkpoint_10000.pth
        if global_step > 0 and global_step % args.save_step_interval == 0:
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
            print(f"🗂️  [Step {global_step}] History Checkpoint saved: {checkpoint_path}")

    return train_sum_loss, acc_meter, lr, global_step


# -----------------------------------------------------------------------------------
# TrainValidate Function
# -----------------------------------------------------------------------------------

def trainValidate(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)

    # Maintain random seed
    torch.backends.cudnn.benchmark = True
    cudnn.benchmark = True

    torch.manual_seed(seed=16)
    torch.cuda.manual_seed(seed=16)

    # 支持 exp_name 为绝对路径或普通实验名
    if args.exp_name:
        dir_name = args.exp_name
    else:
        dir_name = f"{args.dataset}_lr_{args.lr}"

    if os.path.isabs(dir_name):
        save_path = dir_name
    else:
        save_path = osp(args.save_dir, dir_name)

    os.makedirs(save_path, exist_ok=True)

    print(f"📁 Save Directory: {save_path}")

    model = Trainer(args).cuda().float()

    train_transform, val_transform = RSTransforms.SCDTransforms.get_transform_pipelines(args)

    train_loader, val_loader, test_loader, max_batches = create_data_loaders(
        args,
        train_transform,
        val_transform
    )

    logger = setup_logger(args, save_path)
    logger.write(f"Start training... Max Steps: {args.max_steps} | Save Path: {save_path}\n")

    seg_loss = CrossEntropyLoss2d(ignore_index=0).cuda()
    sim_loss = ChangeSimilarity().cuda()

    optimizer = torch.optim.Adam(
        model.parameters(),
        args.lr,
        (0.9, 0.99),
        eps=1e-08,
        weight_decay=1e-4
    )

    # --------------------------------------------------------------------------------
    # Resume Logic
    # --------------------------------------------------------------------------------
    start_epoch = 0
    cur_iter = 0
    best_record = {
        'mIoU': 0.0,
        'Fscd': 0.0,
        'step': 0
    }

    resume_path = None

    # Priority 1: 显式指定完整 checkpoint 路径
    if args.resume:
        if os.path.isfile(args.resume):
            resume_path = args.resume
            print(f"🔄 Explicitly loading checkpoint from '{resume_path}'...")
        else:
            raise FileNotFoundError(f"❌ Resume checkpoint not found: {args.resume}")

    # Priority 2: 根据 step 自动寻找 checkpoint_xxxxx.pth
    elif args.resume_step is not None:
        step_ckpt_name = f"checkpoint_{args.resume_step}.pth"
        step_ckpt_path = osp(save_path, step_ckpt_name)

        if os.path.isfile(step_ckpt_path):
            resume_path = step_ckpt_path
            print(f"🔄 Loading step checkpoint from '{resume_path}'...")
        else:
            raise FileNotFoundError(
                f"❌ Step checkpoint not found: {step_ckpt_path}\n"
                f"   Please check --exp_name, --save_dir, or --resume_step."
            )

    # Priority 3: 自动从 checkpoint.pth 断点续训
    elif os.path.isfile(osp(save_path, 'checkpoint.pth')):
        resume_path = osp(save_path, 'checkpoint.pth')
        print(f"🔄 Auto-resuming from existing checkpoint '{resume_path}'...")

    if resume_path:
        checkpoint = torch.load(resume_path, map_location='cpu')

        start_epoch = checkpoint.get('epoch', 0)
        cur_iter = checkpoint.get('cur_iter', 0)
        best_record = checkpoint.get('best_record', best_record)

        model.load_state_dict(checkpoint['state_dict'])

        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("✅ Optimizer state loaded.")
        else:
            print("⚠️ Optimizer state not found in checkpoint. Optimizer will be re-initialized.")

        print("✅ Resumed successfully!")
        print(f"   Resume Path: {resume_path}")
        print(f"   Start Epoch: {start_epoch}")
        print(f"   Start Step: {cur_iter}")
        print(f"   Target Max Steps: {args.max_steps}")
        print(f"   Best Record: {best_record}")

        if cur_iter >= args.max_steps:
            print(f"⚠️ Warning: Loaded model has {cur_iter} steps, but max_steps is {args.max_steps}.")
            print("   If you want to continue training, please increase --max_steps.")

    else:
        print("🚀 Starting training from scratch.")

        if args.pretrained and os.path.isfile(args.pretrained):
            print(f"📦 Loading pretrained weights from {args.pretrained}")

            pretrained_dict = torch.load(args.pretrained, map_location='cpu')
            model_dict = model.state_dict()

            pretrained_dict = {
                k: v for k, v in pretrained_dict.items()
                if k in model_dict
            }

            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)

    if len(val_loader.dataset) == 0 and len(test_loader.dataset) > 0:
        eval_loader = test_loader
    else:
        eval_loader = val_loader

    # 计算验证间隔：基于步数，而不是只基于 epoch
    if max_batches < 100:
        val_step_interval = args.val_step_interval
        print(
            f"📊 Small dataset detected ({max_batches} batches/epoch). "
            f"Using step-based validation every {val_step_interval} steps."
        )
    else:
        val_step_interval = max_batches * args.val_epoch_interval
        print(
            f"📊 Using epoch-based validation: every {args.val_epoch_interval} epochs "
            f"({val_step_interval} steps)."
        )

    epoch = start_epoch
    last_val_step = cur_iter

    # --------------------------------------------------------------------------------
    # Main Loop
    # --------------------------------------------------------------------------------
    while cur_iter < args.max_steps:
        torch.cuda.empty_cache()

        loss_train, score_tr, lr, cur_iter = train(
            args,
            train_loader,
            model,
            optimizer,
            epoch,
            max_batches,
            cur_iter,
            seg_loss,
            sim_loss,
            logger,
            save_path,
            best_record
        )

        # 基于步数的验证逻辑
        steps_since_last_val = cur_iter - last_val_step
        should_validate = (
            steps_since_last_val >= val_step_interval
            or cur_iter >= args.max_steps
        )

        if should_validate:
            print(f"\n>>> Step {cur_iter} (Epoch {epoch}). Starting Validation...")
            last_val_step = cur_iter

            if eval_loader is not None and len(eval_loader.dataset) > 0:
                Fscd, IoU_mean, Sek, val_acc_meter, loss_val = val(
                    args,
                    eval_loader,
                    model,
                    seg_loss,
                    sim_loss
                )

                val_log = (
                    f"\n>>> Step {cur_iter} (Epoch {epoch}) Validation: "
                    f"Fscd: {Fscd:.4f}\t"
                    f"mIoU: {IoU_mean:.4f}\t"
                    f"Sek: {Sek:.4f}\t"
                    f"Val_Loss: {loss_val.avg:.4f}\n\n"
                )

                logger.write(val_log)
                logger.flush()

                # Save Best Model
                if IoU_mean > best_record['mIoU']:
                    best_record['mIoU'] = IoU_mean
                    best_record['Fscd'] = Fscd
                    best_record['step'] = cur_iter

                    save_dict = {
                        'epoch': epoch,
                        'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'best_record': best_record,
                        'cur_iter': cur_iter
                    }

                    torch.save(save_dict, osp(save_path, 'best_model.pth'))

                    print(f"🏆 New Best Model! mIoU: {IoU_mean:.4f} at Step {cur_iter}")

        # 保存 checkpoint.pth 用于自动断点续训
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

        epoch += 1

    print(f"\n🏁 Training Finished at Step {cur_iter}.")

    # --------------------------------------------------------------------------------
    # Final Test
    # --------------------------------------------------------------------------------
    best_model_path = osp(save_path, 'best_model.pth')

    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location='cpu')

        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)

        print("✅ Loaded Best Model for final evaluation.")

    if len(test_loader.dataset) > 0:
        Fscd, IoU_mean, Sek, val_acc_meter, loss_val = val(
            args,
            test_loader,
            model,
            seg_loss,
            sim_loss
        )

        logger.write(
            f"\nFinal_Test\t"
            f"Fscd: {Fscd:.4f}\t"
            f"mIoU: {IoU_mean:.4f}\t"
            f"Sek: {Sek:.4f}\t"
            f"Acc: {val_acc_meter.avg:.4f}"
        )

    logger.flush()
    logger.close()


if __name__ == '__main__':
    parser = ArgumentParser()

    parser.add_argument(
        '--exp_name',
        default=None,
        type=str,
        help='Custom name for the experiment folder. Can be a folder name or an absolute path.'
    )

    parser.add_argument(
        '--dataset',
        default="HRSCD",
        help='Choose between "HRSCD" or "SECOND".'
    )
    parser.add_argument(
        '--file_root',
        default="path/to/HRSCD",
        help='Path to the dataset directory.'
    )

    parser.add_argument('--in_height', type=int, default=256)
    parser.add_argument('--in_width', type=int, default=256)
    parser.add_argument('--num_perception_frame', type=int, default=3)
    parser.add_argument('--num_class', type=int, default=6)

    parser.add_argument('--max_steps', type=int, default=80000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)

    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--lr_mode', default='poly')
    parser.add_argument('--step_loss', type=int, default=100)

    parser.add_argument('--pretrained', default='model/X3D_L.pyth', type=str)
    parser.add_argument('--save_dir', default='./exp')

    parser.add_argument(
        '--resume',
        default=None,
        type=str,
        help='Explicit checkpoint path, e.g. /path/to/checkpoint_15000.pth'
    )

    parser.add_argument(
        '--resume_step',
        default=None,
        type=int,
        help='Resume from checkpoint_{step}.pth under current save_path, e.g. --resume_step 15000'
    )

    parser.add_argument('--log_file', default='train_val_log.txt')
    parser.add_argument('--gpu_id', default=0, type=int)

    # Shuffle 参数
    parser.add_argument(
        '--shuffle',
        action='store_true',
        help='If true, randomly swap pre and post images for augmentation.'
    )

    # 保存和验证控制参数
    parser.add_argument(
        '--save_step_interval',
        type=int,
        default=5000,
        help='Save history checkpoint every N steps.'
    )

    parser.add_argument(
        '--val_step_interval',
        type=int,
        default=2000,
        help='For small datasets: run validation every N steps.'
    )

    parser.add_argument(
        '--val_epoch_interval',
        type=int,
        default=10,
        help='For large datasets: run validation every N epochs.'
    )

    args = parser.parse_args()

    trainValidate(args)

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import cv2  # 🔥【新增】需要导入 opencv 用于保存图片

from models.networks import *
from misc.metric_tool import ConfuseMatrixMeter
from misc.logger_tool import Logger
from utils import de_norm
import utils

class CDEvaluator():

    def __init__(self, args, dataloader):

        self.dataloader = dataloader

        self.n_class = args.n_class
        # define G
        self.net_G = define_G(args=args, gpu_ids=args.gpu_ids)
        self.device = torch.device("cuda:%s" % args.gpu_ids[0] if torch.cuda.is_available() and len(args.gpu_ids)>0
                                   else "cpu")
        print(f"Running on device: {self.device}")

        # define some other vars to record the training states
        self.running_metric = ConfuseMatrixMeter(n_class=self.n_class)

        # 🔥【新增】手动维护一个全局混淆矩阵
        self.total_cm = np.zeros((self.n_class, self.n_class))

        # define logger file
        logger_path = os.path.join(args.checkpoint_dir, 'log_test.txt')
        self.logger = Logger(logger_path)
        self.logger.write_dict_str(args.__dict__)

        #  training log
        self.epoch_acc = 0
        self.best_val_acc = 0.0
        self.best_epoch_id = 0

        self.steps_per_epoch = len(dataloader)

        self.G_pred = None
        self.pred_vis = None
        self.batch = None
        self.is_training = False
        self.batch_id = 0
        self.epoch_id = 0
        self.checkpoint_dir = args.checkpoint_dir
        self.vis_dir = args.vis_dir

        # check and create model dir
        if os.path.exists(self.checkpoint_dir) is False:
            os.makedirs(self.checkpoint_dir)
        if os.path.exists(self.vis_dir) is False:
            os.mkdir(self.vis_dir)
            
        # 🔥【新增】创建专门存放预测Mask的文件夹
        self.pred_dir = os.path.join(self.vis_dir, 'pred_masks')
        if not os.path.exists(self.pred_dir):
            os.makedirs(self.pred_dir)
        print(f"📂 Predictions will be saved to: {self.pred_dir}")


    def _load_checkpoint(self, checkpoint_name='best_ckpt.pt'):

        if os.path.exists(os.path.join(self.checkpoint_dir, checkpoint_name)):
            self.logger.write('loading last checkpoint...\n')
            # load the entire checkpoint
            checkpoint = torch.load(os.path.join(self.checkpoint_dir, checkpoint_name), map_location=self.device)

            self.net_G.load_state_dict(checkpoint['model_G_state_dict'])

            self.net_G.to(self.device)

            # update some other states
            self.best_val_acc = checkpoint['best_val_acc']
            self.best_epoch_id = checkpoint['best_epoch_id']

            self.logger.write('Eval Historical_best_acc = %.4f (at epoch %d)\n' %
                  (self.best_val_acc, self.best_epoch_id))
            self.logger.write('\n')

        else:
            raise FileNotFoundError('no such checkpoint %s' % checkpoint_name)


    def _visualize_pred(self):
        pred = torch.argmax(self.G_pred, dim=1, keepdim=True)
        pred_vis = pred * 255
        return pred_vis

    def _fast_hist(self, label_true, label_pred, n_class):
        mask = (label_true >= 0) & (label_true < n_class)
        hist = np.bincount(
            n_class * label_true[mask].astype(int) +
            label_pred[mask].astype(int), minlength=n_class ** 2).reshape(n_class, n_class)
        return hist

    def _update_metric(self):
        """
        update metric
        """
        target = self.batch['L'].to(self.device).detach()
        target[target == 255] = 1

        G_pred = self.G_pred.detach()
        G_pred = torch.argmax(G_pred, dim=1)

        current_score = self.running_metric.update_cm(pr=G_pred.cpu().numpy(), gt=target.cpu().numpy())
        
        gt_np = target.cpu().numpy().flatten()
        pr_np = G_pred.cpu().numpy().flatten()
        
        batch_cm = self._fast_hist(gt_np, pr_np, self.n_class)
        self.total_cm += batch_cm

        return current_score

    # 🔥【新增】核心函数：保存当前 Batch 的所有预测图
    def _save_batch_predictions(self):
        """
        保存当前batch的预测结果到磁盘
        """
        # 1. 获取预测结果 (B, H, W)
        # argmax 获取类别索引 (0 或 1)
        preds = torch.argmax(self.G_pred, dim=1).detach().cpu().numpy()
        
        # 2. 获取文件名
        # 假设 dataloader 的 batch 中包含 'name' 或 'fn' 字段
        # 如果你的 dataset 返回的字典 key 不是 'name'，请在这里修改
        if 'name' in self.batch:
            filenames = self.batch['name']
        elif 'fn' in self.batch:
            filenames = self.batch['fn']
        else:
            # 如果没有文件名，使用索引生成（不推荐，因为无法对应GT）
            filenames = [f"batch_{self.batch_id}_{i}.png" for i in range(preds.shape[0])]

        # 3. 循环保存
        for i, filename in enumerate(filenames):
            # 获取单张图的预测结果
            pred_mask = preds[i].astype(np.uint8)
            
            # 将 0/1 转换为 0/255 以便可视化
            pred_mask = pred_mask * 255
            
            # 处理文件名：去掉路径，只留文件名，并添加后缀
            # 这里的逻辑是为了匹配你之前提供的 eval 脚本的要求 (xxxx_mask.jpg/png)
            clean_name = os.path.basename(filename)
            name_no_ext = os.path.splitext(clean_name)[0]
            
            # 保存路径
            save_name = f"{name_no_ext}_mask.png" # 建议用 png 无损保存
            save_path = os.path.join(self.pred_dir, save_name)
            
            # 使用 cv2 保存
            cv2.imwrite(save_path, pred_mask)


    def _collect_running_batch_states(self):

        running_acc = self._update_metric()

        # 🔥【新增】每次运行完 metric 更新后，立即保存图片
        self._save_batch_predictions()

        m = len(self.dataloader)

        if np.mod(self.batch_id, 100) == 1:
            message = 'Is_training: %s. [%d,%d],  running_mf1: %.5f\n' %\
                      (self.is_training, self.batch_id, m, running_acc)
            self.logger.write(message)

        if np.mod(self.batch_id, 100) == 1:
            vis_input = utils.make_numpy_grid(de_norm(self.batch['A']))
            vis_input2 = utils.make_numpy_grid(de_norm(self.batch['B']))

            vis_pred = utils.make_numpy_grid(self._visualize_pred())

            vis_gt = utils.make_numpy_grid(self.batch['L'])
            vis = np.concatenate([vis_input, vis_input2, vis_pred, vis_gt], axis=0)
            vis = np.clip(vis, a_min=0.0, a_max=1.0)
            file_name = os.path.join(
                self.vis_dir, 'eval_' + str(self.batch_id)+'.jpg')
            plt.imsave(file_name, vis)


    def _collect_epoch_states(self):
        cm = self.total_cm
        try:
            TP = cm[1, 1]
            FP = cm[0, 1]
            FN = cm[1, 0]
        except IndexError:
            print("⚠️ 混淆矩阵尺寸异常。")
            return
        
        EPS = 1e-6 
        Precision1 = TP / (TP + FP + EPS)
        Recall1    = TP / (TP + FN + EPS)
        F1_1       = 2 * (Precision1 * Recall1) / (Precision1 + Recall1 + EPS)
        IoU1       = TP / (TP + FP + FN + EPS)

        print("\n" + "=" * 40)
        print("🏗️  Building Foreground Metrics (Class 1) 🏗️")
        print("=" * 40)
        print(f"  IoU:       {IoU1 * 100:.2f} %")
        print(f"  F1-Score:  {F1_1 * 100:.2f} %")
        print(f"  Precision: {Precision1 * 100:.2f} %")
        print(f"  Recall:    {Recall1 * 100:.2f} %")
        print("=" * 40 + "\n")

        message = (f"IoU: {IoU1:.5f}, F1: {F1_1:.5f}, "
                   f"Precision: {Precision1:.5f}, Recall: {Recall1:.5f}")
        self.logger.write(message + '\n')
        self.logger.write('\n')


    def _clear_cache(self):
        self.running_metric.clear()
        self.total_cm = np.zeros((self.n_class, self.n_class))

    def _forward_pass(self, batch):
        self.batch = batch
        img_in1 = batch['A'].to(self.device)
        img_in2 = batch['B'].to(self.device)
        self.G_pred = self.net_G(img_in1, img_in2)[-1]

    def eval_models(self, checkpoint_name='best_ckpt.pt'):

        self._load_checkpoint(checkpoint_name)

        ################## Eval ##################
        ##########################################
        self.logger.write('Begin evaluation...\n')
        self._clear_cache()
        self.is_training = False
        self.net_G.eval()

        # Iterate over data.
        # 🔥 使用 tqdm 可以在终端看到保存进度，建议加上
        from tqdm import tqdm 
        for self.batch_id, batch in tqdm(enumerate(self.dataloader, 0), total=len(self.dataloader), desc="Eval & Saving"):
            with torch.no_grad():
                self._forward_pass(batch)
            self._collect_running_batch_states()
        
        self._collect_epoch_states()

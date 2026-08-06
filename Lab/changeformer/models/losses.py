import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from tqdm import tqdm # 建议加上进度条，因为遍历数据需要时间
def cross_entropy(input, target, weight=[1., 2.], reduction='mean', ignore_index=255):
    """
    logSoftmax_with_loss
    :param input: torch.Tensor, N*C*H*W
    :param target: torch.Tensor, N*1*H*W,/ N*H*W
    :param weight: List or torch.Tensor, C (e.g. [1.0, 2.0])
    :return: torch.Tensor [0]
    """
    target = target.long()
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)
        
    if input.shape[-1] != target.shape[-1]:
        input = F.interpolate(input, size=target.shape[1:], mode='bilinear', align_corners=True)

    # --- 🔥 修改开始：处理 weight 的类型和设备 ---
    if weight is not None:
        # 1. 如果是 list，先转成 Tensor
        if not isinstance(weight, torch.Tensor):
            weight = torch.tensor(weight, dtype=torch.float32)
        
        # 2. 关键：把 weight 移动到和 input 一样的设备 (GPU/CPU)
        weight = weight.to(input.device)
    # --- 🔥 修改结束 ---

    return F.cross_entropy(input=input, target=target, weight=weight,
                           ignore_index=ignore_index, reduction=reduction)

# #Focal Loss
# def get_alpha(supervised_loader):
#     # get number of classes
#     num_labels = 0
#     for batch in supervised_loader:
#         label_batch = batch['L']
#         label_batch.data[label_batch.data==255] = 0 # pixels of ignore class added to background
#         l_unique = torch.unique(label_batch.data)
#         list_unique = [element.item() for element in l_unique.flatten()]
#         num_labels = max(max(list_unique),num_labels)
#     num_classes = num_labels + 1
#     # count class occurrences
#     alpha = [0 for i in range(num_classes)]
#     for batch in supervised_loader:
#         label_batch = batch['L']
#         label_batch.data[label_batch.data==255] = 0 # pixels of ignore class added to background
#         l_unique = torch.unique(label_batch.data)
#         list_unique = [element.item() for element in l_unique.flatten()]
#         l_unique_count = torch.stack([(label_batch.data==x_u).sum() for x_u in l_unique]) # tensor([65920, 36480])
#         list_count = [count.item() for count in l_unique_count.flatten()]
#         for index in list_unique:
#             alpha[index] += list_count[list_unique.index(index)]
#     return alpha
def get_alpha(supervised_loader):
    print("Scanning dataset to calculate class weights...")
    
    # 1. 初始化统计器：[背景像素数, 变化像素数]
    # 我们固定为 2 类，防止因为读不到变化类而导致列表长度为 1
    alpha = [0, 0] 
    
    # 2. 只遍历一遍数据集 (加上 tqdm 显示进度)
    for batch in tqdm(supervised_loader, desc="Calculating Alpha"):
        label_batch = batch['L']
        
        # 【关键修改】
        # 很多数据集读取进来：0是背景，255是变化。
        # 我们必须把 255 变成 1，才能被正确统计为“变化类”。
        # 如果你的数据本身就是 0 和 1，这行代码也不会产生副作用。
        label_batch.data[label_batch.data == 255] = 1 
        
        # 3. 快速统计
        # 统计背景 (0) 的像素总数
        alpha[0] += (label_batch.data == 0).sum().item()
        
        # 统计变化 (1) 的像素总数
        alpha[1] += (label_batch.data == 1).sum().item()
    
    # 4. 安全检查
    # 如果跑完整个数据集，alpha[1] 还是 0，说明数据标签有问题（可能全是黑图）
    if alpha[1] == 0:
        print("⚠️ Warning: No change pixels (class 1) found in the dataset!")
        print("   Check your dataset labels. Are they 0 and 255? Or just 0?")
        print("   Fallback to default balanced weights [0.5, 0.5]")
        return [0.5, 0.5]

    print(f"✅ Count Result: Background={alpha[0]}, Change={alpha[1]}")
    
    # 5. (可选) 归一化或直接返回计数
    # Focal Loss 的实现通常只需要相对比例，或者直接传计数也可以（取决于具体实现），
    # 这里保持原函数逻辑，返回计数列表。
    return alpha
class CombinedLoss(nn.Module):
    def __init__(self, loss_a, loss_b, weight_a=0.5, weight_b=0.5):
        super(CombinedLoss, self).__init__()
        self.loss_a = loss_a
        self.loss_b = loss_b
        self.weight_a = weight_a
        self.weight_b = weight_b

    def forward(self, inputs, targets):
        # 计算两个子损失
        loss1 = self.loss_a(inputs, targets)
        loss2 = self.loss_b(inputs, targets)
        
        # 加权求和
        total_loss = self.weight_a * loss1 + self.weight_b * loss2
        
        # 返回：(用于反向传播的总Loss张量, Loss1的标量值, Loss2的标量值)
        return total_loss, loss1.item(), loss2.item()

# for FocalLoss
def softmax_helper(x):
    # copy from: https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunet/utilities/nd_softmax.py
    rpt = [1 for _ in range(len(x.size()))]
    rpt[1] = x.size(1)
    x_max = x.max(1, keepdim=True)[0].repeat(*rpt)
    e_x = torch.exp(x - x_max)
    return e_x / e_x.sum(1, keepdim=True).repeat(*rpt)

class FocalLoss(nn.Module):
    """
    copy from: https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
    This is a implementation of Focal Loss with smooth label cross entropy supported which is proposed in
    'Focal Loss for Dense Object Detection. (https://arxiv.org/abs/1708.02002)'
        Focal_Loss= -1*alpha*(1-pt)*log(pt)
    :param num_class:
    :param alpha: (tensor) 3D or 4D the scalar factor for this criterion
    :param gamma: (float,double) gamma > 0 reduces the relative loss for well-classified examples (p>0.5) putting more
                    focus on hard misclassified example
    :param smooth: (float,double) smooth value when cross entropy
    :param balance_index: (int) balance class index, should be specific when alpha is float
    :param size_average: (bool, optional) By default, the losses are averaged over each loss element in the batch.
    """

    def __init__(self, apply_nonlin=None, alpha=None, gamma=1, balance_index=0, smooth=1e-5, size_average=True):
        super(FocalLoss, self).__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average

        if self.smooth is not None:
            if self.smooth < 0 or self.smooth > 1.0:
                raise ValueError('smooth value should be in [0,1]')

    def forward(self, logit, target):
        if self.apply_nonlin is not None:
            logit = self.apply_nonlin(logit)
        num_class = logit.shape[1]

        if logit.dim() > 2:
            # N,C,d1,d2 -> N,C,m (m=d1*d2*...)
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))
        target = torch.squeeze(target, 1)
        target = target.view(-1, 1)
	
        alpha = self.alpha

        if alpha is None:
            alpha = torch.ones(num_class, 1)
        elif isinstance(alpha, (list, np.ndarray)):
            assert len(alpha) == num_class
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            alpha = alpha / alpha.sum()
            alpha = 1/alpha # inverse of class frequency
        elif isinstance(alpha, float):
            alpha = torch.ones(num_class, 1)
            alpha = alpha * (1 - self.alpha)
            alpha[self.balance_index] = self.alpha

        else:
            raise TypeError('Not support alpha type')
        
        if alpha.device != logit.device:
            alpha = alpha.to(logit.device)

        idx = target.cpu().long()

        one_hot_key = torch.FloatTensor(target.size(0), num_class).zero_()
	
        # to resolve error in idx in scatter_
        idx[idx==225]=0
        
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        if one_hot_key.device != logit.device:
            one_hot_key = one_hot_key.to(logit.device)

        if self.smooth:
            one_hot_key = torch.clamp(
                one_hot_key, self.smooth/(num_class-1), 1.0 - self.smooth)
        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()

        gamma = self.gamma

        alpha = alpha[idx]
        alpha = torch.squeeze(alpha)
        loss = -1 * alpha * torch.pow((1 - pt), gamma) * logpt

        if self.size_average:
            loss = loss.mean()
        else:
            loss = loss.sum()
        return loss


#miou loss
from torch.autograd import Variable
def to_one_hot_var(tensor, nClasses, requires_grad=False):

    n, h, w = torch.squeeze(tensor, dim=1).size()
    one_hot = tensor.new(n, nClasses, h, w).fill_(0)
    one_hot = one_hot.scatter_(1, tensor.type(torch.int64).view(n, 1, h, w), 1)
    return Variable(one_hot, requires_grad=requires_grad)

import torch
import torch.nn as nn
import torch.nn.functional as F

class mIoULoss(nn.Module):
    def __init__(self, weight=None, size_average=True, n_classes=2, smooth=1e-8):
        super(mIoULoss, self).__init__()
        self.classes = n_classes
        self.smooth = smooth
        self.weights = weight
        # 如果没有传入权重，初始化默认权重
        if self.weights is None:
            self.weights = torch.tensor([1.0, 2.0])

    def forward(self, inputs, target):
        # inputs: N x C x H x W (Logits or Softmaxed)
        # target: N x H x W (Long/Int class indices) or N x 1 x H x W
        
        # 1. 对齐维度
        if target.dim() == 4:
            target = target.squeeze(1)  # N x H x W
        
        # 2. 关键修改：不要把 inputs 上采样去匹配 target，而是把 target 下采样去匹配 inputs
        # 这样能极大节省显存。如果必须保持高分辨率，请保留你原来的 interpolate，但显存压力大。
        if inputs.shape[-2:] != target.shape[-2:]:
            # 方案 A: 下采样 Target (推荐，省显存)
            # target = F.interpolate(target.float().unsqueeze(1), size=inputs.shape[2:], mode='nearest').squeeze(1).long()
            
            # 方案 B: 上采样 Inputs (你原来的做法，费显存，但精度可能略高)
            inputs = F.interpolate(inputs, size=target.shape[-2:], mode='bilinear', align_corners=True)

        # 3. Softmax 归一化
        inputs = F.softmax(inputs, dim=1)
        
        # 4. 展平张量 (N, C, H, W) -> (N, C, H*W)
        # 展平后计算 IoU 速度更快且显存占用更低
        N, C, H, W = inputs.size()
        inputs = inputs.view(N, C, -1)
        
        # 将 target 转换为 one-hot，但在展平后做，减少中间变量
        # target: (N, H, W) -> (N, H*W)
        target = target.view(N, -1)
        
        # 生成 One-Hot: (N, C, H*W)
        # 使用 scatter 更加高效
        target_oneHot = torch.zeros_like(inputs)
        target_oneHot.scatter_(1, target.unsqueeze(1).long(), 1)
        
        # 5. 计算交集 (Intersection)
        inter = (inputs * target_oneHot).sum(2) # N x C
        
        # 6. 计算并集 (Union)
        # Union = A + B - (A * B)
        union = inputs.sum(2) + target_oneHot.sum(2) - inter # N x C
        
        # 7. 计算 IoU
        iou = inter / (union + self.smooth) # N x C
        
        # 8. 处理权重
        if self.weights is not None:
            if self.weights.device != iou.device:
                self.weights = self.weights.to(iou.device)
            iou = iou * self.weights.unsqueeze(0) # 加权
            
        # 9. 返回 Loss (1 - mIoU)
        return 1.0 - torch.mean(iou)

    
class ForegroundFocusedmIoULoss(nn.Module):
    """专门关注前景的mIoU损失"""
    def __init__(self, n_classes=2, foreground_weight=3.0, background_weight=1.0, smooth=1e-8):
        super(ForegroundFocusedmIoULoss, self).__init__()
        self.classes = n_classes
        self.smooth = smooth
        self.foreground_weight = foreground_weight
        self.background_weight = background_weight

    def forward(self, inputs, target):
        # 处理输入维度
        if target.dim() == 4:
            target = torch.squeeze(target, dim=1)
        if inputs.shape[-1] != target.shape[-1]:
            inputs = F.interpolate(inputs, size=target.shape[1:], mode='bilinear', align_corners=True)
        
        N = inputs.size()[0]
        
        # 转换为one-hot编码
        target_oneHot = to_one_hot_var(target, self.classes).float()
        
        # 预测概率
        inputs = F.softmax(inputs, dim=1)

        # 计算每个类别的IoU
        ious = []
        for cls in range(self.classes):
            # 提取当前类别
            pred_cls = inputs[:, cls, :, :]  # N x H x W
            target_cls = target_oneHot[:, cls, :, :]  # N x H x W
            
            # 计算交集和并集
            intersection = (pred_cls * target_cls).sum(dim=(1, 2))  # N
            union = pred_cls.sum(dim=(1, 2)) + target_cls.sum(dim=(1, 2)) - intersection  # N
            
            # 计算IoU
            iou = (intersection + self.smooth) / (union + self.smooth)  # N
            ious.append(iou)
        
        ious = torch.stack(ious, dim=1)  # N x C
        
        # 设置类别权重
        weights = torch.tensor([self.background_weight, self.foreground_weight]).to(ious.device)
        
        # 加权平均
        weighted_ious = ious * weights.unsqueeze(0)
        mean_iou = weighted_ious.mean()
        
        # 返回负IoU作为损失（因为我们要最大化IoU）
        return 1.0 - mean_iou
#Minimax iou
class mmIoULoss(nn.Module):
    def __init__(self, n_classes=2):
        super(mmIoULoss, self).__init__()
        self.classes = n_classes

    def forward(self, inputs, target, is_target_variable=False):
        # inputs => N x Classes x H x W
        # target => N x H x W
        # target_oneHot => N x Classes x H x W

        N = inputs.size()[0]
        if is_target_variable:
            target_oneHot = to_one_hot_var(target.data, self.classes).float()
        else:
            target_oneHot = to_one_hot_var(target, self.classes).float()

        # predicted probabilities for each pixel along channel
        inputs = F.softmax(inputs, dim=1)

        # Numerator Product
        inter = inputs * target_oneHot
        ## Sum over all pixels N x C x H x W => N x C
        inter = inter.view(N, self.classes, -1).sum(2)

        # Denominator
        union = inputs + target_oneHot - (inputs * target_oneHot)
        ## Sum over all pixels N x C x H x W => N x C
        union = union.view(N, self.classes, -1).sum(2)

        iou = inter/ (union + 1e-8)

        #minimum iou of two classes
        min_iou = torch.min(iou)

        #loss
        loss = -min_iou-torch.mean(iou)
        return loss


import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, n_classes=2, smooth=1e-5, weights=None):
        """
        :param n_classes: 类别数量
        :param smooth: 平滑项，防止分母为0
        :param weights: list 或 tensor, 权重列表。
                        如果你只想优化前景(建筑物)，可以传入 [0.0, 1.0]
        """
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes
        self.smooth = smooth
        self.weights = weights
        
    def forward(self, inputs, target):
        # inputs: N x C x H x W (Logits)
        # target: N x H x W (Labels)

        # 1. 维度对齐 (优先下采样 Target 以省显存)
        if target.dim() == 4:
            target = target.squeeze(1)
            
        if inputs.shape[-2:] != target.shape[-2:]:
            # 方案A: 下采样 Target (推荐)
            # target = F.interpolate(target.float().unsqueeze(1), size=inputs.shape[2:], mode='nearest').squeeze(1).long()
            # 方案B: 上采样 Inputs (兼容你原有逻辑)
            inputs = F.interpolate(inputs, size=target.shape[-2:], mode='bilinear', align_corners=True)

        # 2. Softmax 归一化
        inputs = F.softmax(inputs, dim=1)

        # 3. 展平张量 (N, C, H, W) -> (N, C, H*W)
        #这是解决 OOM 的关键步骤
        N, C, H, W = inputs.size()
        inputs = inputs.view(N, C, -1)
        target = target.view(N, -1)

        # 4. 将 Target 转为 One-Hot (N, C, H*W)
        # 在展平后转换，显存占用极低
        target_onehot = torch.zeros_like(inputs)
        target_onehot.scatter_(1, target.unsqueeze(1).long(), 1)

        # 5. 计算 Intersection (分子)
        # dim=2 表示在空间维度(H*W)上求和 -> (N, C)
        intersection = (inputs * target_onehot).sum(dim=2)

        # 6. 计算 Denominator (分母)
        # Dice = 2 * Inter / (Sum(Pred) + Sum(Target))
        denominator = inputs.sum(dim=2) + target_onehot.sum(dim=2)

        # 7. 计算每个类别的 Dice
        dice = (2. * intersection + self.smooth) / (denominator + self.smooth) # (N, C)

        # 8. 处理权重 (如果你只想看前景，这里起作用)
        if self.weights is not None:
            if isinstance(self.weights, list):
                self.weights = torch.tensor(self.weights).to(inputs.device)
            if self.weights.device != inputs.device:
                self.weights = self.weights.to(inputs.device)
            
            # 加权 Dice
            dice = dice * self.weights.unsqueeze(0)
            # 如果权重和不为1，需要归一化吗？通常 Dice Loss 直接取平均即可
            # 这里为了保险，我们只对权重不为0的类求平均
            dice_loss = 1.0 - dice.sum(1) / self.weights.sum()
        else:
            # 默认：所有类别的 Dice 取平均
            dice_loss = 1.0 - dice.mean(1)

        return dice_loss.mean()


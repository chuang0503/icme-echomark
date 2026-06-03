
import torch.nn as nn
import torch
from torchaudio.transforms import Spectrogram
from icecream import ic
import torch.nn.functional as F


# spectral loss
class MSSTFT_Loss(nn.Module):
    def __init__(self, 
        n_fft=[1024, 512, 256],
        win_length=[1024, 512, 256],
        hop_length=[512, 256, 128],
        power=1.0,
        weights=(1, 1)):

        super(MSSTFT_Loss, self).__init__()
        
        multi_scale = []
        for n_fft, win_length, hop_length in zip(n_fft, win_length, hop_length):
            multi_scale.append(
                Spectrogram(
                    n_fft=n_fft,
                    win_length=win_length,
                    hop_length=hop_length,
                    power=power
                )
            )
        self.multi_scale = nn.ModuleList(multi_scale)
        self.weights = weights

    def log_compression(self, x):
        y = torch.log(torch.clamp(x, min=1e-8))
        return y

    def forward(self, predicted, target):
        # Clip predicted and target to the same (shorter) length along the last dimension
        min_len = min(predicted.shape[-1], target.shape[-1])
        predicted = predicted[..., :min_len]
        target = target[..., :min_len]

        # compute loss
        log_mag_loss, spec_conv_loss = 0, 0
        for spec_transform in self.multi_scale:
            predicted_spec = spec_transform(predicted).squeeze(1)
            target_spec = spec_transform(target).squeeze(1)
            ic(predicted_spec.shape, target_spec.shape)
            
            # convergence loss
            diff = predicted_spec - target_spec
            fro_diff = torch.linalg.norm(diff, ord="fro",dim=(-2,-1))
            fro_target = torch.linalg.norm(target_spec, ord="fro",dim=(-2,-1))
            spec_conv_loss += (fro_diff / (fro_target + 1e-6)).mean()

            # log magnitude loss
            log_predicted_spec = self.log_compression(predicted_spec)
            log_target_spec = self.log_compression(target_spec)
            log_mag_diff = log_predicted_spec - log_target_spec
            log_mag_loss += log_mag_diff.abs().mean()
            ic(log_mag_loss, spec_conv_loss)

        loss = log_mag_loss*self.weights[0] + spec_conv_loss*self.weights[1]


        return loss

# class EDCLoss(nn.Module):
#     def __init__(self, mode: str = "log", reduction: str = "mean", eps: float = 1e-10):
#         super().__init__()
#         self.mode = mode
#         self.reduction = reduction
#         self.eps = eps

#     def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
#         # 1. 预处理与 EDC 计算 (保持你原来的逻辑)
#         pred = pred.squeeze(1) if pred.dim() == 3 else pred
#         target = target.squeeze(1) if target.dim() == 3 else target
        
#         min_len = min(pred.shape[-1], target.shape[-1])
#         # 增加能量归一化防止梯度爆炸
#         e_pred = pred[..., :min_len].pow(2)
#         e_target = target[..., :min_len].pow(2)

#         edc_pred = torch.flip(torch.cumsum(torch.flip(e_pred, (-1,)), dim=-1), (-1,))
#         edc_target = torch.flip(torch.cumsum(torch.flip(e_target, (-1,)), dim=-1), (-1,))

#         # 归一化到 0dB
#         edc_pred = edc_pred / (edc_pred[..., :1] + self.eps)
#         edc_target = edc_target / (edc_target[..., :1] + self.eps)

#         if self.mode == "log":
#             log_p = 10 * torch.log10(edc_pred + self.eps)
#             log_t = 10 * torch.log10(edc_target + self.eps)
            
#             # --- 关键改进：加权掩码 ---
#             # 只关注 -5dB 到 -35dB 的区间，这是 RT60 的灵魂
#             # 创建一个权重矩阵，在目标 EDC 的核心衰减区给予 5 倍权重
#             weight = torch.ones_like(log_t)
#             core_mask = (log_t <= -5.0) & (log_t >= -35.0)
#             weight[core_mask] = 5.0
            
#             # 屏蔽掉低于 -45dB 的部分（防止噪声主导梯度）
#             noise_mask = (log_t < -45.0)
#             weight[noise_mask] = 0.1
            
#             diff = (log_p - log_t).abs()
#             loss = (diff * weight).mean(-1)
#         else:
#             loss = F.mse_loss(edc_pred, edc_target, reduction="none").mean(-1)

#         if self.reduction == "mean":
#             return loss.mean()
#         return loss


class EDCLoss(nn.Module):
    """
    Differentiable EDC loss.
    mode='lin'  → NMSE on linear EDC
    mode='log'  → L1 on log10(EDC)
    """
    def __init__(self, mode: str = "log", reduction: str = "mean",
                 eps: float = 1e-8):
        super().__init__()
        assert mode in ("lin", "log")
        assert reduction in ("mean", "sum", "none")
        self.mode      = mode
        self.reduction = reduction
        self.eps       = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred, target : [B, T] or [B, 1, T]
        返回 loss (标量 or batch 维)
        """
        pred   = pred.squeeze(1) if pred.dim() == 3 else pred
        target = target.squeeze(1) if target.dim() == 3 else target

        # pad to the same length
        min_len = min(pred.shape[-1], target.shape[-1])
        pred = pred[..., :min_len]
        target = target[..., :min_len]

        # 1 能量
        e_pred   = pred.pow(2)
        e_target = target.pow(2)

        # 2 Schroeder EDC（reverse cumsum）
        edc_pred   = torch.flip(torch.cumsum(torch.flip(e_pred, (-1,)),  dim=-1), (-1,))
        edc_target = torch.flip(torch.cumsum(torch.flip(e_target, (-1,)), dim=-1), (-1,))

        # 3 归一化
        edc_pred   = edc_pred   / (edc_pred[...,  :1] + self.eps)
        edc_target = edc_target / (edc_target[..., :1] + self.eps)

        if self.mode == "lin":
            # NMSE
            num = F.mse_loss(edc_pred, edc_target, reduction="none").sum(-1)
            den = edc_target.pow(2).sum(-1) + self.eps
            loss = num / den
        else:  # 'log'
            log_pred   = torch.log10(edc_pred   + self.eps)
            log_target = torch.log10(edc_target + self.eps)
            loss = (log_pred - log_target).abs().mean(-1)          # L1

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss        # shape [B]


class WM_Hinge_Loss(nn.Module):
    def __init__(self, msg_len=16):
        super(WM_Hinge_Loss, self).__init__()
        self.margin = 1
    
    def forward(self, wm_logit, msg_logit, wm_exist,msg):
        msg, msg_logit = msg[wm_exist==1,:], msg_logit[wm_exist==1,:]
        msg = msg.float() * 2 - 1
        loss_msg = F.relu(1 - msg_logit * msg).mean()  
        wm_exist = wm_exist.float() * 2 - 1
        loss_wm = F.relu(1 - wm_logit * wm_exist).mean()
        loss = loss_msg + loss_wm
        return loss

class WM_BCE_Loss(nn.Module):
    def __init__(self, msg_len=16):
        super(WM_BCE_Loss, self).__init__()
        self.bce_logit = nn.BCEWithLogitsLoss()
    
    def forward(self, wm_logit, msg_logit, wm_exist, msg):
        msg, msg_logit = msg[wm_exist==1,:], msg_logit[wm_exist==1,:]
        loss_msg = self.bce_logit(msg_logit, msg.float())
        loss_wm = self.bce_logit(wm_logit, wm_exist.float())
        loss = loss_msg + loss_wm
        return loss

class UW_Loss(nn.Module):
    def __init__(self, num_losses=3):
        super(UW_Loss, self).__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_losses))

    def forward(self, losses):
        """
        losses: list or tuple of scalar tensors [loss1, loss2, ...]
        """
        total_loss = 0
        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + self.log_vars[i]
            
        return total_loss
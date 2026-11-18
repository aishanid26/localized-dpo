# localized DPO loss (suffix weight = lam) and standard DPO loss for comparison

import torch
import torch.nn.functional as F
from training.split import MIDDLE, SUFFIX

PAD = -1 # region label for padded pos

def region_weights(labels, lam):
    weights = torch.zeros(labels.shape, dtype=torch.float32, device=labels.device)
    # weight per token (MIDDLE = 1, SUFFIX = lam, PREFIX and PAD = 0)
    weights[labels == MIDDLE] = 1.0
    weights[labels == SUFFIX] = lam
    return weights

def localized_dpo_loss(rho_w, rho_l, labels_w, labels_l, beta, lam): # rho_w/l = log ratios per token w dim = (batch, length); labels_w/l: (batch, length) region labels
    w_w = region_weights(labels_w, lam).to(rho_w.dtype)
    w_l = region_weights(labels_l, lam).to(rho_l.dtype)
    margin = beta * ((w_w * rho_w).sum(dim=-1) - (w_l * rho_l).sum(dim=-1))
    loss = -F.logsigmoid(margin).mean()
    return loss, margin.detach()

def standard_dpo_loss(rho_w, rho_l, labels_w, labels_l, beta):
    # every non-padding token counts incl prefix
    mask_w = (labels_w != PAD).to(rho_w.dtype)
    mask_l = (labels_l != PAD).to(rho_l.dtype)
    margin = beta * ((mask_w * rho_w).sum(dim=-1) - (mask_l * rho_l).sum(dim=-1))
    loss = -F.logsigmoid(margin).mean()
    return loss, margin.detach()
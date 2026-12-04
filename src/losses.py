import torch
import torch.nn.functional as F


def masked_weighted_bce(logits, y, validity, alpha=3):
    if logits.ndim == 4:
        logits = logits[:, 0]
    if validity.ndim == 4:
        validity = validity[:, 0]
    mask = (y != -1) & (validity > 0.5)
    target = y.clamp_min(0).to(logits.dtype)
    loss = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=logits.new_tensor(alpha), reduction='none')
    return loss.masked_fill(~mask, 0).sum()/mask.sum().clamp_min(1)

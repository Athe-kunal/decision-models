"""Permutation-invariant supervision for normalized xyxy evidence boxes."""

from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional


def _area(size: torch.Tensor) -> torch.Tensor:
    return size.clamp_min(0).prod(-1)


def _overlap_union(
    pred: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = pred[:, None, :2], pred[:, None, 2:]
    left, right = target[:, :2], target[:, 2:]
    overlap = _area(torch.minimum(hi, right) - torch.maximum(lo, left))
    return overlap, _area(hi - lo) + _area(right - left) - overlap


def iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU for [queries, 4] and [targets, 4]."""
    overlap, union = _overlap_union(pred, target)
    return overlap / union.clamp_min(1e-8)


def giou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Pairwise generalized IoU for [queries, 4] and [targets, 4]."""
    overlap, union = _overlap_union(pred, target)
    lo, hi = pred[:, None, :2], pred[:, None, 2:]
    left, right = target[:, :2], target[:, 2:]
    hull = _area(torch.maximum(hi, right) - torch.minimum(lo, left))
    return overlap / union.clamp_min(1e-8) + union / hull.clamp_min(1e-8) - 1


def loss(predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Matches boxes once and trains unmatched queries as background.

    Args:
      predictions: [Q, 5] normalized xyxy and objectness logit.
      target: [N, 4] normalized xyxy. Empty means explicit background.
    """
    boxes, logits = predictions.float().split([4, 1], dim=-1)
    labels = torch.zeros_like(logits)
    regression = logits.new_zeros(())
    if target.numel():
        distance = torch.cdist(boxes, target.float(), p=1)
        costs = 5 * distance + 2 * (1 - giou(boxes, target.float()))
        rows, cols = linear_sum_assignment(
            (costs - logits.sigmoid()).detach().cpu().numpy()
        )
        labels[rows] = 1
        regression = costs[rows, cols].mean()
    return regression + functional.binary_cross_entropy_with_logits(
        logits, labels
    )

from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter


@torch.no_grad()
def avg_max_cosine(gt_dictionary: torch.Tensor, decoder_weights: torch.Tensor) -> float:
    """
    For each GT feature g_i, compute max cosine similarity across SAE features (decoder rows),
    then average over all i.
    Args:
        gt_dictionary: (D, H) unit-norm ground truth features
        decoder_weights: (dict_size, H) decoder rows (will be normalized per-row)
    Returns:
        float average of max cosines per GT feature
    """
    gt = F.normalize(gt_dictionary, p=2, dim=-1)
    W = F.normalize(decoder_weights, p=2, dim=-1)
    # Cosine matrix: (D, dict_size)
    cos = gt @ W.T
    vals, _ = cos.max(dim=1)
    return vals.mean().item()


def log_scalar(writer: SummaryWriter, tag: str, value: float, step: int) -> None:
    writer.add_scalar(tag, value, step)


@torch.no_grad()
def mean_max_intra_dict_cosine(decoder_weights: torch.Tensor) -> float:
    """
    For each SAE feature (decoder row), compute its maximum cosine similarity with any other
    feature in the same dictionary. Return the mean across features.
    """
    W = F.normalize(decoder_weights, p=2, dim=-1)
    cos = W @ W.T  # (F, F)
    # Avoid self-similarity by masking or setting diagonal to -inf
    cos = cos - torch.eye(cos.size(0), device=cos.device, dtype=cos.dtype) * 2.0
    vals, _ = cos.max(dim=1)
    return vals.mean().item()



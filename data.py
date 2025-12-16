import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

@dataclass
class SyntheticConfig:
    act_size: int = 10
    dict_size: int = 10*32
    z_low: float = None
    z_high: float = None
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32


class SyntheticActivationSampler:
    """
    Generates synthetic activations X in R^{B x H} as a sum of unit-norm dictionary
    features with Bernoulli activations. Each GT feature has probability p_i where
    z_i ~ U[z_low, z_high] and p_i = 10 ** z_i. When active, the coefficient is 1.
    """

    def __init__(
        self,
        cfg: SyntheticConfig,
        gt_dictionary: Optional[torch.Tensor] = None,
        probs: Optional[torch.Tensor] = None,
    ):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(cfg.seed)

        if gt_dictionary is not None and probs is not None:
            self.gt_dictionary = gt_dictionary.to(self.device, dtype=cfg.dtype)
            self.probs = probs.to(self.device, dtype=cfg.dtype)
        else:
            # Sample GT dictionary on the unit sphere in R^{H}
            gt = torch.randn((cfg.dict_size, cfg.act_size), generator=gen, dtype=cfg.dtype)
            gt = F.normalize(gt, p=2, dim=-1)
            self.gt_dictionary = gt.to(self.device)

            # Sample per-feature activation probabilities so that the expected
            # number of active features per example is approximately 3.
            # Each feature is active with probability p = 3 / dict_size.
            p = 3.0 / float(cfg.dict_size)
            z = [p] * cfg.dict_size
            self.probs = torch.tensor(z, dtype=cfg.dtype).to(self.device)

    @torch.no_grad()
    def sample(self, batch_size: int) -> torch.Tensor:
        """
        Returns:
            x: Tensor of shape (B, H)
        """
        # Construct a mask with exactly 3 active features per example: shape (B, D)
        # Use self.probs as sampling weights (uniform in the default config).
        probs = self.probs
        probs = probs / probs.sum()
        # Indices of active features per example: shape (B, 3)
        idx = torch.multinomial(
            probs.expand(batch_size, -1),
            num_samples=3,
            replacement=False,
        )
        m = torch.zeros(batch_size, self.cfg.dict_size, device=self.device, dtype=self.cfg.dtype)
        m.scatter_(1, idx, 1.0)
        x = m @ self.gt_dictionary
        return x

    def get_gt_dictionary(self) -> torch.Tensor:
        return self.gt_dictionary

    def get_feature_probs(self) -> torch.Tensor:
        return self.probs


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)



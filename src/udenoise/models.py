"""DnCNN with a learned uncertainty head.

Backbone: DnCNN (Zhang et al., IEEE TIP 2017), residual learning: the network predicts the
noise and the clean estimate is x - noise.
Uncertainty head: two 3x3 convolutions on the backbone's last features predict a per-pixel
log-variance of the remaining error (heteroscedastic aleatoric uncertainty, Kendall & Gal,
NeurIPS 2017). With detach_var=True the head sees detached features, so learning the variance
cannot change the denoised image: PSNR is exactly that of an MSE-only DnCNN, and the uncertainty
is a pure add-on. detach_var=False trains both jointly (an ablation).
Extra inputs: with in_channels > channels the network also receives side information (Part 2: a
map of how many frames each pixel was imaged with); the residual is taken on the first
`channels` input channels only.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class DnCNNU(nn.Module):
    def __init__(
        self,
        depth: int = 17,
        width: int = 64,
        channels: int = 1,
        detach_var: bool = True,
        logvar_init: float = -7.0,
        in_channels: int | None = None,
    ):
        super().__init__()
        in_channels = in_channels or channels
        if in_channels < channels:
            raise ValueError("in_channels must include the image channels")
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers += [
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            ]
        self.body = nn.Sequential(*layers)
        self.noise_head = nn.Conv2d(width, channels, 3, padding=1)
        half = max(width // 2, 8)
        self.var_head = nn.Sequential(
            nn.Conv2d(width, half, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(half, channels, 3, padding=1),
        )
        self.detach_var = detach_var
        self.channels = channels
        self.hparams = {
            "depth": depth,
            "width": width,
            "channels": channels,
            "detach_var": detach_var,
            "logvar_init": logvar_init,
            "in_channels": in_channels,
        }
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.noise_head.weight, std=1e-3)
        nn.init.normal_(self.var_head[-1].weight, std=1e-3)
        nn.init.constant_(self.var_head[-1].bias, logvar_init)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        mean = x[:, : self.channels] - self.noise_head(h)
        logvar = self.var_head(h.detach() if self.detach_var else h).clamp(-18.0, 2.0)
        return mean, logvar

    def flops_per_pixel(self, with_var: bool = True) -> int:
        """2 x multiply-accumulates per output pixel (all convolutions are 3x3, stride 1)."""
        total = 0
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d) and (with_var or not name.startswith("var_head")):
                total += 2 * m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
        return total

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save_model(model: DnCNNU, path: str | Path, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hparams": model.hparams, **extra}, path)


def load_model(path: str | Path, device="cpu") -> DnCNNU:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = DnCNNU(**ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

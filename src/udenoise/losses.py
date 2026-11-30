"""Training losses for the mean and the log-variance.

mse              plain DnCNN objective; the variance head gets no signal (a 'no uncertainty' model)
mse+nll          MSE for the mean + Gaussian NLL for the variance with the mean detached in the NLL.
                 With DnCNNU(detach_var=True) the two parts touch disjoint parameters: the mean is
                 exactly an MSE model and the head learns E[err^2 | input].
nll              joint heteroscedastic Gaussian NLL (Kendall & Gal 2017); known to under-fit the
                 mean where the predicted variance is large
beta_nll         NLL weighted by stop-grad(var)^beta (Seitzer et al., ICLR 2022), a fix for that
"""

from __future__ import annotations

import torch

KINDS = ("mse", "mse+nll", "nll", "beta_nll")


def gaussian_nll(err2: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Per-pixel NLL up to the constant 0.5*log(2*pi)."""
    return 0.5 * (logvar + err2 * torch.exp(-logvar))


def denoise_loss(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    clean: torch.Tensor,
    kind: str = "mse+nll",
    beta: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    if kind not in KINDS:
        raise ValueError(f"loss kind must be one of {KINDS}")
    err2 = (mean - clean) ** 2
    mse = err2.mean()
    if kind == "mse":
        loss, nll = mse, gaussian_nll(err2.detach(), logvar.detach()).mean()
    elif kind == "mse+nll":
        nll = gaussian_nll(err2.detach(), logvar).mean()
        loss = mse + nll
    elif kind == "nll":
        nll = gaussian_nll(err2, logvar).mean()
        loss = nll
    else:
        per = gaussian_nll(err2, logvar)
        nll = per.mean()
        loss = (per * torch.exp(logvar).detach() ** beta).mean() / (
            torch.exp(logvar).detach() ** beta
        ).mean()
    return loss, {"mse": float(mse.detach()), "nll": float(nll.detach())}

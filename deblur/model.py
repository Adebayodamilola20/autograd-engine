r"""The network, its loss, and full-image inference.

Architecture
------------
A plain stack of 3x3 convolutions (the DnCNN recipe, minus batch norm), with
two ideas that matter more than depth:

**Residual output.** The network predicts the *correction* to add to the
blurry input, not the sharp image itself. A blurry image is already most of
the way to the answer; learning the small difference converges far faster
and never has to re-learn how to copy the input.

**Two heads.** The final layer has two channels per pixel:

* channel 0 -> :math:`\mu`, the sharpened value (added to the input);
* channel 1 -> :math:`\log\sigma^{2}`, how wrong the model expects
  :math:`\mu` to be at that pixel.

Loss
----
.. math::
    \mathcal L = \underbrace{\overline{(\mu - y)^{2}}}_{\text{sharpness}}
    + \lambda\,\underbrace{\tfrac12\overline{\left(\log\sigma^{2}
      + \frac{(\operatorname{sg}[\mu] - y)^{2}}{\sigma^{2}}\right)}}
      _{\text{Gaussian negative log-likelihood}}

The NLL term is minimised exactly when :math:`\sigma^{2}` equals the expected
squared error -- so the second head learns to *predict its own mistakes*.

:math:`\operatorname{sg}[\cdot]` is stop-gradient, implemented by wrapping the
array in a fresh leaf ``Tensor`` that has no parents. Without it, the NLL
term can lower its loss by making :math:`\mu` *worse* in hard regions and
simply reporting a large :math:`\sigma` there (Seitzer et al., 2022,
"On the Pitfalls of Heteroscedastic Uncertainty Estimation"). With it, the
sharpness is trained only by MSE and the confidence head only by NLL.
"""

from __future__ import annotations

import numpy as np

from nabla.core.tensor import Tensor
from nabla.nn.conv import Conv2d
from nabla.nn.module import Module

__all__ = ["DeblurNet", "deblur_loss", "restore"]

LOGVAR_MIN, LOGVAR_MAX = -12.0, 0.0   # sigma between 0.0025 and 1.0


class DeblurNet(Module):
    """Fully convolutional deblurrer with a per-pixel uncertainty head.

    Parameters
    ----------
    channels
        Feature maps per hidden layer.
    depth
        Number of 3x3 conv layers. Receptive field is ``2 * depth + 1``
        pixels, which must cover the blur: a Gaussian of sigma 2.4 spreads a
        pixel over ~15px, hence the default of 7.
    """

    def __init__(self, channels: int = 32, depth: int = 7, seed: int = 0) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
        rng = np.random.default_rng(seed)
        self.channels = channels
        self.depth = depth
        layers = [Conv2d(1, channels, 3, padding=1, activation="relu", rng=rng)]
        for _ in range(depth - 2):
            layers.append(
                Conv2d(channels, channels, 3, padding=1, activation="relu", rng=rng)
            )
        head = Conv2d(channels, 2, 3, padding=1, rng=rng)
        # Start as the identity map: tiny residual, uniform moderate sigma.
        head.W.data *= 0.1
        layers.append(head)
        self.layers = layers

    @property
    def receptive_radius(self) -> int:
        return self.depth

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """``(N, 1, H, W)`` blurry -> ``(mu, logvar)``, each ``(N, 1, H, W)``."""
        h = x
        for layer in self.layers:
            h = layer(h)
        mu = x + h[:, 0:1]
        # Squash into [LOGVAR_MIN, LOGVAR_MAX] so exp(-logvar) can never blow up.
        half = (LOGVAR_MAX - LOGVAR_MIN) / 2.0
        logvar = h[:, 1:2].tanh() * half + (LOGVAR_MIN + half)
        return mu, logvar


def deblur_loss(
    mu: Tensor, logvar: Tensor, target: np.ndarray, nll_weight: float = 0.01
) -> tuple[Tensor, float, float]:
    """Return ``(total, mse, nll)``; see the module docstring for the maths."""
    y = Tensor(target)
    diff = mu - y
    mse = (diff * diff).mean()
    err2 = Tensor((mu.data - target) ** 2)          # stop-gradient on mu
    nll = ((logvar + err2 * (-logvar).exp()) * 0.5).mean()
    return mse + nll * nll_weight, mse.item(), nll.item()


def _forward_np(model: DeblurNet, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, logvar = model(Tensor(x[None, None]))
    out = mu.data[0, 0].copy(), logvar.data[0, 0].copy()
    # Release this tile's graph before the next one is built: a tile's graph
    # holds ~100 MB of im2col, and dropping the last reference now frees it
    # by refcounting rather than whenever the cycle collector next ran.
    del mu, logvar
    return out


def restore(
    model: DeblurNet, blurred: np.ndarray, tile: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    r"""Deblur a full image of any size; return ``(sharp, sigma)``.

    The image is processed in overlapping tiles so memory stays bounded (the
    im2col buffer for one 512x512 layer would be ~600 MB). Each tile is
    extended by the receptive radius on every side and only its centre is
    kept, so the stitched output is **identical** to running the network on
    the whole image at once -- ``tests/test_deblur.py`` checks this.

    The outer border is reflect-padded, matching how training inputs were
    blurred.
    """
    img = np.asarray(blurred, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"restore expects a greyscale (H, W) image, got {img.shape}")
    h, w = img.shape
    r = model.receptive_radius
    padded = np.pad(img, r, mode="reflect")
    mu = np.empty((h, w))
    logvar = np.empty((h, w))
    for top in range(0, h, tile):
        for left in range(0, w, tile):
            bh, bw = min(tile, h - top), min(tile, w - left)
            block = padded[top : top + bh + 2 * r, left : left + bw + 2 * r]
            m, lv = _forward_np(model, block)
            mu[top : top + bh, left : left + bw] = m[r : r + bh, r : r + bw]
            logvar[top : top + bh, left : left + bw] = lv[r : r + bh, r : r + bw]
    return np.clip(mu, 0.0, 1.0), np.exp(0.5 * logvar)

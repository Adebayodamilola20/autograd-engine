r"""Blur, noise, quality metrics and a classical baseline -- NumPy only.

Everything here operates on greyscale float images in ``[0, 1]``, shaped
``(H, W)`` or batched ``(N, H, W)``.

Why the forward model matters
-----------------------------
A blurry photo is modelled as

.. math:: y = k \ast x + n

a sharp image :math:`x` convolved with a blur kernel :math:`k`, plus sensor
noise :math:`n`. In the Fourier domain the convolution is a product,
:math:`Y = KX + N`, and wherever :math:`|K|` is close to zero the frequency
:math:`X` is multiplied by almost nothing. Dividing by :math:`K` to undo the
blur then amplifies :math:`N` without bound. *That* is why deblurring cannot
be exact, and why ``wiener_deconvolve`` has to regularise -- and why a learned
model can only ever fill those frequencies in with a plausible guess.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "gaussian_kernel1d",
    "gaussian_kernel2d",
    "motion_kernel",
    "blur_gaussian",
    "blur_kernel",
    "degrade",
    "psnr",
    "ssim",
    "wiener_deconvolve",
    "load_grey",
    "save_grey",
    "colourise",
]


# ======================================================================
# kernels
# ======================================================================


def gaussian_kernel1d(sigma: float) -> np.ndarray:
    """Normalised 1-D Gaussian with radius ``ceil(3 sigma)``."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    radius = int(np.ceil(3.0 * sigma))
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def gaussian_kernel2d(sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(sigma)
    return np.outer(k, k)


def motion_kernel(length: int, angle_deg: float = 0.0) -> np.ndarray:
    """A straight-line motion-blur kernel -- camera shake in one direction.

    Not used in training. ``evaluate.py`` uses it to test what the model does
    on a blur it has never seen, which is the honest test of whether the
    confidence map means anything.
    """
    if length < 1:
        raise ValueError("length must be >= 1")
    size = length if length % 2 == 1 else length + 1
    k = np.zeros((size, size))
    c = size // 2
    theta = np.deg2rad(angle_deg)
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, 4 * length):
        r = int(round(c - t * np.sin(theta)))
        q = int(round(c + t * np.cos(theta)))
        k[r, q] = 1.0
    return k / k.sum()


# ======================================================================
# blurring
# ======================================================================


def _as_batch(img: np.ndarray) -> tuple[np.ndarray, bool]:
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return img[None], True
    if img.ndim == 3:
        return img, False
    raise ValueError(f"expected (H, W) or (N, H, W), got shape {img.shape}")


def blur_gaussian(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with reflect padding: two 1-D passes."""
    batch, single = _as_batch(img)
    k = gaussian_kernel1d(sigma)
    r = len(k) // 2
    p = np.pad(batch, ((0, 0), (r, r), (r, r)), mode="reflect")
    p = sliding_window_view(p, len(k), axis=1) @ k          # rows
    p = sliding_window_view(p, len(k), axis=2) @ k          # cols
    return p[0] if single else p


def blur_kernel(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Blur with an arbitrary 2-D kernel (true convolution, reflect padding)."""
    batch, single = _as_batch(img)
    kh, kw = kernel.shape
    rh, rw = kh // 2, kw // 2
    p = np.pad(batch, ((0, 0), (rh, kh - 1 - rh), (rw, kw - 1 - rw)), mode="reflect")
    win = sliding_window_view(p, (kh, kw), axis=(1, 2))
    out = np.tensordot(win, kernel[::-1, ::-1], axes=([3, 4], [0, 1]))
    return out[0] if single else out


def degrade(
    img: np.ndarray,
    sigma: float | None = None,
    *,
    kernel: np.ndarray | None = None,
    noise: float = 0.01,
    quantise: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate a blurry photo: blur, add sensor noise, round to 8 bits.

    Pass exactly one of ``sigma`` (Gaussian blur) or ``kernel``.
    """
    if (sigma is None) == (kernel is None):
        raise ValueError("pass exactly one of sigma or kernel")
    rng = rng or np.random.default_rng()
    y = blur_gaussian(img, sigma) if sigma is not None else blur_kernel(img, kernel)
    if noise:
        y = y + rng.normal(0.0, noise, size=y.shape)
    y = np.clip(y, 0.0, 1.0)
    if quantise:
        y = np.round(y * 255.0) / 255.0
    return y


# ======================================================================
# metrics
# ======================================================================


def psnr(estimate: np.ndarray, reference: np.ndarray, border: int = 0) -> float:
    r"""Peak signal-to-noise ratio in dB, :math:`10\log_{10}(1/\text{MSE})`.

    ``border`` crops that many pixels from each edge first, the convention in
    the deblurring literature, since every method is unreliable at the edge.
    """
    a, b = np.asarray(estimate, float), np.asarray(reference, float)
    if border:
        a = a[..., border:-border, border:-border]
        b = b[..., border:-border, border:-border]
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def ssim(estimate: np.ndarray, reference: np.ndarray, border: int = 0) -> float:
    """Structural similarity (Wang et al., 2004): Gaussian window, sigma 1.5."""
    a, b = np.asarray(estimate, float), np.asarray(reference, float)
    if border:
        a = a[border:-border, border:-border]
        b = b[border:-border, border:-border]
    c1, c2 = 0.01**2, 0.03**2

    def f(z: np.ndarray) -> np.ndarray:
        return blur_gaussian(z, 1.5)

    mu_a, mu_b = f(a), f(b)
    var_a = f(a * a) - mu_a**2
    var_b = f(b * b) - mu_b**2
    cov = f(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


# ======================================================================
# classical baseline
# ======================================================================


def wiener_deconvolve(
    blurred: np.ndarray, kernel: np.ndarray, nsr: float = 1e-2
) -> np.ndarray:
    r"""Wiener deconvolution -- the textbook answer, given the *true* kernel.

    .. math:: \hat X = \frac{\overline{K}}{|K|^{2} + \text{nsr}}\,Y

    ``nsr`` (noise-to-signal ratio) is the regulariser: at 0 this is plain
    inverse filtering and explodes wherever :math:`|K|\approx 0`.

    This baseline is **given the exact blur kernel**, which the learned model
    never is. Beating it is therefore a strong result; losing to it at mild
    blur is expected and fine.
    """
    y = np.asarray(blurred, float)
    h, w = y.shape
    pad = max(kernel.shape)
    yp = np.pad(y, pad, mode="reflect")
    kp = np.zeros_like(yp)
    kh, kw = kernel.shape
    kp[:kh, :kw] = kernel
    kp = np.roll(kp, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    K = np.fft.fft2(kp)
    X = np.conj(K) / (np.abs(K) ** 2 + nsr) * np.fft.fft2(yp)
    return np.clip(np.real(np.fft.ifft2(X))[pad : pad + h, pad : pad + w], 0.0, 1.0)


# ======================================================================
# image I/O  (Pillow is an optional dependency: pip install pillow)
# ======================================================================


def load_grey(path: str | Path) -> np.ndarray:
    """Read any image Pillow understands as greyscale float in [0, 1]."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float64) / 255.0


def save_grey(path: str | Path, img: np.ndarray) -> Path:
    from PIL import Image

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(np.asarray(img) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(p)
    return p


# A perceptually ordered colour ramp (dark purple -> yellow), so the confidence
# map reads at a glance without pulling in matplotlib.
_RAMP = np.array(
    [
        [0.00, 0.00, 0.02],
        [0.25, 0.04, 0.42],
        [0.55, 0.11, 0.50],
        [0.85, 0.30, 0.30],
        [0.98, 0.65, 0.04],
        [0.99, 0.99, 0.64],
    ]
)


def colourise(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map a 2-D array to an ``(H, W, 3)`` uint8 heat-map."""
    t = np.clip((np.asarray(values, float) - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    pos = t * (len(_RAMP) - 1)
    lo = np.floor(pos).astype(int).clip(0, len(_RAMP) - 2)
    frac = (pos - lo)[..., None]
    rgb = _RAMP[lo] * (1 - frac) + _RAMP[lo + 1] * frac
    return np.round(rgb * 255).astype(np.uint8)

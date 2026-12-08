r"""Real photographs, and the blurred/sharp training pairs cut from them.

Datasets
--------
* **Train400** -- 400 greyscale 180x180 crops of the Berkeley Segmentation
  Dataset; the training set used by DnCNN (Zhang et al., 2017).
* **Set12** -- the 12 classic test images (cameraman, house, peppers, ...)
  used across the restoration literature. Never seen in training.

Both are fetched from the DnCNN repository on first use and cached in
``deblur/datasets/`` (git-ignored -- they are not ours to redistribute).

Why train on patches
--------------------
A convolutional network only ever looks at a small neighbourhood (its
*receptive field*: 15x15 pixels for the default 7-layer model), so it cannot
tell a 32x32 patch from a crop of a 4000x3000 photo. Training on patches is
therefore no loss of generality, and it is what makes a pure-NumPy engine
fast enough. At inference the same weights slide over a full-size image.

Why blur a *larger* crop than we keep
-------------------------------------
Blurring a 32x32 patch on its own would invent the pixels outside it (by
reflection), so the edges of every training input would be subtly wrong.
Instead we cut a crop with a margin, blur that, and keep the centre -- the
blur then sees real image content on every side, exactly as it would inside
a real photo.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from .imaging import blur_gaussian, load_grey

__all__ = ["DATASETS", "fetch", "load_dataset", "PatchSampler"]

_BASE = "https://raw.githubusercontent.com/cszn/DnCNN/master/"
DATASETS = {
    "train400": (
        "TrainingCodes/DnCNN_TrainingCodes_v1.0/data/Train400/",
        [f"test_{i:03d}.png" for i in range(1, 401)],
    ),
    "set12": ("testsets/Set12/", [f"{i:02d}.png" for i in range(1, 13)]),
}
CACHE = Path(__file__).resolve().parent / "datasets"


def fetch(name: str, cache: Path = CACHE) -> Path:
    """Download dataset ``name`` once; return its local folder."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    prefix, files = DATASETS[name]
    folder = cache / name
    folder.mkdir(parents=True, exist_ok=True)
    missing = [f for f in files if not (folder / f).exists()]
    for i, fname in enumerate(missing, 1):
        urllib.request.urlretrieve(_BASE + prefix + fname, folder / fname)
        if i % 50 == 0 or i == len(missing):
            print(f"  {name}: downloaded {i}/{len(missing)}", flush=True)
    return folder


def load_dataset(name: str, cache: Path = CACHE) -> list[np.ndarray]:
    """All images of a dataset as greyscale float arrays in [0, 1]."""
    folder = fetch(name, cache)
    return [load_grey(folder / f) for f in DATASETS[name][1]]


class PatchSampler:
    r"""Draws random (blurred, sharp) patch pairs from a list of images.

    Each pair gets its own blur strength :math:`\sigma \sim U[\sigma_{lo},
    \sigma_{hi}]` and noise level, so the model never learns one fixed blur --
    it has to estimate how blurry each input is from the input itself.

    Parameters
    ----------
    images
        Sharp greyscale images in [0, 1].
    patch
        Side length of the patches returned.
    sigma_range, noise_range
        Ranges the per-patch blur and noise are drawn from.
    """

    def __init__(
        self,
        images: list[np.ndarray],
        *,
        patch: int = 32,
        sigma_range: tuple[float, float] = (0.6, 2.4),
        noise_range: tuple[float, float] = (0.0, 0.015),
        seed: int = 0,
    ) -> None:
        self.images = images
        self.patch = patch
        self.sigma_range = sigma_range
        self.noise_range = noise_range
        self.margin = int(np.ceil(3.0 * sigma_range[1]))
        self.rng = np.random.default_rng(seed)
        need = patch + 2 * self.margin
        if any(min(im.shape) < need for im in images):
            raise ValueError(f"every image must be at least {need}px on each side")

    def sample(self, batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(blurred, sharp, sigmas)``; images shaped ``(B, 1, P, P)``."""
        p, m, rng = self.patch, self.margin, self.rng
        big = p + 2 * m
        blurred = np.empty((batch, 1, p, p))
        sharp = np.empty((batch, 1, p, p))
        sigmas = rng.uniform(*self.sigma_range, size=batch)
        for i in range(batch):
            im = self.images[rng.integers(len(self.images))]
            r = rng.integers(im.shape[0] - big + 1)
            c = rng.integers(im.shape[1] - big + 1)
            crop = im[r : r + big, c : c + big]
            # dihedral augmentation: 8 orientations, all equally valid photos
            crop = np.rot90(crop, rng.integers(4))
            if rng.random() < 0.5:
                crop = crop[:, ::-1]
            y = blur_gaussian(crop, sigmas[i])
            y = y + rng.normal(0.0, rng.uniform(*self.noise_range), size=y.shape)
            y = np.round(np.clip(y, 0.0, 1.0) * 255.0) / 255.0
            blurred[i, 0] = y[m : m + p, m : m + p]
            sharp[i, 0] = crop[m : m + p, m : m + p]
        return blurred, sharp, sigmas

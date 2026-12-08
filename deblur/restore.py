"""Deblur your own photo.

    python -m deblur.restore path/to/photo.jpg
    python -m deblur.restore photo.jpg --run deblur/runs/default --out restored/

Writes two files next to ``--out``:

* ``<name>_restored.png``   -- the sharpened image;
* ``<name>_confidence.png`` -- where the model is guessing. Dark = confident,
  bright = unsure. Treat bright regions as *invented detail*, not recovered
  detail.

Colour photos are handled by sharpening the brightness (luma) channel only
and keeping the original colour channels: the eye takes almost all of its
sense of sharpness from luma, and the model was trained on greyscale.

Know the limits: it was trained on moderate Gaussian blur (out-of-focus,
sigma 0.6-2.4 px). On motion blur or camera shake it makes images *worse*,
and -- measured, see README -- the confidence map does **not** warn you: it
reports the same uncertainty it would on a blur it knows. The map says where
the model is unsure *within the kind of blur it was trained on*; it cannot
tell you the image is the wrong kind of blurry.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .imaging import colourise
from .model import DeblurNet, restore
from .train import load_model

if TYPE_CHECKING:
    from PIL import Image


def restore_photo(model: DeblurNet, image: Image.Image, max_side: int = 1024) -> dict:
    """Deblur a PIL image of any mode. Shared by the CLI and ``deblur/app.py``.

    Returns the (possibly downscaled) input, the restored image, the
    confidence heat-map, the raw sigma array, and summary numbers.
    """
    from PIL import Image as PILImage

    im = image.convert("RGB")
    if max(im.size) > max_side:
        scale = max_side / max(im.size)
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                       PILImage.Resampling.LANCZOS)
    ycc = np.asarray(im.convert("YCbCr"), dtype=np.float64) / 255.0

    t0 = time.time()
    luma, sigma = restore(model, ycc[..., 0])
    seconds = time.time() - t0

    ycc[..., 0] = luma
    restored = PILImage.fromarray(
        np.round(ycc * 255).clip(0, 255).astype(np.uint8), "YCbCr"
    ).convert("RGB")
    confidence = PILImage.fromarray(colourise(sigma, 0.0, float(np.percentile(sigma, 99.5))))
    return {
        "input": im,
        "restored": restored,
        "confidence": confidence,
        "sigma": sigma,
        "seconds": seconds,
        "flagged_fraction": float(np.mean(sigma > 2 * np.median(sigma))),
        "mean_sigma": float(sigma.mean()),
    }


def main(argv: list[str] | None = None) -> None:
    from PIL import Image as PILImage

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--run", default="deblur/pretrained")
    ap.add_argument("--out", default=None, help="output folder (default: next to input)")
    ap.add_argument("--max-side", type=int, default=1024,
                    help="downscale larger images first; pure-NumPy inference "
                         "takes ~15 s per megapixel")
    args = ap.parse_args(argv)

    src = Path(args.image)
    out_dir = Path(args.out) if args.out else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.run)
    with PILImage.open(src) as im:
        result = restore_photo(model, im, args.max_side)
    w, h = result["input"].size
    print(f"restored {w}x{h} in {result['seconds']:.1f}s")

    restored_path = out_dir / f"{src.stem}_restored.png"
    conf_path = out_dir / f"{src.stem}_confidence.png"
    result["restored"].save(restored_path)
    result["confidence"].save(conf_path)
    print(f"wrote {restored_path}\nwrote {conf_path}")
    print(f"{result['flagged_fraction']:.1%} of pixels are flagged as low-confidence "
          f"(predicted error over twice the image median)")


if __name__ == "__main__":
    main()

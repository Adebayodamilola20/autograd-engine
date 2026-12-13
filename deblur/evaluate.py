r"""Measure the deblurrer honestly on images it has never seen.

    python -m deblur.evaluate --run deblur/runs/default

Three questions, three sections of output:

1. **Does it sharpen?**  PSNR / SSIM on Set12 at three blur strengths, against
   the blurry input and against Wiener deconvolution. The Wiener filter is
   handed the *true* blur kernel and an oracle-tuned regulariser per image --
   information the network never gets -- so this comparison is deliberately
   tilted against the network.

2. **Does its confidence mean anything?**  If the model says sigma = 0.02 at a
   pixel, the true error there should be about 0.02. We check three ways:
   correlation between predicted sigma and actual error, interval coverage
   (a Gaussian puts 68.3% inside 1 sigma and 95.4% inside 2), and whether the
   pixels it is least sure about are where its worst errors actually are.

3. **What happens on a blur it never trained on?**  Motion blur. Does the
   model at least *report* higher uncertainty, or does it fail silently?
   (Measured answer: silently. The per-pixel variance head learns noise it
   has seen, not inputs it has not -- see deblur/README.md.)

Writes ``results.json``, ``results.md`` and a comparison figure to ``--run``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_dataset
from .imaging import (
    colourise,
    degrade,
    gaussian_kernel2d,
    motion_kernel,
    psnr,
    ssim,
    wiener_deconvolve,
)
from .model import restore
from .train import load_model

SIGMAS = (1.0, 1.6, 2.2)
NOISE = 0.01
BORDER = 8
NSR_GRID = np.logspace(-4, -1, 13)
NAMES = ["cameraman", "house", "peppers", "starfish", "monarch", "airplane",
         "parrot", "lena", "barbara", "boat", "man", "couple"]


def best_wiener(blurred: np.ndarray, kernel: np.ndarray, sharp: np.ndarray):
    """Wiener with the regulariser chosen *using the ground truth* (oracle)."""
    best = None
    for nsr in NSR_GRID:
        est = wiener_deconvolve(blurred, kernel, nsr)
        score = psnr(est, sharp, BORDER)
        if best is None or score > best[0]:
            best = (score, est)
    return best[1]


def calibration(err: np.ndarray, sig: np.ndarray) -> dict:
    """How well predicted sigma tracks the actual absolute error."""
    err, sig = err.ravel(), sig.ravel()
    # binned: sort pixels by predicted sigma, split into 10 equal groups
    order = np.argsort(sig)
    bins = []
    for chunk in np.array_split(order, 10):
        bins.append({
            "mean_predicted_sigma": float(sig[chunk].mean()),
            "rms_actual_error": float(np.sqrt(np.mean(err[chunk] ** 2))),
        })
    k = len(err) // 10
    worst_err = set(np.argpartition(err, -k)[-k:].tolist())
    least_sure = set(np.argpartition(sig, -k)[-k:].tolist())
    return {
        "pearson_abs_err_vs_sigma": float(np.corrcoef(err, sig)[0, 1]),
        "coverage_1sigma": float(np.mean(err <= sig)),
        "coverage_2sigma": float(np.mean(err <= 2 * sig)),
        "worst10pct_errors_caught_by_top10pct_sigma": len(worst_err & least_sure) / k,
        "deciles": bins,
    }


def figure(path: Path, panels: list[tuple[str, np.ndarray]]) -> None:
    """Side-by-side panels with captions; greyscale or RGB uint8 arrays."""
    from PIL import Image, ImageDraw

    h, w = panels[0][1].shape[:2]
    pad, cap = 6, 22
    canvas = Image.new("RGB", (len(panels) * (w + pad) + pad, h + cap + 2 * pad), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, arr) in enumerate(panels):
        if arr.ndim == 2:
            arr = np.repeat(np.clip(np.round(arr * 255), 0, 255).astype(np.uint8)[..., None], 3, 2)
        x0 = pad + i * (w + pad)
        canvas.paste(Image.fromarray(arr), (x0, cap + pad))
        draw.text((x0 + 2, 4), title, fill="black")
    canvas.save(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="deblur/pretrained")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    run = Path(args.run)
    model = load_model(run)
    images = load_dataset("set12")
    rng = np.random.default_rng(args.seed)
    results: dict = {"noise": NOISE, "border": BORDER, "per_sigma": {}}

    # ---------------------------------------------------------- 1 + 2
    all_err, all_sig = [], []
    for s in SIGMAS:
        rows = []
        for name, x in zip(NAMES, images):
            y = degrade(x, s, noise=NOISE, rng=rng)
            mu, sig = restore(model, y)
            wie = best_wiener(y, gaussian_kernel2d(s), x)
            rows.append({
                "image": name,
                "blurry_psnr": psnr(y, x, BORDER), "wiener_psnr": psnr(wie, x, BORDER),
                "nabla_psnr": psnr(mu, x, BORDER),
                "blurry_ssim": ssim(y, x, BORDER), "wiener_ssim": ssim(wie, x, BORDER),
                "nabla_ssim": ssim(mu, x, BORDER),
                "mean_sigma": float(sig[BORDER:-BORDER, BORDER:-BORDER].mean()),
            })
            inner = (slice(BORDER, -BORDER), slice(BORDER, -BORDER))
            all_err.append(np.abs(mu - x)[inner].ravel())
            all_sig.append(sig[inner].ravel())
            if s == 1.6 and name == "house":
                err = np.abs(mu - x)
                figure(run / "figure_house_sigma1.6.png", [
                    ("sharp (truth)", x), (f"blurred s={s}", y),
                    ("wiener (true kernel)", wie), ("nabla", mu),
                    ("|actual error|", colourise(err, 0, 0.15)),
                    ("predicted sigma", colourise(sig, 0, 0.15)),
                ])
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "image"}
        results["per_sigma"][str(s)] = {"mean": mean, "images": rows}
        print(f"sigma {s}:  blurry {mean['blurry_psnr']:.2f} dB  "
              f"wiener* {mean['wiener_psnr']:.2f} dB  nabla {mean['nabla_psnr']:.2f} dB  "
              f"| SSIM {mean['blurry_ssim']:.3f} / {mean['wiener_ssim']:.3f} / "
              f"{mean['nabla_ssim']:.3f}", flush=True)

    cal = calibration(np.concatenate(all_err), np.concatenate(all_sig))
    results["calibration"] = cal
    print(f"calibration: corr(|err|, sigma) {cal['pearson_abs_err_vs_sigma']:.3f}  "
          f"1-sigma coverage {cal['coverage_1sigma']:.1%} (ideal 68.3%)  "
          f"2-sigma {cal['coverage_2sigma']:.1%} (ideal 95.4%)  "
          f"worst-10% caught {cal['worst10pct_errors_caught_by_top10pct_sigma']:.1%} "
          f"(chance 10%)", flush=True)

    # ---------------------------------------------------------- 3
    in_dist_sigma = float(np.mean([r["mean_sigma"]
                                   for r in results["per_sigma"]["1.6"]["images"]]))
    ood = []
    for length, angle in ((9, 0.0), (9, 45.0), (13, 90.0)):
        k = motion_kernel(length, angle)
        rows = []
        for x in images:
            y = degrade(x, kernel=k, noise=NOISE, rng=rng)
            mu, sig = restore(model, y)
            rows.append({
                "blurry_psnr": psnr(y, x, BORDER), "nabla_psnr": psnr(mu, x, BORDER),
                "wiener_psnr": psnr(best_wiener(y, k, x), x, BORDER),
                "mean_sigma": float(sig[BORDER:-BORDER, BORDER:-BORDER].mean()),
            })
        m = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        m.update({"length": length, "angle": angle})
        ood.append(m)
        print(f"motion {length}px @ {angle:g}deg (never trained on):  blurry "
              f"{m['blurry_psnr']:.2f}  wiener* {m['wiener_psnr']:.2f}  nabla "
              f"{m['nabla_psnr']:.2f} dB  mean sigma {m['mean_sigma']:.4f} "
              f"(vs {in_dist_sigma:.4f} on Gaussian s=1.6)", flush=True)
    results["out_of_distribution"] = {"motion": ood, "in_dist_mean_sigma_1.6": in_dist_sigma}

    (run / "results.json").write_text(json.dumps(results, indent=2))
    (run / "results.md").write_text(_markdown(results))
    print(f"wrote {run / 'results.md'}")


def _markdown(r: dict) -> str:
    lines = [
        f"## Set12, Gaussian blur + {r['noise']} noise, 8-bit, {r['border']}px border excluded",
        "",
        "| blur sigma | blurry PSNR | Wiener* PSNR | **nabla PSNR** | blurry SSIM | Wiener* SSIM | **nabla SSIM** |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, d in r["per_sigma"].items():
        m = d["mean"]
        lines.append(
            f"| {s} | {m['blurry_psnr']:.2f} | {m['wiener_psnr']:.2f} | "
            f"**{m['nabla_psnr']:.2f}** | {m['blurry_ssim']:.3f} | "
            f"{m['wiener_ssim']:.3f} | **{m['nabla_ssim']:.3f}** |"
        )
    c = r["calibration"]
    lines += [
        "",
        "\\* Wiener is given the true blur kernel and a per-image regulariser tuned "
        "against the ground truth. nabla is given neither.",
        "",
        "## Is the confidence map honest?",
        "",
        f"- correlation between predicted sigma and actual |error|: **{c['pearson_abs_err_vs_sigma']:.3f}**",
        f"- actual error within 1 predicted sigma: **{c['coverage_1sigma']:.1%}** (a calibrated Gaussian gives 68.3%)",
        f"- within 2 sigma: **{c['coverage_2sigma']:.1%}** (95.4%)",
        f"- of the 10% worst-reconstructed pixels, share flagged in the model's 10% least-confident: "
        f"**{c['worst10pct_errors_caught_by_top10pct_sigma']:.1%}** (random guessing: 10%)",
        "",
        "| predicted sigma (decile mean) | actual RMS error |",
        "|---|---|",
    ]
    for b in c["deciles"]:
        lines.append(f"| {b['mean_predicted_sigma']:.4f} | {b['rms_actual_error']:.4f} |")
    o = r["out_of_distribution"]
    lines += [
        "",
        "## Blur it never saw: motion blur",
        "",
        "| motion | blurry PSNR | Wiener* PSNR | nabla PSNR | mean predicted sigma |",
        "|---|---|---|---|---|",
    ]
    for m in o["motion"]:
        lines.append(
            f"| {m['length']}px @ {m['angle']:g}° | {m['blurry_psnr']:.2f} | "
            f"{m['wiener_psnr']:.2f} | {m['nabla_psnr']:.2f} | {m['mean_sigma']:.4f} |"
        )
    lines.append(f"\nFor comparison, mean predicted sigma on in-distribution Gaussian "
                 f"blur (s=1.6): {o['in_dist_mean_sigma_1.6']:.4f}.\n")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

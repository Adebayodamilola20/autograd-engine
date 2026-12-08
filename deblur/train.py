"""Train the deblurrer on random patches of real photographs.

    python -m deblur.train --steps 3000 --out deblur/runs/default

Writes ``model.npz`` (weights), ``config.json`` and ``history.json`` to
``--out``. Prints validation PSNR on held-out images as it goes, next to the
PSNR of the blurry input, so you can see the gain rather than a bare number.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from nabla.core.tensor import Tensor
from nabla.optim.adam import Adam
from nabla.training.checkpoint import load_npz, save_npz

from .data import PatchSampler, load_dataset
from .model import DeblurNet, deblur_loss


def psnr_batch(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(1.0 / np.mean((a - b) ** 2)))


def save_model(model: DeblurNet, out: Path, config: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    save_npz(out / "model.npz", {k: np.asarray(v) for k, v in model.state_dict().items()})
    (out / "config.json").write_text(json.dumps(config, indent=2))


def load_model(run_dir: str | Path) -> DeblurNet:
    run = Path(run_dir)
    cfg = json.loads((run / "config.json").read_text())
    model = DeblurNet(channels=cfg["channels"], depth=cfg["depth"])
    model.load_state_dict(load_npz(run / "model.npz"))
    return model


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--nll-weight", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="deblur/runs/default")
    args = ap.parse_args(argv)

    out = Path(args.out)
    config = {k: v for k, v in vars(args).items() if k != "out"}

    print("loading Train400 ...", flush=True)
    images = load_dataset("train400")
    train_imgs, val_imgs = images[:380], images[380:]   # last 20 held out
    sampler = PatchSampler(train_imgs, patch=args.patch, seed=args.seed)
    val_x, val_y, _ = PatchSampler(val_imgs, patch=48, seed=12345).sample(48)

    model = DeblurNet(channels=args.channels, depth=args.depth, seed=args.seed)
    rr = model.receptive_radius
    val_base = psnr_batch(val_x[..., rr:-rr, rr:-rr], val_y[..., rr:-rr, rr:-rr])
    opt = Adam(model.parameters(), lr=args.lr)
    print(f"{model.num_parameters():,} parameters, receptive field "
          f"{2 * model.depth + 1}px", flush=True)

    history: list[dict] = []
    best = -math.inf
    t0 = time.time()
    run_mse = run_nll = 0.0
    for step in range(1, args.steps + 1):
        # cosine decay to 5% of the initial rate
        opt.lr = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))

        x, y, _ = sampler.sample(args.batch)
        opt.zero_grad()
        mu, logvar = model(Tensor(x))
        loss, mse, nll = deblur_loss(mu, logvar, y, args.nll_weight)
        loss.backward()
        opt.clip_grad_norm(1.0)
        opt.step()
        run_mse += mse
        run_nll += nll
        # Every Tensor op's _backward closure holds a reference to its own
        # output node, so each step's graph is a reference *cycle* and is only
        # freed when Python's cycle collector runs. The collector triggers on
        # object counts, not bytes, and a conv node owns a multi-MB im2col
        # buffer -- so without this the process grew ~80 MB/step and was
        # OOM-killed. Measured: 3.1 GB after 30 steps without, flat ~450 MB with.
        del mu, logvar, loss
        gc.collect()

        if step % 50 == 0:
            print(f"step {step:5d}  mse {run_mse / 50:.5f}  nll {run_nll / 50:+.3f}  "
                  f"lr {opt.lr:.2e}  {time.time() - t0:6.0f}s", flush=True)
            run_mse = run_nll = 0.0

        if step % 250 == 0 or step == args.steps:
            vm, vlv = model(Tensor(val_x))
            r = model.receptive_radius
            crop = (slice(None), slice(None), slice(r, -r), slice(r, -r))
            vp = psnr_batch(np.clip(vm.data, 0, 1)[crop], val_y[crop])
            vb = psnr_batch(val_x[crop], val_y[crop])
            err = np.abs(vm.data - val_y)[crop]
            sig = np.exp(0.5 * vlv.data)[crop]
            corr = float(np.corrcoef(err.ravel(), sig.ravel())[0, 1])
            del vm, vlv
            gc.collect()
            history.append({"step": step, "val_psnr": vp, "blurry_psnr": vb,
                            "err_sigma_corr": corr, "seconds": time.time() - t0})
            print(f"  val PSNR {vp:.2f} dB (blurry input {vb:.2f}, gain "
                  f"{vp - vb:+.2f})  corr(|err|, sigma) {corr:.3f}", flush=True)
            if vp > best:
                best = vp
                save_model(model, out, config)
            (out / "history.json").write_text(json.dumps(history, indent=2))

    print(f"done in {time.time() - t0:.0f}s; best val PSNR {best:.2f} dB "
          f"(blurry {val_base:.2f}); saved to {out}", flush=True)


if __name__ == "__main__":
    main()

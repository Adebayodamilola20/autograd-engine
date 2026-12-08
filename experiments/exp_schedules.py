"""Experiment 23 -- does the learning-rate schedule actually earn its keep?

Run:
    python experiments/exp_schedules.py
    python experiments/exp_schedules.py --seeds 5 --epochs 12

The question
------------
A constant learning rate forces one compromise across the whole run. Early
on, the loss surface is far from any good minimum and the gradients are
large: a small rate wastes epochs shuffling downhill. Near the end, the
gradients are small and noisy: a large rate makes the optimiser bounce
around the minimum instead of settling into it.

A schedule refuses the compromise. It spends the early epochs buying
distance and the late epochs buying precision:

* **cosine** decays smoothly from ``lr`` to a floor, so most of the descent
  happens in the first half and the second half is refinement.
* **warmup → cosine** starts even smaller. Adam's second-moment estimate is
  a running average that begins near zero, so the first few steps are
  rescaled by a denominator that has not seen enough gradients to be
  trustworthy. Ramping the rate over a few epochs lets that estimate settle
  before the rate matters.
* **step decay** holds, drops by a factor, holds again. Crude, but it is
  what the classical recipes used.
* **exponential** halves the distance to the floor every epoch, a smoother
  version of the same idea.

What we found
-------------
Constant won at both horizons tested, and the gap shrank as the run got
longer (8 epochs: schedules lost 0.5--0.9 points; 20 epochs: cosine closed
to 0.23, warmup to 0.12, the rest still further behind). The final-loss
column shows the mechanism: every schedule ends the run with a higher
training loss than the control, because the decayed rate stops it short of
where constant lr got. On this small subset the model has interpolated the
data before the schedule has decayed much, so the decay buys nothing and
costs learning rate.

That is not a verdict against schedules in general. On the full
54,000-sample MNIST run -- where the model is still learning when the decay
bites and early stopping keeps the run alive -- the same cosine schedule is
what let training keep improving after the constant-rate baseline had
plateaued (97.63% -> 98.09% at seed 0, recorded in ``runs/``; the combined
best is 98.41% in ``configs/mnist_v2.json``). A schedule pays off when the
run outlives it.

What is held fixed
------------------
784→128→64→10, ReLU, Adam at lr=1e-3, batch 64, same data, same seeds.
Only the schedule varies. Every row is the mean over ``--seeds`` runs, so a
difference smaller than the spread column is visibly not a difference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from experiments.common import (  # noqa: E402
    aggregate,
    figure,
    mean_curve,
    results_table,
    rule,
    run_sweep,
    save,
)

VARIANTS = [
    ("constant lr (control)", {}),
    ("cosine", dict(lr_schedule="cosine")),
    ("warmup 3 → cosine", dict(lr_schedule="warmup", warmup_epochs=3)),
    ("step x0.5 every 4", dict(lr_schedule="step", schedule_every=4, schedule_gamma=0.5)),
    ("exponential x0.85", dict(lr_schedule="exponential", schedule_gamma=0.85)),
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    rule("Experiment 23: learning-rate schedules")
    print(
        "    Everything else held fixed: 784→128→64→10, ReLU, Adam lr=1e-3, batch 64.\n"
        f"    {args.seeds} seeds per schedule, {args.epochs} epochs each.\n"
    )

    variants = [
        (label, {**overrides, "epochs": args.epochs, "n_train": args.n_train})
        for label, overrides in VARIANTS
    ]
    results = run_sweep(variants, seeds=tuple(range(args.seeds)))

    rule("Results")
    aggs = aggregate(results)
    print(results_table(aggs, "schedule"))

    rule("What happened")
    best = max(aggs, key=lambda a: a.test_acc_mean)
    control = aggs[0]
    gap = (best.test_acc_mean - control.test_acc_mean) * 100
    spread = best.test_acc_std * 100

    print(
        f"    Best: {best.label.strip()} at {best.acc_text()}.\n\n"
        f"    Against the constant-rate control that is {gap:+.2f} points, with a\n"
        f"    seed-to-seed spread of {spread:.2f}. "
        "If the gap is not clearly larger than\n"
        "    the spread, the schedule has not been shown to help on this\n"
        "    architecture -- which is a result worth knowing too, and the\n"
        "    reason every row here is several runs and not one.\n"
    )

    by_gap = sorted(
        aggs[1:], key=lambda a: a.test_acc_mean - control.test_acc_mean, reverse=True
    )
    for a in by_gap:
        d = (a.test_acc_mean - control.test_acc_mean) * 100
        print(f"      {a.label.strip():<22} {d:+.2f} pts vs control")

    # The mechanism, read off the table rather than asserted: schedules that
    # lost also ended the run with a higher training loss -- they ran out of
    # learning rate before the control did.
    under = sum(1 for a in aggs[1:] if a.final_loss_mean > control.final_loss_mean)
    print(
        f"\n    {under} of {len(aggs) - 1} schedules ended with a higher final\n"
        "    training loss than the control: the decay stops the run short of\n"
        "    where constant lr got. Look at how the accuracy gap changes with\n"
        "    --epochs before concluding anything -- a schedule that loses at a\n"
        "    short horizon may still win on a long one, and vice versa. On the\n"
        "    full 54k-sample MNIST run the same cosine schedule wins because\n"
        "    the model is still learning when the decay bites (see the module\n"
        "    docstring).\n"
    )

    save("schedules", results)

    if not args.no_plot:
        _plot(results, aggs)
        print("    artifacts/experiments/schedules.png")
    print("    artifacts/experiments/schedules.json")
    print()
    return 0


def _plot(results, aggs) -> None:
    plt, path = figure("schedules")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(VARIANTS)))

    ax = axes[0]
    for (label, _), color in zip(VARIANTS, colors):
        curve = mean_curve(results, label, "train_loss")
        if len(curve):
            ax.plot(range(1, len(curve) + 1), curve, label=label, color=color,
                    marker="o", markersize=3)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss (log)")
    ax.set_title("Descent speed")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for (label, _), color in zip(VARIANTS, colors):
        curve = mean_curve(results, label, "val_acc")
        if len(curve):
            ax.plot(range(1, len(curve) + 1), curve * 100, label=label, color=color,
                    marker="o", markersize=3)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("Where schedules earn their keep: the late epochs")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    labels = [a.label for a in aggs]
    means = [a.test_acc_mean * 100 for a in aggs]
    stds = [a.test_acc_std * 100 for a in aggs]
    ax.bar(range(len(aggs)), means, yerr=stds, capsize=4,
           color=[c for c in colors], alpha=0.85)
    ax.set_xticks(range(len(aggs)))
    ax.set_xticklabels([l.split()[0] for l in labels], rotation=20, ha="right")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Mean over seeds, error bars = spread")
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Learning-rate schedules: buy distance early, precision late",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

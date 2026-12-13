# Changelog

All notable changes to this project are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `nabla.nn.conv`: `conv2d` and `Conv2d`, via im2col/col2im as a single graph node, PyTorch `(N, C, H, W)` layout, stride and padding. 25 tests in `tests/test_conv.py`: forward against a naive four-loop reference, finite-difference gradients for input/weight/bias across strides, padding, rectangular kernels and stacked layers, and a layer that recovers a known blur kernel.
- `deblur/`: a separate application built on the engine. An uncertainty-aware deblurring CNN (47k parameters) that outputs a sharpened image and a per-pixel error estimate, trained on Train400. On Set12 it beats the blurry input by 0.9–2.5 dB and matches or beats Wiener deconvolution given the true kernel on SSIM at every blur level; 2σ coverage 95.9%. On motion blur (never trained on) it degrades the image *and its uncertainty does not rise*: measured and documented in `deblur/README.md`. Pretrained weights in `deblur/pretrained/`. 21 tests in `tests/test_deblur.py`.
- `python -m deblur.app`: a local web page for the deblurrer (drag-and-drop or paste, before/after slider, confidence map with an optional overlay, download). Standard-library server bound to localhost, uploads capped at 25 MB, decompression bombs refused, nothing written to disk. 8 HTTP tests in `tests/test_deblur_app.py`.
- Optional dependency group `deblur = ["pillow>=10.0"]`; the engine itself still needs only NumPy.
- `mypy` type-check job in CI; the package is type-clean (42 errors fixed).
- `RMSprop` optimiser, and learning-rate schedules (`nabla.optim.schedules`: constant, step decay, exponential, cosine, warmup) for `Trainer.fit(lr_schedule=...)`.
- Offline tests for the MNIST loader (IDX parsing, caching, subsets).
- `--lr-schedule {none,cosine,step,exponential,warmup}` (with `--schedule-gamma`, `--schedule-every`, `--warmup-epochs`, `--min-lr`), `--optimizer {adamw,rmsprop}` and `--weight-decay` on `examples/train_mnist.py`, so the schedules and the newer optimisers are reachable from the training script.
- `experiments/exp_schedules.py` (registered in `run_all.py`): constant vs cosine vs warmup vs step vs exponential, averaged over seeds, with the spread reported. `experiments/common.py` gained `_build_schedule` so experiment configs can carry `lr_schedule`. Result: on the 8,000-sample subset constant lr beat every schedule at both 8 and 20 epochs — the decay ends the run undertrained (higher final training loss; cosine's gap narrows from −0.80 to −0.23 pts as the horizon doubles). The `mnist_v2` cosine win is a full-data, early-stopped result, not a general law: a schedule pays off only when the run keeps learning after the decay bites.
- The schedules module in `docs/12-training.md`, replacing the raw-lambda example.
- `configs/mnist_v2.json`: a new best on MNIST of **98.41%** test accuracy (from 97.63%) — 784→256→128→10 with a cosine schedule over 30 epochs, early-stopped at 28. Reproduced twice from the config alone; recorded in `runs/reference/mnist_v2.json`. `configs/mnist.json` is unchanged and still reproduces 97.63%.

### Fixed
- `Dataset` accepts image-shaped samples, so `load_mnist(flatten=False)` works.
- The Trainer's non-finite loss check ran *after* `optimizer.step()`, so a run that reported "loss became nan" had already written `nan` into the model. It now fires before `backward()`, leaving the weights inspectable, and a new guard rejects a non-finite gradient norm before the update. Three regression tests in `tests/test_trainer.py`, each verified to fail against the old loop.
- Every `Tensor` op's `_backward` closure captured its own output, so each graph was a reference cycle that refcounting could never free — only the cycle collector could. At MNIST scale that was invisible; with conv-sized buffers `deblur/` grew ~80 MB per step until it was OOM-killed (1.7 GB → 3.1 GB over 30 steps). Backward rules now take the gradient as an argument instead of reading `out.grad`, so no closure holds its own output, the graph is a plain DAG, and dropping the loss frees every buffer immediately. `deblur/`'s per-step `gc.collect()` workaround is removed. Two tests in `tests/test_tensor.py` check it: one with the cycle collector switched off, one inspecting each closure's captured cells — both verified to fail against the old closures.

## [0.2.1] - 2026-10-26

### Changed
- Dependencies are locked with `uv.lock` (the standard uv lockfile); CI installs with `uv sync --locked`, and `requirements.txt` is now the fully pinned export of it. Replaces `requirements.lock`.

### Added
- CI `experiment` job: trains MNIST from `configs/mnist_ci.json`, writes the run record, fails below 94% test accuracy, and uploads the record as an artifact.
- `python -m nabla.training.runs check` to hold a run record to a threshold.

## [0.2.0] - 2026-10-25

### Added
- `requirements.lock`: every dependency pinned for Python 3.10–3.13 on all platforms; CI installs from it and fails if it drifts from `pyproject.toml`.
- 80% coverage gate in CI (suite at ~88%).
- `pip-audit` dependency audit job and Dependabot updates for pip and GitHub Actions.
- Tests for the `Trainer` (17% → 97% coverage) and every plotting function (0% → 98%).
- `nabla.training.runs`: JSON experiment configs (`configs/`) and a run record for every training run (`runs/`); `configs/mnist.json` reproduces the 97.63% result, recorded in `runs/reference/mnist.json`.
- `--config` for `examples/train_mnist.py` and `examples/train_language_model.py`.
- `CONTRIBUTING.md`, this changelog, a `Dockerfile` and a devcontainer.

## [0.1.0] - 2026-09-19

### Added
- Scalar (`Value`) and tensor (`Tensor`) reverse-mode autodiff engines with finite-difference gradient checking.
- MLPs on both engines, SGD/Adam/AdamW, losses, data loading and the `Trainer`.
- MNIST training to 97.63% test accuracy; a GPT-style transformer trained on tinyshakespeare; spiking and energy-based networks.
- `nabla` CLI, graph renderers, plotting, web demo, benchmarks against PyTorch, experiment sweeps and 21 chapters of documentation.

[Unreleased]: https://github.com/Adebayodamilola20/autograd-engine/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/Adebayodamilola20/autograd-engine/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Adebayodamilola20/autograd-engine/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Adebayodamilola20/autograd-engine/releases/tag/v0.1.0

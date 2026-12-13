# deblur: uncertainty-aware deblurring, built on nabla

A convolutional network that sharpens blurry photos **and reports, per pixel,
how much it is guessing**. Every gradient comes from nabla's own engine: no
PyTorch, no autodiff library. The only change to the engine is `nabla.nn.conv`,
the convolution layer this needed (and the item at the top of the main README's
future work).

![truth, blurred, Wiener with the true kernel, nabla, actual error, predicted uncertainty](pretrained/figure_house_sigma1.6.png)

*Left to right: the sharp original, Gaussian blur (σ=1.6) plus noise, Wiener
deconvolution **given the exact blur kernel**, this model (given nothing), the
model's actual error, and the error it **predicted** for itself. The last two
maps are computed independently, and they light up in the same places.*

## Why the second output matters

Blur deletes information. In the frequency domain a blur multiplies fine
detail by numbers near zero, and no method can divide that back out. A
deblurrer therefore **invents** the detail it cannot recover, and the invented
parts look exactly as crisp as the recovered ones. That is how a pixelated
photo of Barack Obama was "upsampled" into a different person (PULSE, 2020).

So this model makes two claims per pixel, not one:

| output | meaning |
|---|---|
| `mu` | its best guess at the sharp value |
| `sigma` | how far off it expects that guess to be |

Read `sigma` as: *bright = reconstructed, don't trust fine detail here.*

## Results

Set12 (12 standard test images, never seen in training), Gaussian blur + 1%
sensor noise, 8-bit quantised. PSNR in dB, higher is better.

| blur σ | blurry input | Wiener\* | **nabla** | SSIM: blurry / Wiener\* / **nabla** |
|---|---|---|---|---|
| 1.0 | 28.21 | 29.69 | **29.13** | 0.837 / 0.799 / **0.853** |
| 1.6 | 25.39 | 27.79 | **27.90** | 0.742 / 0.778 / **0.809** |
| 2.2 | 23.80 | 26.38 | **26.03** | 0.672 / 0.730 / **0.743** |

\* **Wiener is given the true blur kernel**, plus a regulariser tuned per image
*against the ground truth*: information no real deblurring problem provides.
nabla is told neither the kernel nor its strength. Against that rigged
baseline it wins on SSIM at every blur level and on PSNR at σ=1.6, and is
within 0.6 dB elsewhere. Visually the gap is larger than the numbers suggest:
Wiener amplifies the sensor noise into grain (third panel above), and the
learned model does not.

### Is the confidence map honest?

Measured over every pixel of Set12 at all three blur levels:

- **Ranking is right.** Sort pixels into ten bins by predicted σ, and the actual
  RMS error rises monotonically through all ten.
- **2σ coverage: 95.9%** (a calibrated Gaussian gives 95.4%).
- **1σ coverage: 81.3%** (ideal 68.3%). The model is somewhat *cautious*:
  it over-predicts error on hard pixels and under-predicts slightly on easy
  ones (see `pretrained/results.md` for the bins).
- Of the 10% worst-reconstructed pixels, **33%** are in the model's own 10%
  least-confident, more than three times chance.
- Correlation between predicted σ and actual |error|: **0.39**.

### Where it fails, and the confidence map doesn't warn you

On **motion blur**, which it never trained on, the model makes images *worse*
than the blurry input (about −0.7 dB), **and its predicted uncertainty does not
rise** (mean σ 0.042–0.044 vs 0.046 on familiar Gaussian blur).

| motion blur | blurry | Wiener\* | nabla |
|---|---|---|---|
| 9px, 0° | 24.04 | 26.58 | 23.27 |
| 9px, 45° | 23.64 | 26.49 | 22.91 |
| 13px, 90° | 22.89 | 25.76 | 22.23 |

This is the most important result here. The σ head learns **aleatoric**
uncertainty: how noisy the answer is *for inputs like the ones it trained
on*. It has no notion of **epistemic** uncertainty: *I have never seen an input
like this.* Detecting that needs something else, such as an ensemble of models
that disagree off-distribution, or an explicit blur-type classifier. Both are
listed under future work. Until then, **a low σ is only meaningful on
out-of-focus (Gaussian-like) blur.**

## Usage

From the repository root, with `pip install pillow` (the engine itself still
needs only NumPy):

```bash
# the easy way: a local web page. Drop a photo in, drag a before/after slider,
# see the confidence map, download the result. Then open http://127.0.0.1:8001
python -m deblur.app

# or from the command line: writes _restored.png and _confidence.png
python -m deblur.restore path/to/photo.jpg

# reproduce the numbers above (~10 min on a laptop CPU)
python -m deblur.evaluate

# retrain from scratch (~35 min; downloads 400 training photos on first run)
python -m deblur.train --steps 3000 --out deblur/runs/mine
```

Colour photos are sharpened on the brightness (luma) channel only, keeping the
original colour channels; the eye takes almost all of its sense of sharpness
from luma. Images over 1024px on a side are downscaled first (inference is
about 15 s per megapixel in pure NumPy).

## How it works

```
blurry patch ─► Conv3x3(1→32) ─► ReLU ─► 5 × [Conv3x3(32→32) ─► ReLU] ─► Conv3x3(32→2)
                                                                            │
                         mu      = blurry + channel 0   (predict the correction)
                         log σ²  = squash(channel 1) into [-12, 0]
```

- **47,138 parameters**, 7 layers, 15×15 receptive field: enough to see a
  Gaussian blur of σ=2.4, which spreads one pixel over about 15.
- **Residual output.** The network predicts the *correction* to the blurry
  image, not the sharp image. The input is already most of the answer.
- **Loss** = MSE on `mu` + 0.01 × Gaussian negative log-likelihood on `log σ²`,
  with a **stop-gradient** on `mu` inside the NLL. Without it, the model can
  lower its loss by getting worse in hard regions and simply reporting high σ
  there (Seitzer et al., 2022). Stop-gradient is just `Tensor(mu.data)`, a
  fresh leaf with no parents.
- **Training data:** Train400 (400 greyscale photos from the Berkeley
  Segmentation Dataset, as used by DnCNN), cut into random 32×32 patches.
  Each patch gets its own blur σ ∈ [0.6, 2.4] and noise level ∈ [0, 1.5%], so
  the model must judge blur strength from the image itself. Patches are cut
  from a larger blurred crop so their edges see real neighbouring pixels.
- **Inference** runs in overlapping tiles extended by the receptive radius;
  the result is *identical* to a single pass over the whole image
  (`tests/test_deblur.py` checks this to 1e-12).

### Conv2d in nabla

`nabla/nn/conv.py` uses **im2col**: every 3×3 window becomes a row of a
matrix, so a convolution is exactly the `Linear` layer's matmul applied to
every window at once, and its backward pass is the matmul rule from
`tensor.py`. The one new step, **col2im**, scatter-adds each window's
gradient back onto the pixels it was cut from: the same `+=` accumulation
rule as everywhere else in the engine. The whole op is one graph node.

Verified by `tests/test_conv.py` (25 tests): forward against a naive
four-loop reference; finite-difference gradients for input, weight and bias
across strides, padding, rectangular kernels, and stacked layers; and a layer
that recovers a known blur kernel by gradient descent.

## A bug this found in the engine

Training was OOM-killed at about 6 GB. Cause: every `Tensor` op's `_backward`
closure referenced its own output node, so each step's graph was a **reference
cycle** freed only by Python's cycle collector. That collector triggers on
*object counts*, not bytes, and a conv node owns megabytes of im2col buffer.
Memory grew from 1.7 GB to 3.1 GB over 30 steps; with `gc.collect()` after
each step it held flat at about 450 MB.

It never surfaced on MNIST because those arrays are small. **This is now fixed
in `core/tensor.py`.** Backward rules take the gradient as an argument rather
than reaching for `out.grad`, so no closure holds its own output; the graph is
a plain DAG, and dropping the loss frees every buffer by refcounting with no
collector involved. The `gc.collect()` calls this forced into `deblur/` are
gone, and `tests/test_tensor.py` proves the property with the cycle collector
switched off.

## Honest limits

- **Not exact.** This is a best guess plus an error bar, never "the original".
- **Out-of-focus blur only.** Motion blur and camera shake make it worse, and
  silently (see above).
- **Greyscale-trained, 47k parameters, CPU NumPy.** Modern restoration models
  (Restormer, NAFNet, diffusion-based) are 100–1000× larger, train on GPUs,
  and are much better. The point here is that every gradient is readable,
  checked Python, not state-of-the-art PSNR.
- **Small test set.** Twelve images, one noise level. The numbers are
  indicative, not a leaderboard entry.

## Future work

Epistemic uncertainty via a small ensemble (do five models disagree on motion
blur?) · train on motion-blur kernels too · dilated convolutions for a larger
receptive field at the same cost · fix the reference-cycle leak in
`core/tensor.py` · a PyTorch port of the identical architecture to train on
real colour photos at scale.

## Layout

```
deblur/
  imaging.py   blur kernels, degradation, PSNR/SSIM, Wiener baseline (NumPy only)
  data.py      dataset download + random patch pairs
  model.py     DeblurNet, the loss, tiled full-image inference
  train.py     training loop        python -m deblur.train
  evaluate.py  the results above    python -m deblur.evaluate
  restore.py   your own photos      python -m deblur.restore photo.jpg
  app.py       local web UI         python -m deblur.app  (web/index.html)
  pretrained/  shipped weights (364 KB) + the evaluation that produced the tables
nabla/nn/conv.py    Conv2d (the one addition to the engine)
tests/test_conv.py, tests/test_deblur.py, tests/test_deblur_app.py
```

## Set12, Gaussian blur + 0.01 noise, 8-bit, 8px border excluded

| blur sigma | blurry PSNR | Wiener* PSNR | **nabla PSNR** | blurry SSIM | Wiener* SSIM | **nabla SSIM** |
|---|---|---|---|---|---|---|
| 1.0 | 28.21 | 29.69 | **29.13** | 0.837 | 0.799 | **0.853** |
| 1.6 | 25.39 | 27.79 | **27.90** | 0.742 | 0.778 | **0.809** |
| 2.2 | 23.80 | 26.38 | **26.03** | 0.672 | 0.730 | **0.743** |

\* Wiener is given the true blur kernel and a per-image regulariser tuned against the ground truth. nabla is given neither.

## Is the confidence map honest?

- correlation between predicted sigma and actual |error|: **0.389**
- actual error within 1 predicted sigma: **81.3%** (a calibrated Gaussian gives 68.3%)
- within 2 sigma: **95.9%** (95.4%)
- of the 10% worst-reconstructed pixels, share flagged in the model's 10% least-confident: **33.0%** (random guessing: 10%)

| predicted sigma (decile mean) | actual RMS error |
|---|---|
| 0.0135 | 0.0175 |
| 0.0190 | 0.0233 |
| 0.0241 | 0.0284 |
| 0.0294 | 0.0335 |
| 0.0354 | 0.0380 |
| 0.0420 | 0.0404 |
| 0.0495 | 0.0432 |
| 0.0584 | 0.0483 |
| 0.0704 | 0.0560 |
| 0.0989 | 0.0740 |

## Blur it never saw: motion blur

| motion | blurry PSNR | Wiener* PSNR | nabla PSNR | mean predicted sigma |
|---|---|---|---|---|
| 9px @ 0° | 24.04 | 26.58 | 23.27 | 0.0441 |
| 9px @ 45° | 23.64 | 26.49 | 22.91 | 0.0438 |
| 13px @ 90° | 22.89 | 25.76 | 22.23 | 0.0417 |

For comparison, mean predicted sigma on in-distribution Gaussian blur (s=1.6): 0.0460.

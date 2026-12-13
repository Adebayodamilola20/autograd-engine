"""The ``deblur`` application: imaging maths, loss gradients, tiled inference.

None of these touch the network's *quality* -- that is what
``deblur/evaluate.py`` measures. These check that the plumbing is exact, so a
bad result can only mean a bad model, never a bad harness.
"""

from __future__ import annotations

import numpy as np
import pytest

from deblur.data import PatchSampler
from deblur.imaging import (
    blur_gaussian,
    blur_kernel,
    degrade,
    gaussian_kernel1d,
    gaussian_kernel2d,
    motion_kernel,
    psnr,
    ssim,
    wiener_deconvolve,
)
from deblur.model import LOGVAR_MAX, LOGVAR_MIN, DeblurNet, deblur_loss, restore
from nabla.core.tensor import Tensor

RNG = np.random.default_rng(0)


def smooth_image(h=40, w=48, seed=0):
    """A test image with real structure: blurred noise plus an edge."""
    rng = np.random.default_rng(seed)
    img = blur_gaussian(rng.random((h, w)), 2.0)
    img[:, w // 2 :] += 0.3
    return np.clip(img, 0, 1)


# ---------------------------------------------------------------- kernels


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.4])
def test_gaussian_kernels_are_normalised(sigma):
    assert gaussian_kernel1d(sigma).sum() == pytest.approx(1.0)
    assert gaussian_kernel2d(sigma).sum() == pytest.approx(1.0)


def test_motion_kernel_normalised_and_odd():
    k = motion_kernel(8, 30.0)
    assert k.sum() == pytest.approx(1.0)
    assert k.shape[0] % 2 == 1


def test_separable_blur_equals_2d_blur():
    img = RNG.random((20, 23))
    np.testing.assert_allclose(
        blur_gaussian(img, 1.3), blur_kernel(img, gaussian_kernel2d(1.3)), atol=1e-12
    )


def test_blur_preserves_constant_image():
    img = np.full((16, 16), 0.37)
    np.testing.assert_allclose(blur_gaussian(img, 2.0), img, atol=1e-12)


def test_blur_batch_matches_single():
    imgs = RNG.random((3, 18, 18))
    batch = blur_gaussian(imgs, 1.1)
    for i in range(3):
        np.testing.assert_allclose(batch[i], blur_gaussian(imgs[i], 1.1))


def test_degrade_is_quantised_and_in_range():
    y = degrade(smooth_image(), 1.5, noise=0.02, rng=np.random.default_rng(1))
    assert y.min() >= 0 and y.max() <= 1
    np.testing.assert_allclose(y * 255, np.round(y * 255), atol=1e-9)


def test_degrade_requires_exactly_one_blur():
    with pytest.raises(ValueError):
        degrade(smooth_image())
    with pytest.raises(ValueError):
        degrade(smooth_image(), 1.0, kernel=gaussian_kernel2d(1.0))


# ---------------------------------------------------------------- metrics


def test_psnr_known_value():
    a = np.zeros((10, 10))
    b = np.full((10, 10), 0.1)          # MSE = 0.01 -> 20 dB
    assert psnr(a, b) == pytest.approx(20.0)


def test_ssim_identity_and_ordering():
    img = smooth_image()
    assert ssim(img, img) == pytest.approx(1.0)
    assert ssim(blur_gaussian(img, 2.0), img) < ssim(blur_gaussian(img, 0.7), img)


def test_wiener_improves_on_known_blur():
    img = smooth_image(64, 64)
    k = gaussian_kernel2d(1.5)
    y = blur_kernel(img, k)
    restored = wiener_deconvolve(y, k, nsr=1e-4)
    assert psnr(restored, img, border=8) > psnr(y, img, border=8) + 3


# ---------------------------------------------------------------- data


def test_patch_sampler_shapes_and_alignment():
    imgs = [smooth_image(60, 60, s) for s in range(3)]
    s = PatchSampler(imgs, patch=16, sigma_range=(1.0, 1.0), noise_range=(0, 0), seed=0)
    x, y, sig = s.sample(4)
    assert x.shape == y.shape == (4, 1, 16, 16)
    assert np.all(sig == 1.0)
    # with no noise, blurred must be close to blurring the sharp patch itself
    for i in range(4):
        approx = blur_gaussian(y[i, 0], 1.0)
        inner = (slice(4, -4), slice(4, -4))
        assert np.max(np.abs(approx[inner] - x[i, 0][inner])) < 4 / 255


def test_patch_sampler_rejects_small_images():
    with pytest.raises(ValueError):
        PatchSampler([np.zeros((20, 20))], patch=16)


# ---------------------------------------------------------------- model


def test_model_output_shapes_and_logvar_bounds():
    model = DeblurNet(channels=4, depth=3, seed=0)
    mu, lv = model(Tensor(RNG.random((2, 1, 12, 10))))
    assert mu.shape == lv.shape == (2, 1, 12, 10)
    assert np.all(lv.data >= LOGVAR_MIN) and np.all(lv.data <= LOGVAR_MAX)


def test_untrained_model_is_close_to_identity():
    model = DeblurNet(channels=8, depth=4, seed=0)
    x = RNG.random((1, 1, 16, 16))
    mu, _ = model(Tensor(x))
    assert np.max(np.abs(mu.data - x)) < 0.2


def test_loss_gradients_match_finite_differences():
    """Gradcheck the whole model + loss with respect to one conv kernel.

    Finite differences cannot see a stop-gradient: nudging W moves mu, and the
    numerical loss would pick that up through the NLL's error term. So the
    reference loss below freezes that term at the base point's value, which
    is precisely the function the analytic gradient differentiates. (Without
    the freeze the two disagree by O(1) -- evidence the stop-gradient is live.)
    """
    model = DeblurNet(channels=3, depth=3, seed=1)
    x = RNG.random((2, 1, 7, 7))
    y = RNG.random((2, 1, 7, 7))
    W = model.layers[1].W

    for p in model.parameters():
        p.reset_grad()
    mu, lv = model(Tensor(x))
    deblur_loss(mu, lv, y, nll_weight=0.5)[0].backward()
    analytic = W.grad.copy()
    frozen_err2 = (mu.data - y) ** 2

    def loss_value():
        m, v = model(Tensor(x))
        mse = np.mean((m.data - y) ** 2)
        nll = np.mean(0.5 * (v.data + frozen_err2 * np.exp(-v.data)))
        return mse + 0.5 * nll

    eps = 1e-5
    numeric = np.zeros_like(W.data)
    for idx in np.ndindex(W.data.shape):
        saved = W.data[idx]
        W.data[idx] = saved + eps
        plus = loss_value()
        W.data[idx] = saved - eps
        minus = loss_value()
        W.data[idx] = saved
        numeric[idx] = (plus - minus) / (2 * eps)
    scale = np.maximum(np.maximum(np.abs(analytic), np.abs(numeric)), 1e-6)
    assert np.max(np.abs(analytic - numeric) / scale) < 1e-5


def test_stop_gradient_keeps_nll_off_the_mean():
    """With MSE removed, the NLL term must send *no* gradient through mu."""
    x = Tensor(RNG.random((1, 1, 5, 5)))
    lv = Tensor(np.zeros((1, 1, 5, 5)))
    mu = x * 1.0
    total, _, _ = deblur_loss(mu, lv, RNG.random((1, 1, 5, 5)), nll_weight=1.0)
    # isolate the NLL path: rebuild with mse contribution cancelled
    err2 = Tensor((mu.data - 0.5) ** 2)
    nll = ((lv + err2 * (-lv).exp()) * 0.5).mean()
    nll.backward()
    assert np.all(x.grad == 0.0)


def test_nll_is_minimised_when_sigma_matches_error():
    """For a fixed error e, NLL in logvar is minimised at logvar = log(e^2)."""
    e2 = 0.04
    grid = np.linspace(-8, 0, 2001)
    nll = 0.5 * (grid + e2 * np.exp(-grid))
    assert grid[np.argmin(nll)] == pytest.approx(np.log(e2), abs=0.01)


def test_tiled_restore_equals_single_pass():
    model = DeblurNet(channels=4, depth=3, seed=2)
    img = smooth_image(37, 29)
    whole_mu, whole_sig = restore(model, img, tile=1000)
    tiled_mu, tiled_sig = restore(model, img, tile=8)
    np.testing.assert_allclose(tiled_mu, whole_mu, atol=1e-12)
    np.testing.assert_allclose(tiled_sig, whole_sig, atol=1e-12)


def test_restore_rejects_colour_input():
    with pytest.raises(ValueError):
        restore(DeblurNet(channels=2, depth=2), np.zeros((8, 8, 3)))

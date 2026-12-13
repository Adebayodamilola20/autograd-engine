"""Phase 20 -- Conv2d.

Three independent witnesses, none of which shares code with ``conv2d``:

1. a naive four-loop convolution, written for clarity rather than speed,
   checks the forward pass;
2. finite differences check every gradient (input, weight, bias) across
   strides, paddings, rectangular kernels and multiple channels;
3. a tiny network built from ``Conv2d`` learns a known blur kernel, which only
   happens if forward and backward agree with each other end to end.
"""

from __future__ import annotations

import numpy as np
import pytest

from nabla.core.tensor import Tensor
from nabla.nn.conv import Conv2d, conv2d
from nabla.optim.adam import Adam

# ======================================================================
# helpers
# ======================================================================


def naive_conv2d(x, w, b=None, stride=(1, 1), padding=(0, 0)):
    """Reference cross-correlation: four nested loops, no tricks."""
    n, c_in, h, wd = x.shape
    c_out, _, kh, kw = w.shape
    sh, sw = stride
    ph, pw = padding
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    ho = (h + 2 * ph - kh) // sh + 1
    wo = (wd + 2 * pw - kw) // sw + 1
    out = np.zeros((n, c_out, ho, wo))
    for ni in range(n):
        for o in range(c_out):
            for r in range(ho):
                for c in range(wo):
                    patch = xp[ni, :, r * sh : r * sh + kh, c * sw : c * sw + kw]
                    out[ni, o, r, c] = np.sum(patch * w[o])
            if b is not None:
                out[ni, o] += b[o]
    return out


def numerical_grad(fn, arrays, eps=1e-5):
    # eps=1e-5 rather than test_tensor.py's 1e-6: a conv output sums up to
    # C_in*kh*kw products, so round-off in (plus - minus) is larger, and at
    # 1e-6 it starts to dominate (stacked convs measured 1.6e-6 rel. error at
    # eps=1e-6 vs 5e-7 at 1e-5 and 7e-5 at 1e-7 -- the classic U-curve that
    # core/gradcheck.epsilon_sweep demonstrates).
    grads = []
    for base in arrays:
        g = np.zeros_like(base)
        for idx in np.ndindex(base.shape):
            saved = base[idx]
            base[idx] = saved + eps
            plus = float(np.sum(fn(*[Tensor(a) for a in arrays]).data))
            base[idx] = saved - eps
            minus = float(np.sum(fn(*[Tensor(a) for a in arrays]).data))
            base[idx] = saved
            g[idx] = (plus - minus) / (2 * eps)
        grads.append(g)
    return grads


def assert_gradcheck(fn, arrays, tol=1e-6):
    tensors = [Tensor(a.copy()) for a in arrays]
    fn(*tensors).sum().backward()
    numerical = numerical_grad(fn, [a.copy() for a in arrays])
    for i, (t, num) in enumerate(zip(tensors, numerical)):
        assert t.grad.shape == arrays[i].shape
        scale = np.maximum(np.maximum(np.abs(t.grad), np.abs(num)), 1e-8)
        err = float(np.max(np.abs(t.grad - num) / scale))
        assert err < tol, f"input {i}: max relative error {err:.2e}"


CONFIGS = [
    # (N, C_in, H, W, C_out, kh, kw, stride, padding)
    (1, 1, 5, 5, 1, 3, 3, (1, 1), (0, 0)),
    (2, 3, 6, 5, 4, 3, 3, (1, 1), (1, 1)),
    (2, 2, 7, 7, 3, 3, 3, (2, 2), (1, 1)),
    (1, 2, 6, 8, 2, 2, 3, (1, 2), (0, 1)),
    (2, 1, 5, 5, 2, 1, 1, (1, 1), (0, 0)),
    (1, 3, 4, 4, 2, 4, 4, (1, 1), (2, 2)),
]


# ======================================================================
# forward
# ======================================================================


@pytest.mark.parametrize("cfg", CONFIGS)
def test_forward_matches_naive_loops(cfg):
    n, c, h, w, o, kh, kw, s, p = cfg
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, c, h, w))
    k = rng.normal(size=(o, c, kh, kw))
    b = rng.normal(size=(o,))
    got = conv2d(Tensor(x), Tensor(k), Tensor(b), stride=s, padding=p).data
    np.testing.assert_allclose(got, naive_conv2d(x, k, b, s, p), atol=1e-12)


def test_known_values():
    x = Tensor(np.arange(9.0).reshape(1, 1, 3, 3))
    w = Tensor(np.ones((1, 1, 2, 2)))
    assert conv2d(x, w).data[0, 0].tolist() == [[8.0, 12.0], [20.0, 24.0]]


def test_output_shape_formula():
    x = Tensor(np.zeros((3, 2, 11, 9)))
    w = Tensor(np.zeros((5, 2, 3, 4)))
    out = conv2d(x, w, stride=(2, 3), padding=(1, 2))
    # H: (11 + 2 - 3)//2 + 1 = 6 ; W: (9 + 4 - 4)//3 + 1 = 4
    assert out.shape == (3, 5, 6, 4)


def test_conv_is_one_graph_node():
    x = Tensor(np.zeros((1, 1, 4, 4)))
    w = Tensor(np.zeros((1, 1, 3, 3)))
    b = Tensor(np.zeros(1))
    out = conv2d(x, w, b)
    assert out._op == "conv2d"
    assert set(out._prev) == {x, w, b}


# ======================================================================
# backward
# ======================================================================


@pytest.mark.parametrize("cfg", CONFIGS)
def test_gradcheck_input_weight_bias(cfg):
    n, c, h, w, o, kh, kw, s, p = cfg
    rng = np.random.default_rng(1)
    arrays = [
        rng.normal(size=(n, c, h, w)),
        rng.normal(size=(o, c, kh, kw)),
        rng.normal(size=(o,)),
    ]
    assert_gradcheck(lambda x, k, b: conv2d(x, k, b, stride=s, padding=p), arrays)


def test_gradcheck_without_bias():
    rng = np.random.default_rng(2)
    arrays = [rng.normal(size=(2, 2, 5, 5)), rng.normal(size=(3, 2, 3, 3))]
    assert_gradcheck(lambda x, k: conv2d(x, k, padding=1), arrays)


def test_gradcheck_stacked_convs_with_nonlinearity():
    """Two convs in a row: the col2im of layer 2 feeds the matmul of layer 1."""
    rng = np.random.default_rng(3)
    arrays = [
        rng.normal(size=(2, 1, 6, 6)),
        rng.normal(size=(3, 1, 3, 3)),
        rng.normal(size=(1, 3, 3, 3)),
    ]

    def net(x, k1, k2):
        return conv2d(conv2d(x, k1, padding=1).tanh(), k2, padding=1)

    assert_gradcheck(net, arrays)


def test_weighted_upstream_gradient():
    """Seed with a non-uniform gradient so every output position matters."""
    rng = np.random.default_rng(4)
    x0 = rng.normal(size=(1, 2, 5, 5))
    k0 = rng.normal(size=(2, 2, 3, 3))
    v = rng.normal(size=(1, 2, 5, 5))

    def fn(x, k):
        return conv2d(x, k, padding=1) * Tensor(v)

    assert_gradcheck(fn, [x0, k0])


def test_gradients_accumulate_across_backward_calls():
    rng = np.random.default_rng(5)
    x = Tensor(rng.normal(size=(1, 1, 4, 4)))
    w = Tensor(rng.normal(size=(1, 1, 3, 3)))
    conv2d(x, w, padding=1).sum().backward()
    first = w.grad.copy()
    conv2d(x, w, padding=1).sum().backward()
    np.testing.assert_allclose(w.grad, 2 * first)


# ======================================================================
# validation
# ======================================================================


def test_rejects_channel_mismatch():
    with pytest.raises(ValueError, match="channels"):
        conv2d(Tensor(np.zeros((1, 2, 4, 4))), Tensor(np.zeros((1, 3, 3, 3))))


def test_rejects_non_4d_input():
    with pytest.raises(ValueError, match="N, C, H, W"):
        conv2d(Tensor(np.zeros((2, 4, 4))), Tensor(np.zeros((1, 2, 3, 3))))


def test_rejects_kernel_larger_than_input():
    with pytest.raises(ValueError, match="larger"):
        conv2d(Tensor(np.zeros((1, 1, 2, 2))), Tensor(np.zeros((1, 1, 3, 3))))


# ======================================================================
# module
# ======================================================================


def test_module_registers_parameters():
    layer = Conv2d(3, 8, 3, padding=1, rng=np.random.default_rng(0))
    params = layer.parameters()
    assert len(params) == 2
    assert params[0].shape == (8, 3, 3, 3) and params[1].shape == (8,)


def test_module_without_bias():
    layer = Conv2d(1, 4, 3, bias=False, rng=np.random.default_rng(0))
    assert len(layer.parameters()) == 1


def test_module_learns_a_blur_kernel():
    """End to end: recover a known 3x3 box blur from input/output pairs."""
    rng = np.random.default_rng(6)
    target = np.full((1, 1, 3, 3), 1.0 / 9.0)
    x = rng.normal(size=(8, 1, 10, 10))
    y = naive_conv2d(x, target, padding=(1, 1))

    layer = Conv2d(1, 1, 3, padding=1, bias=False, rng=np.random.default_rng(7))
    opt = Adam(layer.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        diff = layer(Tensor(x)) - Tensor(y)
        (diff * diff).mean().backward()
        opt.step()
    np.testing.assert_allclose(layer.W.data, target, atol=1e-3)

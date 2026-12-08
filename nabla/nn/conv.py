r"""Phase 20 -- ``Conv2d``: a layer that knows pixels have neighbours.

A ``Linear`` layer treats a 28x28 image as 784 unrelated numbers. Move the
digit one pixel to the right and, as far as the weights are concerned, it is a
different input. A convolution fixes that by sliding *one small* weight kernel
over every position, so the same feature detector is reused everywhere.

Why this is still just a matmul
-------------------------------
The trick that makes convolution fast is **im2col**: cut every
``kh x kw`` window out of the (padded) input and lay them out as the rows of a
matrix. The convolution is then

.. math::
    \underbrace{Y}_{(N H_o W_o) \times C_{out}}
    = \underbrace{\text{cols}}_{(N H_o W_o) \times (C_{in} k_h k_w)}
      \;\underbrace{W^{\top}}_{(C_{in} k_h k_w) \times C_{out}}
      + \mathbf{b}

which is exactly the ``Linear`` layer from ``tensor_mlp.py`` applied to every
window at once. So the backward rules are the matmul rules from ``tensor.py``:

.. math::
    \bar W = \bar Y^{\top}\,\text{cols}, \qquad
    \bar{\text{cols}} = \bar Y\, W, \qquad
    \bar{\mathbf b} = \textstyle\sum \bar Y

The only genuinely new step is undoing im2col (**col2im**). Every input pixel
was copied into up to ``kh * kw`` different windows, and section 10 of the
theory doc says a value used *k* times collects *k* gradient contributions --
so col2im must **scatter-add** each window's gradient back onto the pixels it
was cut from. That ``+=`` is the whole of convolution's backward pass, and it
is the same accumulation rule as everywhere else in the engine.

The whole op is **one** graph node, for the same reason ``Linear`` is: the
graph stays small enough that Python is never the bottleneck.

Layout is PyTorch's: activations are ``(N, C, H, W)`` and kernels are
``(C_out, C_in, kh, kw)``, so weights can be compared against ``torch`` in
``benchmarks/`` without transposing anything.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..core.tensor import Tensor
from .module import Module
from .tensor_mlp import TensorParameter

__all__ = ["conv2d", "Conv2d"]


def _pair(v: int | tuple[int, int]) -> tuple[int, int]:
    return (v, v) if isinstance(v, int) else (int(v[0]), int(v[1]))


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
) -> Tensor:
    r"""2-D cross-correlation (what every framework calls "convolution").

    Parameters
    ----------
    x
        Input of shape ``(N, C_in, H, W)``.
    weight
        Kernels of shape ``(C_out, C_in, kh, kw)``.
    bias
        Optional, shape ``(C_out,)``.
    stride, padding
        Ints or ``(h, w)`` pairs. Padding is zeros.

    Returns
    -------
    Tensor
        Shape ``(N, C_out, H_out, W_out)`` with
        :math:`H_{out} = \lfloor (H + 2p_h - k_h)/s_h \rfloor + 1`.

    Examples
    --------
    >>> x = Tensor(np.ones((1, 1, 3, 3)))
    >>> w = Tensor(np.ones((1, 1, 2, 2)))
    >>> conv2d(x, w).data[0, 0].tolist()      # each 2x2 window sums to 4
    [[4.0, 4.0], [4.0, 4.0]]
    """
    if x.ndim != 4:
        raise ValueError(f"conv2d expects (N, C, H, W) input, got shape {x.shape}")
    if weight.ndim != 4:
        raise ValueError(
            f"conv2d expects (C_out, C_in, kh, kw) weight, got shape {weight.shape}"
        )
    n, c_in, h, w = x.shape
    c_out, c_w, kh, kw = weight.shape
    if c_in != c_w:
        raise ValueError(
            f"input has {c_in} channels but weight expects {c_w} "
            f"(weight shape {weight.shape})"
        )
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    if sh < 1 or sw < 1:
        raise ValueError(f"stride must be >= 1, got {(sh, sw)}")
    if ph < 0 or pw < 0:
        raise ValueError(f"padding must be >= 0, got {(ph, pw)}")

    hp, wp = h + 2 * ph, w + 2 * pw
    if hp < kh or wp < kw:
        raise ValueError(
            f"kernel {(kh, kw)} is larger than the padded input {(hp, wp)}"
        )
    h_out = (hp - kh) // sh + 1
    w_out = (wp - kw) // sw + 1

    # ---- im2col -------------------------------------------------------
    xp = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    # (N, C, Hp-kh+1, Wp-kw+1, kh, kw) -- a strided *view*, no copy yet
    windows = sliding_window_view(xp, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]
    # rows = one window each; this reshape is where the copy happens
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, -1)
    w_mat = weight.data.reshape(c_out, -1)  # (C_out, C_in*kh*kw)

    out_mat = cols @ w_mat.T
    if bias is not None:
        out_mat = out_mat + bias.data
    out_data = out_mat.reshape(n, h_out, w_out, c_out).transpose(0, 3, 1, 2)

    parents = (x, weight) if bias is None else (x, weight, bias)
    out = Tensor(np.ascontiguousarray(out_data), parents, "conv2d")

    def _backward(grad: np.ndarray) -> None:
        # (N, C_out, Ho, Wo) -> (N*Ho*Wo, C_out): the same row order as cols
        g = grad.transpose(0, 2, 3, 1).reshape(-1, c_out)

        # matmul rules, exactly as in Tensor.__matmul__
        weight.grad = weight.grad + (g.T @ cols).reshape(weight.shape)
        if bias is not None:
            bias.grad = bias.grad + g.sum(axis=0)

        # ---- col2im: scatter-add every window's gradient home ----------
        # One contiguous transpose up front, so each of the kh*kw slices read
        # in the loop below is a dense block rather than a stride-kh*kw gather.
        # (Measured ~2x faster on a 32-channel layer than slicing in place.)
        dcols = np.ascontiguousarray(
            (g @ w_mat).reshape(n, h_out, w_out, c_in, kh, kw).transpose(4, 5, 0, 3, 1, 2)
        )
        dxp = np.zeros((n, c_in, hp, wp))
        for i in range(kh):
            for j in range(kw):
                # every output position (r, c) read input (r*sh + i, c*sw + j)
                dxp[:, :, i : i + sh * h_out : sh, j : j + sw * w_out : sw] += dcols[i, j]
        x.grad = x.grad + dxp[:, :, ph : ph + h, pw : pw + w]

    out._backward = _backward
    return out


class Conv2d(Module):
    r"""A learnable 2-D convolution layer.

    .. math:: Y = \sigma(W \star X + \mathbf b)

    Initialisation follows the same rule as ``Linear``: He for ReLU,
    Xavier for tanh/sigmoid, LeCun otherwise -- with
    :math:`\text{fan}_{in} = C_{in} k_h k_w`, because that is how many inputs
    each output actually sums over.

    Examples
    --------
    >>> layer = Conv2d(1, 8, 3, padding=1, activation='relu',
    ...                rng=np.random.default_rng(0))
    >>> layer(Tensor(np.zeros((2, 1, 16, 16)))).shape
    (2, 8, 16, 16)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        *,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        bias: bool = True,
        activation: str = "linear",
        rng: np.random.Generator | None = None,
        label: str = "",
    ) -> None:
        super().__init__()
        rng = rng or np.random.default_rng()
        kh, kw = _pair(kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kh, kw)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.activation_name = activation

        fan_in = in_channels * kh * kw
        fan_out = out_channels * kh * kw
        shape = (out_channels, in_channels, kh, kw)
        if activation in ("relu", "leaky_relu"):
            data = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)
        elif activation in ("tanh", "sigmoid"):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            data = rng.uniform(-limit, limit, size=shape)
        else:
            data = rng.normal(0.0, np.sqrt(1.0 / fan_in), size=shape)

        self.W = TensorParameter(data, label=f"{label}W")
        self.b = (
            TensorParameter(np.zeros(out_channels), label=f"{label}b") if bias else None
        )

    def forward(self, x: Tensor) -> Tensor:
        """``(N, C_in, H, W) -> (N, C_out, H_out, W_out)``, activation applied."""
        z = conv2d(x, self.W, self.b, stride=self.stride, padding=self.padding)
        name = self.activation_name
        if name in ("linear", "none", "identity"):
            return z
        if name == "relu":
            return z.relu()
        if name == "tanh":
            return z.tanh()
        if name == "sigmoid":
            return z.sigmoid()
        if name == "leaky_relu":
            return z.relu() - 0.01 * (-z).relu()
        raise ValueError(f"unknown activation {name!r}")

    def __repr__(self) -> str:
        kh, kw = self.kernel_size
        return (
            f"Conv2d({self.in_channels} → {self.out_channels}, {kh}x{kw}, "
            f"stride={self.stride}, padding={self.padding}, "
            f"{self.activation_name}, {self.num_parameters():,} params)"
        )

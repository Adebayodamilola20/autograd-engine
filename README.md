<div align="center">

# ∇ nabla

**An automatic differentiation engine built from scratch, and a neural network trained with it to 98.41% on MNIST.**

No PyTorch. No TensorFlow. No JAX. The computational graph, the backward pass,
the neural network, the optimisers and the training loop are all implemented
here, from the mathematics up.

[![tests](https://github.com/Adebayodamilola20/autograd-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/Adebayodamilola20/autograd-engine/actions/workflows/tests.yml)
[![MNIST](https://img.shields.io/badge/MNIST-98.41%25-22c55e)](docs/14-mnist.md)
[![gradient checks](https://img.shields.io/badge/gradient%20checks-183-4c72b0)](docs/06-gradient-checking.md)
[![python](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.13-4c72b0)](https://github.com/Adebayodamilola20/autograd-engine/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

---

```python
from nabla import Value

a = Value(2.0, label='a')
b = Value(3.0, label='b')
d = a * b + a

d.backward()

a.grad    # 4.0   =  b + 1
b.grad    # 2.0   =  a
```

Three lines of arithmetic build a graph. `backward()` walks it in reverse
topological order, multiplying local derivatives, and every leaf ends up holding
its partial derivative of the output.

Scale that to 109,386 parameters and you have a network that reads handwriting.

![The computational graph for L = tanh(x·w + b), with values and gradients](docs/images/neuron-graph.png)

*Every node stores its value, its gradient, and how it was computed. This is what
`.backward()` actually operates on.*

---

## Why I built this

I could train models. I could not have told you what `loss.backward()` did.

That gap bothered me, so I closed it the only way that reliably works: build the
thing. The rule for the whole project was that **anything I could not derive, I
could not implement**: every backward rule in this repository is derived in the
docs before it appears in the code, and then checked numerically against finite
differences.

The result is a working autodiff engine, and the ability to explain every step
between "here is an image" and "here is a trained classifier".

## Results

| | |
|---|---|
| **MNIST test accuracy** | **98.41%** (9,841 / 10,000 unseen digits), `configs/mnist_v2.json` |
| Architecture | 784 → 256 → 128 → 10, ReLU, cosine schedule |
| Parameters | 235,146 |
| Training time | 28 of 30 epochs (early stopped) |
| Baseline | 97.63% with `configs/mnist.json` (109,386 params, constant lr) |
| Tests | 999, including 183 finite-difference gradient checks |
| Reproducible | seed 0, identical result every run |

<div align="center">

![MNIST training curves](docs/images/mnist-training-curves.png)

</div>

**The mistakes are the interesting part:**

```
4 misread as 9:   25 times      3 misread as 9:   11 times
2 misread as 7:   10 times      5 misread as 3:    8 times
```

These are not random. 4/9 differ only by whether the top closes; 7/2 share a
horizontal stroke; 3/5 share an open right side. The model is failing on
**genuinely ambiguous pairs**: the signature of something that learned about
shape rather than memorising. A uniformly scattered confusion matrix would be far
more worrying.

## Try it

<div align="center">

![The interactive demo, recognising a hand-drawn 4](docs/images/web-demo.png)

</div>

```bash
python examples/train_mnist.py     # train it, 16 seconds
python web/server.py               # then draw a digit at http://127.0.0.1:8000
```

The demo shows the prediction, the full class distribution, and **live per-layer
activations**, including the ~50% of hidden units that go silent on any given
digit. That is ReLU, made visible.

Or train a language model on your own text and make it write:

```bash
nabla train-lm yourbook.txt --steps 3000 --save model.json
nabla generate model.json --prompt "Once upon a "
```

Same architecture as GPT: multi-head causal self-attention, LayerNorm, GELU,
residual connections, weight tying.

An 810k-parameter model, trained on tinyshakespeare for 4,000 steps in **8.8
minutes on a laptop CPU**, taken from validation loss 4.25 (chance) to 1.71,
perplexity 65 to 5.5:

```
QUEEN:
Goland thee, to so atter moniners of this sous
the perform, to the worthy hands distress
Till not be than their fight, worse of sell membere,
As charge me:--lo marry become the love.

SAMPSON:
My lord,
Lord is thy crief, my brother never r
```

Nobody will mistake that for Shakespeare. But nothing told it about speaker
names, colons, blank lines between speeches, or verse line lengths: it learned
all of it, character by character, from the gradient rule in
[`value.py`](nabla/core/value.py). See [the honest limits](#honest-limits) for
what this does and does not buy you.

---

## What automatic differentiation is

Three ways to get a derivative:

| approach | how | problem |
|---|---|---|
| **Symbolic** | manipulate the formula (like Mathematica) | expression swell: the derivative can be exponentially larger than the function |
| **Numerical** | $\frac{f(x+h)-f(x-h)}{2h}$ | approximate, and needs **2 evaluations per parameter**: 218,772 for our network |
| **Automatic** | apply the chain rule to the *execution trace* | exact to machine precision, **one** backward pass for all parameters |

Automatic differentiation is neither of the first two. It exploits the fact that
every program, however complicated, is a composition of elementary operations
whose derivatives we know. Record what actually ran, then apply the chain rule to
that record.

**Reverse mode** works backwards from the output. That direction matters
enormously: a loss function has **many inputs and one output**, and reverse mode
computes one *row* of the Jacobian per sweep. For a scalar output there is only
one row, so a single sweep gives all 109,386 partial derivatives.

Forward mode would need 109,386 sweeps. This asymmetry, the **cheap gradient
principle**, is why deep learning is computationally possible at all.

## How backpropagation works

The entire algorithm:

```python
def backward(self):
    order = topological_sort(self)      # 1. parents before children

    for node in order:                  # 2. clear intermediates
        if node._prev:
            node.reset_grad()

    self.grad += 1.0                    # 3. ∂L/∂L = 1

    for node in reversed(order):        # 4. walk consumers-first
        node._backward()                # 5. each applies its local rule
```

Six lines. Everything else in this repository is built on them.

Two guarantees make it correct on any graph:

- **Reverse topological order** ensures a node's gradient is *complete* before it
  is used.
- **Accumulation** (`+=`, never `=`) ensures it *collected everything*: when a
  value is used on several paths, the multivariable chain rule says those
  contributions sum.

That second one is the classic bug, and it is invisible on any expression where
each variable appears exactly once.

**Worked example.** For `L = (x·y + b)²` at `x=2, y=3, b=1`:

| node | rule | result |
|---|---|---|
| `L` | `pow`: ∂L/∂s = 2s | `s.grad = 14` |
| `s` | `add` passes through | `p.grad = 14`, `b.grad = 14` |
| `p` | `mul` swaps operands | `x.grad = 42`, `y.grad = 28` |

Analytically: ∂L/∂x = 2(xy+b)·y = 42 ✓, ∂L/∂y = 2(xy+b)·x = 28 ✓.

## What's implemented

**The engine**: `Value` with `+ - * / ** neg exp log tanh sigmoid relu`, every
derivative derived and gradient-checked. Iterative topological sort (recursion
overflows at our depth of 1,000). Full `backward()` with correct accumulation.

**Verification**: finite-difference gradient checking with central differences,
183 checks covering every operator, activation, loss and full-network parameter
gradient.

**Visualisation**: SVG renderer with **zero dependencies** (a from-scratch
project should not require Graphviz to draw its own graphs), plus a DOT exporter
when Graphviz is available.

**Neural networks**: `Module`, `Parameter`, `Neuron`, `Layer`, `MLP`, with
He/Xavier/LeCun initialisation selected automatically from the activation.

**Losses**: MSE, MAE, and softmax cross-entropy with **log-sum-exp
stabilisation**, so overflow is impossible by construction rather than merely
unlikely.

**Optimisers**: SGD, momentum, Adam with bias correction, AdamW, gradient
clipping.

**Training**: epochs, batching, stratified validation split, metrics,
checkpointing (model *and* optimiser state), early stopping, LR schedules.

**A tensor engine**: the same reverse-mode algorithm where a node is an array
instead of a float. Broadcasting, reductions, matmul, reshape, transpose, and
`Conv2d` (im2col, one graph node, gradient-checked).

**A transformer**: `Embedding`, `LayerNorm`, `GELU`, multi-head causal
self-attention, and a full GPT, with byte-level BPE and character tokenizers.
Every layer is gradient-checked against finite differences, including the whole
model end to end.

This needed **no new backward rules**. A transformer turns out to be an
arrangement of matrix multiplies, softmax and addition that the engine already
differentiated: embedding lookup is `weight[ids]`, whose backward is the
scatter-add `__getitem__` already performed, and attention is two batched
matmuls that differentiate with the same code as a 2-D one. Which is the whole
argument of this repository, stated in one file.

**Spiking networks**: LIF neurons, three surrogate gradients, and
backpropagation through time. The one place a backward pass is deliberately
*not* the derivative of its forward pass, because the forward pass is a step
function whose true derivative is zero everywhere. Includes an A/B against the
dense network that the spiking arm lost: see below.

## Why frameworks are built around tensors

This turned out to be the most interesting result in the project.

| engine | forward + backward, per sample | vs the next |
|---|---|---|
| our scalar `Value` engine | 1.68 s | n/a |
| our tensor engine | 6.6 µs | **~254,000× faster** |
| PyTorch | 4.7 µs | 1.4× faster |

Read that twice. The step from **our scalar engine to our tensor engine** is
~254,000×. The step from our tensor engine to **PyTorch** (thousands of
contributors, hand-tuned kernels, a C++ core) is about 1.4×.

The cause is granularity. One MNIST sample on the scalar engine builds a graph
of **328,804 nodes**. The tensor engine computes the same gradients for a batch
of 64 in **33 nodes**.

So the answer to *"why are frameworks built around tensors?"* is not that tensors
are mathematically necessary: our scalar engine computes identical gradients.
It is that **the unit of work has to be big enough that per-operation interpreter
overhead stops mattering.**

### Measured against PyTorch

Same architecture, same parameter count (verified equal), same batch size, same
optimiser, **float64 and single-threaded on both sides**: the comparison least
flattering to us.

| operation | nabla | PyTorch | PyTorch faster by |
|---|---|---|---|
| forward (batch of 64) | 118 µs | 91 µs | 1.3× |
| forward + backward | 424 µs | 302 µs | 1.4× |
| full training step | 882 µs | 609 µs | 1.4× |
| **one MNIST epoch** | 161 ms | 89 ms | **1.8×** |
| inference over test set | 4.6 ms | 2.1 ms | 2.2× |

*Measured on one machine; `python benchmarks/compare.py` regenerates this table
and [docs/18-performance.md](docs/18-performance.md) from scratch. Run-to-run
variation is a few tenths on the ratios.*

Accuracy after one epoch: **91.5% (ours) vs 89.8% (PyTorch)**: close enough to
confirm both are solving the same problem, which is what makes the timings mean
anything.

**Why PyTorch is faster:** no Python object per graph node; fused kernels
(`F.cross_entropy` computes `p − y` in one pass without materialising the one-hot
matrix); its own allocator and buffer reuse; C++ dispatch instead of Python
method lookup; and, at larger scale, multi-threading, `torch.compile`, mixed
precision and CUDA.

**And what NumPy already does for us:** both libraries hand a `(64,784) @
(784,128)` matmul to a tuned BLAS kernel that blocks for cache and issues SIMD
FMAs. That kernel is where nearly all the floating-point work happens. It is why
the gap is a handful of times rather than a thousand.

## The bug worth telling you about

Phase 17's benchmark table contained a contradiction: a **single training step**
was 1.4× slower than PyTorch, but a **whole epoch**, nothing but a sequence of
steps, was 4.5× slower. 157 steps at 837 µs should be 131 ms; it took 510 ms.

`cProfile` named it instantly. The two most expensive entries in the entire epoch
were `numpy.asarray` and `ndarray.tolist`: **type conversions, ranked above
every piece of real arithmetic.** The `DataLoader` was converting each batch to
Python lists and the model was converting them straight back:

```
ndarray --tolist()--> 50,176 Python floats --asarray()--> ndarray
```

Every batch, every epoch. **39% of training was spent converting data between
two representations of the same numbers.**

It was correct for the engine it was written for (the scalar engine genuinely
wants Python floats), and nobody revisited it when the tensor engine arrived.
That is the most common shape of a real performance bug: not a stupid mistake,
but a reasonable decision that outlived its context.

Fixed: **MNIST training 56.2 s → 16.3 s, with bit-identical output.** Still
97.63%, same epochs, same seed. And `nabla/data/` had *zero tests* before this,
which is exactly why the bug lived there.

Full write-up: [docs/19-optimisation.md](docs/19-optimisation.md).

## Experiments

Five sweeps, three seeds each, ~160 seconds total
([docs/20-experiments.md](docs/20-experiments.md)). Several contradicted the folk
wisdom:

- **Tuned SGD matched Adam**: 94.77% vs 94.60%, overlapping error bars. Adam's
  product is *robustness to a hyperparameter you cannot compute in advance*
  (usable across two orders of magnitude of lr, where SGD managed one), not a
  better optimum.
- **"Large batches hurt accuracy" is really "few updates hurt accuracy."** Batch
  512 at fixed lr scored 91.95%; scale the lr by 8 and it recovers to 94.55%,
  level with batch 64, at twice the speed. Batch 512 gets 13 updates per epoch
  against batch 8's 850.
- **Nothing ever produced a NaN**, including SGD at lr=1000 with a first-epoch
  loss around **1e57**. That is log-sum-exp making overflow impossible by
  construction. The model was destroyed; the arithmetic was fine. Those are
  different failures.
- **Depth past 3 layers bought nothing**, and the 6-layer network scored *below*
  the 3-layer one with *more* parameters: an optimisation failure, not a
  representational one.
- **Linear activations still reach 89.92%.** The 4.7-point gap to ReLU is the
  entire contribution of a function with no parameters, and it is a quiet
  failure, with a perfectly smooth loss curve.

And the meta-lesson: **report variance or report nothing.** Some configurations
vary by over 15 percentage points across seeds.

## Getting started

```bash
git clone https://github.com/Adebayodamilola20/autograd-engine.git && cd autograd-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt         # exact, pinned versions
pip install -e . --no-deps               # nabla itself, editable
# or, with uv:  uv sync --extra dev --extra viz   (installs exactly uv.lock)

python -m pytest                         # the full suite, should be all green
python examples/train_mnist.py           # downloads MNIST, trains, ~16 s
```

Python 3.10+. The engine itself needs only NumPy; matplotlib is for plots and
PyTorch is needed *only* for the benchmark comparison (`pip install -e ".[bench]"`).

`uv.lock` pins every package, including transitive ones, for Python 3.10 to
3.13 on every platform, and CI installs exactly that (`uv sync --locked`).
`requirements.txt` is the same pins exported for pip. After changing
dependencies in `pyproject.toml`, run

```bash
uv lock
uv export --frozen --extra dev --extra viz --no-hashes --no-emit-project -o requirements.txt
```

CI fails if either file is out of date.

### Reproducing the results

The headline numbers come from config files, and every training run writes a
record of exactly what ran:

```bash
python examples/train_mnist.py --config configs/mnist_v2.json                   # 98.41%
python examples/train_mnist.py --config configs/mnist.json                      # 97.63%, the baseline
python examples/train_language_model.py --config configs/tinyshakespeare.json   # needs data/raw/tinyshakespeare.txt
```

Each run saves `runs/<name>_<timestamp>.json` with the full config, its hash,
the git commit, Python/NumPy versions and the final metrics.
[`runs/reference/mnist.json`](runs/reference/mnist.json) is the record of the
97.63% run; same config hash plus same commit means the same experiment.
[`runs/reference/mnist_v2.json`](runs/reference/mnist_v2.json) is the record
of the 98.41% run. Command-line flags still override anything in a config, and
`--lr-schedule {cosine,step,exponential,warmup}` switches the learning-rate
schedule without editing the file. CI runs
`configs/mnist_ci.json` on every push and fails if the recorded test accuracy
drops below 94% (`python -m nabla.training.runs check ...`); the record is
kept as a build artifact.

### Everything you can run

```bash
python examples/basic_autograd.py         # the engine, explained by example
python examples/backprop_step_by_step.py  # one backward pass, narrated
python examples/gradient_check.py         # every rule vs finite differences
python examples/train_xor.py              # the smallest real network
python examples/train_mnist.py            # 97.63%
python examples/train_language_model.py   # a GPT that writes text

python -m pytest                          # 999 tests
python benchmarks/compare.py              # vs PyTorch, regenerates docs/18
python benchmarks/profile_training.py     # where the time goes
python experiments/run_all.py             # the five sweeps
python experiments/exp_spiking_ab.py      # spiking vs dense, the A/B above
python web/server.py                      # the interactive demo
```

## Repository layout

```
nabla/
  core/        value.py  graph.py  tensor.py  gradcheck.py
  nn/          module  parameter  neuron  layer  mlp  activations  init  tensor_mlp  conv
  losses/      mse  cross_entropy  tensor_losses
  optim/       optimizer  sgd  adam
  data/        dataset  mnist
  training/    trainer  metrics  checkpoint
  visualization/  graph_svg  graph_dot  plots

tests/         999 tests across 21 files
examples/      runnable, narrated demonstrations
benchmarks/    vs PyTorch, and the profiler
experiments/   the Phase 22 sweeps
web/           the interactive demo (stdlib server + vanilla JS)
deblur/        uncertainty-aware image deblurring built on the engine (see deblur/README.md)
docs/          21 chapters, ~4,400 lines
```

## Documentation

Start at **[docs/README.md](docs/README.md)**. The chapters build in order, from
what a derivative is to why PyTorch exists.

Highlights: [what AD actually
is](docs/01-what-is-automatic-differentiation.md) ·
[every operator derived](docs/03-operators.md) ·
[backpropagation](docs/05-backpropagation.md) ·
[gradient checking](docs/06-gradient-checking.md) ·
[losses and numerical stability](docs/10-losses.md) ·
[scalars → tensors](docs/15-tensors.md) ·
[vs PyTorch](docs/18-performance.md) ·
[a transformer, with no new autodiff](docs/22-transformer.md) ·
[spiking networks, and an A/B I lost](docs/23-spiking.md) ·
[what I learned](docs/21-conclusions.md)

## What I learned

**Backpropagation is smaller than its reputation.** Six lines. It is the chain
rule applied in reverse topological order, with accumulation. A neural network is
not a special case: it is a large expression.

**The dangerous bugs are the ones that pass tests.** Our gradient-accumulation
bug survived because the test used `L = x*x`, which has no intermediate node to
contaminate. Add one node and it produced 18 where 12 was correct. A test that
exercises the minimum structure often cannot see the bug.

**Verify against something that shares no reasoning.** A unit test written by the
person who derived the formula is circular. Finite differences share no code and
no reasoning with the analytic rules, which is why 183 of them are the
foundation everything else rests on.

**Measure before optimising, and trust contradictions.** One number in isolation
is nearly useless. Two numbers that cannot both be true is a map to the bug.

**Granularity beat every other optimisation available**, by five orders of
magnitude.

## An A/B test I lost

Spiking neural networks are argued for on energy: activations are binary, so a
synapse whose input did not spike does no work, and one whose input did needs
an add rather than a multiply-accumulate. The claimed trade is some accuracy
for much less energy.

I tested it. One starting point, two arms, identical split, identical 101,770
parameters, identical optimiser, three frozen seeds, held-out test set touched
once:

| arm | test accuracy | spikes/image | simulated energy |
|---|---|---|---|
| dense | **97.69% ± 0.12%** | n/a | **467.5 nJ** |
| spiking | 97.29% ± 0.11% | 1,423 | 489.1 nJ |

Paired difference **-0.40% ± 0.22%**, negative on all three seeds. It lost the
accuracy, as expected. **It also lost on energy, at 1.05x, which was not
expected**, and that is the more interesting half.

The itemised budget says why:

| term | energy |
|---|---|
| static input layer (MACs) | **461.6 nJ** |
| spike-driven synapses | 13.1 nJ |
| membrane updates | 14.7 nJ |

The spike-driven part is genuinely 36x cheaper than the dense equivalent. It
does not matter, because it is 3% of the budget. Injecting a static image as
analog current makes the first layer a full dense layer of real multiplies, and
on this architecture that single term is 99% of the dense network's entire
cost. Membrane updates, charged every timestep even to a silent network, exceed
the whole spike-driven saving on their own.

Sweeping the simulation length made it sharper. From T=5 to T=50, accuracy
moves 0.06% while energy climbs 11%: **the extra timesteps buy nothing at
all.** With a static image every timestep sees identical input, so there is no
temporal structure for the leak to integrate, and the mechanism that
distinguishes a spiking neuron from a step function is dead weight on this
task.

The gap also survives tuning the spiking arm's learning rate separately, so it
is not an artefact of the matched setting.

This does not show spiking networks are a bad idea. It shows that static images
in a shallow network is close to the least favourable setting they could be
tested in, and that the energy argument does not survive honest accounting of
the input layer and the membrane updates. [The full
chapter](docs/23-spiking.md) states what would change the answer.

## Honest limits

The transformer is architecturally the same thing GPT is. It is not the same
size, and no amount of architectural fidelity substitutes for scale.

Measured on this machine, one training step of the shipped `GPT` class:

| d_model | layers | context | batch | parameters | s/step | tokens/s |
|---|---|---|---|---|---|---|
| 64 | 2 | 32 | 8 | 106,304 | 0.017 | 15,332 |
| 96 | 3 | 48 | 12 | 346,560 | 0.085 | 6,795 |
| 128 | 4 | 64 | 8 | 809,856 | 0.152 | 3,370 |
| 128 | 4 | 64 | 16 | 809,856 | 0.427 | 2,399 |
| 192 | 4 | 64 | 16 | 1,804,608 | 0.821 | 1,247 |

So the practical ceiling is **one to two million parameters**, and a real
training run is minutes to hours rather than days. That is enough to learn the
structure of English: real words, local grammar, punctuation, the shape of
dialogue. It is nowhere near enough for conversation, reasoning, or factual
recall, which need parameter counts three to five orders of magnitude larger
and hardware to match.

The gap is not a missing feature. It is CPU NumPy against a datacentre:

- **no GPU.** The scalar engine is Python objects, where the bottleneck is the
  interpreter and a GPU cannot help. The tensor engine is NumPy, which is
  CPU-only. Reaching a GPU means swapping the NumPy backend for CuPy or JAX, or
  adding a device abstraction over the tensor ops: a real project, not a flag.
- **no kernel fusion, no mixed precision, no distributed training.**
- **attention is quadratic in context length,** with none of the tricks
  (FlashAttention and friends) that make long contexts affordable.

If you need a large model, use PyTorch. What this offers instead is that every
gradient in the thing is readable Python, and independently verified against
finite differences.

## Future work

A convolutional MNIST model (`Conv2d` now exists, and is already used by
[`deblur/`](deblur/README.md); 99.5% needs the translation equivariance our MLP
has to learn separately for every position) · batch norm,
whose backward rule is genuinely tricky · a fuller Tensor API · forward mode, to
make the duality concrete · second derivatives, by making `backward()` itself
differentiable · a GPU backend.

One optimisation was measured and **deliberately declined**: lazy gradient
allocation, worth ~4%, would need `None`-handling threaded through all ~30
backward closures, and those closures are the educational point of the
repository. It is recorded in [docs/19](docs/19-optimisation.md#6-the-second-fix-and-one-we-declined)
so it does not have to be re-derived.

---

<div align="center">

**Built to understand what happens when you call `.backward()`.**

*Conceptual debt to Andrej Karpathy's micrograd, which showed a scalar autodiff
engine could be small enough to read. The design, code, tensor engine,
benchmarks and experiments here are my own.*

</div>

<div align="center">

<img src="./assets/adancfgd-banner.svg" width="100%" alt="AdaNCFGD — Adaptive fractional-gradient descent for PyTorch" />

<br/>

[![PyPI](https://img.shields.io/pypi/v/adancfgd?style=flat-square&color=147D78)](https://pypi.org/project/adancfgd/)
[![PyTorch](https://img.shields.io/badge/PyTorch-optimizers-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)](./LICENSE)

**Fractional gradient descent meets adaptive optimization.**

[Quick start](#quick-start) · [Method](#method) · [Experiments](#experiments) · [API](#api-reference) · [Citation](#citation)

</div>

## Overview

AdaNCFGD is a PyTorch research package that combines fractional-gradient updates with adaptive learning rates. It provides two history-aware optimizers for ordinary neural networks and an accompanying spiking neural network (SNN) research framework.

| Optimizer | Full name | Parameter history |
| :--- | :--- | :--- |
| **AdaFGD** | Adaptive Fractional Gradient Descent | One previous state |
| **AdaNCFGD** | Adaptive Non-Causal Fractional Gradient Descent | Two previous states, with trajectory-dependent mode selection |

Both optimizers retain the standard PyTorch training interface and build on `torch.optim.SGD`.

## Quick start

### Installation

**Option 1 — From source (recommended)**

Install the current repository version, especially for research and development. The version published on PyPI may lag behind the source.

```bash
git clone https://github.com/HunLuanZhiZhu/AdaNCFGD.git
cd AdaNCFGD
python -m pip install .
```

For an editable installation, replace the last command with `python -m pip install -e .`.

**Option 2 — From PyPI**

Install the published release without cloning the repository:

```bash
python -m pip install adancfgd
```

### Usage

Use AdaNCFGD in a standard PyTorch training loop:

```python
import torch
from torch import nn
from adancfgd import AdaFGD, AdaNCFGD

torch.manual_seed(42)
model = nn.Linear(10, 1)
optimizer = AdaNCFGD(model.parameters(), lr=1e-3, alpha=1.2)
# Alternatively:
# optimizer = AdaFGD(model.parameters(), lr=1e-3, alpha=1.2)

x = torch.randn(32, 10)
y = x.sum(dim=1, keepdim=True)
criterion = nn.MSELoss()

for _ in range(100):
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
```

Here, `alpha` controls the fractional order, and `lr` sets the base learning rate. The values above illustrate the API rather than a tuned training configuration.

<details>
<summary><b>Environment requirements</b></summary>

The package metadata declares Python ≥ 3.6, PyTorch ≥ 1.7.0 and NumPy. Actual support for newer SGD options depends on the installed PyTorch version. The separate MNIST training script uses `torch.compile` and requires a PyTorch version that provides it.

</details>

## Method

The two optimizers construct a fractional contribution from gradient and positional information, then rescale it using adaptive gradient statistics.

<div align="center">

<table>
<tr>
<td width="50%" valign="top">

**Fractional component**

Parameter displacements and the order α determine the fractional weighting of gradients.

</td>
<td width="50%" valign="top">

**Adaptive component**

Bias-corrected running statistics of gradient signs and squared gradients rescale the update.

</td>
</tr>
</table>

</div>

### 1. Fractional weights

Let $\theta_k$ denote a scalar parameter coordinate at iteration $k$, and let $g_k$ denote its ordinary gradient evaluated at the current parameters. All operations below are applied element-wise. Define

$$
\begin{aligned}
d_1 &= \theta_k-\theta_{k-1},\\
d_2 &= \theta_k-\theta_{k-2},\\
d_{12} &= \theta_{k-1}-\theta_{k-2},\\
w_j &= \frac{(|d_j|+\varepsilon)^{1-\alpha}}{\Gamma(2-\alpha)},
\qquad j\in\{1,2\}.
\end{aligned}
$$

Here, $0<\alpha<2$ is the fractional order and $\varepsilon>0$ is the displacement stability constant.

### 2. Adaptive learning rate

Both optimizers maintain running statistics of gradient signs and squared gradients:

$$
\begin{aligned}
m_k &= \beta_1m_{k-1}+(1-\beta_1)\mathrm{sign}(g_k),\\
v_k &= \beta_2v_{k-1}+(1-\beta_2)g_k^2,\\
\widehat m_k &= \frac{|m_k|}{1-\beta_1^k},\\
\widehat v_k &= \frac{v_k}{1-\beta_2^k}.
\end{aligned}
$$

AdaFGD initializes these statistics to zero and applies the recurrences from the first iteration. AdaNCFGD uses the initialization described in Section 4 and applies the recurrences from iteration 3 onward.

The adaptive multiplier for the regular iterations is

$$
A_k=\frac{\widehat m_k+\epsilon}{\sqrt{\widehat v_k}+\epsilon}.
$$

$\epsilon$ corresponds to the optimizer argument `eps`, distinct from the displacement constant $\varepsilon$ (`epsilon`). For AMSGrad, the implementation uses the running maximum of the uncorrected second-moment statistic in the numerator of $\widehat v_k$.

### 3. AdaFGD

AdaFGD uses the previous gradient and the one-step displacement:

$$
F_k^{\mathrm{AdaFGD}}=w_1g_{k-1}.
$$

With base learning rate $\mu$, the update is

$$
\boxed{
\theta_{k+1}=\theta_k-\mu A_k
\frac{g_{k-1}(|\theta_k-\theta_{k-1}|+\varepsilon)^{1-\alpha}}
{\Gamma(2-\alpha)}
}
$$

### 4. AdaNCFGD

**Initialization (iterations 1 and 2).** Let the initial gradient be $g_1$. The moment statistics and the initial displacement magnitude are prescribed as

$$
\begin{aligned}
m_2 &= (1-\beta_1^2)\mathrm{sign}(g_1),\\
v_2 &= (1-\beta_2^2)g_1^2,\\
|\Delta\theta_1| &= \left(\frac{\mu}{\Gamma(2-\alpha)}\right)^{1/\alpha}.
\end{aligned}
$$

For both initialization iterations, use the initial gradient rather than the regular adaptive multiplier or mode selection:

$$
\begin{aligned}
A_k &= \frac{1}{|g_1|+\epsilon},\\
F_k^{\mathrm{AdaNCFGD}} &=
\frac{g_1(|\Delta\theta_k|+\varepsilon)^{1-\alpha}}
{\Gamma(2-\alpha)},\qquad k=1,2.
\end{aligned}
$$

For the second iteration, $\Delta\theta_2=\theta_2-\theta_1$. The parameter update is $\theta_{k+1}=\theta_k-\mu A_k F_k^{\mathrm{AdaNCFGD}}$.

**Regular iterations.** From iteration 3 onward, AdaNCFGD updates the moment statistics as in Section 2 and selects one of three fractional update modes using the relative positions of the current and two historical parameters:

$$
F_k^{\mathrm{AdaNCFGD}}=
\begin{cases}
\frac{1}{2}(w_1g_k+w_2g_{k-2}),
& d_1d_2<0,\\
w_1g_{k-1},
& d_1d_{12}>0,\\
w_1g_k,
& \text{otherwise}.
\end{cases}
$$

| Mode | Condition | Gradient information |
| :--- | :--- | :--- |
| **1 · Non-causal** | Current point lies between the two previous points | Current and second-previous gradients |
| **2 · Causal** | Consecutive displacements have the same nonzero sign | Previous gradient |
| **3 · Causal** | Otherwise | Current gradient |

Substituting the fractional weights gives the complete update:

$$
\boxed{
\theta_{k+1}=\theta_k-\mu A_k F_k^{\mathrm{AdaNCFGD}}
}
$$

where

$$
F_k^{\mathrm{AdaNCFGD}}=
\frac{1}{\Gamma(2-\alpha)}
\begin{cases}
\frac{g_k(|d_1|+\varepsilon)^{1-\alpha}
+g_{k-2}(|d_2|+\varepsilon)^{1-\alpha}}{2},
& d_1d_2<0,\\
g_{k-1}(|d_1|+\varepsilon)^{1-\alpha},
& d_1d_{12}>0,\\
g_k(|d_1|+\varepsilon)^{1-\alpha},
& \text{otherwise}.
\end{cases}
$$

Together, the initialization and regular iterations describe the default AdaNCFGD update rule, with no additional SGD momentum, weight decay, maximization or AMSGrad.

See [`adancfgd/adancfgd.py`](./adancfgd/adancfgd.py) for the implementation.

<details>
<summary><b>Implementation details</b></summary>

The constructed surrogate gradient $A_k F_k$ replaces `p.grad` in place before the parent SGD optimizer performs the parameter update. If you need the original gradient for logging or clipping, access it before `optimizer.step()`.

</details>

## Experiments

### Convergence example

<div align="center">
  <img src="./adafgd_vs_adancfgd_convergence.png" width="83%" alt="MSE loss over 100 epochs for AdaFGD and AdaNCFGD on a linear regression problem" />
  <p><sub>Linear regression · MSE loss · 100 epochs · α = 1.6 · base learning rate = 0.5</sub></p>
</div>

This controlled example compares AdaFGD and AdaNCFGD using identical model initialization and a fixed random seed. It illustrates optimizer behavior on a simple problem; it is not a general performance benchmark.

<details>
<summary><b>Loss difference and reproduction command</b></summary>

<div align="center">
  <img src="./adafgd_vs_adancfgd_diff.png" width="72%" alt="Loss difference between AdaFGD and AdaNCFGD" />
  <p><sub>Loss difference: AdaFGD − AdaNCFGD.</sub></p>
</div>

```bash
pip install matplotlib
python -m adancfgd.adancfgd
```

The script generates both figures in the working directory.

</details>

### Spiking neural networks

The repository includes a time-averaged SNN research framework and a local MNIST training pipeline with Bernoulli spike encoding, evaluation, checkpointing and learning-rate scheduling.

| Resource | Description |
| :--- | :--- |
| [`snn.py`](./adancfgd/snn.py) | Spiking layers, normalization and fully connected models |
| [`snn_cnn.py`](./adancfgd/snn_cnn.py) | Convolutional SNN architecture |
| [`train_mnist.py`](./train_mnist.py) | Training and evaluation pipeline |
| [`data/`](./data/) | Local dataset files |

The training function accepts an optimizer factory, so the optimizer can be selected without changing the model architecture. Its default factory uses Adam.

```python
from adancfgd import AdaNCFGD, SNNCNN
from train_mnist import train

def make_optimizer(model):
    return AdaNCFGD(model.parameters(), lr=3.3e-4, alpha=1.2)

# Run from the repository root with MNIST available under data/.
model, history = train(
    SNNCNN(),
    "adancfgd_example",
    optimizer_make=make_optimizer,
    mnist_dir="data/",
)
```

The training example requires `torchvision` and `tqdm` in addition to the package dependencies. Use a unique experiment name to avoid loading an existing checkpoint. The dataset loader does not download MNIST automatically. This is an example configuration, not a claim of reproducing a specific paper result.

## API reference

Both optimizers expose the following main parameters.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `lr` | `0.001` | Base learning rate |
| `alpha` | `1.0` | Fractional order, between 0 and 2 (exclusive) |
| `epsilon` | `1e-4` | Fractional displacement stability constant |
| `betas` | `(0.9, 0.999)` | Running-statistic coefficients |
| `eps` | `1e-8` | Adaptive-factor stability constant |
| `amsgrad` | `False` | AMSGrad-style maximum second moment |
| `momentum` | `0.0` | SGD momentum |
| `weight_decay` | `0.0` | SGD weight decay |
| `nesterov` | `False` | Nesterov momentum |

Additional SGD options include `dampening`, `maximize`, `foreach`, `differentiable` and `fused`, subject to PyTorch compatibility.

<details>
<summary><b>Exported SNN components</b></summary>

| Component | Description |
| :--- | :--- |
| `SNNLinear` / `SNNConv2d` | Spiking linear and convolutional layers |
| `SNNBatchNorm1d` / `SNNBatchNorm2d` | Batch normalization |
| `SNNLinearWithBatchNorm` / `SNNConv2dWithBatchNorm` | Composite layers |
| `SNNDropout` | Dropout for spike representations |
| `SNN` / `SNNCNN` | Fully connected and convolutional models |
| `ForwardFirstBackwardSecond` / `pool_spikes` | Supporting operations |

See the [package exports](./adancfgd/__init__.py) for the complete interface.

</details>

## Repository structure

```text
AdaNCFGD/
├── adancfgd/
│   ├── adancfgd.py     # Fractional-gradient optimizers
│   ├── snn.py          # Spiking layers and models
│   ├── snn_cnn.py      # Convolutional SNN
│   └── __init__.py     # Public package API
├── train_mnist.py      # MNIST training pipeline
├── data/               # Local datasets
├── assets/             # Documentation graphics
├── setup.cfg           # Package metadata
└── LICENSE
```

## Citation

If you use this software in your research, please cite the repository:

```bibtex
@software{adancfgd,
  author  = {HunLuanZhiZhu},
  title   = {AdaNCFGD: Adaptive Fractional Gradient Descent Optimizers},
  url     = {https://github.com/HunLuanZhiZhu/AdaNCFGD},
  version = {0.1.5}
}
```

For experimental comparisons, match the data split, initialization, random seeds, training budget and hyperparameter search across methods.

## License

Released under the [MIT License](./LICENSE).

---

<div align="center">
<sub><a href="https://pypi.org/project/adancfgd/">PyPI</a> · <a href="./adancfgd/adancfgd.py">Source code</a> · <a href="https://github.com/HunLuanZhiZhu/AdaNCFGD/issues">Issues</a></sub>
</div>

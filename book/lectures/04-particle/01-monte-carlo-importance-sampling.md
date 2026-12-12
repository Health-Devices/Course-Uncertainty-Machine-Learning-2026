---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Particle filters: Monte Carlo and importance sampling

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from bookplot import show, slider_figure, gauss_pdf, C
from particle import ess
```

The Kalman filter gives the exact Bayesian filter when the model is linear and the noise is Gaussian. Many engineering problems are neither: a sonar measures only an **angle** to a target, a car's position is constrained to a **road network**, a tracker has to cope with **non-Gaussian** disturbances. Then the prediction and update integrals of the Bayesian filter have no closed form.

A **particle filter** keeps the Bayesian filter and replaces the integrals by **Monte Carlo sampling**. The posterior is represented by a cloud of random samples (particles), each with a weight, and every estimate is computed from that cloud:

$$
\textbf{particle filter} \;=\; \underbrace{\textbf{Bayesian filtering}}_{\text{what to compute}} \;+\; \underbrace{\textbf{Monte Carlo / importance sampling}}_{\text{how to compute it}} .
$$

The same idea appears under several names: *bootstrap filtering*, *the condensation algorithm*, *sequential Monte Carlo (SMC)*, *interacting particle approximations* and *survival of the fittest*.

## Where particle filters come from

| Year | Milestone |
|---|---|
| 1953 | Metropolis et al.: sampling-based computation becomes practical (Metropolis MCMC) |
| 1955 | Rosenbluth and Rosenbluth: an early *sequential* Monte Carlo ("growth") method for molecular chains |
| 1993 | Gordon, Salmond and Smith: the **bootstrap filter** for nonlinear, non-Gaussian state estimation |
| 1996–1998 | Kitagawa (Monte Carlo filter and smoother); Isard and Blake (CONDENSATION for visual tracking); Liu and Chen (the SMC framework) |
| 2002 | Arulampalam et al.: the widely used tutorial on particle filters for tracking |

Particle filters are now used in tracking and navigation, positioning in wireless networks, channel estimation and blind equalization, image segmentation and model selection, and well beyond engineering: biology, chemistry, economics, geosciences, pharmacology and the social sciences.

## Two motivating examples

**Bearings-only tracking.** A passive sonar or an electro-optical sensor measures only the **bearing** (angle) to a target, never its range. The target's position and velocity must be inferred from a sequence of angles. The measurement $y_k=\operatorname{atan2}(s_{y,k}, s_{x,k}) + v_k$ is nonlinear, and the posterior is stretched along the line of sight. This example is worked out in [Bearings-only tracking](04-bearings-only-tracking.md).

**Car positioning with a road map.** A car knows its speed and its turns, and carries an electronic road map, but its initial position is known only to within about 1 km. Particles are first spread evenly over all roads in that area. As the car drives and turns, particles on roads that do not match the observed turns lose weight, and the cloud concentrates on the true location. The posterior is **multimodal** (several candidate roads) until the data rule them out, something a single Gaussian cannot represent.

## Classical Monte Carlo integration

The basic tool is the approximation of an expectation by an average of samples. To estimate

$$
\E_Z[f(\mathbf Z)] = \int f(\mathbf z)\, p(\mathbf z)\, d\mathbf z ,
$$

draw $M$ independent samples $\mathbf z^{(m)} \sim p(\mathbf z)$ and average:

$$
\E_Z[f(\mathbf Z)] \approx \hat f = \frac{1}{M} \sum_{m=1}^{M} f(\mathbf z^{(m)}) .
$$

The estimate is unbiased and its standard error falls like $1/\sqrt M$, **whatever the dimension of $\mathbf z$**. Example: estimate the variance of a zero-mean Gaussian with $\sigma^2 = 4$ using $f(z) = z^2$. Move the slider to change the number of samples.

```{code-cell} ipython3
:tags: [hide-input]
sigma2 = 4.0
draws = np.random.default_rng(2).normal(0, np.sqrt(sigma2), 20000)
x = np.linspace(-8, 8, 400)

def build(M):
    z = draws[:M]
    est = np.mean(z**2)
    traces = [
        go.Histogram(x=z, histnorm="probability density", nbinsx=40, name=f"{M} samples",
                     marker=dict(color="rgba(37,99,235,0.45)")),
        go.Scatter(x=x, y=gauss_pdf(x, 0, sigma2), name="true density p(z)",
                   line=dict(color=C["truth"], width=3)),
    ]
    return traces, f"M = {M}:  Monte Carlo estimate of the variance = {est:.3f}  (true value 4)"

fig = slider_figure([10, 30, 100, 300, 1000, 3000, 20000], build, label="number of samples M", active=2)
fig.update_xaxes(title="z", range=[-8, 8])
fig.update_yaxes(title="density", range=[0, 0.4])
show(fig, height=480)
```

## Importance sampling

Often we cannot sample from $p(\mathbf z)$ directly, and in filtering $p$ is precisely the posterior we are trying to find. **Importance sampling** draws from an easier **proposal** $q(\mathbf z)$ and corrects with weights:

$$
\E_Z[f(\mathbf Z)] = \int f(\mathbf z)\,\frac{p(\mathbf z)}{q(\mathbf z)}\, q(\mathbf z)\, d\mathbf z .
$$

:::{admonition} Importance sampling
:class: tip
1. Draw $M$ samples from the proposal: $\mathbf z^{(m)} \sim q(\mathbf z)$.
2. Compute the importance weights $w^{(m)} = p(\mathbf z^{(m)}) / q(\mathbf z^{(m)})$. The target only needs to be known **up to a constant**, because of the next step.
3. Normalize, $\tilde w^{(m)} = w^{(m)} / \sum_{j} w^{(j)}$, and estimate $\E_Z[f(\mathbf Z)] \approx \sum_{m} \tilde w^{(m)} f(\mathbf z^{(m)})$.
:::

How good is the proposal? In the figure the target is $p = \mathcal N(3, 1)$ and the proposal is a Gaussian with standard deviation 1.5 whose **mean** you move with the slider. Each sample is drawn as a stem whose height is its normalized weight. The title reports the estimate of $\E[z]$ (true value 3) and the **effective sample size** $1/\sum_m (\tilde w^{(m)})^2$, which counts how many samples effectively contribute (more on this in [Resampling and degeneracy](03-resampling-degeneracy.md)).

```{code-cell} ipython3
:tags: [hide-input]
M = 200
std_draws = np.random.default_rng(5).standard_normal(M)
x = np.linspace(-6, 9, 500)

def build(mq):
    zq = mq + 1.5 * std_draws                                  # samples from q
    logw = -0.5 * (zq - 3) ** 2 + 0.5 * ((zq - mq) / 1.5) ** 2  # log p - log q (constants cancel)
    w = np.exp(logw - logw.max()); w /= w.sum()
    stems_x = np.column_stack([zq, zq, np.full(M, np.nan)]).ravel()      # one vertical line per sample
    stems_y = np.column_stack([np.zeros(M), w, np.full(M, np.nan)]).ravel()
    traces = [
        go.Scatter(x=x, y=gauss_pdf(x, 3, 1), name="target p(z)", line=dict(color=C["post"], width=3), yaxis="y"),
        go.Scatter(x=x, y=gauss_pdf(x, mq, 1.5**2), name="proposal q(z)", line=dict(color=C["pred"], width=3, dash="dash"), yaxis="y"),
        go.Scatter(x=stems_x, y=stems_y, mode="lines", name="normalized weights", line=dict(color=C["meas"], width=1.5), yaxis="y2"),
    ]
    return traces, f"proposal mean {mq:g}:  estimate of E[z] = {w @ zq:.2f} (true 3),  effective sample size = {ess(w):.0f} of {M}"

fig = slider_figure([-3, -2, -1, 0, 1, 2, 3, 4, 5], build, label="proposal mean", active=5)
fig.update_layout(yaxis=dict(title="density", range=[0, 0.45]),
                  yaxis2=dict(title="weight", overlaying="y", side="right", range=[0, 0.3], showgrid=False))
fig.update_xaxes(title="z", range=[-6, 9])
show(fig, height=500)
```

- When the proposal **overlaps the target well**, the weights are nearly equal, the effective sample size is close to $M$, and the estimate is accurate.
- When the proposal sits **far from the target**, only the few samples that happen to land in the target's region get noticeable weight. The effective sample size collapses and the estimate becomes noisy.

### Choosing a proposal

Importance sampling is free to choose $q(\mathbf z)$, but a good proposal is

- **easy to sample from**;
- **close to the target** $p(\mathbf z)$, with heavier rather than lighter tails;
- **positive wherever $p$ is positive** (the support condition), otherwise parts of the target are never visited.

Good overlap keeps the weights from varying wildly, and the variance of the weights decides how accurate the estimate is. In a particle filter the proposal is how new particles are generated at each step, which is why the choice of proposal returns in [Better proposals](05-proposals-and-summary.md).

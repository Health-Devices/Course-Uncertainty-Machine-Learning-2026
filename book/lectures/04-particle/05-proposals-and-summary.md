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

# Better proposals, strengths and limits

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, C
from particle import ess, normalize_log_weights
```

## Using the observation in the proposal

The bootstrap filter proposes new particles from the motion model alone, $p(\mathbf z_k\mid\mathbf z_{k-1})$, without looking at the new measurement. When the measurement is precise, or surprising, most proposed particles land where the likelihood $p(\mathbf y_k\mid\mathbf z_k)$ is tiny, and a few particles take almost all the weight.

**Example.** Suppose $\mathbf y_k$ strongly suggests $z_k\approx 10$, but the motion model predicts values around 6. The prior proposal draws most particles near 6 and wastes them. An observation-dependent proposal shifts the draws towards 10, so far fewer samples are wasted.

Any proposal that uses the new observation, $q(\mathbf z_k\mid\mathbf z_{k-1},\mathbf y_k)$, is allowed, provided the weights are corrected with the general SIS update:

$$
w_k^{(m)} \propto w_{k-1}^{(m)}\,
\frac{p(\mathbf y_k\mid \mathbf z_k^{(m)})\,p(\mathbf z_k^{(m)}\mid \mathbf z_{k-1}^{(m)})}
{q(\mathbf z_k^{(m)}\mid \mathbf z_{k-1}^{(m)},\mathbf y_k)} .
$$

A good $q$ puts particles where the data say the state should be, so the weights vary less.

## The optimal proposal

The proposal that minimizes the conditional variance of the incremental weights is the posterior of the new state given the old state **and** the new measurement:

$$
q^{\mathrm{opt}}(\mathbf z_k\mid \mathbf z_{k-1},\mathbf y_k)=p(\mathbf z_k\mid \mathbf z_{k-1},\mathbf y_k)
=\frac{p(\mathbf y_k\mid \mathbf z_k)\,p(\mathbf z_k\mid \mathbf z_{k-1})}{p(\mathbf y_k\mid \mathbf z_{k-1})}.
$$

Substituting it into the weight update, the ratio collapses to the **predictive likelihood**:

$$
w_k^{(m)} \propto w_{k-1}^{(m)}\,p(\mathbf y_k\mid \mathbf z_{k-1}^{(m)}),
\qquad
p(\mathbf y_k\mid \mathbf z_{k-1})=\int p(\mathbf y_k\mid \mathbf z_k)\,p(\mathbf z_k\mid \mathbf z_{k-1})\,d\mathbf z_k .
$$

The new weight depends only on the **ancestor**, not on where the new particle landed.

**When is it tractable?** For the scalar random walk $z_k=z_{k-1}+u_k$, $y_k=z_k+v_k$ with $u_k\sim\mathcal N(0,Q)$ and $v_k\sim\mathcal N(0,R)$, everything is Gaussian:

$$
q^{\mathrm{opt}} = \mathcal N(z_k;\ \mu_q,\ \sigma_q^2),
\qquad
\sigma_q^2=\Big(\frac{1}{Q}+\frac{1}{R}\Big)^{-1}=\frac{QR}{Q+R},
\qquad
\mu_q=z_{k-1}+\sigma_q^2\,\frac{y_k-z_{k-1}}{R},
$$

$$
p(y_k\mid z_{k-1})=\mathcal N(y_k;\ z_{k-1},\ Q+R).
$$

In nonlinear or non-Gaussian models, sampling from $p(\mathbf z_k\mid \mathbf z_{k-1},\mathbf y_k)$ or computing $p(\mathbf y_k\mid \mathbf z_{k-1})$ is usually intractable. Practical filters then approximate the optimal proposal, for example with an EKF, UKF or Laplace approximation around each particle.

### Prior versus optimal proposal

One update of the random walk with $Q=1$, from particles representing $z_{k-1}\sim\mathcal N(0,1)$, after observing $y_k=2.5$. Move the slider to make the sensor more or less precise. Each stem is a particle and its normalized weight.

```{code-cell} ipython3
:tags: [hide-input]
M, Q, y_obs = 200, 1.0, 2.5
rng = np.random.default_rng(6)
z_prev = rng.standard_normal(M)
eps = rng.standard_normal(M)

def stems(zs, ws, colour, name, show_legend=True):
    xs = np.column_stack([zs, zs, np.full(len(zs), np.nan)]).ravel()
    ys = np.column_stack([np.zeros(len(zs)), ws, np.full(len(zs), np.nan)]).ravel()
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=colour, width=1.8), name=name, showlegend=show_legend)

def build(R):
    # prior proposal: move with the dynamics, weight with the likelihood
    z_prior = z_prev + np.sqrt(Q) * eps
    w_prior, _ = normalize_log_weights(-0.5 * (y_obs - z_prior) ** 2 / R)
    # optimal proposal: sample from p(z_k | z_{k-1}, y_k), weight with p(y_k | z_{k-1})
    s2 = Q * R / (Q + R)
    z_opt = z_prev + s2 * (y_obs - z_prev) / R + np.sqrt(s2) * eps
    w_opt, _ = normalize_log_weights(-0.5 * (y_obs - z_prev) ** 2 / (Q + R))
    items = [(stems(z_prior, w_prior, C["orange"], "prior proposal", show_legend=False), 1, 1),
             (stems(z_opt, w_opt, C["post"], "optimal proposal", show_legend=False), 1, 2)]
    return items, (f"sensor variance R = {R:g}:  ESS with prior proposal {ess(w_prior):.0f},  "
                   f"with optimal proposal {ess(w_opt):.0f}  (of {M})")

fig = slider_figure([0.01, 0.05, 0.1, 0.25, 0.5, 1, 4], build, label="sensor variance R",
                    rows=1, cols=2, subplot_titles=("Prior (bootstrap) proposal", "Optimal proposal"), active=2)
fig.update_xaxes(title_text="new particle position z_k", range=[-3, 5])
fig.update_yaxes(title_text="normalized weight", row=1, col=1)
show(fig, height=460)
```

With a precise sensor (small $R$), the prior proposal wastes almost all its particles, while the optimal proposal moves them to where the measurement points and keeps the weights far more even. With a poor sensor the two behave similarly.

## Check your understanding

:::{admonition} Problem 2: State-space models and the optimal proposal
:class: note
Assume a Markov state-space model with conditionally independent observations given the states: $\mathbf z_k = f_z(\mathbf z_{k-1}, \mathbf u_k)$, $\mathbf y_k = f_y(\mathbf z_k, \mathbf v_k)$, with transition density $p(\mathbf z_k\mid\mathbf z_{k-1})$ and likelihood $p(\mathbf y_k\mid\mathbf z_k)$.

1. What is the optimal proposal distribution $q^{\text{opt}}(\mathbf z_k\mid\mathbf z_{1:k-1}, \mathbf y_{1:k})$?
2. Show that this proposal gives the following unnormalized weight recursion for a fixed ancestor:
   $w_k(\mathbf z_{1:k}) = w_{k-1}(\mathbf z_{1:k-1})\, p(\mathbf y_k\mid\mathbf z_{k-1})$.
:::

:::{dropdown} Solution
1. Given an ancestor, the locally optimal proposal is

   $$
   q^{\rm opt}(\mathbf z_k\mid\mathbf z_{k-1},\mathbf y_k)
   =\frac{p(\mathbf y_k\mid\mathbf z_k)\,p(\mathbf z_k\mid\mathbf z_{k-1})}{p(\mathbf y_k\mid\mathbf z_{k-1})}.
   $$

   The denominator is the integral of the numerator over $\mathbf z_k$. The Markov and observation assumptions remove the need to condition explicitly on earlier states and observations.
2. In sequential importance sampling, the incremental weight is the transition density times the likelihood divided by the proposal. Substituting $q^{\rm opt}$ makes this ratio equal to $p(\mathbf y_k\mid\mathbf z_{k-1})$, which gives the stated recursion. The incremental weight is the same for every new draw from the same ancestor, so its conditional variance is zero. Different ancestors can still have different incremental weights.
:::

## Strengths and weaknesses

| Advantages | Disadvantages |
|---|---|
| **Arbitrary densities:** represents multimodal, non-Gaussian posteriors | **Cost:** computation grows with the number of particles |
| **Adaptive:** concentrates effort on probable regions of the state space | **Choosing $M$:** hard to know in advance how many particles are enough |
| **Non-Gaussian noise:** handled directly, without approximation | **Curse of dimensionality:** $M$ must grow rapidly with the state dimension |
| **Nonlinear models:** no linearization needed | **Weight degeneracy:** many particles end up with negligible weight |
| **Multiple models:** switching between models fits the same framework | **Loss of diversity:** resampling can collapse the particle set |
| | **Proposal choice:** the best proposal is problem-dependent |

## Summary

**What a particle filter assumes.**

| Model assumptions | Computational assumptions |
|---|---|
| Markov latent state: $p(\mathbf z_k\mid \mathbf z_{0:k-1}) = p(\mathbf z_k\mid \mathbf z_{k-1})$ | We can **sample** from the proposal (bootstrap: from $p(\mathbf z_k\mid \mathbf z_{k-1})$) |
| Conditionally independent observations: $p(\mathbf y_k\mid \mathbf z_{0:k},\mathbf y_{1:k-1}) = p(\mathbf y_k\mid \mathbf z_k)$ | We can **evaluate** the likelihood $p(\mathbf y_k\mid \mathbf z_k)$ pointwise, up to a constant |
| Known model: $f_z$, $f_y$, the noise densities and the prior $p(\mathbf z_0)$ | **Support:** $q>0$ wherever the posterior is positive |
| | $M$ large enough for the state dimension $d$ |

It does **not** assume linear $f_z$ or $f_y$, Gaussian noise, or a unimodal posterior: this is the key difference from the Kalman filter. The assumptions are strained when the likelihood is very peaked or the proposal is poor (weight degeneracy), and when the state dimension is large ($M$ grows rapidly).

**Bayesian filtering (what) + Monte Carlo (how).**

| | Exact Bayesian filter | Particle approximation |
|---|---|---|
| **Posterior** | $p(\mathbf z_k\mid \mathbf y_{1:k})$ | $\sum_{m=1}^{M} w_k^{(m)}\,\delta(\mathbf z_k-\mathbf z_k^{(m)})$ |
| **Predict** | $\int p(\mathbf z_k\mid \mathbf z_{k-1})\,p(\mathbf z_{k-1}\mid \mathbf y_{1:k-1})\,d\mathbf z_{k-1}$ | sample $\mathbf z_k^{(m)} \sim p(\mathbf z_k\mid \mathbf z_{k-1}^{(m)})$ |
| **Update** | $\propto p(\mathbf y_k\mid \mathbf z_k)\,p(\mathbf z_k\mid \mathbf y_{1:k-1})$ | $w_k^{(m)} \propto w_{k-1}^{(m)}\,p(\mathbf y_k\mid \mathbf z_k^{(m)})$ |
| **Normalizer** | $p(\mathbf y_k\mid \mathbf y_{1:k-1})$ | $\sum_j w_k^{*(j)}$ |
| **Estimate** | $\int g(\mathbf z_k)\,p(\mathbf z_k\mid \mathbf y_{1:k})\,d\mathbf z_k$ | $\sum_m w_k^{(m)}\,g(\mathbf z_k^{(m)})$ |

Two special cases connect the pieces: for a **linear-Gaussian** model the integrals are available in closed form and the exact filter is the **Kalman filter**; as $M\to\infty$ the particle filter converges to the **exact Bayesian filter**.

## Further reading

- N. J. Gordon, D. J. Salmond, A. F. M. Smith (1993), "Novel approach to nonlinear/non-Gaussian Bayesian state estimation," *IEE Proceedings F* (the bootstrap filter).
- G. Kitagawa (1996), "Monte Carlo filter and smoother for non-Gaussian nonlinear state space models," *Journal of Computational and Graphical Statistics*.
- M. Isard and A. Blake (1998), "CONDENSATION: conditional density propagation for visual tracking," *International Journal of Computer Vision*.
- J. S. Liu and R. Chen (1998), "Sequential Monte Carlo methods for dynamic systems," *Journal of the American Statistical Association*.
- M. S. Arulampalam, S. Maskell, N. Gordon, T. Clapp (2002), "A tutorial on particle filters for online nonlinear/non-Gaussian Bayesian tracking," *IEEE Transactions on Signal Processing*.

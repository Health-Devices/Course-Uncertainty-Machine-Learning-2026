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

# Latent variables and the probabilistic view

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from scipy.stats import norm, multivariate_normal
from bookplot import show, slider_figure, band, C
from kalman import kf_1d
```

## What is a latent variable?

A **latent variable** is a variable in the model that is **not directly observed** but helps explain the observed data. The model says that the observed $\mathbf y$ is generated from the latent $\mathbf z$.

Latent variables let us represent hidden structure:

- **clusters or segments:** which group generated this data point?
- **dynamics:** a hidden state that evolves over time;
- **missing or uncertain quantities:** unknowns treated as random variables.

The key idea is that latent variables are **random variables**, so we infer them from data by computing a posterior distribution,

$$
p(\mathbf z \mid \mathbf y).
$$

## Latent variables, parameters and hyperparameters

Machine learning models have three kinds of unknowns, and it helps to keep them apart.

- **Latent variables** $\mathbf z$: hidden random quantities that can vary across data points or over time.
- **Parameters** $\boldsymbol\theta$: fixed but unknown quantities (weights, matrices) that define the distributions.
- **Hyperparameters** $\boldsymbol\lambda$: settings that control priors, regularization or model capacity, often chosen by cross-validation or set in advance.

| Question | Latent variables | Parameters | Hyperparameters |
|---|---|---|---|
| Vary per data point or over time? | Yes | No | No |
| Random variables? | Yes | Bayesian: yes. Frequentist: fixed | Fixed |
| Typical target | infer $p(\mathbf z \mid \mathbf y, \boldsymbol\theta)$ | learn $\hat{\boldsymbol\theta}$ | tune or set $\boldsymbol\lambda$ |

In a tracking problem, for example, the target's position and velocity at each time are latent variables, the matrices $\mathbf F$, $\mathbf H$, $\mathbf Q$, $\mathbf R$ are parameters, and the prior placed on the noise levels (if they are learned) is controlled by hyperparameters.

## Latent variables in state space models

In a state space model the latent variable is the **whole hidden state sequence** $\mathbf z_{1:T} = (\mathbf z_1, \ldots, \mathbf z_T)$, and we observe the measurements $\mathbf y_{1:T} = (\mathbf y_1, \ldots, \mathbf y_T)$. What makes these models special is their time structure. They assume:

- **Markov dynamics:** $\mathbf z_t$ depends only on $\mathbf z_{t-1}$ (and the input $\mathbf u_t$);
- **conditionally independent observations:** $\mathbf y_t$ depends only on $\mathbf z_t$ (and $\mathbf u_t$).

These two assumptions are exactly the transition density $p(\mathbf z_t \mid \mathbf z_{t-1})$ and the observation likelihood $p(\mathbf y_t \mid \mathbf z_t)$. The most common inference task is **filtering**, $p(\mathbf z_t \mid \mathbf y_{1:t})$: the real-time estimate of the current state.

## The model in probabilistic notation

The linear state update

$$
\mathbf z_t = \mathbf F_t \mathbf z_{t-1} + \mathbf B_t \mathbf u_t + \mathbf b_t + \mathbf q_t,
\qquad \mathbf q_t \sim \mathcal N(\mathbf 0, \mathbf Q_t)
$$

says the same thing as the conditional distribution

$$
p(\mathbf z_t \mid \mathbf z_{t-1}, \mathbf u_t) = \mathcal N\big(\mathbf z_t;\ \mathbf F_t \mathbf z_{t-1} + \mathbf B_t \mathbf u_t + \mathbf b_t,\ \mathbf Q_t\big).
$$

Likewise the observation model

$$
\mathbf y_t = \mathbf H_t \mathbf z_t + \mathbf D_t \mathbf u_t + \mathbf d_t + \mathbf r_t,
\qquad \mathbf r_t \sim \mathcal N(\mathbf 0, \mathbf R_t)
$$

says the same thing as the likelihood

$$
p(\mathbf y_t \mid \mathbf z_t, \mathbf u_t) = \mathcal N\big(\mathbf y_t;\ \mathbf H_t \mathbf z_t + \mathbf D_t \mathbf u_t + \mathbf d_t,\ \mathbf R_t\big).
$$

Writing the model as distributions is what lets us replace the Gaussians later by anything else: a nonlinear mean, a heavy-tailed noise, a bearing measurement. The particle filter works directly with these densities.

## The full joint distribution

Read as a **generative story**, the model says how the data could have been produced. Given the inputs $\mathbf u_{1:T}$:

1. sample the initial state, $\mathbf z_0 \sim p(\mathbf z_0)$;
2. for $t = 1, \ldots, T$:
   - sample the state, $\mathbf z_t \sim p(\mathbf z_t \mid \mathbf z_{t-1}, \mathbf u_t)$;
   - sample the observation, $\mathbf y_t \sim p(\mathbf y_t \mid \mathbf z_t, \mathbf u_t)$.

The joint distribution of everything then factorizes into small pieces:

$$
\boxed{\;
p(\mathbf z_{0:T}, \mathbf y_{1:T} \mid \mathbf u_{1:T})
= p(\mathbf z_0) \prod_{t=1}^{T} p(\mathbf z_t \mid \mathbf z_{t-1}, \mathbf u_t) \prod_{t=1}^{T} p(\mathbf y_t \mid \mathbf z_t, \mathbf u_t)
\;}
$$

This factorization is the whole model. Every inference algorithm for state space models, from the Kalman filter to the particle filter, is a way of exploiting it.

For a linear-Gaussian model the joint is one big Gaussian, so we can check the factorization numerically. The code samples a random walk observed in noise ($z_t = z_{t-1} + q_t$, $y_t = z_t + r_t$) and evaluates its log density both ways.

```{code-cell} ipython3
:tags: [hide-input]
q, r, var0, T = 0.3, 2.0, 4.0, 40
rng = np.random.default_rng(26)
z = np.zeros(T + 1)
z[0] = rng.normal(0, np.sqrt(var0))
for t in range(1, T + 1):
    z[t] = z[t - 1] + rng.normal(0, np.sqrt(q))
y = z[1:] + rng.normal(0, np.sqrt(r), T)

# 1) the factorization: one prior term, T transition terms, T likelihood terms
log_fact = (norm.logpdf(z[0], 0, np.sqrt(var0))
            + norm.logpdf(z[1:], z[:-1], np.sqrt(q)).sum()
            + norm.logpdf(y, z[1:], np.sqrt(r)).sum())

# 2) the same joint written as one (2T+1)-dimensional Gaussian
idx = np.arange(T + 1)
Sz = var0 + q * np.minimum.outer(idx, idx)          # Cov(z_i, z_j)
Sigma = np.block([[Sz, Sz[:, 1:]], [Sz[1:, :], Sz[1:, 1:] + r * np.eye(T)]])
log_joint = multivariate_normal(np.zeros(2 * T + 1), Sigma).logpdf(np.r_[z, y])

print(f"log p from the factorization: {log_fact:.6f}")
print(f"log p as one big Gaussian:   {log_joint:.6f}")
```

## From the joint to the posterior: filtering, smoothing and prediction

Because the joint is Gaussian, the posterior of the **whole** latent path given the measurements so far, $p(\mathbf z_{1:T} \mid \mathbf y_{1:t})$, follows from the standard formula for conditioning a Gaussian. One picture then shows all three inference tasks:

- for times **before** $t$ we get **smoothed** estimates (they use later data too);
- **at** $t$ we get the **filtered** estimate;
- **after** $t$ we get **predictions**, whose uncertainty grows with the horizon.

Move the slider to reveal measurements one block at a time.

```{code-cell} ipython3
:tags: [hide-input]
times = np.arange(1, T + 1)
Szz = Sz[1:, 1:]                       # Cov(z_1:T)

def posterior(t_obs):
    if t_obs == 0:
        return np.zeros(T), np.sqrt(np.diag(Szz))
    Szy = Szz[:, :t_obs]
    Syy = Szz[:t_obs, :t_obs] + r * np.eye(t_obs)
    K = np.linalg.solve(Syy, Szy.T).T
    mean = K @ y[:t_obs]
    cov = Szz - K @ Szy.T
    return mean, np.sqrt(np.clip(np.diag(cov), 0, None))

def build(t_obs):
    mean, sd = posterior(t_obs)
    items = [
        band(times, mean, sd, name="posterior mean ± 2σ"),
        go.Scatter(x=times, y=z[1:], mode="lines", line=dict(color=C["truth"], width=1.5, dash="dot"),
                   name="true hidden state"),
        go.Scatter(x=times[:t_obs], y=y[:t_obs], mode="markers", marker=dict(color=C["meas"], size=6),
                   name="measurements used"),
        go.Scatter(x=times, y=mean, mode="lines", line=dict(color=C["post"], width=2.5),
                   name="posterior mean"),
    ]
    if t_obs > 0:
        items.append(go.Scatter(x=[t_obs, t_obs], y=[-14, 10], mode="lines",
                                line=dict(color=C["grey"], width=1, dash="dash"),
                                name="now (time t)", showlegend=True))
        title = (f"t = {t_obs}: smoothed before t, filtered at t (sd {sd[t_obs-1]:.2f}), "
                 f"predicted after t (sd at T: {sd[-1]:.2f})")
    else:
        title = "t = 0: no measurements yet, only the prior and the dynamics"
    return items, title

fig = slider_figure([0, 1, 3, 10, 20, 30, 40], build, label="measurements observed up to t", active=3)
fig.update_xaxes(title_text="time step")
fig.update_yaxes(title_text="state", range=[-14, 10])
show(fig, height=470)
```

Two things to notice. First, the band is narrower **inside** the observed stretch than at $t$ itself: a past state is pinned down by measurements on both sides of it, the present state only by measurements before it. Second, the filtered value at $t$ is exactly what the Kalman filter will compute recursively, without ever forming the big covariance matrix:

```{code-cell} ipython3
:tags: [hide-input]
for t_obs in (10, 40):
    mean, sd = posterior(t_obs)
    kf_mean, kf_var, *_ = kf_1d(y[:t_obs], q, r, mu0=0.0, var0=var0)
    print(f"t = {t_obs}: batch conditioning  mean {mean[t_obs-1]: .5f}, var {sd[t_obs-1]**2:.5f}  |  "
          f"Kalman filter  mean {kf_mean[-1]: .5f}, var {kf_var[-1]:.5f}")
```

The batch computation inverts a $t \times t$ matrix, which costs $O(t^3)$ and grows without limit. The Kalman filter gets the same numbers with a fixed amount of work per step. That recursion is the subject of the next part.

## Latent variables beyond state space models

Latent-variable models appear throughout machine learning, and several return later in this course.

- **Mixture models:** a latent cluster label $z_n$ explains multimodal data.
- **Topic models:** latent topic proportions explain documents.
- **Factor analysis and PCA:** latent factors explain correlations between features.
- **Variational autoencoders:** a latent code explains data through a neural decoder (topic 6).
- **Missing data:** missing entries are treated as latent variables and inferred.

What we do with them follows a few common patterns:

- **posterior inference:** compute or approximate $p(\mathbf z \mid \mathbf y)$;
- **learning parameters:** maximize $\log p(\mathbf y \mid \boldsymbol\theta)$, or do Bayesian learning over $\boldsymbol\theta$;
- **approximate inference** when exact computation is too hard: variational methods (topic 5), MCMC (topic 3) and particle methods (later in this topic).

:::{admonition} Takeaway
:class: important
Latent variables are a principled way to model **hidden structure and uncertainty** together, whether the hidden quantity is a time-evolving state (state space models) or something else (clusters, topics, factors).
:::

## Check your understanding

**Problem 5.** A radar tracks an aircraft with the 2-D constant-velocity model. The noise intensities $q$ and $r$ are learned from data, with an inverse-gamma prior on each whose shape and scale are fixed in advance. Classify each of the following as a latent variable, a parameter or a hyperparameter: (a) the aircraft's velocity at 12:03:07; (b) $r$; (c) the shape of the prior on $r$; (d) the sampling interval $\Delta t$.

:::{dropdown} Solution
(a) **Latent variable**: it is never measured, and it changes over time. (b) **Parameter**: one fixed but unknown number for the whole data set; in a Bayesian treatment it is random with a prior. (c) **Hyperparameter**: it controls the prior and is set in advance. (d) Neither: it is a **known constant** of the measurement system, so it is not inferred at all.
:::

**Problem 6.** The measurement at time $t = 5$ is lost. How does the joint distribution change, and what should a filter do at that step?

:::{dropdown} Solution
The factor $p(\mathbf y_5 \mid \mathbf z_5, \mathbf u_5)$ simply disappears from the product (integrating it over the unobserved $\mathbf y_5$ gives 1). The transition factors stay, so the chain of states is unbroken. A filter therefore runs only its **prediction** step at $t = 5$ and skips the update: the uncertainty grows for one step, then shrinks again when $\mathbf y_6$ arrives. Handling missing data this naturally is one of the advantages over the AR model, where a missing $y_t$ breaks the regression.
:::

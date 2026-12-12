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

# The filtering problem and the Bayesian filter

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, gauss_pdf, C
```

Imagine a robot moving along a straight line. Its **position** $z_t$ is what we care about, but we never see it directly. All we get are **noisy GPS readings** $y_t$, one per time step. We also know roughly how the robot moves. The question of this lecture is:

> How do we optimally combine noisy measurements with predictions from a motion model to estimate the current position?

This is the **filtering problem**. The Kalman filter is its exact solution when everything is linear and Gaussian, and it is the template for every filter you will meet later (extended and unscented Kalman filters, particle filters).

## What is filtering?

In general we have a sequence of **hidden states** $\mathbf z_1, \mathbf z_2, \ldots, \mathbf z_t$ and a sequence of **observations** $\mathbf y_1, \mathbf y_2, \ldots, \mathbf y_t$. Each state depends on the previous one, and each observation depends only on the current state:

```{image} ../../images/kf-ssm-graph.svg
:alt: Graphical model of a state space model. Hidden states z1 to z4 form a chain, and each state generates its own observation y1 to y4.
:width: 520px
:align: center
```

Depending on which data we condition on, three kinds of inference are possible:

| Task | Distribution | What it answers |
|---|---|---|
| **Filtering** | $p(\mathbf z_t \mid \mathbf y_{1:t})$ | Where is it *now*, given everything measured so far? |
| **Smoothing** | $p(\mathbf z_t \mid \mathbf y_{1:T})$, $T>t$ | Where *was* it, now that we have later data too? |
| **Prediction** | $p(\mathbf z_{t+k} \mid \mathbf y_{1:t})$ | Where *will* it be $k$ steps ahead? |

This lecture is about filtering: computing the posterior of the current state, online, as each measurement arrives.

## Why the Kalman filter?

When the dynamics and the measurements are **linear** and all noise is **Gaussian**, the filtering problem has an **exact, closed-form solution**: the Kalman filter. It is

1. **optimal**: it is the minimum mean squared error (MMSE) estimator;
2. **recursive**: it processes data online with constant memory, $O(n_z^2)$;
3. **efficient**: no integrals, only matrix operations;
4. **interpretable**: every step has a clear meaning (predict, then update).

It guided the Apollo lunar missions in the 1960s and is still inside GPS receivers, autonomous vehicles, economic forecasting, signal processing and control systems.

## The probabilistic state space model

The Kalman filter assumes the linear-Gaussian **state space model** introduced in [the previous part](../04-ssm/02-linear-gaussian-ssm.md). As a reminder:

$$
\textbf{dynamics:}\qquad \mathbf z_t = \mathbf F_t \mathbf z_{t-1} + \mathbf B_t \mathbf u_t + \mathbf b_t + \mathbf q_t, \qquad \mathbf q_t \sim \mathcal N(\mathbf 0, \mathbf Q_t)
$$

$$
\textbf{measurement:}\qquad \mathbf y_t = \mathbf H_t \mathbf z_t + \mathbf D_t \mathbf u_t + \mathbf d_t + \mathbf r_t, \qquad \mathbf r_t \sim \mathcal N(\mathbf 0, \mathbf R_t)
$$

| Symbol | Meaning |
|---|---|
| $\mathbf z_t \in \mathbb R^{n_z}$ | hidden state (position, velocity, …) |
| $\mathbf y_t \in \mathbb R^{n_y}$ | observation (sensor measurement) |
| $\mathbf u_t \in \mathbb R^{n_u}$ | known control input |
| $\mathbf F_t$, $\mathbf H_t$ | state transition matrix, observation matrix |
| $\mathbf Q_t$, $\mathbf R_t$ | process noise covariance, measurement noise covariance |

## Two assumptions behind every filter

The joint distribution of states and observations factorizes along the chain in the figure above:

$$
p(\mathbf z_{0:t}, \mathbf y_{1:t}) = p(\mathbf z_0)\prod_{k=1}^{t} p(\mathbf z_k \mid \mathbf z_{k-1})\,p(\mathbf y_k \mid \mathbf z_k).
$$

This factorization encodes two assumptions:

- **Markov property:** the next state depends only on the current one, $p(\mathbf z_k \mid \mathbf z_{0:k-1}) = p(\mathbf z_k \mid \mathbf z_{k-1})$.
- **Conditional independence of observations:** a measurement depends only on the current state, $p(\mathbf y_k \mid \mathbf z_{0:k}, \mathbf y_{1:k-1}) = p(\mathbf y_k \mid \mathbf z_k)$.

:::{important}
Together, these assumptions mean that the posterior $p(\mathbf z_{t-1}\mid\mathbf y_{1:t-1})$ summarizes **everything** the past measurements tell us about the future. We never need to store old data, so filtering can be done **recursively**.
:::

## The Bayesian filter

The goal is to compute $p(\mathbf z_t \mid \mathbf y_{1:t})$ recursively. We start from a prior $p(\mathbf z_0) = \mathcal N(\mathbf z_0 \mid \boldsymbol\mu_0, \boldsymbol\Sigma_0)$ and then repeat two steps for $t = 1, 2, \ldots$

**Prediction (Chapman–Kolmogorov equation).** Push the previous posterior through the dynamics and marginalize out the previous state:

$$
p(\mathbf z_t \mid \mathbf y_{1:t-1}) = \int p(\mathbf z_t \mid \mathbf z_{t-1})\, p(\mathbf z_{t-1} \mid \mathbf y_{1:t-1})\, d\mathbf z_{t-1}.
$$

**Update (Bayes' rule).** Incorporate the new measurement:

$$
p(\mathbf z_t \mid \mathbf y_{1:t}) = \frac{p(\mathbf y_t \mid \mathbf z_t)\, p(\mathbf z_t \mid \mathbf y_{1:t-1})}{p(\mathbf y_t \mid \mathbf y_{1:t-1})}.
$$

**Prediction propagates uncertainty**, so the distribution gets wider. **The update incorporates evidence**, so it gets narrower.

:::{dropdown} Derivation of the prediction step
Start from the posterior at time $t-1$ and introduce $\mathbf z_{t-1}$ by marginalization:

$$
\begin{aligned}
p(\mathbf z_t \mid \mathbf y_{1:t-1})
&= \int p(\mathbf z_t, \mathbf z_{t-1}\mid \mathbf y_{1:t-1})\,d\mathbf z_{t-1} \\
&= \int p(\mathbf z_t \mid \mathbf z_{t-1}, \mathbf y_{1:t-1})\, p(\mathbf z_{t-1}\mid \mathbf y_{1:t-1})\,d\mathbf z_{t-1} \\
&\overset{\text{Markov}}{=} \int p(\mathbf z_t \mid \mathbf z_{t-1})\, p(\mathbf z_{t-1}\mid \mathbf y_{1:t-1})\,d\mathbf z_{t-1}.
\end{aligned}
$$
:::

:::{dropdown} Derivation of the update step
Write Bayes' theorem for the posterior and split $\mathbf y_{1:t} = \{\mathbf y_{1:t-1}, \mathbf y_t\}$:

$$
p(\mathbf z_t \mid \mathbf y_{1:t}) = \frac{p(\mathbf y_t, \mathbf y_{1:t-1}\mid \mathbf z_t)\, p(\mathbf z_t)}{p(\mathbf y_t, \mathbf y_{1:t-1})}.
$$

By the product rule, $p(\mathbf y_t,\mathbf y_{1:t-1}\mid \mathbf z_t) = p(\mathbf y_t\mid \mathbf y_{1:t-1},\mathbf z_t)\,p(\mathbf y_{1:t-1}\mid \mathbf z_t)$, and conditional independence gives $p(\mathbf y_t\mid \mathbf y_{1:t-1},\mathbf z_t)=p(\mathbf y_t\mid \mathbf z_t)$. Substituting,

$$
p(\mathbf z_t \mid \mathbf y_{1:t}) = \frac{p(\mathbf y_t\mid \mathbf z_t)\; p(\mathbf y_{1:t-1}\mid \mathbf z_t)\; p(\mathbf z_t)}{p(\mathbf y_t,\mathbf y_{1:t-1})}.
$$

Finally use the two identities

$$
\frac{p(\mathbf y_{1:t-1}\mid \mathbf z_t)\,p(\mathbf z_t)}{p(\mathbf y_{1:t-1})} = p(\mathbf z_t\mid \mathbf y_{1:t-1}),
\qquad
\frac{p(\mathbf y_{1:t-1})}{p(\mathbf y_t,\mathbf y_{1:t-1})} = \frac{1}{p(\mathbf y_t\mid \mathbf y_{1:t-1})},
$$

which give the update formula above.
:::

### One predict–update cycle, interactively

The figure below runs one cycle for a scalar state. The previous posterior (grey) is moved by the dynamics and widened by the process noise to give the **prediction** (blue). A measurement arrives (red: the likelihood $p(y_t\mid z_t)$ viewed as a function of $z_t$). Multiplying prediction and likelihood gives the **posterior** (green).

Move the slider to change the **sensor noise variance** $r$.

```{code-cell} ipython3
:tags: [hide-input]
# Previous posterior, dynamics z_t = z_{t-1} + 1 + w_t, and one measurement
mu_prev, var_prev = 0.0, 0.5
shift, q = 1.0, 0.3
y_obs = 2.6
mu_pred, var_pred = mu_prev + shift, var_prev + q          # prediction

x = np.linspace(-3, 6, 600)

def build(r):
    var_post = 1 / (1 / var_pred + 1 / r)                    # product of two Gaussians
    mu_post = var_post * (mu_pred / var_pred + y_obs / r)
    traces = [
        go.Scatter(x=x, y=gauss_pdf(x, mu_prev, var_prev), name="previous posterior",
                   line=dict(color=C["grey"], dash="dot")),
        go.Scatter(x=x, y=gauss_pdf(x, mu_pred, var_pred), name="prediction",
                   line=dict(color=C["pred"], width=3)),
        go.Scatter(x=x, y=gauss_pdf(x, y_obs, r), name="likelihood (measurement)",
                   line=dict(color=C["meas"], width=3, dash="dash")),
        go.Scatter(x=x, y=gauss_pdf(x, mu_post, var_post), name="posterior",
                   line=dict(color=C["post"], width=4)),
    ]
    title = (f"Posterior mean {mu_post:.2f}, variance {var_post:.3f}  "
             f"(prediction variance {var_pred:.2f}, sensor variance {r:g})")
    return traces, title

values = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]
fig = slider_figure(values, build, label="sensor noise variance r", active=4)
fig.update_xaxes(title="state z", range=[-3, 6])
fig.update_yaxes(title="density", range=[0, 1.9])
show(fig, height=520)
```

As you move the slider, notice three things:

- The posterior always lies **between** the prediction and the measurement, closer to whichever is narrower.
- The posterior is **narrower than both**: combining two independent pieces of information always helps.
- With a precise sensor (small $r$) the posterior almost coincides with the measurement. With a poor sensor (large $r$) it stays close to the prediction.

If the cycle is repeated, the widening (prediction) and the narrowing (update) balance and the width settles to a **steady state**. We will come back to this in [Understanding the Kalman gain](05-kalman-gain.md).

## The catch: two integrals

The prediction needs an integral over $\mathbf z_{t-1}$, and the update needs the normalizing constant

$$
p(\mathbf y_t\mid\mathbf y_{1:t-1}) = \int p(\mathbf y_t\mid\mathbf z_t)\,p(\mathbf z_t\mid\mathbf y_{1:t-1})\,d\mathbf z_t .
$$

For general nonlinear or non-Gaussian models these integrals have **no closed form**, which is why approximations such as the extended Kalman filter, the unscented Kalman filter and particle filters exist.

:::{admonition} Linear dynamics + linear observations + Gaussian noise
:class: tip
In this case every distribution in the recursion stays **Gaussian**. A Gaussian is fully described by its mean and covariance, so the whole Bayesian filter reduces to a few matrix equations for $\boldsymbol\mu$ and $\boldsymbol\Sigma$:

$$
\textbf{Bayesian filter} \ \xrightarrow{\ \text{linear-Gaussian}\ }\ \textbf{Kalman filter}
$$

The next chapter derives those equations.
:::

## Check your understanding

:::{admonition} Problem 3.1: Prediction and update steps
:class: note
Consider the scalar system $z_{t+1} = z_t + q_t$, $y_t = z_t + r_t$ with $q_t \sim \mathcal N(0, Q)$, $r_t \sim \mathcal N(0, R)$, initial estimate $\hat z_{0|0} = 5$ and true value $z_0 = 10$.

1. Describe the prediction step: what does the filter predict for $\hat z_{1|0}$?
2. If the measurement $y_1 = 11$ is observed, describe the update step.
3. Write the update equation $\hat z_{1|1} = \hat z_{1|0} + K_1(y_1 - \hat z_{1|0})$.
4. Explain what the Kalman gain $K_1$ represents.
:::

:::{dropdown} Solution
1. **Prediction.** Since $z_{t+1} = z_t + q_t$ and the noise has zero mean, the filter predicts $\hat z_{1|0} = \hat z_{0|0} = 5$. The prediction equals the current estimate because the model contains no deterministic change; only the uncertainty grows, by $Q$.
2. **Update.** The measurement $y_1 = 11$ gives the innovation (residual) $y_1 - \hat z_{1|0} = 11 - 5 = 6$. This large innovation suggests that the true value is higher than estimated.
3. **Update equation.** $\hat z_{1|1} = 5 + 6K_1$, where $K_1$ is the Kalman gain.
4. **Meaning of the gain.** $K_1$ is the fraction of the innovation the filter trusts:
   - $K_1 \approx 1$: trust the measurement, move the estimate close to the measured value;
   - $K_1 \approx 0$: trust the prediction, barely adjust;
   - $K_1 \approx 0.5$: weigh prediction and measurement equally.
:::

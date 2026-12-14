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

# Review and practice: Kalman filtering

```{code-cell} ipython3
:tags: [remove-cell]
import numpy as np
np.set_printoptions(precision=4, suppress=True)
```

The problems of the problem set now sit inside the chapters, next to the material they test. Use this table to find them, then try the review problems below, which combine several ideas.

| Problem | Topic | Where |
|---|---|---|
| 1.1 | 2-D joint distribution | [Understanding the covariance](04-covariance.md) |
| 1.2 | Covariance and correlation | [Understanding the covariance](04-covariance.md) |
| 1.3 | Multivariate Gaussian transformation | [From Bayes to Kalman](02-from-bayes-to-kalman.md) |
| 2.1 | Constant-velocity model | [2-D tracking, properties and extensions](07-tracking-and-extensions.md) |
| 3.1 | Prediction and update steps | [The filtering problem](01-bayesian-filtering.md); with numbers in [the 1-D filter](03-kalman-1d.md) |
| 3.2 | Kalman gain properties | [The one-dimensional Kalman filter](03-kalman-1d.md) |
| 3.3 | Covariance evolution | [The Kalman gain](05-kalman-gain.md) |
| 3.4 | 2-D constant-velocity model, one update | [2-D tracking, properties and extensions](07-tracking-and-extensions.md) |

Each chapter also has **quick checks** (click an answer to see why it is right or wrong) and **worked examples** with collapsed solutions and a collapsed code check.

## Quick review

:::::{container} mcq
Which of these quantities of a linear-Gaussian Kalman filter depend on the measured values $\mathbf y_{1:t}$?

::::{container} mcq-option
$\mathbf K_t$ and $\boldsymbol\Sigma_{t|t}$
:::{container} mcq-why
Both come from the variance recursion, which uses only $\mathbf F$, $\mathbf H$, $\mathbf Q$, $\mathbf R$ and $\boldsymbol\Sigma_0$.
:::
::::
::::{container} mcq-option correct
$\boldsymbol\mu_{t|t}$ and the innovation $\tilde{\mathbf y}_t$
:::{container} mcq-why
Right. Only the mean path uses the data. That is why the gains can be computed offline and why a steady-state filter exists.
:::
::::
::::{container} mcq-option
All of them
:::{container} mcq-why
In the linear-Gaussian filter the covariance does not depend on the data. (In the EKF it does, through the linearization point.)
:::
::::
:::::

:::::{container} mcq
A position-only sensor improves the velocity estimate. Which quantity makes that possible?

::::{container} mcq-option
The measurement noise $\mathbf R$
:::{container} mcq-why
$\mathbf R$ describes the sensor. It sets how much the measurement is trusted, not which states it informs.
:::
::::
::::{container} mcq-option correct
The position–velocity covariance $\Sigma_{pv}$ created by the prediction
:::{container} mcq-why
Right. The velocity gain is $K_v = \Sigma_{pv}/S_t$. Without that correlation the position measurement says nothing about velocity.
:::
::::
::::{container} mcq-option
The process noise $\mathbf Q$
:::{container} mcq-why
$\mathbf Q$ keeps the filter responsive, but the link between position and velocity comes from $\mathbf F$ (position moves by velocity × $\Delta t$).
:::
::::
:::::

:::::{container} mcq
A deployed filter's average NIS has risen from about 1 to about 12. Which response is reasonable?

::::{container} mcq-option
Nothing; a larger NIS means more information per measurement.
:::{container} mcq-why
The NIS measures surprise relative to the filter's own uncertainty. A consistently large value means that the filter is wrong about its uncertainty.
:::
::::
::::{container} mcq-option correct
Investigate the model: the target may be manoeuvring more than $\mathbf Q$ allows, or the sensor may have become noisier than $\mathbf R$ says.
:::{container} mcq-why
Right. Innovations are about $\sqrt{12} \approx 3.5$ times larger than predicted. Something in the model has stopped matching reality.
:::
::::
::::{container} mcq-option
Reduce $\mathbf R$ so that the filter follows the measurements more closely.
:::{container} mcq-why
Reducing $\mathbf R$ shrinks $\mathbf S_t$ and makes the NIS even larger. If anything, $\mathbf Q$ or $\mathbf R$ needs to grow.
:::
::::
:::::

## Review problems

:::{admonition} Review problem 1: Missing measurements
:class: note
A random walk with $q = 1$ is observed with $r = 1$, starting from $\sigma^2_{0|0} = 1$. The measurements at $t = 2$ and $t = 3$ are lost (the sensor dropped out); measurements arrive at $t = 1$ and $t = 4$.

1. What should the filter do at a time step without a measurement?
2. Compute the predicted variance, the gain and the updated variance for $t = 1, 2, 3, 4$.
3. Compare the gain at $t = 4$ with the gain at $t = 1$. Explain.
:::

:::{dropdown} Solution
1. Predict as usual and **skip the update**: $\mu_{t|t} = \mu_{t|t-1}$ and $\sigma^2_{t|t} = \sigma^2_{t|t-1}$. Formally this is an update with $r = \infty$, so $K_t = 0$. There is no need to invent a measurement.
2. | $t$ | $\sigma^2_{t\mid t-1}$ | $K_t$ | $\sigma^2_{t\mid t}$ |
   |---|---|---|---|
   | 1 | 2 | 2/3 | 0.667 |
   | 2 | 1.667 | – (no data) | 1.667 |
   | 3 | 2.667 | – (no data) | 2.667 |
   | 4 | 3.667 | 0.786 | 0.786 |
3. $K_4 = 0.786 > K_1 = 0.667$. During the dropout the variance kept growing by $q$ per step, so when data returns the filter trusts it more and catches up quickly. This is automatic: no special logic is needed beyond skipping the update.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with code
var, q, r = 1.0, 1.0, 1.0
for t, has_measurement in [(1, True), (2, False), (3, False), (4, True)]:
    P = var + q
    K = P / (P + r) if has_measurement else 0.0
    var = (1 - K) * P
    print(f"t={t}: predicted {P:.3f}, gain {K:.3f}, updated {var:.3f}")
```

:::{admonition} Review problem 2: Two sensors, one update or two?
:class: note
Two independent sensors measure the same scalar state at the same time. The prediction is $\mathcal N(0, 4)$. Sensor A reports $y_A = 2$ with $r_A = 1$; sensor B reports $y_B = -1$ with $r_B = 4$.

1. **Stacked update.** Treat $\mathbf y = [y_A, y_B]^\top$ as one measurement with $\mathbf H = [1, 1]^\top$ and $\mathbf R = \operatorname{diag}(1, 4)$. Use the information form to find the posterior.
2. **Sequential update.** Update with A, then use the result as the prediction for an update with B.
3. Do the answers agree? When would they not?
:::

:::{dropdown} Solution
1. Precisions add: $1/\sigma^2 = 1/4 + 1/1 + 1/4 = 1.5$, so $\sigma^2 = 0.667$. The mean is the precision-weighted average:

   $$
   \mu = \frac{0.25 \times 0 + 1 \times 2 + 0.25 \times (-1)}{1.5} = 1.167 .
   $$
2. After A: $K = 4/5 = 0.8$, $\mu = 1.6$, $\sigma^2 = 0.8$. After B: $K = 0.8/4.8 = 1/6$, $\mu = 1.6 + \tfrac16(-1 - 1.6) = 1.167$, $\sigma^2 = 0.8 \times \tfrac56 = 0.667$.
3. They agree exactly. Sequential updates are allowed whenever the sensor noises are **independent** (diagonal $\mathbf R$), and they avoid inverting a large $\mathbf S_t$. If the noises are correlated (for example two sensors sharing a power supply that injects the same interference), the sequential version double-counts information; decorrelate first or use the stacked update. The order of the sequential updates does not matter.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with code: stacked matrix update vs two scalar updates
mu, P = np.array([0.0]), np.array([[4.0]])
H, R, y = np.array([[1.0], [1.0]]), np.diag([1.0, 4.0]), np.array([2.0, -1.0])
S = H @ P @ H.T + R; K = P @ H.T @ np.linalg.inv(S)
print("stacked:   ", (mu + K @ (y - H @ mu)).item(), ((np.eye(1) - K @ H) @ P).item())
m, v = 0.0, 4.0
for yi, ri in [(2.0, 1.0), (-1.0, 4.0)]:
    k = v / (v + ri); m, v = m + k * (yi - m), (1 - k) * v
print("sequential:", m, v)
```

::::{admonition} Review problem 3: Find the bug
:class: note
A student's 1-D filter runs, but after a while its estimate stops responding to the measurements, even though $q = 0.1 > 0$ and $r = 1$. One step of the code is

```python
mu_pred, var_pred = mu, var + q        # predict
K = var / (var + r)                    # gain
mu = mu_pred + K * (y - mu_pred)       # update the mean
var = (1 - K) * var                    # update the variance
```

Find the bug and explain the symptom. What should the gain settle at?
::::

:::{dropdown} Solution
The gain and the variance update use `var`, the **previous posterior** variance, instead of `var_pred`. The process noise $q$ is computed but never used, so the filter behaves as if $q = 0$: the variance only shrinks, the gain falls like $1/t$, and the filter turns into a running average of all past measurements. It stops following a state that moves.

Fix: use `var_pred` in both places,

```python
K = var_pred / (var_pred + r)
var = (1 - K) * var_pred
```

The gain then settles at $K_\infty = 0.270$ (the steady state of [the Kalman gain chapter](05-kalman-gain.md) for $q = 0.1$, $r = 1$).
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with code: the gain after 100 steps, buggy and fixed
def final_gain(buggy, q=0.1, r=1.0, steps=100):
    var = 1.0
    for _ in range(steps):
        var_pred = var + q
        P = var if buggy else var_pred
        K = P / (P + r)
        var = (1 - K) * P
    return K
print(f"fixed: K = {final_gain(False):.3f};  buggy: K = {final_gain(True):.4f} (about 1/t)")
```

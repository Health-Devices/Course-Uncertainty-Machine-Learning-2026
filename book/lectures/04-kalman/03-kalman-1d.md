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

# The one-dimensional Kalman filter

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, band, C
```

The scalar case strips the Kalman filter down to its essentials. Every matrix becomes a number, and the update becomes a weighted average that you can compute by hand.

## Model and algorithm

Take a random walk observed with noise, where $q_t$ and $r_t$ are the **noise variances**:

$$
z_t = z_{t-1} + w_t,\quad w_t \sim \mathcal N(0,q_t),
\qquad\qquad
y_t = z_t + v_t,\quad v_t \sim \mathcal N(0,r_t).
$$

Compared with the matrix filter, $\boldsymbol\mu_{t|t}\to \mu_{t|t}$ and $\boldsymbol\Sigma_{t|t}\to \sigma^2_{t|t}$; $F_t=H_t=1$; there are no inputs, so $\hat y_t = \mu_{t|t-1}$; and $S_t = \sigma^2_{t|t-1}+r_t$.

:::{admonition} 1-D Kalman filter
:class: tip
**Initialize:** $z_0\sim\mathcal N(\mu_0,\sigma_0^2)$. For $t=1,\dots,T$:

- **Predict:** $\quad\mu_{t|t-1}=\mu_{t-1|t-1}, \qquad \sigma^2_{t|t-1}=\sigma^2_{t-1|t-1}+q_t$
- **Update:**

  $$
  K_t=\frac{\sigma^2_{t|t-1}}{\sigma^2_{t|t-1}+r_t},
  \qquad
  \mu_{t|t}=\mu_{t|t-1}+K_t\,(y_t-\mu_{t|t-1}),
  $$

  $$
  \sigma^2_{t|t}=(1-K_t)\,\sigma^2_{t|t-1}
  $$
:::

The variance $q_t$ makes uncertainty **grow** over time (prediction). The variance $r_t$ controls how much we **trust** each measurement (update).

### The filter as a feedback loop

Engineers often draw the filter as a block diagram. Written for a general scalar model ($z_t = F z_{t-1} + b + w_t$, $y_t = H z_t + v_t$), it has two separate paths:

```{image} ../../images/kf-1d-loop.svg
:alt: Block diagram of the one-dimensional Kalman filter. Top, the variance path: the predicted variance, the gain and the updated variance form a loop that uses no data. Bottom, the data path: the measurement minus the predicted measurement gives the innovation, which is multiplied by the gain and added to the predicted mean to give the estimate; the estimate is delayed one step, moved by the dynamics, and fed back as the next predicted mean.
:class: diagram
:width: 90%
:align: center
```

- The **data path** (bottom) is a feedback loop, like a control system: the filter predicts the next measurement, compares it with the real one, and corrects its estimate by a fraction $K_t$ of the error. This is the structure of a state **observer** in control engineering.
- The **variance path** (top) contains no data. It decides how large that fraction is.

:::::{container} mcq
Two engineers run the same standard linear 1-D Kalman filter, with the same **fixed** $q$, $r$ and $\sigma_0^2$ and no outlier rejection, on different recordings. One recording is calm, the other full of outliers. After 20 steps, how do their gains $K_{20}$ compare?

::::{container} mcq-option
The noisy recording has the larger gain, because the filter has more to correct.
:::{container} mcq-why
Large innovations produce large *corrections* $K_t\tilde y_t$, but the gain itself does not see the data.
:::
::::
::::{container} mcq-option
The noisy recording has the smaller gain, because the filter learns to distrust the sensor.
:::{container} mcq-why
A standard Kalman filter cannot learn this: $r$ is fixed, and the variance path has no input from the data. (Adaptive filters that re-estimate $r$ exist, but they are a different algorithm.)
:::
::::
::::{container} mcq-option correct
They are exactly equal.
:::{container} mcq-why
Right. The gain is computed on the variance path, which uses only $q$, $r$ and $\sigma_0^2$. Both runs start from the same $\sigma_0^2$, and no measurement ever enters the variance recursion, so the two runs have the same variance and gain at **every** step, not just at step 20. The earlier measurements change only the mean. The whole gain sequence could have been computed before either recording was made.

This holds only for the standard linear filter. The covariance, and therefore the gain, does depend on the data in an EKF (the Jacobians are evaluated at the estimate), in adaptive filters that re-estimate $q$ or $r$ from the innovations, and when measurements are rejected by a gate or missing (those steps skip the update).
:::
::::
:::::

## The update is a product of two Gaussians

In one dimension there is a shortcut. Bayes' rule says the posterior is proportional to prediction times likelihood:

$$
p(z_t\mid y_{1:t}) \;\propto\; \underbrace{\mathcal N(z_t;\ \mu_{t|t-1},\ \sigma^2_{t|t-1})}_{\text{prediction}} \times \underbrace{\mathcal N(y_t;\ z_t,\ r_t)}_{=\ \mathcal N(z_t;\ y_t,\ r_t)} .
$$

The product of two Gaussians in $z_t$ is again Gaussian: **precisions add** and the mean is the **precision-weighted average**. Renaming and simplifying,

$$
\sigma^2_{t|t}=\frac{\sigma^2_{t|t-1}\, r_t}{\sigma^2_{t|t-1}+r_t}=(1-K_t)\,\sigma^2_{t|t-1},
\qquad
\mu_{t|t}=\frac{r_t\,\mu_{t|t-1}+\sigma^2_{t|t-1}\,y_t}{\sigma^2_{t|t-1}+r_t}=\mu_{t|t-1}+K_t(y_t-\mu_{t|t-1}).
$$

The 1-D prediction is Corollary 2 with $A=1$, $b=0$ and $\Sigma_{y|x}=q_t$.

## A worked step

Model: $w_t\sim\mathcal N(0,0.2^2)$ and $v_t\sim\mathcal N(0,0.5^2)$. Suppose that at $t-1$ we have $\mu_{t-1|t-1}=2.0$ and $\sigma^2_{t-1|t-1}=0.3^2=0.09$, and the measurement $y_t=2.6$ arrives.

| Step | Calculation |
|---|---|
| Predict | $\mu_{t|t-1}=2.0$, $\quad\sigma^2_{t|t-1}=0.09+0.04=0.13$, $\quad\hat y_t=2.0$ |
| Innovation | $\tilde y_t=y_t-\hat y_t=0.6$ |
| Update | $S_t=0.13+0.25=0.38$, $\quad K_t=0.13/0.38=0.342$ |
| | $\mu_{t|t}=2.0+0.342\cdot0.6=2.205$, $\quad\sigma^2_{t|t}=(1-K_t)\,0.13=0.0855$ |

The same step in code:

```{code-cell} ipython3
:tags: [hide-input]
mu, var = 2.0, 0.3**2          # posterior at t-1
q, r = 0.2**2, 0.5**2          # process and measurement noise variances
y = 2.6                        # new measurement

mu_pred, var_pred = mu, var + q          # predict
K = var_pred / (var_pred + r)            # gain
mu_post = mu_pred + K * (y - mu_pred)    # update
var_post = (1 - K) * var_pred

print(f"K = {K:.3f},  posterior mean = {mu_post:.3f},  posterior variance = {var_post:.4f}")
print(f"posterior variance < min(prediction, sensor) = {min(var_pred, r)}: {var_post < min(var_pred, r)}")
```

:::{important}
$0.0855 < \min(0.13,\ 0.25)$: the posterior is **more certain than both** the prediction and the measurement. Changing $y_t$ would change $\mu_{t|t}$ but **not** $K_t$ or $\sigma^2_{t|t}$. The gain and the variance never depend on the data.
:::

:::::{container} mcq
In the worked step, the measurement had been $y_t = 1.4$ instead of $2.6$. What changes?

::::{container} mcq-option
The gain becomes negative, because the measurement is below the prediction.
:::{container} mcq-why
The gain is always between 0 and 1 here. The *innovation* becomes negative ($-0.6$), so the correction points down.
:::
::::
::::{container} mcq-option correct
Only the mean: $\mu_{t|t} = 2.0 + 0.342 \times (-0.6) = 1.795$. The gain and the variance stay the same.
:::{container} mcq-why
Right. The estimate moves down by the same amount it moved up before; $K_t = 0.342$ and $\sigma^2_{t|t} = 0.0855$ do not change.
:::
::::
::::{container} mcq-option
The mean and the variance both change, because the measurement is further from the truth.
:::{container} mcq-why
The filter does not know the truth, and the variance formula $(1-K_t)\sigma^2_{t|t-1}$ contains no measurement.
:::
::::
:::::

:::{admonition} Problem 3.1 with numbers (final revision problem)
:class: note
Take the model of Problem 3.1 in [the first chapter](01-bayesian-filtering.md), $z_{t+1}=z_t+q_t$ and $y_t=z_t+r_t$, with $Q=1$, $R=4$, $\hat z_{0|0}=5$, $P_{0|0}=2$. The measurement $y_1=11$ arrives.

1. Compute the prediction $\hat z_{1|0}$, $P_{1|0}$.
2. Compute the gain, the innovation, $\hat z_{1|1}$ and $P_{1|1}$.
3. Is the innovation surprisingly large?
:::

:::{dropdown} Solution
1. **Predict:** $\hat z_{1|0} = \hat z_{0|0} = 5$ and $P_{1|0} = P_{0|0} + Q = 3$. The best guess is unchanged, but the uncertainty has grown from 2 to 3.
2. **Update:** $K_1 = 3/(3+4) = 3/7 \approx 0.429$; since $R > P_{1|0}$, the filter trusts the prediction a little more than the measurement. The innovation is $11 - 5 = 6$, so

   $$
   \hat z_{1|1} = 5 + \tfrac{3}{7}\times 6 \approx 7.57,
   \qquad
   P_{1|1} = \big(1-\tfrac37\big)\times 3 = \tfrac{12}{7} \approx 1.71 .
   $$

   Check with precisions: $1/P_{1|1} = 1/3 + 1/4 = 7/12$. The posterior variance, $1.71$, is smaller than both $3$ and $4$.
3. The innovation variance is $S_1 = 3 + 4 = 7$, so the innovation is $6/\sqrt 7 \approx 2.3$ standard deviations from zero (normalized innovation squared $36/7 \approx 5.1 > 3.84$, outside the 95% range). One such value proves nothing, but many of them would mean that $Q$ or $R$ is too small. The chapter [Tuning and failure modes](06-tuning-failure-modes.md) turns this into a test.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check the numbers
P, Q, R, z, y = 2.0, 1.0, 4.0, 5.0, 11.0
P_pred = P + Q; K = P_pred / (P_pred + R)
print(f"K = {K:.4f}, z = {z + K * (y - z):.4f}, P = {(1 - K) * P_pred:.4f}, NIS = {(y - z)**2 / (P_pred + R):.3f}")
```

## Example: tracking the robot

The robot moves with a known speed $s$ plus a random disturbance, and a GPS reads its position:

$$
z_t = z_{t-1} + s\,\Delta t + w_t,\qquad y_t=z_t+v_t
\quad\Rightarrow\quad F_t=1,\ b_t=s\Delta t,\ Q_t=q,\ H_t=1,\ R_t=r.
$$

The known drift $s\Delta t$ moves the mean but adds no uncertainty. We simulate the robot and run the filter with $q=0.05$, $r=1$ and a prior variance $\sigma_0^2=1$.

```{code-cell} ipython3
:tags: [hide-input]
from kalman import kf_1d   # the 1-D filter above, as a function

rng = np.random.default_rng(4)
T, s, dt = 60, 0.5, 1.0
q, r = 0.05, 1.0

# simulate the robot and its GPS
w = rng.normal(0, 1, T)                       # standard normal draws, reused below
v = rng.normal(0, 1, T)
z = np.cumsum(s * dt + np.sqrt(q) * w)        # true positions
y = z + np.sqrt(r) * v                        # GPS readings

means, variances, gains, _, _ = kf_1d(y, q, r, mu0=0.0, var0=1.0, drift=s * dt)

rmse = lambda e: np.sqrt(np.mean(e**2))
print(f"RMSE of raw measurements: {rmse(y - z):.2f}")
print(f"RMSE of filtered estimate: {rmse(means - z):.2f}")
print(f"gain: K_1 = {gains[0]:.2f}, K_T = {gains[-1]:.2f}")
```

Now vary the **sensor noise** $r$. The same random draws are scaled, so only the noise level changes.

```{code-cell} ipython3
:tags: [hide-input]
t = np.arange(1, T + 1)

def build(r_val):
    y_r = z + np.sqrt(r_val) * v
    m, var_, k, _, _ = kf_1d(y_r, q, r_val, mu0=0.0, var0=1.0, drift=s * dt)
    traces = [
        band(t, m, np.sqrt(var_), name="±2σ band"),
        go.Scatter(x=t, y=y_r, mode="markers", name="GPS measurement",
                   marker=dict(color=C["meas"], size=6, opacity=0.6)),
        go.Scatter(x=t, y=z, name="true position", line=dict(color=C["truth"], width=2)),
        go.Scatter(x=t, y=m, name="Kalman estimate", line=dict(color=C["post"], width=3)),
    ]
    title = (f"steady-state gain K = {k[-1]:.2f}  ·  RMSE: measurements {rmse(y_r - z):.2f}, "
             f"filter {rmse(m - z):.2f}")
    return traces, title

fig = slider_figure([0.1, 0.25, 0.5, 1, 2, 4, 8], build, label="sensor noise variance r", active=3)
fig.update_xaxes(title="time step t")
fig.update_yaxes(title="position", range=[-6, 38])
show(fig, height=540)
```

What to look for:

- At $r=1$ the filter's error is about **a third** of the raw measurement error.
- $K_t$ starts at about $0.5$ (because $\sigma_0^2=1\approx r$) and settles near $0.2$ within a few steps; the $\pm2\sigma$ band then has constant width.
- $1/K_\infty\approx5$: the filter behaves like an average over the last five or so measurements, while following the known drift exactly.
- A noisier sensor lowers the gain, so the filter averages over more measurements; a precise sensor pushes the gain towards 1 and the estimate towards the measurements.

:::::{container} mcq
The robot is given a new command and now moves twice as fast (the known speed $s$ doubles). What happens to the filter's gain?

::::{container} mcq-option
It increases, because the robot is harder to follow.
:::{container} mcq-why
The known motion is predicted exactly by the term $b_t = s\Delta t$. Only the *unknown* part, the disturbance with variance $q$, creates uncertainty.
:::
::::
::::{container} mcq-option correct
It does not change.
:::{container} mcq-why
Right. A known input moves the mean and adds no uncertainty, so $\sigma^2_{t|t-1}$, and therefore $K_t$, are unchanged.
:::
::::
::::{container} mcq-option
It decreases, because the prediction is more informative.
:::{container} mcq-why
The prediction's uncertainty is set by $q$ and the previous variance, not by how fast the robot moves.
:::
::::
:::::

:::::{container} mcq
At $r = 1$ the gain settles at $K_\infty \approx 0.2$. Roughly how many recent measurements does the estimate average over?

::::{container} mcq-option
About 2
:::{container} mcq-why
A gain of 0.5 would correspond to about 2. With $K=0.2$ each new measurement gets weight 0.2, and older ones fade by a factor $0.8$ per step.
:::
::::
::::{container} mcq-option correct
About 5
:::{container} mcq-why
Right. The steady-state filter is an exponential moving average with weight $K_\infty$ on the newest measurement; its effective memory is about $1/K_\infty = 5$ steps.
:::
::::
::::{container} mcq-option
All measurements since the start, equally weighted
:::{container} mcq-why
That would happen with $q = 0$ (a static state), where the gain keeps falling like $1/t$. With $q > 0$ old measurements are forgotten.
:::
::::
:::::

## Check your understanding

:::{admonition} Problem 3.2: Kalman gain properties
:class: note
The scalar Kalman gain is $K_t = \dfrac{\Sigma_{t|t-1}}{\Sigma_{t|t-1} + R}$.

1. What happens to $K_t$ if $R \to 0$ (very accurate measurements)?
2. What happens to $K_t$ if $R \to \infty$ (very noisy measurements)?
3. What happens to $K_t$ if $\Sigma_{t|t-1} \to 0$ (very confident prediction)?
4. Interpret the Kalman gain as a confidence-weighted average.
:::

:::{dropdown} Solution
1. $R \to 0$: $K_t \to 1$. The filter trusts the measurement fully and sets the estimate equal to it.
2. $R \to \infty$: $K_t \to 0$. The filter ignores the measurement and keeps its prediction.
3. $\Sigma_{t|t-1} \to 0$: $K_t \to 0$. The filter is already confident and does not correct based on the measurement.
4. The update can be written as

   $$
   \hat z_{t|t} = (1-K_t)\,\hat z_{t|t-1} + K_t\, y_t ,
   $$

   a weighted average of prediction and measurement. The weights depend on their relative confidence (inverse noise levels): the more certain source gets the larger weight.
:::

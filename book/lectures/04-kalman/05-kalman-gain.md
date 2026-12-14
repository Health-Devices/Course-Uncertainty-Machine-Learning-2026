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

# Understanding the Kalman gain

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from bookplot import show, slider_figure, C
from kalman import kf_1d
```

The gain

$$
\mathbf K_t = \boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top \big(\mathbf H_t \boldsymbol\Sigma_{t|t-1} \mathbf H_t^\top + \mathbf R_t\big)^{-1}
$$

decides how far the estimate moves towards each new measurement:

$$
\boldsymbol\mu_{t|t} = \boldsymbol\mu_{t|t-1} + \mathbf K_t \underbrace{(\mathbf y_t - \hat{\mathbf y}_t)}_{\text{innovation } \tilde{\mathbf y}_t}.
$$

The innovation $\tilde{\mathbf y}_t$ is the "surprise" in the measurement. A large gain means trusting the measurement more; a small gain means trusting the prediction more. This chapter looks at the gain in four ways: as the **optimal blend**, as a **ratio of uncertainties**, as something that **does not depend on the data**, and as a sequence that **converges to a steady state**.

In one dimension the update is a weighted average, and the gain is the weight on the measurement:

```{image} ../../images/kf-gain-blend.svg
:alt: Diagram of the Kalman update as a blend. The prediction, weighted by one minus K, and the measurement, weighted by K, are added to give the estimate. A scale below runs from K equal to 0, keep the prediction, through K equal to 0.5, equal trust, to K equal to 1, copy the measurement.
:class: diagram
:width: 85%
:align: center
```

## Why this gain? The minimum-variance blend

Take the scalar case with $H_t=1$. Any blend $\mu_{t|t}=(1-K)\,\mu_{t|t-1}+K\,y_t$ looks reasonable. If the prediction error and the measurement error are independent, the error variance of the blend is

$$
\sigma^2_{t|t}(K)=(1-K)^2\,\sigma^2_{t|t-1}+K^2\,r_t,
\qquad
\frac{d\sigma^2_{t|t}}{dK}=0\ \Rightarrow\ K_t=\frac{\sigma^2_{t|t-1}}{\sigma^2_{t|t-1}+r_t}.
$$

The figure fixes the prediction variance at $\sigma^2_{t|t-1}=1$. Move the slider to change the sensor variance $r_t$ and watch the minimum move.

```{code-cell} ipython3
:tags: [hide-input]
var_pred = 1.0
Kgrid = np.linspace(0, 1, 201)

def build(r):
    from_pred = (1 - Kgrid) ** 2 * var_pred
    from_meas = Kgrid**2 * r
    total = from_pred + from_meas
    K_opt = var_pred / (var_pred + r)
    v_opt = (1 - K_opt) * var_pred
    traces = [
        go.Scatter(x=Kgrid, y=from_pred, name="(1−K)² σ²_pred  (prediction error)",
                   line=dict(color=C["pred"], dash="dash")),
        go.Scatter(x=Kgrid, y=from_meas, name="K² r  (measurement error)",
                   line=dict(color=C["meas"], dash="dash")),
        go.Scatter(x=Kgrid, y=total, name="total error variance", line=dict(color=C["post"], width=4)),
        go.Scatter(x=[K_opt], y=[v_opt], mode="markers", name="Kalman gain (minimum)",
                   marker=dict(color=C["gain"], size=14, symbol="diamond")),
    ]
    return traces, f"r = {r:g}:  Kalman gain K = {K_opt:.3f},  minimum error variance = {v_opt:.3f}"

fig = slider_figure([0.1, 0.25, 0.5, 1, 2, 4, 10], build, label="sensor variance r", active=3)
fig.update_xaxes(title="blend weight K  (0 = keep prediction, 1 = take measurement)")
fig.update_yaxes(title="error variance of the blend", range=[0, 2])
show(fig, height=520)
```

- At $K=0$ we keep the prediction (error $\sigma^2_{t|t-1}$); at $K=1$ we take the measurement (error $r_t$).
- In between, the two independent errors partly cancel. The minimum is exactly the Kalman gain, and there $\sigma^2_{t|t}=(1-K_t)\sigma^2_{t|t-1}$, below both end points.
- In the matrix case the gain minimizes the trace of the posterior covariance: this is the **MMSE** property of the Kalman filter.

:::{dropdown} Derivation: optimality of the gain (matrix form)
Consider *any* linear update $\boldsymbol\mu_{t|t}=\boldsymbol\mu_{t|t-1}+\mathbf K(\mathbf y_t-\hat{\mathbf y}_t)$. The estimation error is

$$
\mathbf e_{t|t}=(\mathbf I-\mathbf K\mathbf H_t)\,\mathbf e_{t|t-1}-\mathbf K\,\mathbf r_t ,
$$

with $\mathbf e_{t|t-1}$ and $\mathbf r_t$ independent, so its covariance is (Joseph form)

$$
\boldsymbol\Sigma_{t|t}(\mathbf K)=(\mathbf I-\mathbf K\mathbf H_t)\,\boldsymbol\Sigma_{t|t-1}(\mathbf I-\mathbf K\mathbf H_t)^\top+\mathbf K\mathbf R_t\mathbf K^\top .
$$

Minimize the mean squared error $\operatorname{tr}\boldsymbol\Sigma_{t|t}(\mathbf K)$:

$$
\frac{\partial\operatorname{tr}\boldsymbol\Sigma_{t|t}}{\partial\mathbf K}
=-2(\mathbf I-\mathbf K\mathbf H_t)\boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top+2\mathbf K\mathbf R_t=\mathbf 0
\quad\Rightarrow\quad
\mathbf K\underbrace{(\mathbf H_t\boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top+\mathbf R_t)}_{\mathbf S_t}=\boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top .
$$

Hence $\mathbf K_t=\boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top\mathbf S_t^{-1}$ and $\boldsymbol\Sigma_{t|t}(\mathbf K_t)=(\mathbf I-\mathbf K_t\mathbf H_t)\boldsymbol\Sigma_{t|t-1}$. In the scalar case this is the formula above. The Joseph form is valid for any $\mathbf K$ and is numerically more robust than $(\mathbf I-\mathbf K_t\mathbf H_t)\boldsymbol\Sigma_{t|t-1}$.
:::

## The gain depends only on relative uncertainty

Dividing numerator and denominator by $r_t$,

$$
K_t = \frac{\sigma_{t|t-1}^2}{\sigma_{t|t-1}^2 + r_t}=\frac{\lambda}{1+\lambda},\qquad \lambda=\frac{\sigma^2_{t|t-1}}{r_t}.
$$

```{code-cell} ipython3
:tags: [hide-input]
lam = np.logspace(-2, 2, 300)
fig = go.Figure()
fig.add_trace(go.Scatter(x=lam, y=lam / (1 + lam), name="K = λ/(1+λ)", line=dict(color=C["gain"], width=4)))
for x0, label in [(0.05, "confident prediction,<br>noisy sensor: K≈0"), (1, "equal: K = 0.5"),
                  (20, "uncertain prediction,<br>accurate sensor: K≈1")]:
    fig.add_trace(go.Scatter(x=[x0], y=[x0 / (1 + x0)], mode="markers+text", text=[label],
                             textposition="bottom right" if x0 < 10 else "bottom left",
                             marker=dict(size=11, color=C["truth"]), showlegend=False))
fig.update_xaxes(type="log", title="λ = prediction variance / sensor variance")
fig.update_yaxes(title="Kalman gain K", range=[-0.05, 1.05])
fig.update_layout(title="The gain is a function of the variance ratio only")
show(fig, height=430)
```

- $\sigma_{t|t-1}^2 \ll r_t$ (confident prediction, noisy sensor): $K_t \approx 0$, so $\mu_{t|t} \approx \mu_{t|t-1}$.
- $\sigma_{t|t-1}^2 = r_t$: $K_t = 0.5$, so $\mu_{t|t} = 0.5\,\mu_{t|t-1} + 0.5\,y_t$.
- $\sigma_{t|t-1}^2 \gg r_t$ (uncertain prediction, accurate sensor): $K_t \approx 1$, so $\mu_{t|t} \approx y_t$.
- Doubling both variances leaves $K_t$ unchanged; only the posterior width doubles.

:::::{container} mcq
Prediction and sensor are equally uncertain ($\sigma^2_{t|t-1} = r$), so $K_t = 0.5$. You replace the sensor by one whose noise **variance** is four times smaller. What is the new gain (for the same prediction)?

::::{container} mcq-option
$0.5$, because the prediction has not changed
:::{container} mcq-why
The gain depends on the *ratio* of the two variances, and the sensor's variance has changed.
:::
::::
::::{container} mcq-option correct
$0.8$
:::{container} mcq-why
Right. $\lambda = \sigma^2_{t|t-1}/r = 4$, so $K = 4/5 = 0.8$. The filter now trusts the measurement four times as much as the prediction.
:::
::::
::::{container} mcq-option
$1$, because the sensor is now better than the prediction
:::{container} mcq-why
$K = 1$ only for a perfect sensor ($r = 0$). A better but noisy sensor still leaves some weight on the prediction.
:::
::::
::::{container} mcq-option
$0.25$
:::{container} mcq-why
That would correspond to $\lambda = 1/3$, a sensor *worse* than the prediction. A sensor four times worse would give $\lambda = 1/4$ and $K = 0.2$.
:::
::::
:::::

## A common misconception: "a big surprise increases the gain"

The gain depends on $\boldsymbol\Sigma_{t|t-1}$, $\mathbf H_t$ and $\mathbf R_t$ only, **never on the innovation**. To see this, run the same filter on two data sets that differ only by an outlier at $t=10$:

```{code-cell} ipython3
:tags: [hide-input]
rng = np.random.default_rng(1)
T, q, r = 30, 0.1, 1.0
z = np.cumsum(rng.normal(0, np.sqrt(q), T))
y_clean = z + rng.normal(0, np.sqrt(r), T)
y_outlier = y_clean.copy()
y_outlier[9] += 8.0                                  # one bad measurement at t = 10

m_clean, _, K_clean, e_clean, S_clean = kf_1d(y_clean, q, r, mu0=0.0, var0=1.0)
m_out, _, K_out, e_out, S_out = kf_1d(y_outlier, q, r, mu0=0.0, var0=1.0)

print("identical gain sequences:", np.allclose(K_clean, K_out))
print(f"gain at t=10: {K_out[9]:.2f};  innovation: {e_out[9]:.1f} "
      f"= {e_out[9] / np.sqrt(S_out[9]):.1f} predicted standard deviations")
print(f"jump in the estimate at t=10: {m_out[9] - m_clean[9]:.2f}  (= K × extra innovation = {K_out[9] * 8:.2f})")
print("extra error afterwards decays by (1-K) per step:",
      np.round((m_out[9:15] - m_clean[9:15]) / (m_out[9] - m_clean[9]), 2))
```

```{code-cell} ipython3
:tags: [hide-input]
t = np.arange(1, T + 1)
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.08)
fig.add_trace(go.Scatter(x=t, y=z, name="true state", line=dict(color=C["truth"])), 1, 1)
fig.add_trace(go.Scatter(x=t, y=y_outlier, mode="markers", name="measurements (with outlier)",
                         marker=dict(color=C["meas"], size=7)), 1, 1)
fig.add_trace(go.Scatter(x=t, y=m_clean, name="estimate without outlier",
                         line=dict(color=C["grey"], dash="dash")), 1, 1)
fig.add_trace(go.Scatter(x=t, y=m_out, name="estimate with outlier", line=dict(color=C["post"], width=3)), 1, 1)
fig.add_trace(go.Scatter(x=t, y=K_clean, name="gain (both runs)", line=dict(color=C["gain"], width=3)), 2, 1)
fig.update_yaxes(title_text="state", row=1, col=1)
fig.update_yaxes(title_text="gain K", range=[0, 0.6], row=2, col=1)
fig.update_xaxes(title_text="time step t", row=2, col=1)
fig.update_layout(title="Same gains, different corrections")
show(fig, height=560)
```

- A surprise produces a large **correction** $\mathbf K_t\tilde{\mathbf y}_t$, not a different gain.
- **The estimate reacts linearly** to the outlier, and the extra error then decays by a factor $(1-K)$ per step.
- **This linear reaction is the filter's sensitivity to outliers.** The outlier is many predicted standard deviations away, which is practically impossible under the model, yet it gets the same weight as any other measurement. Its influence grows with its size. Robust filters (gating, heavy-tailed noise models) address exactly this.

:::::{container} mcq
The outlier had been **twice as large** (16 units instead of 8). How large is the jump in the estimate at $t = 10$?

::::{container} mcq-option
The same, because the gain is the same
:::{container} mcq-why
The gain is the same, but the jump is gain × innovation, and the innovation is twice as large.
:::
::::
::::{container} mcq-option correct
Twice as large, about $0.27 \times 16 \approx 4.4$
:::{container} mcq-why
Right. The update is linear in the measurement, so the influence of an outlier grows without limit as it grows. That is why real trackers reject measurements that are too far from the prediction (gating).
:::
::::
::::{container} mcq-option
Smaller, because the filter recognizes the outlier as implausible
:::{container} mcq-why
A standard Kalman filter has no such mechanism. It never checks whether a measurement is plausible unless you add a gate or a robust noise model.
:::
::::
:::::

## Extreme cases

**Perfect measurements, $\mathbf R_t \to \mathbf 0$.** $\mathbf K_t\mathbf H_t \to \mathbf I$ on the measured subspace. If $\mathbf H_t$ is square and invertible, $\mathbf K_t \to \mathbf H_t^{-1}$ and $\boldsymbol\mu_{t|t}\to\mathbf H_t^{-1}\mathbf y_t$: the filter trusts the measurement fully.

**Perfect model, $\mathbf Q_t \to \mathbf 0$.** Prediction adds no uncertainty, so $\boldsymbol\Sigma_{t|t}$ keeps shrinking and $\mathbf K_t \to \mathbf 0$ **as $t\to\infty$**. In the scalar case $K_t=\sigma_0^2/(t\,\sigma_0^2+r)\approx1/t$, which is a running average. Early gains can still be large if $\boldsymbol\Sigma_0$ is large.

:::{important}
A filter with $\mathbf Q_t=\mathbf 0$ eventually **stops listening to measurements**. A small positive $\mathbf Q_t$ is often added on purpose, even for nearly static states. The chapter [Tuning and failure modes](06-tuning-failure-modes.md) shows what goes wrong otherwise.
:::

:::::{container} mcq
A thermometer measures the temperature of a large water tank that does not change ($q = 0$), with $r = 4$ and a very vague prior. After 100 measurements, what does the filter's estimate equal?

::::{container} mcq-option correct
Almost exactly the average of the 100 measurements
:::{container} mcq-why
Right. With $q = 0$ and $\sigma_0^2 \to \infty$ the gain is $K_t = 1/t$, which is the recursive formula for a running average. The variance is $r/t = 0.04$.
:::
::::
::::{container} mcq-option
The last measurement
:::{container} mcq-why
That would require $K_t = 1$. Here the gain has fallen to $1/100$.
:::
::::
::::{container} mcq-option
An exponentially weighted average of the last few measurements
:::{container} mcq-why
That is the steady state of a filter with $q > 0$. With $q = 0$ there is no steady gain: every measurement keeps equal weight.
:::
::::
:::::

## Gain evolution and the steady-state filter

The variance recursion contains **no data**:

$$
P_{t+1}=\underbrace{(1-K_t)P_t}_{\sigma^2_{t|t}}+q=\frac{P_t\,r}{P_t+r}+q,\qquad P_t=\sigma^2_{t|t-1}.
$$

So the whole gain schedule can be computed offline, before any measurement arrives. It also converges to a fixed value $K_\infty$ from **any** starting variance $\sigma_0^2$. Move the slider to change the process noise $q$ (with $r=1$):

```{code-cell} ipython3
:tags: [hide-input]
def gain_sequence(q, r, var0, n=30):
    var, gains = var0, []
    for _ in range(n):
        P = var + q
        K = P / (P + r)
        var = (1 - K) * P
        gains.append(K)
    return np.array(gains)

r_fixed = 1.0
steps = np.arange(1, 31)

def build(q):
    P_inf = (q + np.sqrt(q**2 + 4 * q * r_fixed)) / 2
    K_inf = P_inf / (P_inf + r_fixed)
    traces = []
    for var0, dash in [(100.0, "solid"), (1.0, "dash"), (0.01, "dot")]:
        traces.append(go.Scatter(x=steps, y=gain_sequence(q, r_fixed, var0), name=f"σ₀² = {var0:g}",
                                 line=dict(color=C["gain"], dash=dash, width=3)))
    traces.append(go.Scatter(x=[1, 30], y=[K_inf, K_inf], name="steady state K∞",
                             line=dict(color=C["orange"], width=2)))
    return traces, f"q = {q:g}, r = 1:  steady-state gain K∞ = {K_inf:.3f}"

fig = slider_figure([0.001, 0.01, 0.05, 0.1, 0.5, 1, 5], build, label="process noise q", active=3)
fig.update_xaxes(title="time step t")
fig.update_yaxes(title="Kalman gain K_t", range=[0, 1.02])
show(fig, height=500)
```

For a time-invariant system the **steady-state Kalman filter** simply uses $K_\infty$ from the start. For the scalar random walk the fixed point can be found in closed form; in the matrix case it solves the **discrete algebraic Riccati equation (DARE)**. Both agree:

```{code-cell} ipython3
:tags: [hide-input]
from scipy.linalg import solve_discrete_are

q, r = 0.1, 1.0
P = (q + np.sqrt(q**2 + 4 * q * r)) / 2                       # closed form (derivation below)
P_dare = solve_discrete_are(np.array([[1.0]]), np.array([[1.0]]),
                            np.array([[q]]), np.array([[r]]))[0, 0]   # F=1, H=1 (passed as F^T, H^T)
print(f"predicted variance P: closed form {P:.4f}, DARE {P_dare:.4f}")
print(f"steady-state gain K = P/(P+r) = {P / (P + r):.4f}")
```

:::{dropdown} Derivation: steady-state gain of the scalar random walk
At the fixed point $P_{t+1}=P_t=P$:

$$
P(P+r)=P\,r+q(P+r)\;\Rightarrow\;P^2-qP-qr=0
\;\Rightarrow\;
P=\frac{q+\sqrt{q^2+4qr}}{2},
\qquad
K_\infty=\frac{P}{P+r}.
$$

- Example: $q=0.1,\ r=1\Rightarrow P=0.370,\ K_\infty=0.270$.
- $q=r\Rightarrow K_\infty=(\sqrt5-1)/2\approx0.62$, and $q\to0\Rightarrow K_\infty\to0$.
- The map $P_t\mapsto P_{t+1}$ is increasing with slope $r^2/(P_t+r)^2<1$, so it converges to $P$ from any $\sigma_0^2$.
:::

:::::{container} mcq
In the figure, the three curves start from very different prior variances $\sigma_0^2$. What does $\sigma_0^2$ change about the steady-state gain $K_\infty$?

::::{container} mcq-option
A larger $\sigma_0^2$ gives a larger $K_\infty$.
:::{container} mcq-why
A larger $\sigma_0^2$ gives larger gains at the *start*, but the curves meet.
:::
::::
::::{container} mcq-option correct
Nothing: $K_\infty$ depends only on $q$ and $r$.
:::{container} mcq-why
Right. The prior affects only the transient. $K_\infty$ solves $P^2 - qP - qr = 0$, which contains no $\sigma_0^2$.
:::
::::
::::{container} mcq-option
It decides whether the gain converges at all.
:::{container} mcq-why
The recursion converges from any starting variance; the slope of the map is below 1.
:::
::::
:::::

:::{admonition} Problem 3.3 (problem set): Covariance evolution
:class: note
Starting with $\Sigma_{0|0} = 100$ (very uncertain), $Q = 0.01$ and $R = 4$ for the scalar random walk $z_{t+1}=z_t+q_t$, $y_t=z_t+r_t$:

1. Compute $\Sigma_{1|0}$ (predicted variance).
2. Compute $K_1$.
3. Compute $\Sigma_{1|1}$ (updated variance).
4. Repeat for $t=2,3,4$ and describe the trend.
5. At what iteration does steady state occur?
:::

:::{dropdown} Solution
1. $\Sigma_{1|0} = \Sigma_{0|0} + Q = 100 + 0.01 = 100.01$.
2. $K_1 = \dfrac{100.01}{100.01 + 4} \approx 0.9615$.
3. $\Sigma_{1|1} = (1-K_1)\,\Sigma_{1|0} \approx 0.0385 \times 100.01 \approx 3.85$.
4. Continuing:

   | $t$ | $\Sigma_{t\mid t-1}$ | $K_t$ | $\Sigma_{t\mid t}$ |
   |---|---|---|---|
   | 1 | 100.01 | 0.962 | 3.85 |
   | 2 | 3.86 | 0.491 | 1.96 |
   | 3 | 1.97 | 0.330 | 1.32 |
   | 4 | 1.33 | 0.250 | 1.00 |

   The variance drops sharply at the first measurement (the prior was very uncertain), then more slowly. While $Q$ is negligible, $\Sigma_{t|t}\approx R/t$, the variance of an average of $t$ measurements.
5. The steady state is reached when the variance added by $Q$ at each prediction balances the reduction from each update. The fixed point is

   $$
   \Sigma_{\infty|\infty-1}=\frac{Q+\sqrt{Q^2+4QR}}{2}\approx 0.205,
   \qquad K_\infty\approx 0.049,
   \qquad \Sigma_{\infty|\infty}\approx 0.195 .
   $$

   Because $Q$ is small compared with $R$, convergence is slow: the gain is within 5% of $K_\infty$ after about 38 steps and within 1% after about 54.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with code
S, Q, R = 100.0, 0.01, 4.0
K_inf = None
for t in range(1, 61):
    P = S + Q
    K = P / (P + R)
    S = (1 - K) * P
    if t <= 4 or t in (10, 20, 40, 60):
        print(f"t={t:2d}: predicted {P:8.4f}, gain {K:.4f}, updated {S:.4f}")
P_inf = (Q + np.sqrt(Q**2 + 4 * Q * R)) / 2
print(f"steady state: predicted {P_inf:.4f}, gain {P_inf / (P_inf + R):.4f}")
```


:::{admonition} Worked example: designing the filter for a target gain
:class: note
A sensor has noise variance $r = 1$. You want a steady-state filter that moves halfway towards every new measurement, $K_\infty = 0.5$. Which process noise $q$ gives this gain? What is the steady-state estimation variance?
:::

:::{dropdown} Solution
$K_\infty = P/(P+r) = 0.5$ requires $P = r = 1$. Put $P = 1$ in the fixed-point equation $P^2 - qP - qr = 0$:

$$
1 - q - q = 0 \quad\Rightarrow\quad q = 0.5 .
$$

The steady-state estimation variance is $\sigma^2_{t|t} = (1-K_\infty)P = 0.5$. In practice $q$ is a design knob: it sets how quickly the filter forgets, and therefore its effective memory ($1/K_\infty = 2$ measurements here).
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check: run the gain recursion with q = 0.5, r = 1
print("gain after 30 steps:", round(gain_sequence(0.5, 1.0, 100.0)[-1], 4))
```

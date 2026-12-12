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

# Tuning and failure modes

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from bookplot import show, slider_figure, band, C
from kalman import kf_1d, kf_predict, kf_update

rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
```

The Kalman filter is optimal **if the model is right**. In practice you have to choose the initial conditions $\boldsymbol\mu_0$, $\boldsymbol\Sigma_0$ and the noise covariances $\mathbf Q_t$, $\mathbf R_t$ yourself. This chapter shows what each choice does, what a badly tuned filter looks like, and how to detect problems without knowing the true state.

## Initial conditions: $\boldsymbol\Sigma_0$ and $\boldsymbol\mu_0$

Suppose the initial guess $\mu_0=0$ is wrong: the true state starts near 5. The slider changes how confident the filter is in that wrong guess.

```{code-cell} ipython3
:tags: [hide-input]
rng = np.random.default_rng(7)
T0, q0, r0 = 40, 0.01, 0.25
z0 = 5 + np.cumsum(rng.normal(0, np.sqrt(q0), T0))
y0 = z0 + rng.normal(0, np.sqrt(r0), T0)
t0 = np.arange(1, T0 + 1)

def build(var0):
    m, v, k, _, _ = kf_1d(y0, q0, r0, mu0=0.0, var0=var0)
    within = np.flatnonzero(np.abs(m - z0) < 2 * np.sqrt(v))
    traces = [
        band(t0, m, np.sqrt(v)),
        go.Scatter(x=t0, y=y0, mode="markers", name="measurements",
                   marker=dict(color=C["meas"], size=6, opacity=0.6)),
        go.Scatter(x=t0, y=z0, name="true state", line=dict(color=C["truth"], width=2)),
        go.Scatter(x=t0, y=m, name="estimate", line=dict(color=C["post"], width=3)),
    ]
    return traces, f"σ₀² = {var0:g}:  first gain K₁ = {k[0]:.2f},  error after 10 steps = {abs(m[9] - z0[9]):.2f}"

fig = slider_figure([0.001, 0.01, 0.1, 1, 10, 1000], build, label="prior variance σ₀²", fmt="{:g}", active=1)
fig.update_xaxes(title="time step t")
fig.update_yaxes(title="state", range=[-1, 7])
show(fig, height=500)
```

- With an **overconfident** prior (small $\sigma_0^2$) the first gain is tiny and the filter needs many steps to "unlearn" the wrong prior.
- With a **diffuse** prior (large $\sigma_0^2$) the first gain is close to 1 and the filter jumps onto the first measurement.
- **When in doubt, choose $\boldsymbol\Sigma_0$ large.**

A wrong $\boldsymbol\mu_0$ is also forgotten. Two filters that differ only in $\mu_0$ see the same data and have the same gains, so their difference obeys $e_t=(1-K_t)F_t\,e_{t-1}$ and shrinks **geometrically**:

```{code-cell} ipython3
:tags: [hide-input]
m_a, *_ = kf_1d(y0, q0, r0, mu0=0.0, var0=1.0)
m_b, *_ = kf_1d(y0, q0, r0, mu0=100.0, var0=1.0)
diff = np.abs(m_b - m_a)
for t in [1, 5, 10, 20, 40]:
    print(f"t = {t:2d}: difference between the two estimates = {diff[t - 1]:.2e}")
```

Both effects are **transients**, provided that the model is right and $K_\infty>0$.

## Choosing $\mathbf R_t$

$\mathbf R_t$ should describe the real sensor noise. If you choose it **too small**, $K\approx1$ and the estimate copies the measurement noise. **Too large**, and $K\approx0$: the estimate is smooth but lags. Here a long random walk with true $r=1$ is filtered with different assumed values of $r$:

```{code-cell} ipython3
:tags: [hide-input]
rng = np.random.default_rng(3)
T, q_true, r_true = 5000, 0.05, 1.0
z = np.cumsum(rng.normal(0, np.sqrt(q_true), T))
y = z + rng.normal(0, np.sqrt(r_true), T)

r_assumed = np.logspace(-2, 2, 41)
errors = [rmse(kf_1d(y, q_true, r_a, 0.0, 1.0)[0] - z) for r_a in r_assumed]
best = r_assumed[int(np.argmin(errors))]
print(f"lowest RMSE at assumed r = {best:.2f} (true r = {r_true})")
```

```{code-cell} ipython3
:tags: [hide-input]
fig = go.Figure(go.Scatter(x=r_assumed, y=errors, mode="lines+markers", line=dict(color=C["post"], width=3),
                           name="RMSE of the estimate"))
fig.add_vline(x=r_true, line=dict(color=C["truth"], dash="dash"), annotation_text="true r")
fig.update_xaxes(type="log", title="r assumed by the filter")
fig.update_yaxes(title="RMSE")
fig.update_layout(title="The true measurement noise gives the lowest error", showlegend=False)
show(fig, height=400)
```

## Choosing $\mathbf Q_t$: a manoeuvring target

$\mathbf Q_t$ describes how much the true motion can deviate from the model. Below, a target moves with constant velocity, then **turns around** at $t=40$. The filter uses a constant-velocity model with random-acceleration noise of intensity $q_a$:

$$
\mathbf F=\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix},\qquad
\mathbf Q=q_a\begin{bmatrix}\Delta t^4/4&\Delta t^3/2\\ \Delta t^3/2&\Delta t^2\end{bmatrix},\qquad
\mathbf H=[1\ \ 0].
$$

```{code-cell} ipython3
:tags: [hide-input]
def run_cv_filter(y, q_a, r, dt=1.0, mu0=(0.0, 0.0), Sigma0=None):
    """Constant-velocity Kalman filter; returns means, covariances, innovations, S."""
    F = np.array([[1, dt], [0, 1]])
    Q = q_a * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
    H, R = np.array([[1.0, 0.0]]), np.array([[r]])
    mu, Sigma = np.array(mu0, float), (np.diag([10.0, 10.0]) if Sigma0 is None else Sigma0)
    out_mu, out_Sigma, innov, S_all = [], [], [], []
    for yt in y:
        mu, Sigma = kf_predict(mu, Sigma, F, Q)
        e = yt - (H @ mu)[0]
        mu, Sigma, K, S = kf_update(mu, Sigma, np.array([yt]), H, R)
        out_mu.append(mu); out_Sigma.append(Sigma); innov.append(e); S_all.append(S[0, 0])
    return np.array(out_mu), np.array(out_Sigma), np.array(innov), np.array(S_all)

# true motion: velocity +1, then -0.8 after t = 40; measurement noise variance 4
rng = np.random.default_rng(11)
Tm, r_m = 100, 4.0
vel = np.where(np.arange(Tm) < 40, 1.0, -0.8)
pos = np.cumsum(vel)
y_m = pos + rng.normal(0, np.sqrt(r_m), Tm)
```

```{code-cell} ipython3
:tags: [hide-input]
tm = np.arange(1, Tm + 1)

def build(q_a):
    mu, Sig, _, _ = run_cv_filter(y_m, q_a, r_m)
    sd = np.sqrt(Sig[:, 0, 0])
    traces = [
        band(tm, mu[:, 0], sd),
        go.Scatter(x=tm, y=y_m, mode="markers", name="measurements",
                   marker=dict(color=C["meas"], size=5, opacity=0.5)),
        go.Scatter(x=tm, y=pos, name="true position", line=dict(color=C["truth"], width=2)),
        go.Scatter(x=tm, y=mu[:, 0], name="estimate", line=dict(color=C["post"], width=3)),
    ]
    after = slice(40, 70)
    return traces, (f"q_a = {q_a:g}:  RMSE {rmse(mu[:, 0] - pos):.2f} overall, "
                    f"{rmse(mu[after, 0] - pos[after]):.2f} in the 30 steps after the turn")

fig = slider_figure([0, 1e-4, 1e-3, 0.01, 0.05, 0.2, 1, 5], build, label="process noise q_a",
                    fmt="{:g}", active=4)
fig.add_vline(x=40, line=dict(color=C["grey"], dash="dot"))
fig.update_xaxes(title="time step t")
fig.update_yaxes(title="position", range=[-12, 50])
show(fig, height=520)
```

- **$\mathbf Q_t$ too small:** the filter "knows" that the velocity cannot change, so it lags badly after the turn. With $q_a=0$ it never recovers.
- **$\mathbf Q_t$ too large:** it reacts instantly to the turn but is noisy everywhere else.
- $\mathbf Q_t$ and $\mathbf R_t$ act only through $\mathbf K_t$. Together they set the filter's **bandwidth**: responsiveness versus noise suppression.

## Checking a filter without ground truth: the NIS

In practice the true state is unknown, so RMSE cannot be computed. What we *can* check is whether each measurement is farther from its prediction than the filter's own uncertainty suggests. Before each update we know the innovation and its predicted covariance,

$$
\tilde{\mathbf y}_t=\mathbf y_t-\hat{\mathbf y}_t \quad\text{(measurement prediction error)},\qquad
\mathbf S_t=\Cov(\mathbf y_t\mid\mathbf y_{1:t-1})\quad\text{(predicted uncertainty)}.
$$

:::{admonition} Normalized innovation squared (NIS)
:class: tip
$$
\epsilon_t=\tilde{\mathbf y}_t^\top\mathbf S_t^{-1}\tilde{\mathbf y}_t,
\qquad\text{scalar case: }\ \epsilon_t=\left(\frac{\tilde y_t}{\sqrt{S_t}}\right)^2 .
$$

For one measurement, the NIS is the **squared number of predicted standard deviations** between the measurement and its prediction. Example: $\tilde y_t=3$ m and $\sqrt{S_t}=2$ m give $\epsilon_t=(3/2)^2=2.25$, an error of 1.5 predicted standard deviations.
:::

How to interpret it:

- Under a correct linear-Gaussian model with consistent initialization, $\epsilon_t\sim\chi^2_{n_y}$ and $\E[\epsilon_t]=n_y$, where $n_y$ is the number of measurement components.
- For $n_y=1$, about 95% of values should satisfy $\epsilon_t\le3.84$, equivalently $|\tilde y_t|\le1.96\sqrt{S_t}$. Occasional exceedances are expected.
- Over many steps, an average $\bar\epsilon\gg n_y$ suggests underestimated uncertainty, bias or model mismatch; $\bar\epsilon\ll n_y$ suggests overestimated uncertainty.

**No true state is needed**: we compare each measurement with its prediction *before* the update. Here is the NIS of the manoeuvring-target filter, tuned ($q_a=0.05$) and assuming a perfect model ($q_a=0$):

```{code-cell} ipython3
:tags: [hide-input]
for q_a in [0.05, 0.0]:
    _, _, e, S = run_cv_filter(y_m, q_a, r_m)
    nis = e**2 / S
    print(f"q_a = {q_a:<5}: mean NIS = {nis.mean():6.2f},  "
          f"share above the 95% line (3.84) = {np.mean(nis > 3.84):.0%}")
```

```{code-cell} ipython3
:tags: [hide-input]
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                    subplot_titles=("Estimate with q_a = 0: confidently wrong after the turn",
                                    "NIS: the health check that needs no ground truth"))
mu0_, Sig0_, e0_, S0_ = run_cv_filter(y_m, 0.0, r_m)
mu5_, _, e5_, S5_ = run_cv_filter(y_m, 0.05, r_m)
fig.add_trace(band(tm, mu0_[:, 0], np.sqrt(Sig0_[:, 0, 0]), name="±2σ (q_a = 0)",
                   color="rgba(234,88,12,0.25)"), 1, 1)
fig.add_trace(go.Scatter(x=tm, y=pos, name="true position", line=dict(color=C["truth"])), 1, 1)
fig.add_trace(go.Scatter(x=tm, y=mu0_[:, 0], name="estimate, q_a = 0", line=dict(color=C["orange"], width=3)), 1, 1)
fig.add_trace(go.Scatter(x=tm, y=e5_**2 / S5_, name="NIS, q_a = 0.05", line=dict(color=C["post"])), 2, 1)
fig.add_trace(go.Scatter(x=tm, y=e0_**2 / S0_, name="NIS, q_a = 0", line=dict(color=C["orange"])), 2, 1)
fig.add_hline(y=3.84, line=dict(color=C["truth"], dash="dash"), row=2, col=1)
fig.update_yaxes(title_text="position", row=1, col=1)
fig.update_yaxes(title_text="NIS (log scale)", type="log", row=2, col=1)
fig.update_xaxes(title_text="time step t", row=2, col=1)
show(fig, height=640)
```

## Innovations, consistency and divergence

With $\mathbf Q_t=\mathbf 0$ the filter believes its model is perfect. Then $\boldsymbol\Sigma_{t|t}\to\mathbf 0$ and $\mathbf K_t\to\mathbf 0$, so after the manoeuvre it is **confidently wrong**: a thin uncertainty band, far from the truth. This is called **filter divergence**.

Under a correct model the innovations are white, $\tilde{\mathbf y}_t\sim\mathcal N(\mathbf 0,\mathbf S_t)$, and about 5% of NIS values lie above the 95% line. The diverging filter exceeds the line most of the time after the turn. Because the truth is unknown in practice, **innovation monitoring is the real-time health check** of a deployed filter.

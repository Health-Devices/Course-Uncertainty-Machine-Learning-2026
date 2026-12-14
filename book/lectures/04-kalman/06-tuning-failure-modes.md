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

:::::{container} mcq
You have no idea where the target starts. Which initialization is safest?

::::{container} mcq-option
$\boldsymbol\mu_0 = \mathbf 0$ with a small $\boldsymbol\Sigma_0$, so the filter starts stable
:::{container} mcq-why
A small $\boldsymbol\Sigma_0$ says "I am sure the target is at $\mathbf 0$". The first gains are then tiny, and the filter takes a long time to move away from a wrong guess.
:::
::::
::::{container} mcq-option correct
Any reasonable $\boldsymbol\mu_0$ with a large $\boldsymbol\Sigma_0$
:::{container} mcq-why
Right. A large $\boldsymbol\Sigma_0$ makes the first gain close to 1, so the first measurement replaces the guess. The cost is a noisy first estimate, which the following steps quickly average out.
:::
::::
::::{container} mcq-option
$\boldsymbol\Sigma_0 = \mathbf 0$, so that the filter does not add uncertainty of its own
:::{container} mcq-why
With $\boldsymbol\Sigma_0 = \mathbf 0$ (and small $\mathbf Q$) the gain starts at zero, and the filter would ignore the first measurements entirely.
:::
::::
:::::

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

:::::{container} mcq
A filter's estimate jumps around almost as much as the raw measurements. Which mistake is most likely?

::::{container} mcq-option correct
$\mathbf R$ is set too small.
:::{container} mcq-why
Right. A too-small $\mathbf R$ makes the filter trust each measurement, so $K \approx 1$ and the estimate copies the measurement noise. (A too-large $\mathbf Q$ has the same effect, since only the ratio matters.)
:::
::::
::::{container} mcq-option
$\mathbf R$ is set too large.
:::{container} mcq-why
A too-large $\mathbf R$ gives a small gain and a smooth, lagging estimate — the opposite symptom.
:::
::::
::::{container} mcq-option
$\boldsymbol\Sigma_0$ is set too large.
:::{container} mcq-why
A large $\boldsymbol\Sigma_0$ only affects the first few steps. A jittery estimate *throughout* points to the steady-state gain, which $\boldsymbol\Sigma_0$ does not change.
:::
::::
:::::

:::{admonition} Worked example: a detector that reports the wrong noise (final revision problem)
:class: note
A sensor's true noise variance is $R = 4$, but its data sheet reports $R = 0.25$, and the filter uses the reported value. The predicted variance is $P_{t|t-1} = 3$.

1. Compute the gain with the true and with the reported $R$.
2. What posterior variance does each filter report? What is the actual error variance of the second filter's estimate?
:::

:::{dropdown} Solution
1. True $R$: $K = 3/(3+4) = 0.429$. Reported $R$: $K = 3/(3+0.25) = 0.923$. The misinformed filter follows the measurement almost completely.
2. The correct filter reports $(1-K)P = 1.71$, and that is its real error variance. The misinformed filter reports $(1-0.923)\times 3 = 0.23$, but its estimate actually has error variance

   $$
   (1-K)^2 P + K^2 R_{\text{true}} = 0.077^2 \times 3 + 0.923^2 \times 4 \approx 3.43 .
   $$

   It is twice as wrong as the correct filter **and** claims to be about 15 times more certain. Overconfidence hurts twice: worse estimates, and error bars that hide it. The NIS below would expose it, because innovations would be much larger than $\mathbf S_t$ predicts.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check: reported vs actual error variance (any gain K: (1-K)^2 P + K^2 R_true)
P, R_true = 3.0, 4.0
for R_used in (4.0, 0.25):
    K = P / (P + R_used)
    print(f"R used {R_used:4}: K = {K:.3f}, reported variance {(1 - K) * P:.3f}, "
          f"actual variance {(1 - K)**2 * P + K**2 * R_true:.3f}")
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

:::::{container} mcq
A car tracker works well on the motorway but falls behind every time the car takes an exit ramp. What would you change first?

::::{container} mcq-option
Decrease $\mathbf R$
:::{container} mcq-why
That would also raise the gain, but $\mathbf R$ describes the sensor, which has not changed. The problem is the motion model.
:::
::::
::::{container} mcq-option correct
Increase $\mathbf Q$ (the acceleration noise $q_a$)
:::{container} mcq-why
Right. Lagging after a manoeuvre means that the model does not allow the velocity to change fast enough. A larger $\mathbf Q$ tells the filter that such changes are possible.
:::
::::
::::{container} mcq-option
Increase $\boldsymbol\Sigma_0$
:::{container} mcq-why
$\boldsymbol\Sigma_0$ helps only at the start. Each exit ramp happens later, when the filter is in steady state.
:::
::::
:::::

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

The NIS turns the filter into a self-checking loop:

```{image} ../../images/kf-nis-check.svg
:alt: Diagram of the NIS consistency check. The innovation and its covariance S give the NIS. Its average over a window is compared with the chi-squared distribution. If it is consistent, keep the tuning; if too large, increase Q or R or fix the model; if too small, decrease Q or R.
:class: diagram
:width: 100%
```

:::{admonition} Worked example: NIS for a 2-D measurement
:class: note
A radar measures range and bearing (after scaling). The innovation is $\tilde{\mathbf y}_t = [2,\ 1]^\top$ and its predicted covariance is $\mathbf S_t = \operatorname{diag}(4,\ 1)$. Compute the NIS. Is this measurement unusual at the 95% level?
:::

:::{dropdown} Solution
$\epsilon_t = \tilde{\mathbf y}_t^\top\mathbf S_t^{-1}\tilde{\mathbf y}_t = 2^2/4 + 1^2/1 = 2$. Each component is one predicted standard deviation from zero. With $n_y = 2$ the reference is $\chi^2_2$, whose mean is 2 and whose 95% point is $5.99$. This measurement is perfectly ordinary. (Using the 1-D threshold 3.84 for a 2-D measurement is a common mistake: the threshold grows with $n_y$.)
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check
from scipy.stats import chi2
e = np.array([2.0, 1.0]); S = np.diag([4.0, 1.0])
print(f"NIS = {e @ np.linalg.solve(S, e):.2f};  95% threshold for n_y = 2: {chi2.ppf(0.95, 2):.2f}")
```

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

:::::{container} mcq
Over 500 steps of a scalar filter ($n_y = 1$), the average NIS is 0.2. What does it suggest?

::::{container} mcq-option
The filter is excellent: small innovations mean small errors.
:::{container} mcq-why
A consistent filter has average NIS close to $n_y = 1$, not close to 0. Innovations that are much smaller than $\mathbf S_t$ predicts mean that the filter overstates its uncertainty.
:::
::::
::::{container} mcq-option correct
$\mathbf Q$ or $\mathbf R$ is too large: the filter is under-confident.
:::{container} mcq-why
Right. The measurements fall much closer to the predictions than the filter expects, so its error bars are too wide. Reducing $\mathbf Q$ or $\mathbf R$ would give a tighter, still honest, filter.
:::
::::
::::{container} mcq-option
The filter is diverging.
:::{container} mcq-why
A diverging filter has *large* innovations compared with $\mathbf S_t$, so its NIS is far *above* $n_y$.
:::
::::
:::::

:::::{container} mcq
Which situation does the NIS test **not** detect?

::::{container} mcq-option
A sensor whose noise is larger than $\mathbf R$ says
:::{container} mcq-why
That makes innovations larger than $\mathbf S_t$ predicts, so the NIS rises. It is detected.
:::
::::
::::{container} mcq-option
A target that manoeuvres more than $\mathbf Q$ allows
:::{container} mcq-why
The predictions then miss the measurements by more than expected, and the NIS rises. It is detected (see the figure).
:::
::::
::::{container} mcq-option correct
A constant bias shared by the sensor and the model, for example a GPS antenna mounted 1 m off the vehicle centre and never modelled
:::{container} mcq-why
Right. If every measurement and therefore every estimate is shifted by the same amount, the predictions still match the measurements and the innovations look healthy. The NIS checks consistency *between* model and data; it cannot see an error that both share. Detecting it requires an independent reference.
:::
::::
:::::

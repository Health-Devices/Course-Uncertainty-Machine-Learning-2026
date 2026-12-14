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

# Understanding the covariance

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, ellipse, C
np.set_printoptions(precision=4, suppress=True)
```

In the scalar filter, uncertainty is a single number. With several state variables it is a **covariance matrix**, and the off-diagonal entries turn out to be the most interesting part: they are how the filter learns about quantities it never measures.

## Reading a covariance matrix: uncertainty ellipses

For two variables,

$$
\boldsymbol\Sigma = \begin{bmatrix}\sigma_1^2 & \rho\,\sigma_1\sigma_2\\ \rho\,\sigma_1\sigma_2 & \sigma_2^2\end{bmatrix},
$$

and we draw it as the $2\sigma$ ellipse of $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$, which contains about 86% of the probability mass. Move the slider to change the **correlation** $\rho$. The means and variances are those of Problem 1.1 below: $\mu_1=1$, $\mu_2=2$, $\sigma_1^2=1$, $\sigma_2^2=2$.

```{code-cell} ipython3
:tags: [hide-input]
mu = np.array([1.0, 2.0])
s1, s2 = 1.0, np.sqrt(2.0)
std_draws = np.random.default_rng(0).standard_normal((400, 2))   # same draws for every rho

def build(rho):
    Sigma = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    samples = mu + std_draws @ np.linalg.cholesky(Sigma).T
    ex, ey = ellipse(mu, Sigma, k=2)
    vals, vecs = np.linalg.eigh(Sigma)
    axes = []
    for lam, vec in zip(vals, vecs.T):            # principal axes, half-length 2*sqrt(lambda)
        a = 2 * np.sqrt(lam) * vec
        axes.append(go.Scatter(x=[mu[0] - a[0], mu[0] + a[0]], y=[mu[1] - a[1], mu[1] + a[1]],
                               mode="lines", line=dict(color=C["grey"], dash="dot"),
                               showlegend=False, hoverinfo="skip"))
    traces = [
        go.Scatter(x=samples[:, 0], y=samples[:, 1], mode="markers", name="samples",
                   marker=dict(color=C["pred"], size=4, opacity=0.35)),
        go.Scatter(x=ex, y=ey, name="2σ ellipse", line=dict(color=C["post"], width=3)),
        *axes,
    ]
    title = (f"Cov(z₁,z₂) = ρσ₁σ₂ = {rho * s1 * s2:.2f}  ·  "
             f"area ∝ √det Σ = σ₁σ₂√(1−ρ²) = {s1 * s2 * np.sqrt(1 - rho**2):.2f}")
    return traces, title

rhos = [-0.9, -0.7, -0.5, -0.25, 0.0, 0.25, 0.5, 0.7, 0.9]
fig = slider_figure(rhos, build, label="correlation ρ", active=6)
fig.update_xaxes(title="z₁", range=[-3.5, 5.5])
fig.update_yaxes(title="z₂", range=[-2.5, 6.5], scaleanchor="x", scaleratio=1)
show(fig, height=600)
```

- The diagonal entries stretch the ellipse along the axes; the correlation $\rho$ **tilts** it.
- The principal axes (dotted) are the eigenvectors of $\boldsymbol\Sigma$, with half-lengths $2\sqrt{\lambda_i}$.
- The area is proportional to $\sqrt{\det\boldsymbol\Sigma}=\sigma_1\sigma_2\sqrt{1-\rho^2}$. Correlation **reduces** joint uncertainty: knowing one variable tells us something about the other.

:::::{container} mcq
An uncertainty ellipse runs from the upper left to the lower right. What does that tell you?

::::{container} mcq-option
$\sigma_1 > \sigma_2$
:::{container} mcq-why
The relative sizes of $\sigma_1$ and $\sigma_2$ decide which way an *untilted* ellipse is stretched. The tilt comes from the correlation.
:::
::::
::::{container} mcq-option correct
$\rho < 0$: when $z_1$ is above its mean, $z_2$ tends to be below its mean.
:::{container} mcq-why
Right. A tilt along the negative diagonal means negative correlation. Set $\rho = -0.7$ in the figure to see it.
:::
::::
::::{container} mcq-option
$\rho = 0$, because the ellipse is still centred at the mean
:::{container} mcq-why
Every ellipse is centred at the mean. With $\rho = 0$ its axes would be horizontal and vertical.
:::
::::
:::::

:::::{container} mcq
Keep $\sigma_1$ and $\sigma_2$ fixed. Which correlation gives the **smallest** ellipse area?

::::{container} mcq-option
$\rho = 0$
:::{container} mcq-why
With $\rho = 0$ the area is largest: $\sqrt{1-\rho^2}$ is 1.
:::
::::
::::{container} mcq-option correct
$\rho = 0.9$ (or $-0.9$)
:::{container} mcq-why
Right. The area is proportional to $\sqrt{1-\rho^2}$, which is $0.44$ for $|\rho| = 0.9$. Strongly correlated variables leave less room for joint uncertainty, even though each one alone is as uncertain as before.
:::
::::
::::{container} mcq-option
It does not depend on $\rho$, only on $\sigma_1$ and $\sigma_2$.
:::{container} mcq-why
The marginal spreads do not depend on $\rho$, but the joint area does: watch the title of the figure as you move the slider.
:::
::::
:::::

:::{admonition} Problem 1.1: A 2-D joint distribution
:class: note
Two random time series have means $\mu_1=1$, $\mu_2=2$, variances $\sigma_1^2=1$, $\sigma_2^2=2$, and correlation coefficient $\rho=0.5$.

1. Write the covariance matrix $\boldsymbol\Sigma$.
2. What is the covariance $\text{COV}(z_1, z_2)$?
3. Describe the shape of the 2-D Gaussian distribution (orientation, spread).
4. How would the shape change if $\rho = -0.5$? If $\rho = 0$?

Use the slider above to check your answers to 3 and 4.
:::

:::{dropdown} Solution
1. $$
   \boldsymbol\Sigma = \begin{bmatrix} \sigma_1^2 & \rho\sigma_1\sigma_2 \\ \rho\sigma_1\sigma_2 & \sigma_2^2 \end{bmatrix} = \begin{bmatrix} 1 & 0.707 \\ 0.707 & 2 \end{bmatrix}
   $$
2. $\text{COV}(z_1, z_2) = \rho \sigma_1 \sigma_2 = 0.5 \cdot 1 \cdot \sqrt{2} \approx 0.707$.
3. The density has elliptical contours centred at $(\mu_1, \mu_2) = (1, 2)$. With $\rho = 0.5 > 0$, the ellipse tilts along the positive diagonal. The spread is larger in the $z_2$ direction ($\sigma_2 = \sqrt{2}$) than in $z_1$ ($\sigma_1 = 1$).
4. With $\rho = -0.5$ the ellipse tilts along the negative diagonal (negative correlation). With $\rho = 0$ its axes align with the coordinate axes (no correlation).
:::

:::{admonition} Problem 1.2 (problem set): Covariance and correlation
:class: note
1. Define the sample covariance between two time series $z_1(t)$ and $z_2(t)$ with $N$ samples.
2. Define the correlation coefficient $\rho(z_1, z_2)$ and explain its range and interpretation.
3. If $\text{COV}(z_1, z_2) = 3.0$, $\sigma_1 = 2$ and $\sigma_2 = 3$, compute the correlation coefficient.
4. What does $\rho = 0.9$ imply about the relationship between $z_1$ and $z_2$?
:::

:::{dropdown} Solution
1. Sample covariance (biased estimator):

   $$
   \text{COV}(z_1, z_2) = \frac{1}{N} \sum_{t=1}^{N} \big(z_1(t) - \bar z_1\big)\big(z_2(t) - \bar z_2\big),
   $$

   where $\bar z_i$ is the sample mean. The unbiased version divides by $N-1$.
2. Correlation coefficient:

   $$
   \rho(z_1, z_2) = \frac{\text{COV}(z_1, z_2)}{\sigma_1 \sigma_2}, \qquad \rho \in [-1, 1].
   $$

   $\rho > 0$: positive relationship; $\rho < 0$: negative; $\rho = 0$: uncorrelated; $|\rho| = 1$: perfectly linear.
3. $\rho = \dfrac{3.0}{2 \times 3} = 0.5$.
4. A strong positive correlation: when $z_1$ is high, $z_2$ tends to be high too. The relationship is nearly, but not perfectly, linear. In a filter, this is what lets a measurement of $z_1$ correct $z_2$.
:::

## What prediction and update do to $\boldsymbol\Sigma$

Take a **constant-velocity** model with state $\mathbf z_t=[\text{position},\text{velocity}]^\top$, where only the position is measured:

$$
\mathbf F_t=\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix},
\qquad
\mathbf H_t=[1\ \ 0].
$$

Step through one cycle with the slider: three predictions without a measurement, then one position measurement. The dashed ellipse shows the previous stage.

```{code-cell} ipython3
:tags: [hide-input]
dt, q, R = 1.0, 0.2, 0.25
F = np.array([[1, dt], [0, 1]])
Q = q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
H = np.array([[1.0, 0.0]])

stages = [("start: posterior at t−1", np.diag([1.0, 0.5]))]
S0 = stages[0][1]
stages.append(("after F Σ Fᵀ (shear)", F @ S0 @ F.T))
stages.append(("after + Q (inflate): one prediction", stages[-1][1] + Q))
stages.append(("two predictions", F @ stages[-1][1] @ F.T + Q))
stages.append(("three predictions", F @ stages[-1][1] @ F.T + Q))
P = stages[-1][1]
K = P @ H.T / (H @ P @ H.T + R)
stages.append(("update with one position measurement", (np.eye(2) - K @ H) @ P))

def build(i):
    name, Sig = stages[i]
    ex, ey = ellipse([0, 0], Sig)
    traces = []
    if i > 0:
        px, py = ellipse([0, 0], stages[i - 1][1])
        traces.append(go.Scatter(x=px, y=py, name="previous stage",
                                 line=dict(color=C["grey"], dash="dash")))
    colour = C["post"] if "update" in name or i == 0 else C["pred"]
    traces.append(go.Scatter(x=ex, y=ey, name="2σ ellipse", fill="toself",
                             line=dict(color=colour, width=3),
                             fillcolor="rgba(37,99,235,0.12)" if colour == C["pred"] else "rgba(22,163,74,0.15)"))
    sp, sv = np.sqrt(np.diag(Sig))
    rho = Sig[0, 1] / (sp * sv)
    title = (f"{name}<br><sup>σ_position = {sp:.2f}, σ_velocity = {sv:.2f}, "
             f"correlation ρ = {rho:.2f}, √det Σ = {np.sqrt(np.linalg.det(Sig)):.2f}</sup>")
    return traces, title

labels = ["start", "F Σ Fᵀ", "+ Q", "2nd prediction", "3rd prediction", "update"]
fig = slider_figure(list(range(len(stages))), build, label="stage", fmt="{}")
for step, lab in zip(fig.layout.sliders[0].steps, labels):
    step.label = lab
fig.layout.sliders[0].currentvalue.visible = False
fig.update_xaxes(title="position error", range=[-7, 7])
fig.update_yaxes(title="velocity error", range=[-3.2, 3.2], scaleanchor="x", scaleratio=1)
show(fig, height=560)
```

- $\mathbf F_t\boldsymbol\Sigma\mathbf F_t^\top$ **shears** the ellipse: states with a larger velocity move further, so position and velocity become **correlated**. Since $\det\mathbf F_t=1$, the area does not change.
- Adding $\mathbf Q_t$ **inflates** the ellipse. This is the only source of new uncertainty.
- Without measurements the ellipse keeps growing. A single position measurement collapses it in position **and** in velocity.

:::::{container} mcq
The filter starts with a **diagonal** covariance (position and velocity uncorrelated) and a diagonal $\mathbf Q$. Which step creates the correlation between them?

::::{container} mcq-option correct
The multiplication by $\mathbf F$ in the prediction
:::{container} mcq-why
Right. $p_t = p_{t-1} + \Delta t\,v_{t-1}$: the new position depends on the old velocity, so $\mathbf F\boldsymbol\Sigma\mathbf F^\top$ has an off-diagonal term $\Delta t\,\Sigma_{vv}$.
:::
::::
::::{container} mcq-option
Adding $\mathbf Q$
:::{container} mcq-why
A diagonal $\mathbf Q$ adds variance to each component separately; it cannot create correlation.
:::
::::
::::{container} mcq-option
The update with the position measurement
:::{container} mcq-why
The update *uses* the correlation (to correct the velocity), but with a diagonal predicted covariance there would be nothing to use. The correlation must already be there.
:::
::::
:::::

## Why measuring position also reduces velocity uncertainty

Write the predicted covariance in blocks, $\boldsymbol\Sigma_{t|t-1}=\begin{bmatrix}\Sigma_{pp}&\Sigma_{pv}\\ \Sigma_{pv}&\Sigma_{vv}\end{bmatrix}$. With $\mathbf H_t=[1\ \ 0]$,

$$
S_t=\Sigma_{pp}+R_t,
\qquad
\mathbf K_t=\begin{bmatrix}K_p\\ K_v\end{bmatrix}=\frac{1}{\Sigma_{pp}+R_t}\begin{bmatrix}\Sigma_{pp}\\ \Sigma_{pv}\end{bmatrix},
$$

and the velocity variance after the update is

$$
\Sigma_{vv,\,t|t}=\Sigma_{vv}-\frac{\Sigma_{pv}^2}{\Sigma_{pp}+R_t},
\qquad
\frac{\Sigma_{vv,\,t|t}}{\Sigma_{vv}}=1-\rho^2K_p,
\qquad
\rho=\frac{\Sigma_{pv}}{\sqrt{\Sigma_{pp}\Sigma_{vv}}}.
$$

- The **velocity gain** $K_v$ is *linear* in the cross-covariance $\Sigma_{pv}$, which the prediction step created. It sets the direction and size of the velocity correction $K_v\tilde y_t$.
- The **reduction in velocity variance** is *quadratic* in $\Sigma_{pv}$. Positive and negative correlation remove the same amount, and the fraction removed is $\rho^2K_p$.
- If $\Sigma_{pv}=0$ ($\rho=0$), measuring position tells us **nothing** about velocity.

The diagram traces the information from the sensor to the velocity:

```{image} ../../images/kf-hidden-state.svg
:alt: Diagram of how a position measurement corrects velocity. The prediction step makes position depend on velocity, which creates the correlation Sigma p v. The sensor measures position only. The innovation is multiplied by the gain K p to correct position and by K v, proportional to Sigma p v, to correct velocity. If Sigma p v is zero, K v is zero.
:class: diagram
:width: 90%
:align: center
```

:::{admonition} Worked example: correcting a velocity you never measured
:class: note
After the prediction, $\boldsymbol\Sigma_{t|t-1} = \begin{bmatrix}4 & 2\\ 2 & 3\end{bmatrix}$ (position first), the position sensor has $R = 1$, and the innovation is $\tilde y_t = 2$.

1. Compute $K_p$ and $K_v$, and the corrections to position and velocity.
2. Compute the velocity variance after the update, and check it against $1-\rho^2K_p$.
3. What changes if $\Sigma_{pv} = -2$?
:::

:::{dropdown} Solution
1. $S_t = 4 + 1 = 5$, so $K_p = 4/5 = 0.8$ and $K_v = 2/5 = 0.4$. The position moves by $0.8 \times 2 = 1.6$ and the velocity by $0.4 \times 2 = 0.8$.
2. $\Sigma_{vv,\,t|t} = 3 - 2^2/5 = 2.2$. With $\rho = 2/\sqrt{4\times3} = 0.577$, $1 - \rho^2 K_p = 1 - 0.333\times0.8 = 0.733$, and indeed $2.2/3 = 0.733$: the measurement removed 27% of the velocity variance.
3. $K_v = -0.4$: the velocity correction changes sign ($-0.8$). The variance reduction is the same, $(-2)^2/5 = 0.8$, because it depends on $\Sigma_{pv}^2$.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check the worked example with the full matrix update
for Spv in (2.0, -2.0):
    P = np.array([[4.0, Spv], [Spv, 3.0]]); H = np.array([[1.0, 0.0]]); Rm = np.array([[1.0]])
    S = H @ P @ H.T + Rm; K = P @ H.T / S
    P_post = (np.eye(2) - K @ H) @ P
    print(f"Sigma_pv = {Spv:+.0f}: K = {K.ravel()}, corrections = {(2 * K).ravel()}, velocity variance after = {P_post[1, 1]:.3f}")
```

Let us check this on the covariance after three predictions from the figure above:

```{code-cell} ipython3
:tags: [hide-input]
P = stages[4][1]                                  # after three predictions
Spp, Spv, Svv = P[0, 0], P[0, 1], P[1, 1]
K_p, K_v = Spp / (Spp + R), Spv / (Spp + R)
rho = Spv / np.sqrt(Spp * Svv)

Svv_post = Svv - Spv**2 / (Spp + R)               # from the formula
Sigma_post = stages[5][1]                         # from the full matrix update

print(f"K_p = {K_p:.3f}, K_v = {K_v:.3f}, rho = {rho:.3f}")
print(f"velocity variance: before {Svv:.3f}, after {Sigma_post[1, 1]:.3f} (formula: {Svv_post:.3f})")
print(f"fraction kept: {Sigma_post[1, 1] / Svv:.3f}  vs  1 - rho^2 K_p = {1 - rho**2 * K_p:.3f}")
```

:::{important}
**Hidden (unmeasured) states are estimated through the correlations encoded in $\boldsymbol\Sigma$.** This is why a GPS that measures only position still lets a navigation filter estimate speed.
:::

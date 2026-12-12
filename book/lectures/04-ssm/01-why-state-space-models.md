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

# Why state space models?

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, C
```

Many engineering systems share the same difficulty: the quantity we care about is not the quantity we measure.

- **Tracking an aircraft.** Radar gives a noisy position, but the velocity is never measured.
- **Economic modelling.** We observe GDP, but the structural factors that drive it are hidden.
- **Robotics.** Sensors give readings, but the true pose of the robot is uncertain.

Three questions follow. How do we model a system when we see only *part* of its state? How do we handle noise in what we do see? And how do we use what we already know about the physics of the system?

:::{admonition} The state space idea
:class: important
Introduce a **latent (hidden) state** $\mathbf z_t$ and write down two models:

- a **transition model** $p(\mathbf z_t \mid \mathbf z_{t-1})$: how the state evolves;
- a **measurement model** $p(\mathbf y_t \mid \mathbf z_t)$: how the observations are produced from the state.
:::

## What makes state space models powerful?

1. **Separation of concerns.** The dynamics (what we believe happens) are modelled separately from the observations (what we see).
2. **A probabilistic framework.** Uncertainty in the state is part of the model, so it can be quantified in a principled way.
3. **Recursive inference.** Efficient online algorithms exist: the Kalman filter for linear-Gaussian models and particle filters for the rest.
4. **Generality.** ARIMA models, hidden Markov models and dynamic linear models are all special cases.

In short, state space models let us reason about **what we don't see** from **what we do see**.

## Classical time series: the AR(p) model

The autoregressive model of order $p$ predicts the next value from the last $p$ values:

$$
y_t = \phi_1 y_{t-1} + \phi_2 y_{t-2} + \cdots + \phi_p y_{t-p} + \epsilon_t,
\qquad \epsilon_t \sim \mathcal N(0, \sigma^2).
$$

It is useful, but it has clear limitations:

- everything is directly observed;
- there is no natural way to include external inputs;
- missing data are hard to handle;
- there is no distinction between the **true state** and a **noisy measurement** of it.

## AR(2) as a state space model

An AR(2) model looks back two steps, so a single number $y_t$ is not enough to predict the future. The trick is to **stack the memory into a state vector**.

**Step 1: define the hidden state.**

$$
\mathbf z_t = \begin{bmatrix} y_t \\ y_{t-1} \end{bmatrix}.
$$

**Step 2: write the transition.** The first row is the AR(2) equation; the second row just copies $y_{t-1}$ down:

$$
\mathbf z_t =
\underbrace{\begin{bmatrix} \phi_1 & \phi_2 \\ 1 & 0 \end{bmatrix}}_{\mathbf F}
\mathbf z_{t-1} + \mathbf q_t,
\qquad
\mathbf q_t = \begin{bmatrix} \epsilon_t \\ 0 \end{bmatrix} \sim \mathcal N(\mathbf 0, \mathbf Q),
\qquad
\mathbf Q = \begin{bmatrix} \sigma_\epsilon^2 & 0 \\ 0 & 0 \end{bmatrix}.
$$

**Step 3: write the observation.** We observe the first component, with no measurement noise:

$$
y_t = \underbrace{\begin{bmatrix} 1 & 0 \end{bmatrix}}_{\mathbf H} \mathbf z_t + r_t,
\qquad r_t \sim \mathcal N(0, R), \qquad R = 0.
$$

This is a state space model. The matrix $\mathbf F$ is called the **companion matrix** of the AR polynomial. The same construction works for any order $p$: the state holds the last $p$ values.

The two forms generate exactly the same series when they are driven by the same noise:

```{code-cell} ipython3
:tags: [hide-input]
phi1, phi2, sigma = 0.7, -0.3, 1.0
T = 200
rng = np.random.default_rng(42)
eps = sigma * rng.standard_normal(T)

# AR(2) written directly
y_ar = np.zeros(T)
for t in range(2, T):
    y_ar[t] = phi1 * y_ar[t-1] + phi2 * y_ar[t-2] + eps[t]

# The same model in state space form
F = np.array([[phi1, phi2], [1.0, 0.0]])
H = np.array([1.0, 0.0])
z = np.zeros(2)
y_ss = np.zeros(T)
for t in range(2, T):
    z = F @ z + np.array([eps[t], 0.0])
    y_ss[t] = H @ z

print(f"largest difference between the two series: {np.max(np.abs(y_ar - y_ss)):.1e}")
```

### Stability is an eigenvalue question

Once the model is in state space form, its long-run behaviour is read from the **eigenvalues of $\mathbf F$**. These are the roots of $\lambda^2 - \phi_1 \lambda - \phi_2 = 0$. If every eigenvalue lies inside the unit circle the series is stationary; complex eigenvalues produce oscillations; an eigenvalue outside the circle makes the series explode.

Move the slider through four choices of $(\phi_1, \phi_2)$.

```{code-cell} ipython3
:tags: [hide-input]
from plotly.subplots import make_subplots

cases = {
    "A": (0.7, -0.3, "complex roots, |λ| = 0.55: short memory"),
    "B": (0.5, 0.3, "real roots 0.85 and −0.35: smooth, persistent"),
    "C": (1.6, -0.9, "complex roots, |λ| = 0.95: near-periodic oscillation"),
    "D": (0.6, 0.45, "a root at 1.035, outside the circle: explodes"),
}
T = 150
e = np.random.default_rng(7).standard_normal(T)
circle = np.exp(1j * np.linspace(0, 2 * np.pi, 200))

def build(case):
    p1, p2, note = cases[case]
    F = np.array([[p1, p2], [1.0, 0.0]])
    z, y = np.zeros(2), np.zeros(T)
    for t in range(T):
        z = F @ z + np.array([e[t], 0.0])
        y[t] = z[0]
    lam = np.linalg.eigvals(F)
    items = [
        (go.Scatter(x=np.arange(T), y=y, mode="lines", line=dict(color=C["pred"], width=1.5),
                    name="y_t", showlegend=False), 1, 1),
        (go.Scatter(x=circle.real, y=circle.imag, mode="lines", line=dict(color=C["grey"], dash="dot"),
                    name="unit circle", showlegend=False), 1, 2),
        (go.Scatter(x=lam.real, y=lam.imag, mode="markers", marker=dict(size=12, color=C["meas"], symbol="x"),
                    name="eigenvalues of F", showlegend=False), 1, 2),
    ]
    return items, f"φ₁ = {p1}, φ₂ = {p2}: {note}"

fig = slider_figure(list(cases), build, label="case", fmt="{}", rows=1, cols=2,
                    column_widths=[0.68, 0.32],
                    subplot_titles=("a sample path", "eigenvalues of F"))
fig.update_xaxes(title_text="t", row=1, col=1)
fig.update_xaxes(title_text="Re λ", range=[-1.3, 1.3], row=1, col=2)
fig.update_yaxes(title_text="Im λ", range=[-1.3, 1.3], scaleanchor="x2", row=1, col=2)
show(fig, height=440)
```

In case C the eigenvalues have angle $\pm 0.57$ rad, so the series oscillates with a period of about $2\pi / 0.57 \approx 11$ steps. In case D the path looks reasonable for a while and then runs away: that is what an eigenvalue of $1.035$ does over 150 steps.

## Why the distinction between state and measurement matters

The AR model has no place for sensor noise. Suppose the AR(2) process from above is real, but we measure it with a noisy sensor, $y_t = s_t + r_t$ with $r_t \sim \mathcal N(0, R)$. In state space form this is a one-line change: set $R > 0$. If instead we ignore the noise and fit an AR(2) model to the measurements by least squares, the estimated coefficients are **biased toward zero**, and the bias grows with $R$.

```{code-cell} ipython3
:tags: [hide-input]
phi1, phi2 = 0.7, -0.3
N = 20000
rng = np.random.default_rng(1)
s = np.zeros(N + 200)
e = rng.standard_normal(N + 200)
for t in range(2, N + 200):
    s[t] = phi1 * s[t-1] + phi2 * s[t-2] + e[t]
s = s[200:]                                  # drop the start-up transient
r_noise = np.random.default_rng(2).standard_normal(N)

def ls_ar2(y):
    X = np.c_[y[1:-1], y[:-2]]
    return np.linalg.lstsq(X, y[2:], rcond=None)[0]

def build(R):
    y = s + np.sqrt(R) * r_noise
    p = ls_ar2(y)
    k = np.arange(120)
    items = [
        go.Scatter(x=k, y=y[k], mode="markers", marker=dict(color=C["meas"], size=5),
                   name="measurement y_t"),
        go.Scatter(x=k, y=s[k], mode="lines", line=dict(color=C["truth"], width=1.5),
                   name="hidden AR(2) state s_t"),
    ]
    return items, (f"R = {R:g}: least squares on y gives φ̂ = ({p[0]:.2f}, {p[1]:.2f}); "
                   f"true (0.70, −0.30)")

fig = slider_figure([0, 0.25, 1, 4], build, label="R (measurement noise variance)", active=2)
fig.update_xaxes(title_text="t")
fig.update_yaxes(title_text="value", range=[-7, 7])
show(fig, height=430)
```

The estimates are computed from 20 000 samples, so the gap is bias, not random error. With $R = 1$ (noise variance about two thirds of the signal variance of 1.5) the fitted model loses most of its structure. A state space model avoids this because it keeps the noise-free state $s_t$ and the noisy measurement $y_t$ apart; the Kalman filter then estimates $s_t$ from $y_{1:t}$.

## Check your understanding

**Problem 1.** Write the AR(3) model $y_t = \phi_1 y_{t-1} + \phi_2 y_{t-2} + \phi_3 y_{t-3} + \epsilon_t$ in state space form. Give $\mathbf z_t$, $\mathbf F$, $\mathbf H$ and $\mathbf Q$.

:::{dropdown} Solution
Stack the last three values: $\mathbf z_t = [y_t,\ y_{t-1},\ y_{t-2}]^\top$. The first row of $\mathbf F$ is the AR equation; the other rows shift the memory down by one:

$$
\mathbf F = \begin{bmatrix} \phi_1 & \phi_2 & \phi_3 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix},
\qquad
\mathbf H = \begin{bmatrix} 1 & 0 & 0 \end{bmatrix},
\qquad
\mathbf Q = \begin{bmatrix} \sigma_\epsilon^2 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix},
\qquad R = 0.
$$

The eigenvalues of $\mathbf F$ are the roots of $\lambda^3 - \phi_1\lambda^2 - \phi_2\lambda - \phi_3 = 0$, and the model is stationary when all of them lie inside the unit circle.
:::

**Problem 2.** In the last figure the measurement noise is white. Why does it still bias the least-squares estimate of $\phi_1$ toward zero?

:::{dropdown} Solution
The regressor is $y_{t-1} = s_{t-1} + r_{t-1}$, which contains noise that has nothing to do with $y_t$. Least squares then sees a regressor with extra variance $R$ but no extra covariance with the target, so the slope shrinks. For an AR(1) the effect is exact: $\hat\phi \to \phi\,\dfrac{\operatorname{Var}(s)}{\operatorname{Var}(s) + R}$. This is the classic *errors-in-variables* (attenuation) bias. Modelling the noise explicitly, as a state space model does, removes it.
:::

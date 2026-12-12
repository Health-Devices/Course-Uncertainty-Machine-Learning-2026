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

# The linear-Gaussian state space model

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, band, C
```

The AR(2) example is one case of a general recipe. The **linear state space model** has a transition equation and an observation equation.

**Transition model (dynamics):**

$$
\mathbf z_t = \mathbf F_t \mathbf z_{t-1} + \mathbf B_t \mathbf u_t + \mathbf b_t + \mathbf q_t,
\qquad \mathbf q_t \sim \mathcal N(\mathbf 0, \mathbf Q_t).
$$

**Observation model (measurement):**

$$
\mathbf y_t = \mathbf H_t \mathbf z_t + \mathbf D_t \mathbf u_t + \mathbf d_t + \mathbf r_t,
\qquad \mathbf r_t \sim \mathcal N(\mathbf 0, \mathbf R_t).
$$

The notation follows Murphy's *Probabilistic Machine Learning*:

| Symbol | Meaning |
|---|---|
| $\mathbf z_t \in \mathbb R^{n_z}$ | hidden state (latent variable) |
| $\mathbf y_t \in \mathbb R^{n_y}$ | observation |
| $\mathbf u_t \in \mathbb R^{n_u}$ | known control input |
| $\mathbf F_t$, $\mathbf H_t$ | state transition matrix, observation matrix |
| $\mathbf B_t$, $\mathbf D_t$ | input matrices for the state and for the observation |
| $\mathbf b_t$, $\mathbf d_t$ | known offsets (biases) |
| $\mathbf Q_t$, $\mathbf R_t$ | process noise covariance, measurement noise covariance |

The subscript $t$ allows every matrix to change with time. When they are constant the model is **time-invariant**, and we drop the subscript.

## The graphical model

The two equations say that each state depends only on the previous state, and each observation depends only on the current state:

```{image} ../../images/kf-ssm-graph.svg
:alt: Graphical model of a state space model. Hidden states z1 to z4 form a chain through the transition matrix F, and each state generates its own observation y1 to y4 through the observation matrix H.
:width: 520px
:align: center
```

The **latent states** (white) evolve according to the dynamics. The **observations** (grey) are noisy measurements of the states. Every arrow $\mathbf z_{t-1} \to \mathbf z_t$ is labelled by $\mathbf F$, and every arrow $\mathbf z_t \to \mathbf y_t$ by $\mathbf H$.

## Familiar models in this form

| Model | State $\mathbf z_t$ | $\mathbf F$ | $\mathbf H$ | Noise |
|---|---|---|---|---|
| Random walk observed in noise | $z_t$ | $1$ | $1$ | $Q = q$, $R = r$ |
| AR(2) | $[y_t, y_{t-1}]^\top$ | $\begin{bmatrix}\phi_1 & \phi_2\\ 1 & 0\end{bmatrix}$ | $[1\ \ 0]$ | $\mathbf Q = \operatorname{diag}(\sigma_\epsilon^2, 0)$, $R = 0$ |
| Constant velocity (1-D) | $[p_t, v_t]^\top$ | $\begin{bmatrix}1 & \Delta t\\ 0 & 1\end{bmatrix}$ | $[1\ \ 0]$ | $\mathbf Q$ from random acceleration, $R = \sigma_p^2$ |
| Constant velocity (2-D) | $[p_x, v_x, p_y, v_y]^\top$ | block-diagonal copies of the 1-D $\mathbf F$ | picks out $p_x$, $p_y$ | as above, per axis |

In the constant-velocity model the velocity is part of the state but is **never measured**. It is inferred from how the measured position changes. That is the hidden-state problem from the start of the lecture, in its simplest form.

## What $\mathbf Q$ does: propagating uncertainty through the dynamics

Before any measurement arrives, the model already says how uncertain the future is. If $\mathbf z_{t-1} \sim \mathcal N(\mathbf m_{t-1}, \mathbf P_{t-1})$, the transition equation gives

$$
\mathbf m_t = \mathbf F \mathbf m_{t-1},
\qquad
\mathbf P_t = \mathbf F \mathbf P_{t-1} \mathbf F^\top + \mathbf Q.
$$

These two lines are the **prediction step** of the Kalman filter, which you will meet in the next part. The figure checks them against simulation for a 1-D constant-velocity model, $\Delta t = 0.25$ s, with random acceleration of intensity $q$:

$$
\mathbf Q = q \begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^2/2 & \Delta t \end{bmatrix}.
$$

The grey lines are 40 trajectories sampled from the model, all starting at position 0 with velocity 1. The green band is $\mathbf m_t \pm 2\sqrt{[\mathbf P_t]_{11}}$ from the formulas. Move the slider to change $q$.

```{code-cell} ipython3
:tags: [hide-input]
dt, T, n_paths = 0.25, 40, 40
F = np.array([[1.0, dt], [0.0, 1.0]])
Qunit = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
t_axis = np.arange(T + 1) * dt
L = np.linalg.cholesky(Qunit)
noise = np.random.default_rng(3).standard_normal((n_paths, T, 2))

def build(q):
    Q = q * Qunit
    # sample paths
    Z = np.zeros((n_paths, T + 1, 2)); Z[:, 0] = [0.0, 1.0]
    for t in range(T):
        Z[:, t + 1] = Z[:, t] @ F.T + np.sqrt(q) * noise[:, t] @ L.T
    # moments from the formulas
    m = np.zeros((T + 1, 2)); m[0] = [0.0, 1.0]
    P = np.zeros((T + 1, 2, 2))
    for t in range(T):
        m[t + 1] = F @ m[t]
        P[t + 1] = F @ P[t] @ F.T + Q
    sd = np.sqrt(P[:, 0, 0])
    items = [band(t_axis, m[:, 0], sd, name="m_t ± 2σ (formula)")]
    for i in range(n_paths):
        items.append(go.Scatter(x=t_axis, y=Z[i, :, 0], mode="lines",
                                line=dict(color="rgba(107,114,128,0.45)", width=1),
                                name="sampled trajectories", legendgroup="paths", showlegend=(i == 0)))
    items.append(go.Scatter(x=t_axis, y=m[:, 0], mode="lines", line=dict(color=C["post"], width=2.5),
                            name="mean m_t"))
    inside = np.mean(np.abs(Z[:, -1, 0] - m[-1, 0]) < 2 * sd[-1])
    return items, (f"q = {q:g}: position sd after {T*dt:g} s is {sd[-1]:.1f} m "
                   f"({inside:.0%} of the 40 paths end inside the band)")

fig = slider_figure([0.05, 0.2, 0.5, 1, 2], build, label="q (acceleration noise intensity)", active=2)
fig.update_xaxes(title_text="time (s)")
fig.update_yaxes(title_text="position (m)", range=[-50, 70])
show(fig, height=460)
```

The band widens faster and faster because position uncertainty comes from integrating an uncertain velocity: with no measurements, the position variance grows like $q\,t^3/3$. That is why a tracker that loses its measurements for a while quickly loses the target, and why the measurement model is the other half of the story.

## Check your understanding

**Problem 3.** A car moves along a road. Its state is position and velocity, $\mathbf z_t = [p_t, v_t]^\top$, the driver's commanded acceleration $a_t$ is known, and a sensor measures the position. Write $\mathbf F$, $\mathbf B$ and $\mathbf H$ for a sampling interval $\Delta t$, assuming the acceleration is held constant over each interval.

:::{dropdown} Solution
With constant acceleration over the interval, $p_t = p_{t-1} + \Delta t\, v_{t-1} + \tfrac12 \Delta t^2 a_t$ and $v_t = v_{t-1} + \Delta t\, a_t$. So

$$
\mathbf F = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix},
\qquad
\mathbf B = \begin{bmatrix} \Delta t^2/2 \\ \Delta t \end{bmatrix},
\qquad
\mathbf u_t = a_t,
\qquad
\mathbf H = \begin{bmatrix} 1 & 0 \end{bmatrix}.
$$

The known command enters through $\mathbf B \mathbf u_t$; unknown disturbances (wind, road slope) go into $\mathbf q_t$. The next section shows that this $\mathbf B$ is exactly what the matrix-exponential discretization gives.
:::

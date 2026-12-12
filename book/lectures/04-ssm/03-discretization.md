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

# From continuous to discrete time

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from scipy.linalg import expm
from scipy.signal import cont2discrete
from scipy.integrate import trapezoid
from bookplot import show, slider_figure, C
np.set_printoptions(precision=4, suppress=True)
```

## Continuous-time state space models

Physics is usually written in continuous time, as differential equations:

$$
\frac{d\mathbf z(t)}{dt} = \mathbf A_c \mathbf z(t) + \mathbf B_c \mathbf u(t) + \mathbf w(t),
\qquad
\mathbf y(t) = \mathbf C_c \mathbf z(t) + \mathbf v(t).
$$

Some examples:

- **Newton's laws:** $\dfrac{d^2 x}{dt^2} = F/m$.
- **RC circuits:** $\dfrac{dV}{dt} = -\dfrac{1}{RC} V + \dfrac{1}{RC} V_{\text{in}}$.
- **Chemical reactions:** $\dfrac{d[A]}{dt} = -k[A]$.

## Why discretize?

Computers work in discrete time, sensors sample at fixed intervals (for example 100 Hz), and the filtering algorithms of this course need a discrete-time model. Our goal is to turn the continuous dynamics into

$$
\mathbf z_{t+1} = \mathbf F \mathbf z_t + \mathbf B \mathbf u_t + \mathbf q_t .
$$

The key question is how to choose $\mathbf F$ and $\mathbf B$ so that the discrete model behaves like the continuous one at the sampling instants.

## Method 1: Euler discretization

Replace the derivative by a forward difference over one sampling interval $\Delta t$:

$$
\frac{\mathbf z_{t+1} - \mathbf z_t}{\Delta t} \approx \mathbf A_c \mathbf z_t + \mathbf B_c \mathbf u_t
\quad\Longrightarrow\quad
\mathbf z_{t+1} = (\mathbf I + \Delta t\, \mathbf A_c)\, \mathbf z_t + \Delta t\, \mathbf B_c \mathbf u_t .
$$

So $\mathbf F = \mathbf I + \Delta t\, \mathbf A_c$ and $\mathbf B = \Delta t\, \mathbf B_c$. It is simple and intuitive, but it is only accurate for small $\Delta t$, and it can turn a stable system into an unstable one.

## Method 2: exact discretization with the matrix exponential

A linear ODE can be solved exactly over one interval:

$$
\mathbf z(t + \Delta t) = e^{\mathbf A_c \Delta t}\, \mathbf z(t) + \int_0^{\Delta t} e^{\mathbf A_c (\Delta t - \tau)}\, \mathbf B_c\, \mathbf u(t + \tau)\, d\tau .
$$

If the input is held constant over the interval, $\mathbf u(t + \tau) = \mathbf u_t$ (a *zero-order hold*), the integral can be done once and for all:

$$
\mathbf F = e^{\mathbf A_c \Delta t},
\qquad
\mathbf B = \mathbf A_c^{-1}\big(e^{\mathbf A_c \Delta t} - \mathbf I\big)\, \mathbf B_c .
$$

This is exact at the sampling instants for linear time-invariant systems, and it keeps a stable system stable for every $\Delta t$. The cost is computing a matrix exponential, which is one function call: `scipy.linalg.expm`, or `scipy.signal.cont2discrete` for the whole model.

:::{dropdown} When $\mathbf A_c$ is not invertible
The formula for $\mathbf B$ needs $\mathbf A_c^{-1}$, but many models have a singular $\mathbf A_c$ (the constant-velocity model, for one). The general form is $\mathbf B = \int_0^{\Delta t} e^{\mathbf A_c s}\, ds\; \mathbf B_c$, and both $\mathbf F$ and $\mathbf B$ come out of a single exponential of a larger matrix:

$$
\exp\!\left(\begin{bmatrix} \mathbf A_c & \mathbf B_c \\ \mathbf 0 & \mathbf 0 \end{bmatrix} \Delta t\right)
= \begin{bmatrix} \mathbf F & \mathbf B \\ \mathbf 0 & \mathbf I \end{bmatrix}.
$$

This is what `cont2discrete(..., method="zoh")` does internally.
:::

## Example: the spring-mass-damper

A mass $m$ on a spring of stiffness $k$ with a damper $c$, driven by a force $F(t)$:

$$
m\ddot x + c\dot x + kx = F(t).
$$

With the state $\mathbf z = [x, \dot x]^\top$ this becomes a first-order system:

$$
\frac{d}{dt}\begin{bmatrix} x \\ \dot x \end{bmatrix}
= \begin{bmatrix} 0 & 1 \\ -k/m & -c/m \end{bmatrix}
\begin{bmatrix} x \\ \dot x \end{bmatrix}
+ \begin{bmatrix} 0 \\ 1/m \end{bmatrix} F(t).
$$

We use $m = 1$ kg, $c = 0.5$ N·s/m and $k = 2$ N/m, as in the notebook. Here are both discretizations for $\Delta t = 0.1$ s:

```{code-cell} ipython3
:tags: [hide-input]
m, c, k = 1.0, 0.5, 2.0
A_c = np.array([[0.0, 1.0], [-k / m, -c / m]])
B_c = np.array([[0.0], [1.0 / m]])

dt = 0.1
F_euler, B_euler = np.eye(2) + dt * A_c, dt * B_c
F_exact = expm(A_c * dt)
B_exact = np.linalg.solve(A_c, (F_exact - np.eye(2)) @ B_c)
F_zoh, B_zoh, *_ = cont2discrete((A_c, B_c, np.eye(2), np.zeros((2, 1))), dt, method="zoh")

print("Euler:  F =", F_euler.tolist(), "  B =", B_euler.ravel().tolist())
print("Exact:  F =", np.round(F_exact, 4).tolist(), "  B =", np.round(B_exact.ravel(), 4).tolist())
print(f"cont2discrete agrees with the formula: {np.allclose(F_zoh, F_exact) and np.allclose(B_zoh, B_exact)}")
```

The two $\mathbf F$ matrices differ by less than 0.01 in every entry. That small difference is applied at every step, though, and it compounds.

### How large can $\Delta t$ be?

The figure releases the mass from $x = 1$ m at rest, with no force, and runs each discrete model for 10 s. The black line is the exact continuous solution. Move the slider to change the sampling interval.

```{code-cell} ipython3
:tags: [hide-input]
from plotly.subplots import make_subplots

t_fine = np.linspace(0, 10, 1001)
z0 = np.array([1.0, 0.0])
z_true = np.array([expm(A_c * t) @ z0 for t in t_fine])

def simulate(F, dt):
    n = int(round(10 / dt))
    z = np.zeros((n + 1, 2)); z[0] = z0
    for i in range(n):
        z[i + 1] = F @ z[i]
    return np.arange(n + 1) * dt, z

def build(dt):
    F_e = np.eye(2) + dt * A_c
    t_e, z_e = simulate(F_e, dt)
    t_x, z_x = simulate(expm(A_c * dt), dt)
    rho = max(abs(np.linalg.eigvals(F_e)))
    mk = dict(size=4) if dt >= 0.05 else dict(size=0.1)
    items = []
    for row, j in [(1, 0), (2, 1)]:
        first = row == 1
        items += [
            (go.Scatter(x=t_fine, y=z_true[:, j], mode="lines", line=dict(color=C["truth"], width=1.5),
                        name="continuous (exact)", legendgroup="c", showlegend=first), row, 1),
            (go.Scatter(x=t_x, y=z_x[:, j], mode="markers", marker=dict(color=C["post"], **mk),
                        name="matrix exponential", legendgroup="x", showlegend=first), row, 1),
            (go.Scatter(x=t_e, y=z_e[:, j], mode="lines+markers", line=dict(color=C["meas"], width=1.5),
                        marker=dict(**mk), name="Euler", legendgroup="e", showlegend=first), row, 1),
        ]
    verdict = "stable" if rho < 1 - 1e-9 else ("on the edge" if rho < 1 + 1e-9 else "unstable")
    return items, f"Δt = {dt:g} s: largest |eigenvalue| of the Euler F is {rho:.3f} ({verdict})"

fig = slider_figure([0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5], build, label="Δt (s)", active=3,
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
fig.update_yaxes(title_text="position x (m)", range=[-3, 3], row=1, col=1)
fig.update_yaxes(title_text="velocity (m/s)", range=[-4, 4], row=2, col=1)
fig.update_xaxes(title_text="time (s)", row=2, col=1)
show(fig, height=600)
```

The matrix-exponential points sit on the black curve for every $\Delta t$; only their spacing changes. Euler behaves very differently:

- at $\Delta t = 0.01$ s it is close to the true response;
- at $\Delta t = 0.1$ and $0.2$ s it is still stable, but it **under-damps**: the oscillation dies out far more slowly than it should;
- at $\Delta t = 0.25$ s its eigenvalues sit exactly on the unit circle, and the oscillation never decays;
- above $0.25$ s it **grows**, even though the physical system is damped.

The threshold is not a coincidence. For a continuous eigenvalue $\lambda = a + ib$ with $a < 0$, the Euler eigenvalue is $1 + \Delta t\,\lambda$, and $|1 + \Delta t\,\lambda| < 1$ exactly when

$$
\Delta t < \frac{-2a}{|\lambda|^2} .
$$

For the spring-mass-damper, $a = -c/(2m)$ and $|\lambda|^2 = k/m$, which gives $\Delta t < c/k = 0.25$ s.

:::{admonition} Rule of thumb
:class: tip
Use the matrix exponential (`cont2discrete`) unless you have a reason not to. If you use Euler, choose $\Delta t$ well below the fastest time constant of the system, and check the eigenvalues of the resulting $\mathbf F$.
:::

## Going further: discretizing the noise

The process noise must be discretized too. If the continuous model is driven by white noise $\mathbf w(t)$ with spectral density $\mathbf Q_c$, the exact discrete covariance is

$$
\mathbf Q = \int_0^{\Delta t} e^{\mathbf A_c s}\, \mathbf Q_c\, e^{\mathbf A_c^\top s}\, ds .
$$

For the constant-velocity model driven by white acceleration noise of intensity $q$ this gives the matrix used in the previous section,

$$
\mathbf Q = q\begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^2/2 & \Delta t \end{bmatrix}.
$$

You will also see $q\begin{bmatrix} \Delta t^4/4 & \Delta t^3/2 \\ \Delta t^3/2 & \Delta t^2 \end{bmatrix}$ (it is used in the course notebook). That version comes from a different assumption: the acceleration is constant over each interval and independent between intervals. Both are reasonable; they are different models of the disturbance.

```{code-cell} ipython3
:tags: [hide-input]
# Check the integral numerically for the constant-velocity model (Δt = 0.5, q = 1)
A_cv = np.array([[0.0, 1.0], [0.0, 0.0]])
Qc = np.array([[0.0, 0.0], [0.0, 1.0]])
dt = 0.5
s = np.linspace(0, dt, 2001)
integrand = np.array([expm(A_cv * si) @ Qc @ expm(A_cv * si).T for si in s])
Q_num = trapezoid(integrand, s, axis=0)
Q_formula = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
print("numerical integral:\n", Q_num)
print("formula:\n", Q_formula)
```

## Check your understanding

**Problem 4.** An RC low-pass filter obeys $\dfrac{dV}{dt} = -\dfrac{1}{RC}V + \dfrac{1}{RC}V_{\text{in}}$. Let $\tau = RC$.

1. Find $F$ and $B$ for the exact (zero-order hold) discretization.
2. Find $F$ and $B$ for Euler, and the largest $\Delta t$ for which Euler is stable.

:::{dropdown} Solution
1. Here $A_c = -1/\tau$ and $B_c = 1/\tau$ are scalars. Then $F = e^{-\Delta t/\tau}$ and
   $B = A_c^{-1}(F - 1)B_c = (-\tau)(e^{-\Delta t/\tau} - 1)(1/\tau) = 1 - e^{-\Delta t/\tau}$.
   Note that $F + B = 1$: a constant input $V_{\text{in}}$ gives the steady state $V = V_{\text{in}}$, as it should.
2. Euler gives $F = 1 - \Delta t/\tau$ and $B = \Delta t/\tau$. It is stable when $|1 - \Delta t/\tau| < 1$, that is $\Delta t < 2\tau$. For $\tau < \Delta t < 2\tau$ it is stable but $F < 0$, so the response oscillates in sign, which the real circuit never does. In practice Euler needs $\Delta t \ll \tau$.
:::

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

# Exercises: state space models

Problems 1 to 6 appear in the chapters, next to the material they practise. The problems below use the whole lecture.

```{code-cell} ipython3
:tags: [remove-cell]
import numpy as np
from scipy.linalg import expm
np.set_printoptions(precision=4, suppress=True)
```

**Problem 7: an undamped oscillator.** Remove the damper from the spring-mass system ($c = 0$), so that $\mathbf A_c = \begin{bmatrix} 0 & 1 \\ -\omega^2 & 0 \end{bmatrix}$ with $\omega = \sqrt{k/m}$.

1. Show that Euler discretization is unstable for **every** $\Delta t > 0$.
2. Find the exact $\mathbf F$, and show that it neither gains nor loses energy.

:::{dropdown} Solution
1. The eigenvalues of $\mathbf A_c$ are $\pm i\omega$, so the Euler eigenvalues are $1 \pm i\omega\Delta t$, with modulus $\sqrt{1 + \omega^2 \Delta t^2} > 1$. The amplitude grows by that factor at every step, however small $\Delta t$ is. The stability bound $\Delta t < -2a/|\lambda|^2$ from the chapter gives $\Delta t < 0$ here, since $a = 0$.
2. $\mathbf F = e^{\mathbf A_c \Delta t} = \begin{bmatrix} \cos\omega\Delta t & \sin(\omega\Delta t)/\omega \\ -\omega\sin\omega\Delta t & \cos\omega\Delta t \end{bmatrix}$. Its eigenvalues are $e^{\pm i\omega\Delta t}$, with modulus exactly 1, and $\omega^2 x^2 + \dot x^2$ is preserved from step to step: the discrete model oscillates forever at the right amplitude, like the physical system.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with ω = 2 and Δt = 0.05
w, dt = 2.0, 0.05
A = np.array([[0.0, 1.0], [-w**2, 0.0]])
print("|eig| Euler:", np.abs(np.linalg.eigvals(np.eye(2) + dt * A)), " predicted:", np.sqrt(1 + w**2 * dt**2))
F = expm(A * dt)
z = np.array([1.0, 0.0])
energy = lambda z: w**2 * z[0]**2 + z[1]**2
for _ in range(1000):
    z = F @ z
print(f"energy after 1000 exact steps: {energy(z):.6f} (start 4.000000)")
```

**Problem 8: discretizing the constant-velocity model.** A point mass has state $\mathbf z = [p, v]^\top$ and a known acceleration input $u$: $\mathbf A_c = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$, $\mathbf B_c = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$.

1. Why can't you use $\mathbf B = \mathbf A_c^{-1}(e^{\mathbf A_c\Delta t} - \mathbf I)\mathbf B_c$ here? Compute $\mathbf F$ and $\mathbf B$ another way.
2. Compare with Euler. Which matrix does Euler get right, and what does its error in the other mean physically?

:::{dropdown} Solution
1. $\mathbf A_c$ is singular (its determinant is 0), so $\mathbf A_c^{-1}$ does not exist. Use the series instead. Since $\mathbf A_c^2 = \mathbf 0$, $e^{\mathbf A_c\Delta t} = \mathbf I + \mathbf A_c \Delta t$ exactly, and

   $$
   \mathbf F = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix},
   \qquad
   \mathbf B = \int_0^{\Delta t} e^{\mathbf A_c s}\,ds\;\mathbf B_c = \begin{bmatrix} \Delta t^2/2 \\ \Delta t \end{bmatrix}.
   $$

   The augmented exponential $\exp\!\big(\begin{bmatrix} \mathbf A_c & \mathbf B_c \\ \mathbf 0 & 0 \end{bmatrix}\Delta t\big)$ gives the same result.
2. Euler gives the same $\mathbf F$ (because the series stops after the linear term) but $\mathbf B = [0,\ \Delta t]^\top$. It updates the velocity correctly but ignores the effect of the acceleration on the position **within** the step, the $\tfrac12 a\Delta t^2$ term. The position error accumulates over time even though $\mathbf F$ is exact.
:::

```{code-cell} ipython3
:tags: [hide-cell]
dt = 0.1
A = np.array([[0.0, 1.0], [0.0, 0.0]]); B = np.array([[0.0], [1.0]])
M = expm(np.block([[A, B], [np.zeros((1, 3))]]) * dt)
print("F =\n", M[:2, :2], "\nB =", M[:2, 2], " expected", [dt**2 / 2, dt])
```

**Problem 9: a measurement that depends on two states.** A wheel encoder measures the distance travelled since the last sample, $y_t = z_t - z_{t-1} + r_t$, where $z_t$ is the position and $z_t = z_{t-1} + v + q_t$.

1. Write the joint distribution $p(z_{0:T}, y_{1:T})$. Which assumption of the standard state space model does this sensor break?
2. Turn it back into a standard state space model by augmenting the state. Give $\mathbf F$, $\mathbf H$ and $\mathbf Q$.

:::{dropdown} Solution
1. $p(z_{0:T}, y_{1:T}) = p(z_0) \prod_{t=1}^T p(z_t \mid z_{t-1}) \prod_{t=1}^T p(y_t \mid z_t, z_{t-1})$. The likelihood now depends on **two** states, so $y_t$ is not conditionally independent of the past given $z_t$ alone.
2. Put both positions in the state: $\mathbf x_t = [z_t,\ z_{t-1}]^\top$. Then

   $$
   \mathbf x_t = \underbrace{\begin{bmatrix} 1 & 0 \\ 1 & 0 \end{bmatrix}}_{\mathbf F} \mathbf x_{t-1} + \begin{bmatrix} v \\ 0 \end{bmatrix} + \begin{bmatrix} q_t \\ 0 \end{bmatrix},
   \qquad
   y_t = \underbrace{\begin{bmatrix} 1 & -1 \end{bmatrix}}_{\mathbf H} \mathbf x_t + r_t,
   \qquad
   \mathbf Q = \begin{bmatrix} \sigma_q^2 & 0 \\ 0 & 0 \end{bmatrix}.
   $$

   The second row of $\mathbf F$ copies the old position down, exactly like the AR(2) construction. Now $y_t$ depends only on $\mathbf x_t$, and every filter in this course applies unchanged. Augmenting the state is the standard trick whenever a model "remembers" more than one step.
:::

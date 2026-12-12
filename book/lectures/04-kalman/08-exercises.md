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

# Exercises: Kalman filtering

```{code-cell} ipython3
:tags: [remove-cell]
import numpy as np
np.set_printoptions(precision=4, suppress=True)
```

Try each problem before opening the solution. For the computational problems, a **"Check with code"** cell (collapsed) reproduces the numbers. The concept problems 1.1, 3.1 and 3.2 appear in the chapters, next to the material they test:

- Problem 1.1 (2-D joint distribution): [Understanding the covariance](04-covariance.md)
- Problem 3.1 (prediction and update steps): [The filtering problem and the Bayesian filter](01-bayesian-filtering.md)
- Problem 3.2 (Kalman gain properties): [The one-dimensional Kalman filter](03-kalman-1d.md)

## Joint distributions and correlation

:::{admonition} Problem 1.2: Covariance and correlation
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
4. A strong positive correlation: when $z_1$ is high, $z_2$ tends to be high too. The relationship is nearly, but not perfectly, linear.
:::

:::{admonition} Problem 1.3: Multivariate Gaussian transformation
:class: note
Let $\mathbf z = [z_1, z_2]^\top$ be Gaussian with mean $\boldsymbol\mu$ and covariance $\boldsymbol\Sigma_z$, and let $\mathbf y = A\mathbf z + \mathbf b$ with $A$ a $2 \times 2$ matrix.

1. Derive the mean of $\mathbf y$.
2. Derive the covariance of $\mathbf y$.
3. For $A = \begin{bmatrix} 2 & 0.5 \\ 0 & 1 \end{bmatrix}$, $\mathbf b = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$, $\boldsymbol\mu = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$ and $\boldsymbol\Sigma_z = \mathbf I$, compute $\boldsymbol\mu_y$ and $\boldsymbol\Sigma_y$.
:::

:::{dropdown} Solution
1. By linearity of expectation, $\boldsymbol\mu_y = \E[A\mathbf z + \mathbf b] = A\boldsymbol\mu + \mathbf b$.
2. $\boldsymbol\Sigma_y = \E\big[(A(\mathbf z-\boldsymbol\mu))(A(\mathbf z-\boldsymbol\mu))^\top\big] = A\boldsymbol\Sigma_z A^\top$. The constant $\mathbf b$ shifts the mean but does not change the spread.
3. $$
   \boldsymbol\mu_y = \begin{bmatrix} 2 & 0.5 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \end{bmatrix} + \begin{bmatrix} 1 \\ 2 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \end{bmatrix},
   \qquad
   \boldsymbol\Sigma_y = \begin{bmatrix} 2 & 0.5 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0.5 & 1 \end{bmatrix} = \begin{bmatrix} 4.25 & 0.5 \\ 0.5 & 1 \end{bmatrix}.
   $$

This is the prediction step of the Kalman filter without process noise: $\mathbf F_t \to A$, known input $\to \mathbf b$.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with code: exact formulas and a Monte Carlo estimate
A = np.array([[2, 0.5], [0, 1]]); b = np.array([1, 2]); mu = np.zeros(2); Sz = np.eye(2)
print("mu_y    =", A @ mu + b)
print("Sigma_y =\n", A @ Sz @ A.T)
samples = np.random.default_rng(0).multivariate_normal(mu, Sz, 200_000) @ A.T + b
print("Monte Carlo covariance =\n", np.cov(samples.T))
```

## State space models

:::{admonition} Problem 2.1: Constant-velocity model
:class: note
An object moves in 2-D with constant velocity. The state is $\mathbf z_t = [z_{1,t}, \dot z_{1,t}, z_{2,t}, \dot z_{2,t}]^\top$.

1. Derive the state transition matrix $F$ for sampling interval $\Delta t$.
2. If only the position $(z_1, z_2)$ is measured, what is $H$?
:::

:::{dropdown} Solution
1. For each coordinate, the new position is the old position plus velocity × $\Delta t$, and the velocity is unchanged. In one dimension, with state $[z, \dot z]^\top$, this gives $\begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}$. With the 2-D state ordered as above, the two coordinates move independently, so $F$ is block-diagonal:

   $$
   F = \begin{bmatrix}
   1 & \Delta t & 0 & 0 \\
   0 & 1 & 0 & 0 \\
   0 & 0 & 1 & \Delta t \\
   0 & 0 & 0 & 1
   \end{bmatrix}.
   $$

2. $H$ picks out the two positions (components 1 and 3 of the state):

   $$
   H = \begin{bmatrix}
   1 & 0 & 0 & 0 \\
   0 & 0 & 1 & 0
   \end{bmatrix}.
   $$
:::

## Kalman filter fundamentals

:::{admonition} Problem 3.3: Covariance evolution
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

:::{admonition} Problem 3.4: 2-D constant-velocity model: matrix shapes and one update
:class: note
State $\mathbf z_t=[x_t,\dot{x}_t,y_t,\dot{y}_t]^\top$ with $\Delta t=1$ and

$$
\mathbf F=
\begin{bmatrix}
1&1&0&0\\
0&1&0&0\\
0&0&1&1\\
0&0&0&1
\end{bmatrix},
\qquad
\mathbf H=
\begin{bmatrix}
1&0&0&0\\
0&0&1&0
\end{bmatrix}.
$$

Assume $\mathbf Q=0.1\,\mathbf I_4$, $\mathbf R=\mathrm{diag}(1,4)$, prior $\boldsymbol\mu_{t-1|t-1}=\mathbf 0$, $\boldsymbol\Sigma_{t-1|t-1}=\mathbf I_4$, no control inputs, and measurement $\mathbf y_t=[1, -2]^\top$.

1. Compute $\boldsymbol\mu_{t|t-1}$ and $\boldsymbol\Sigma_{t|t-1}$.
2. Compute $\hat{\mathbf y}_t$, $\mathbf S_t$ and $\mathbf K_t$.
3. Compute the updated mean $\boldsymbol\mu_{t|t}$ (you may leave $\boldsymbol\Sigma_{t|t}$ in symbolic form).
4. Intuition: which coordinate ($x$ or $y$) should be corrected more strongly, and why?
:::

:::{dropdown} Solution
1. **Prediction.** $\boldsymbol\mu_{t|t-1}=\mathbf F\,\mathbf 0=\mathbf 0$. Each $2\times2$ block of $\mathbf F\mathbf F^\top$ is $\begin{bmatrix}1&1\\0&1\end{bmatrix}\begin{bmatrix}1&0\\1&1\end{bmatrix}=\begin{bmatrix}2&1\\1&1\end{bmatrix}$, so

   $$
   \boldsymbol\Sigma_{t|t-1}=\mathbf F\mathbf F^\top+0.1\,\mathbf I=
   \begin{bmatrix}
   2.1&1&0&0\\
   1&1.1&0&0\\
   0&0&2.1&1\\
   0&0&1&1.1
   \end{bmatrix}.
   $$

   The prediction has created a position–velocity correlation in each coordinate.
2. **Measurement quantities.** $\hat{\mathbf y}_t=\mathbf H\boldsymbol\mu_{t|t-1}=\mathbf 0$ (a $2\times1$ vector). $\mathbf H\boldsymbol\Sigma_{t|t-1}\mathbf H^\top$ picks the position variances, so

   $$
   \mathbf S_t=\begin{bmatrix}2.1&0\\0&2.1\end{bmatrix}+\begin{bmatrix}1&0\\0&4\end{bmatrix}=\begin{bmatrix}3.1&0\\0&6.1\end{bmatrix}\ (2\times2),
   \qquad
   \mathbf K_t=\boldsymbol\Sigma_{t|t-1}\mathbf H^\top\mathbf S_t^{-1}=
   \begin{bmatrix}
   2.1/3.1&0\\
   1/3.1&0\\
   0&2.1/6.1\\
   0&1/6.1
   \end{bmatrix}\approx
   \begin{bmatrix}
   0.677&0\\
   0.323&0\\
   0&0.344\\
   0&0.164
   \end{bmatrix}\ (4\times2).
   $$
3. **Update.** The innovation is $\mathbf y_t-\hat{\mathbf y}_t=[1,-2]^\top$, so

   $$
   \boldsymbol\mu_{t|t}=\mathbf K_t\begin{bmatrix}1\\-2\end{bmatrix}\approx
   \begin{bmatrix}0.677\\0.323\\-0.689\\-0.328\end{bmatrix},
   \qquad
   \boldsymbol\Sigma_{t|t}=(\mathbf I-\mathbf K_t\mathbf H)\,\boldsymbol\Sigma_{t|t-1}.
   $$
4. **Intuition.** The $x$ coordinate is corrected more strongly ($K\approx0.68$ versus $0.34$ for $y$) because its sensor is more accurate ($R_x=1 < R_y=4$) while both predictions are equally uncertain. Both velocities are also corrected, although velocity is never measured, through the position–velocity correlation created by the prediction step.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with code
F = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]], dtype=float)
H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=float)
Q, R = 0.1 * np.eye(4), np.diag([1.0, 4.0])
mu, Sigma, y = np.zeros(4), np.eye(4), np.array([1.0, -2.0])

mu_p, Sigma_p = F @ mu, F @ Sigma @ F.T + Q
S = H @ Sigma_p @ H.T + R
K = Sigma_p @ H.T @ np.linalg.inv(S)
mu_post = mu_p + K @ (y - H @ mu_p)
print("Sigma_pred =\n", Sigma_p, "\nS =\n", S, "\nK =\n", K, "\nmu_post =", mu_post)
print("Sigma_post =\n", (np.eye(4) - K @ H) @ Sigma_p)
```

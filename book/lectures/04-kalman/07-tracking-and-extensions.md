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

# 2-D tracking, properties and extensions

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, ellipse, C
from kalman import kf_predict, kf_update

rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
```

## Example: constant-velocity tracking in 2-D

Before reading the model, try to write it yourself.

:::{admonition} Problem 2.1 (problem set): Constant-velocity model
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

An aircraft is tracked by a radar that reports noisy positions. The state holds position and velocity in both directions, $\mathbf z_t = [x_t, \dot x_t, y_t, \dot y_t]^\top$, and the dynamics follow Newton's laws with a random acceleration:

$$
\mathbf F = \begin{bmatrix}
1 & \Delta t & 0 & 0 \\
0 & 1 & 0 & 0 \\
0 & 0 & 1 & \Delta t \\
0 & 0 & 0 & 1
\end{bmatrix}, \qquad
\mathbf Q = q \begin{bmatrix}
\frac{\Delta t^4}{4} & \frac{\Delta t^3}{2} & 0 & 0 \\
\frac{\Delta t^3}{2} & \Delta t^2 & 0 & 0 \\
0 & 0 & \frac{\Delta t^4}{4} & \frac{\Delta t^3}{2} \\
0 & 0 & \frac{\Delta t^3}{2} & \Delta t^2
\end{bmatrix}.
$$

Only the position is measured:

$$
\mathbf H = \begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 0 & 1 & 0
\end{bmatrix}, \qquad
\mathbf R = \begin{bmatrix}
\sigma_x^2 & 0 \\
0 & \sigma_y^2
\end{bmatrix}.
$$

(Here $x_t, y_t$ are position coordinates, not the measurement vector $\mathbf y_t$.)

The aircraft flies a **circle**, which the constant-velocity model does not know about: the process noise $q$ has to absorb the turning. (With a much tighter turn, the same filter lags behind the aircraft and becomes worse than the raw measurements. See [Tuning and failure modes](06-tuning-failure-modes.md).) We use $\Delta t=0.5$, $q=0.5$ and $\sigma_x=\sigma_y=5$, and the filter starts with **zero velocity**.

```{code-cell} ipython3
:tags: [hide-input]
dt, q, sigma = 0.5, 0.5, 5.0
F1 = np.array([[1, dt], [0, 1]])
Q1 = q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
F = np.kron(np.eye(2), F1)                      # block-diagonal: x and y move independently
Q = np.kron(np.eye(2), Q1)
H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=float)
R = sigma**2 * np.eye(2)

# true circular trajectory (radius 100, speed 5 units/s)
T = 150
time = np.arange(1, T + 1) * dt
omega, radius = 5 / 100, 100.0
truth = np.stack([radius * np.cos(omega * time), -radius * omega * np.sin(omega * time),
                  radius * np.sin(omega * time),  radius * omega * np.cos(omega * time)], axis=1)
rng = np.random.default_rng(5)
meas = truth[:, [0, 2]] + rng.normal(0, sigma, (T, 2))

# filter, starting at the first measurement with zero velocity
mu = np.array([meas[0, 0], 0.0, meas[0, 1], 0.0])
Sigma = np.diag([sigma**2, 100.0, sigma**2, 100.0])
est, covs, gains = [], [], []
for t in range(T):
    mu, Sigma = kf_predict(mu, Sigma, F, Q)
    mu, Sigma, K, _ = kf_update(mu, Sigma, meas[t], H, R)
    est.append(mu); covs.append(Sigma); gains.append(K)
est, covs, gains = np.array(est), np.array(covs), np.array(gains)

skip = 10   # ignore the start-up transient
pos_err_meas = np.linalg.norm(meas[skip:] - truth[skip:, [0, 2]], axis=1)
pos_err_kf = np.linalg.norm(est[skip:, [0, 2]] - truth[skip:, [0, 2]], axis=1)
vel_err = np.linalg.norm(est[skip:, [1, 3]] - truth[skip:, [1, 3]], axis=1)
print(f"position RMSE: measurements {rmse(pos_err_meas):.1f}, Kalman filter {rmse(pos_err_kf):.1f}")
print(f"velocity RMSE: {rmse(vel_err):.1f}  (true speed {radius * omega:.0f}; velocity is never measured)")
print("steady-state gain for x:", np.round(gains[-1][:2, 0], 3), "(position, velocity)")
```

Step through the flight with the slider. The red circle is the $2\sigma$ region of a single measurement; the green ellipse is the filter's $2\sigma$ region; the arrow is the estimated velocity.

```{code-cell} ipython3
:tags: [hide-input]
cx, cy = ellipse([0, 0], R)

def build(k):
    i = k - 1
    ex, ey = ellipse(est[i, [0, 2]], covs[i][np.ix_([0, 2], [0, 2])])
    v = est[i, [1, 3]]
    tip = est[i, [0, 2]] + 4.0 * v                       # arrow showing 4 s of motion
    traces = [
        go.Scatter(x=truth[:, 0], y=truth[:, 2], name="true path",
                   line=dict(color="rgba(17,24,39,0.25)", width=2)),
        go.Scatter(x=meas[:k, 0], y=meas[:k, 1], mode="markers", name="radar measurements",
                   marker=dict(color=C["meas"], size=5, opacity=0.55)),
        go.Scatter(x=est[:k, 0], y=est[:k, 2], name="Kalman estimate", line=dict(color=C["post"], width=3)),
        go.Scatter(x=meas[i, 0] + cx, y=meas[i, 1] + cy, name="2σ of one measurement",
                   line=dict(color=C["meas"], dash="dot")),
        go.Scatter(x=ex, y=ey, name="2σ of the estimate", fill="toself",
                   fillcolor="rgba(22,163,74,0.2)", line=dict(color=C["post"])),
        go.Scatter(x=[est[i, 0], tip[0]], y=[est[i, 2], tip[1]], mode="lines+markers",
                   name="estimated velocity", line=dict(color=C["gain"], width=3),
                   marker=dict(symbol=["circle", "arrow"], angleref="previous", size=[6, 14])),
    ]
    speed_est, speed_true = np.linalg.norm(v), np.linalg.norm(truth[i, [1, 3]])
    return traces, (f"t = {time[i]:.1f} s:  estimated speed {speed_est:.1f} (true {speed_true:.1f}),  "
                    f"position error {np.linalg.norm(est[i, [0, 2]] - truth[i, [0, 2]]):.1f}")

ks = list(range(2, T + 1, 6))
fig = slider_figure(ks, build, label="time step", fmt="{}", active=8)
fig.update_xaxes(title="x", range=[-130, 130])
fig.update_yaxes(title="y", range=[-130, 130], scaleanchor="x", scaleratio=1)
show(fig, height=680)
```

- After the start-up transient the filter's position error is clearly smaller than that of a single measurement, and its ellipses are much smaller than a measurement's circle.
- **Velocity is estimated even though it is never measured**, through the position–velocity cross-covariance $\Sigma_{pv}$.
- The gains converge quickly to a steady state. The velocity gain is small but not zero.

:::::{container} mcq
In this tracker, the $x$ and $y$ motions are independent and $\mathbf R$ is diagonal. A measurement arrives whose $x$ value is surprising but whose $y$ value is exactly as predicted. What happens to the $y$ estimate?

::::{container} mcq-option correct
Nothing: the $y$ position and velocity are not corrected.
:::{container} mcq-why
Right. With block-diagonal $\mathbf F$, $\mathbf Q$, $\boldsymbol\Sigma_0$ and diagonal $\mathbf R$, the covariance between the $x$ and $y$ blocks stays zero, so the gain has zeros in those places, and the $y$ innovation is zero. The 4-D filter is two independent 2-D filters.
:::
::::
::::{container} mcq-option
The $y$ position is corrected a little, because all state components are coupled through $\mathbf K$.
:::{container} mcq-why
Components are coupled only through non-zero covariances. Here the cross-covariance between the $x$ block and the $y$ block is zero at every step.
:::
::::
::::{container} mcq-option
Only the $y$ velocity is corrected, through $\Sigma_{pv}$.
:::{container} mcq-why
$\Sigma_{pv}$ couples each position with *its own* velocity. The $y$ velocity is corrected only by the $y$ innovation, which is zero.
:::
::::
:::::

Now do one step of a similar tracker by hand.

:::{admonition} Problem 3.4 (problem set): 2-D constant-velocity model: matrix shapes and one update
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

## Computational complexity

Per time step, with $n_z$ state components and $n_y$ measurement components:

| Operation | Cost |
|---|---|
| Predicted mean (matrix–vector) | $O(n_z^2)$ |
| Predicted covariance (matrix–matrix) | $O(n_z^3)$ |
| $\mathbf S_t$, gain, mean and covariance update | $O(n_z^2 n_y)$ |
| Inverse of $\mathbf S_t$ | $O(n_y^3)$ |

The total is $O(n_z^3)$ per step with **constant memory** $O(n_z^2)$: only the current $\boldsymbol\mu_{t|t}$ and $\boldsymbol\Sigma_{t|t}$ are stored. Batch inference over all $T$ steps at once would cost $O(T^3 n_z^3)$.

:::::{container} mcq
A tracker runs for 10 hours instead of 1 hour, with the same model. How do the cost per step and the memory change?

::::{container} mcq-option
Both grow ten times, because ten times more measurements must be remembered.
:::{container} mcq-why
The filter does not store old measurements. Everything it needs from the past is summarized in $\boldsymbol\mu_{t|t}$ and $\boldsymbol\Sigma_{t|t}$.
:::
::::
::::{container} mcq-option correct
Neither changes; only the total running time grows ten times.
:::{container} mcq-why
Right. The cost per step is $O(n_z^3)$ and the memory $O(n_z^2)$, independent of $t$. This is the practical payoff of the Markov assumption and the recursive form.
:::
::::
::::{container} mcq-option
The cost per step stays the same, but the covariance matrix grows.
:::{container} mcq-why
$\boldsymbol\Sigma_{t|t}$ is always $n_z \times n_z$; its size is set by the state, not by time.
:::
::::
:::::

## Key properties

1. **Optimality.** For linear-Gaussian models the Kalman filter is the minimum mean squared error (MMSE) estimator, the best linear unbiased estimator (BLUE), and the maximum a posteriori (MAP) estimator.
2. **Consistency.** The innovations are white noise, $\tilde{\mathbf y}_t \sim \mathcal N(\mathbf 0, \mathbf S_t)$, and $\boldsymbol\Sigma_{t|t}$ represents the true uncertainty, provided the model is correct.
3. **Separability.** Estimation and control can be designed independently. This is the basis of linear quadratic Gaussian (LQG) control.

## Why carry the variance? A decision example

The filter's output is a distribution, not just a number, and decisions often depend on the spread.

:::{admonition} Worked example: same mean, different variance (final revision problem)
:class: note
A filter tracks a patient's physiological marker. Treatment is needed if the true value is above 10. Treating when it is not needed costs 1; missing a needed treatment costs 4. Two filters report the same mean but different uncertainty: A gives $\mathcal N(9, 0.5^2)$ and B gives $\mathcal N(9, 2^2)$.

1. For each filter, compute $p = P(z > 10)$.
2. Which decision minimizes the expected loss for each filter?
3. How much would perfect knowledge of $z$ be worth in each case?
:::

:::{dropdown} Solution
1. A: $p = P(Z > 2) = 0.023$. B: $p = P(Z > 0.5) = 0.31$.
2. Treating costs $1 - p$ in expectation, not treating costs $4p$, so treat when $p > 0.2$.
   - A: don't treat (expected loss $4 \times 0.023 = 0.09$, against $0.98$ for treating).
   - B: treat (expected loss $0.69$, against $1.23$ for not treating).
3. With perfect knowledge the loss would be 0, so the value of perfect information equals the expected loss of the best decision: $0.09$ for A and $0.69$ for B. For B, another measurement is worth much more.

**Both filters report the same estimate, 9, yet the right decision differs.** A filter that reported only its mean would make the same decision in both cases. This is why the covariance must be honest: an overconfident filter (as in [Tuning and failure modes](06-tuning-failure-modes.md)) leads to wrong decisions, not just wrong error bars.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check
from scipy.stats import norm
for name, sd in (("A", 0.5), ("B", 2.0)):
    p = norm.sf(10, loc=9, scale=sd)
    print(f"{name}: p = {p:.3f}, loss if treat = {1 - p:.3f}, loss if not = {4 * p:.3f}")
```

## Limitations and extensions

The Kalman filter assumes linear dynamics and observations, Gaussian noise, and known parameters $\mathbf F_t, \mathbf H_t, \mathbf Q_t, \mathbf R_t$. When these fail:

| Violated assumption | Remedies |
|---|---|
| Nonlinear system | Extended Kalman filter (Jacobians), unscented Kalman filter (sigma points), particle filter (Monte Carlo) |
| Non-Gaussian noise | Mixture Kalman filters, particle filters |
| Unknown parameters | Expectation–maximization (EM), adaptive Kalman filtering |

:::::{container} mcq
For which problem is a standard Kalman filter **least** suitable?

::::{container} mcq-option
Tracking the level of a tank from a noisy level sensor
:::{container} mcq-why
A slowly varying level with additive sensor noise is a textbook linear-Gaussian model.
:::
::::
::::{container} mcq-option
Estimating position and velocity of a car from GPS positions
:::{container} mcq-why
The constant-velocity model with GPS positions is linear, and this is exactly the tracker above.
:::
::::
::::{container} mcq-option correct
Locating a robot in a building with two identical corridors, from door detections
:::{container} mcq-why
Right. The posterior can have two separate peaks (one per corridor), and a single Gaussian cannot represent that; it would put the mean between the corridors, inside a wall. A particle filter or a discrete Bayes filter can.
:::
::::
:::::

### The extended Kalman filter (EKF)

For a nonlinear system

$$
\mathbf z_t = f(\mathbf z_{t-1}, \mathbf u_t) + \mathbf q_t,\qquad
\mathbf y_t = h(\mathbf z_t) + \mathbf r_t,
$$

the EKF linearizes around the current estimate using the Jacobians

$$
\mathbf F_t = \left. \frac{\partial f}{\partial \mathbf z} \right|_{\mathbf z = \boldsymbol\mu_{t-1|t-1}},\qquad
\mathbf H_t = \left. \frac{\partial h}{\partial \mathbf z} \right|_{\mathbf z = \boldsymbol\mu_{t|t-1}} .
$$

The equations are those of the Kalman filter, except that the means are propagated through the nonlinear functions: $\boldsymbol\mu_{t|t-1} = f(\boldsymbol\mu_{t-1|t-1}, \mathbf u_t)$ and $\hat{\mathbf y}_t = h(\boldsymbol\mu_{t|t-1})$. The EKF works well for mildly nonlinear systems but can diverge if the system is highly nonlinear.

```{image} ../../images/kf-ekf.svg
:alt: Diagram of the extended Kalman filter. The nonlinear functions f and h are linearized at the current estimate by computing their Jacobians. The Jacobians replace F and H in the covariance and gain equations, while the means are passed through the nonlinear functions themselves.
:class: diagram
:width: 100%
```

:::{admonition} Worked example: one EKF update
:class: note
A sensor measures the square of the state, $y_t = z_t^2 + r_t$ with $R = 1$. The prediction is $\mu_{t|t-1} = 2$, $\Sigma_{t|t-1} = 0.5$, and the measurement is $y_t = 4.6$. Do one EKF update.
:::

:::{dropdown} Solution
- **Linearize** at the prediction: $H_t = \dfrac{dh}{dz}\Big|_{z=2} = 2z\,\Big|_{z=2} = 4$.
- **Predicted measurement** through the nonlinear function: $\hat y_t = h(2) = 4$; innovation $4.6 - 4 = 0.6$.
- **Gain:** $S_t = 4 \times 0.5 \times 4 + 1 = 9$, $K_t = 0.5 \times 4 / 9 = 0.222$.
- **Update:** $\mu_{t|t} = 2 + 0.222 \times 0.6 = 2.133$ and $\Sigma_{t|t} = (1 - 0.222 \times 4) \times 0.5 = 0.056$.

Check: $2.133^2 = 4.55$, close to the measurement. The slope $H_t = 4$ means that a small change in $z$ produces a 4 times larger change in $y$, so the measurement pins $z$ down well. Near $z = 0$ the slope is close to zero, and there both $z$ and $-z$ explain a measurement almost equally well, so the true posterior has two peaks. A linearization cannot see this, and that is the kind of situation where the EKF fails.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check
mu, P, R, y = 2.0, 0.5, 1.0, 4.6
H = 2 * mu; S = H * P * H + R; K = P * H / S
print(f"H = {H}, S = {S}, K = {K:.4f}, mu = {mu + K * (y - mu**2):.4f}, P = {(1 - K * H) * P:.4f}")
```

:::::{container} mcq
In the EKF, where is the measurement Jacobian $\mathbf H_t$ evaluated?

::::{container} mcq-option
At the true state $\mathbf z_t$
:::{container} mcq-why
The true state is unknown; if we knew it, we would not need a filter.
:::
::::
::::{container} mcq-option correct
At the predicted mean $\boldsymbol\mu_{t|t-1}$
:::{container} mcq-why
Right. It is the best guess available before $\mathbf y_t$ is used. If the prediction is poor, the linearization is poor too, which is one way an EKF can diverge.
:::
::::
::::{container} mcq-option
At the previous posterior mean $\boldsymbol\mu_{t-1|t-1}$
:::{container} mcq-why
That is where the dynamics Jacobian $\mathbf F_t$ is evaluated. The measurement concerns time $t$, so $h$ is linearized at the prediction for time $t$.
:::
::::
:::::

## Connections to modern machine learning

**Deep Kalman filters** parameterize $f(\cdot)$ and $h(\cdot)$ with neural networks, learn them from data by gradient descent, and use Kalman-style inference given the learned model. Examples are the **variational RNN**, where $p(\mathbf z_t\mid\mathbf z_{t-1})$ and $p(\mathbf y_t\mid\mathbf z_t)$ are neural networks trained with amortized variational inference, and **neural ODEs with Kalman updates**, where continuous-time dynamics $d\mathbf z/dt = f_\theta(\mathbf z, t)$ are combined with discrete observations.

The Kalman filter is also the motion model inside many **multi-object visual trackers**:

| Tracker | Year | State estimator / motion model | Highlights |
|---|---|---|---|
| SORT | 2016 | Linear KF (constant velocity) | Fast baseline; short-term linear motion |
| DeepSORT | 2017 | Linear KF (constant velocity) | Adds deep re-identification; longer occlusions |
| Tracktor++ | 2019 | Detector box regression | Detector regression as motion model |
| CenterTrack | 2020 | Learned offsets (no KF) | Tracks centres via regressed inter-frame offsets |
| ByteTrack | 2021 | Linear KF (constant velocity) | Uses low-score detections for continuity |
| BoT-SORT | 2022 | KF + camera motion compensation | Improved box state, stable motion |
| StrongSORT | 2022 | KF + motion/camera correction | Upgraded DeepSORT baseline |
| TrackFormer | 2022 | Track queries (Transformer) | End-to-end tracking by attention; no explicit KF |
| OC-SORT | 2023 | KF + observation-centric re-update | Reduces KF drift during occlusion |

## Summary

1. **Bayesian filter → Kalman filter.** Predict (propagate uncertainty), then update (Bayes' rule). Linear-Gaussian models keep everything Gaussian, so only $\boldsymbol\mu$ and $\boldsymbol\Sigma$ are tracked.
2. **Covariance.** Prediction reshapes ($\mathbf F_t$) and inflates ($\mathbf Q_t$) the uncertainty; the update shrinks it. Correlations let us estimate states that are never measured.
3. **Kalman gain.** It is the minimum-variance blend and depends only on relative uncertainty. It does not depend on the data and converges to a steady state.
4. **Design.** A large $\boldsymbol\Sigma_0$ is safe and $\boldsymbol\mu_0$ is forgotten. $\mathbf Q_t$ and $\mathbf R_t$ set the bandwidth. Check the innovations (NIS) for consistency.
5. **Extensions.** EKF and UKF for nonlinear systems, the RTS smoother for offline problems, and deep learning variants.

## Further reading

**Classic references**

- R. E. Kalman (1960), "A new approach to linear filtering and prediction problems," *ASME Journal of Basic Engineering*. doi:10.1115/1.3662552
- H. E. Rauch, F. Tung, C. T. Striebel (1965), "Maximum likelihood estimates of linear dynamic systems," *AIAA Journal* (the RTS smoother). doi:10.2514/3.3166

**Textbooks**

- K. P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (MIT Press, 2023), Chapter 8 (Gaussian filtering and smoothing).
- S. Särkkä and L. Svensson, *Bayesian Filtering and Smoothing*, 2nd ed. (Cambridge University Press, 2023).
- D. Simon, *Optimal State Estimation: Kalman, $H_\infty$, and Nonlinear Approaches* (Wiley, 2006).

**Tutorials**

- G. Welch and G. Bishop, "An introduction to the Kalman filter," UNC TR 95-041 (1995; updated 2006).
- Y. Pei, S. Biswas, D. S. Fussell, K. Pingali, "An elementary introduction to Kalman filtering," arXiv:1710.04055 (2017).

**Modern sequence models built on state spaces**

- A. Gu, K. Goel, C. Ré, "Efficiently modeling long sequences with structured state spaces (S4)," ICLR 2022, arXiv:2111.00396.
- A. Gu and T. Dao, "Mamba: linear-time sequence modeling with selective state spaces," arXiv:2312.00752 (2023).

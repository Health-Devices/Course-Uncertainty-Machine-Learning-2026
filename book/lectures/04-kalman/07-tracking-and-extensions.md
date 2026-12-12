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

## Computational complexity

Per time step, with $n_z$ state components and $n_y$ measurement components:

| Operation | Cost |
|---|---|
| Predicted mean (matrix–vector) | $O(n_z^2)$ |
| Predicted covariance (matrix–matrix) | $O(n_z^3)$ |
| $\mathbf S_t$, gain, mean and covariance update | $O(n_z^2 n_y)$ |
| Inverse of $\mathbf S_t$ | $O(n_y^3)$ |

The total is $O(n_z^3)$ per step with **constant memory** $O(n_z^2)$: only the current $\boldsymbol\mu_{t|t}$ and $\boldsymbol\Sigma_{t|t}$ are stored. Batch inference over all $T$ steps at once would cost $O(T^3 n_z^3)$.

## Key properties

1. **Optimality.** For linear-Gaussian models the Kalman filter is the minimum mean squared error (MMSE) estimator, the best linear unbiased estimator (BLUE), and the maximum a posteriori (MAP) estimator.
2. **Consistency.** The innovations are white noise, $\tilde{\mathbf y}_t \sim \mathcal N(\mathbf 0, \mathbf S_t)$, and $\boldsymbol\Sigma_{t|t}$ represents the true uncertainty, provided the model is correct.
3. **Separability.** Estimation and control can be designed independently. This is the basis of linear quadratic Gaussian (LQG) control.

## Limitations and extensions

The Kalman filter assumes linear dynamics and observations, Gaussian noise, and known parameters $\mathbf F_t, \mathbf H_t, \mathbf Q_t, \mathbf R_t$. When these fail:

| Violated assumption | Remedies |
|---|---|
| Nonlinear system | Extended Kalman filter (Jacobians), unscented Kalman filter (sigma points), particle filter (Monte Carlo) |
| Non-Gaussian noise | Mixture Kalman filters, particle filters |
| Unknown parameters | Expectation–maximization (EM), adaptive Kalman filtering |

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

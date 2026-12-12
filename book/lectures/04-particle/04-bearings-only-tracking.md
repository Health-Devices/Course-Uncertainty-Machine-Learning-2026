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

# Example: bearings-only tracking

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, C
from particle import ess, normalize_log_weights, systematic_resample, wrap_angle, bearing_loglik
```

A passive sensor (sonar, an electro-optical camera) at the origin measures only the **bearing** to a moving target, never its range. From a sequence of noisy angles we want the target's position and velocity. This is the classic test problem of Gordon, Salmond and Smith (1993), the paper that introduced the bootstrap filter.

## The model

The state holds position and velocity in 2-D, $\mathbf z_k = [s_{x,k}, V_{x,k}, s_{y,k}, V_{y,k}]^\top$, and the target moves with nearly constant velocity, disturbed by a small random acceleration:

$$
\mathbf z_k = \mathbf F \mathbf z_{k-1} + \boldsymbol\Gamma \mathbf a_k,
\qquad
\mathbf F = \begin{bmatrix} 1 & \Delta t & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & \Delta t \\ 0 & 0 & 0 & 1 \end{bmatrix},
\qquad
\boldsymbol\Gamma = \begin{bmatrix} \Delta t^2/2 & 0 \\ \Delta t & 0 \\ 0 & \Delta t^2/2 \\ 0 & \Delta t \end{bmatrix},
\qquad
\mathbf a_k \sim \mathcal N(\mathbf 0, \sigma_a^2 \mathbf I).
$$

The measurement is the bearing, wrapped to $[-\pi, \pi)$:

$$
y_k = \operatorname{wrap}\big(\operatorname{atan2}(s_{y,k}, s_{x,k}) + v_k\big), \qquad v_k \sim \mathcal N(0, \sigma_v^2).
$$

The dynamics are linear, but the measurement is **strongly nonlinear**, and one bearing says nothing about range: all positions along the line of sight fit it equally well. The posterior is therefore elongated along the bearing and can be far from Gaussian, which is exactly where a Kalman filter (even an extended one) struggles and a particle filter does not.

## The particle filter

The bootstrap filter needs only two ingredients:

- **Propagation:** for each particle draw $\mathbf a_k^{(m)} \sim \mathcal N(\mathbf 0, \sigma_a^2 \mathbf I)$ and set $\mathbf z_k^{(m)} = \mathbf F \mathbf z_{k-1}^{(m)} + \boldsymbol\Gamma \mathbf a_k^{(m)}$.
- **Weighting:** $w_k^{*(m)} = w_{k-1}^{(m)}\, \mathcal N\big(\operatorname{wrap}(y_k - \operatorname{atan2}(s_{y,k}^{(m)}, s_{x,k}^{(m)}));\ 0,\ \sigma_v^2\big)$. Wrapping the difference avoids a false jump of $2\pi$ when the bearing crosses $\pm\pi$.

Normalize, estimate with the weighted mean, and resample (systematically) when the effective sample size drops below $M/2$.

We keep the noise levels of the original paper ($\Delta t = 1$, $\sigma_a = 0.001$, $\sigma_v = 0.005$ rad) but run 30 time steps with a target that **crosses** the field of view: it starts at $(-0.5,\ 0.6)$ and moves to the right at about 0.03 units per step. The filter starts from a vague prior, $s_x \sim \mathcal N(-0.3, 0.4^2)$, $V_x \sim \mathcal N(0.03, 0.015^2)$, $s_y \sim \mathcal N(0.6, 0.3^2)$, $V_y \sim \mathcal N(0, 0.015^2)$, and uses $M = 5000$ particles.

```{code-cell} ipython3
:tags: [hide-input]
F = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1.0]])
G = np.array([[0.5, 0], [1, 0], [0, 0.5], [0, 1.0]])
sigma_a, sigma_v, T = 0.001, 0.005, 30
R = sigma_v**2
prior_mean = np.array([-0.3, 0.03, 0.6, 0.0])
prior_sd = np.array([0.4, 0.015, 0.3, 0.015])

# simulate the target and the bearings
rng = np.random.default_rng(3)
z = np.array([-0.5, 0.03, 0.6, -0.005])
truth, bearings = [], []
for k in range(T):
    z = F @ z + G @ rng.normal(0, sigma_a, 2)
    truth.append(z)
    bearings.append(wrap_angle(np.arctan2(z[2], z[0]) + rng.normal(0, sigma_v)))
truth, bearings = np.array(truth), np.array(bearings)

def run_pf(M, seed, keep=False):
    r = np.random.default_rng(seed)
    P = prior_mean + prior_sd * r.standard_normal((M, 4))
    logw = np.full(M, -np.log(M))
    est, ess_k, range_sd, clouds = [], [], [], []
    for k in range(T):
        P = P @ F.T + r.normal(0, sigma_a, (M, 2)) @ G.T                     # propagate
        w, logw = normalize_log_weights(logw + bearing_loglik(bearings[k], P, R))   # weight
        est.append(w @ P); ess_k.append(ess(w))
        rng_k = np.hypot(P[:, 0], P[:, 2])
        range_sd.append(np.sqrt(w @ (rng_k - w @ rng_k) ** 2))
        if keep:                                   # a 600-point sample of the posterior, for plotting
            clouds.append(P[r.choice(M, 600, p=w)])
        if ess(w) < M / 2:                                                   # resample
            P = P[systematic_resample(w, r)]
            logw = np.full(M, -np.log(M))
    return np.array(est), np.array(ess_k), np.array(range_sd), clouds

est, ess_k, range_sd, clouds = run_pf(5000, seed=108, keep=True)
pos_err = np.linalg.norm(est[:, [0, 2]] - truth[:, [0, 2]], axis=1)
true_range = np.hypot(truth[:, 0], truth[:, 2])
for k in [1, 10, 20, 30]:
    print(f"k = {k:2d}: position error {pos_err[k-1]:.3f},  true range {true_range[k-1]:.2f},  "
          f"posterior std of range {range_sd[k-1]:.3f}")
```

Step through time with the slider. The grey points are a sample from the particle filter's posterior; the red line is the measured bearing.

```{code-cell} ipython3
:tags: [hide-input]
def build(k):
    i = k - 1
    cloud = clouds[i]
    L = 1.5
    traces = [
        go.Scatter(x=cloud[:, 0], y=cloud[:, 2], mode="markers", name="posterior sample (particles)",
                   marker=dict(size=4, color="rgba(71,85,105,0.35)")),
        go.Scatter(x=[0, L * np.cos(bearings[i])], y=[0, L * np.sin(bearings[i])], mode="lines",
                   name="measured bearing", line=dict(color=C["meas"], width=2)),
        go.Scatter(x=truth[:k, 0], y=truth[:k, 2], mode="lines+markers", name="true path",
                   line=dict(color=C["truth"], width=2), marker=dict(size=4)),
        go.Scatter(x=est[:k, 0], y=est[:k, 2], mode="lines+markers", name="particle filter estimate",
                   line=dict(color=C["post"], width=3), marker=dict(size=5)),
        go.Scatter(x=[0], y=[0], mode="markers", name="sensor",
                   marker=dict(symbol="triangle-up", size=13, color=C["pred"])),
    ]
    return traces, (f"k = {k}:  position error {pos_err[i]:.3f},  posterior std of range {range_sd[i]:.3f},  "
                    f"ESS {ess_k[i]:.0f} of 5000")

fig = slider_figure([1, 2, 3, 5, 8, 12, 16, 20, 25, 30], build, label="time step k", fmt="{}", active=0)
fig.update_xaxes(title="s_x", range=[-1.2, 1.2])
fig.update_yaxes(title="s_y", range=[-0.2, 1.4], scaleanchor="x", scaleratio=1)
show(fig, height=620)
```

What to look for:

- **After the first bearing**, the posterior is a thin cloud along the line of sight, spanning every range the prior allows: an elongated, non-Gaussian shape that a single Kalman-filter ellipse describes poorly.
- **As the target crosses the field of view**, the cloud narrows across the line of sight, but it **stays stretched along it**: the range remains the least certain quantity.
- This is not a weakness of the filter but of the data. For a constant-velocity target and a fixed sensor, a target twice as far away moving twice as fast produces exactly the same bearings, so bearings alone cannot pin down the range; what the filter knows about range comes largely from the prior. In practice the observer manoeuvres, or a second sensor is added, to make the range observable.

### Particles and honesty

Here the process noise is tiny, so the particles are vulnerable to **sample impoverishment**. Repeating the filter 20 times for each number of particles compares the final **range error** with the filter's own **reported** uncertainty (the posterior standard deviation of the range). For an honest filter their ratio is around 1:

```{code-cell} ipython3
:tags: [hide-input]
for M in [200, 1000, 5000]:
    runs = [run_pf(M, seed=s) for s in range(100, 120)]
    err = np.array([abs(np.hypot(e[-1, 0], e[-1, 2]) - true_range[-1]) for e, *_ in runs])
    sd = np.array([r_sd[-1] for _, _, r_sd, _ in runs])
    print(f"M = {M:5d}:  median range error {np.median(err):.3f},  median reported std {np.median(sd):.3f},  "
          f"median error / reported std {np.median(err / sd):.1f}")
```

With few particles the cloud collapses after repeated resampling: the filter reports a **small range uncertainty while its error is many times larger**. It is overconfident. With more particles the reported uncertainty grows towards the genuine ambiguity, and the error becomes roughly consistent with it, although individual runs can still be overconfident because the process noise is so small. More particles do not create information that the bearings lack, but they keep the filter **honest** about what it does not know. Jittering the particles after resampling is a common remedy, but it must be tuned with care: here, jitter large enough to matter disturbs the velocities and makes the estimates worse.

## Computational cost

For $M$ particles, one time step needs, per particle, a few random numbers, a propagation through the state equation, and one evaluation of the nonlinear likelihood (an arctangent and an exponential), followed by normalization and possibly resampling:

| Component | Cost per particle | Total |
|---|---|---|
| Random number generation | $O(1)$ | $O(M)$ |
| State propagation | $O(d^2)$ | $O(M d^2)$ |
| Likelihood evaluation | $O(1)$ | $O(M)$ |
| Weight normalization | – | $O(M)$ |
| Resampling | – | $O(M)$ systematic, $O(M\log M)$ by sorting |

Here $d$ is the state dimension. The cost grows linearly with $M$, and the steps for different particles are independent, so particle filters parallelize well (resampling is the only step that couples the particles).

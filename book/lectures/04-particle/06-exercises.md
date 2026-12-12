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

# Exercises: particle filtering

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
from particle import ess, normalize_log_weights, systematic_resample
```

Try each problem before opening the solution. The concept problems appear in the chapters, next to the material they test:

- Problem 1 (multinomial resampling), Problem 4 (effective sample size) and Problem 7 (degeneracy versus impoverishment): [Resampling, degeneracy and the effective sample size](03-resampling-degeneracy.md)
- Problem 2 (optimal proposal): [Better proposals, strengths and limits](05-proposals-and-summary.md)
- Problem 3 (prior proposal): [Sequential importance sampling and the bootstrap filter](02-sequential-importance-sampling.md)

## Practical applications

:::{admonition} Problem 5: Bearings-only tracking
:class: note
Consider the bearings-only tracking problem with state $\mathbf z_k = [s_{x,k}, V_{x,k}, s_{y,k}, V_{y,k}]^\top$ (position and velocity in 2-D) and

$$
\mathbf z_{k+1} = \begin{bmatrix} 1 & \Delta t & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & \Delta t \\ 0 & 0 & 0 & 1 \end{bmatrix} \mathbf z_k + \mathbf u_k,
\qquad \mathbf u_k \sim \mathcal N(0, Q),
$$

$$
y_k=\operatorname{wrap}\bigl(\operatorname{atan2}(s_{y,k},s_{x,k})+v_k\bigr), \qquad v_k\sim\mathcal N(0,R),
$$

with angles in radians and $\operatorname{wrap}$ returning an angle in $[-\pi,\pi)$. Assume the target never occupies the sensor position and that an initial state prior is available.

1. Design a particle filter for this nonlinear, non-Gaussian problem.
2. Specify the state equation $\mathbf z_k = f_z(\mathbf z_{k-1}, \mathbf u_k)$ and observation equation $y_k = f_y(\mathbf z_k, v_k)$ explicitly.
3. With $M=100$ particles, describe the complete algorithm.
4. Explain why the standard linear Kalman filter does not give the exact Bayesian update for this problem.
:::

:::{dropdown} Solution
1. Use a bootstrap particle filter: propagate the particles with the transition model and weight them with the bearing likelihood.
2. With the transition matrix $F$ above, $f_z(\mathbf z,\mathbf u)=F\mathbf z+\mathbf u$. Write $h(\mathbf z)=\operatorname{atan2}(s_y,s_x)$. Then $f_y(\mathbf z,v)=\operatorname{wrap}(h(\mathbf z)+v)$, and the likelihood on $[-\pi,\pi)$ is the wrapped Gaussian

   $$
   p(y\mid\mathbf z)=\sum_{m\in\mathbb Z}\mathcal N\big(y-h(\mathbf z)+2\pi m;\,0,\,R\big).
   $$

   For small $R$ only the term with the wrapped difference matters, which is what the implementation in [Bearings-only tracking](04-bearings-only-tracking.md) uses.
3. Draw 100 particles from the initial prior and set every weight to $1/100$. At each step, propagate each particle independently with $\mathcal N(0,Q)$ process noise. Multiply its previous weight by the bearing likelihood and normalize, as in Problem 3. Estimate the state by the weighted mean before resampling. If the ESS is below 50, draw one $U\sim\mathcal U[0,1/100)$ and select the ancestors by inverting the cumulative weights at $U+j/100$, $j=0,\ldots,99$ (systematic resampling). Copy the selected states and reset the weights to $1/100$.
4. The measurement is nonlinear and the posterior can be non-Gaussian, even though the process and measurement noise are Gaussian before wrapping. The standard linear Kalman update therefore does not give the exact posterior. The particle filter evaluates the nonlinear likelihood directly; its accuracy still depends on the number of particles, how well the prior covers the truth, and how much information the bearings provide.
:::

:::{admonition} Problem 6: Visual object tracking
:class: note
Track an object in 2-D with uniform process noise:

$$
\mathbf z_k = \mathbf z_{k-1} + \mathbf u_k, \quad \mathbf u_k \sim \mathcal U([-10,10]^2),
\qquad
\mathbf y_k = \mathbf z_k + \mathbf v_k, \quad \mathbf v_k \sim \mathcal N(0, \Sigma_v),
\quad \Sigma_v = \begin{bmatrix} 2 & 0.5 \\ 0.5 & 2 \end{bmatrix}.
$$

1. What kind of optimality can the Kalman filter retain, and why does its update generally differ from the exact Bayesian update?
2. Design a particle filter for this non-Gaussian process-noise problem.
3. Simulate a target moving on a circle with $\mathbf z^{\rm true}_k=30[\cos(0.12k),\sin(0.12k)]^\top$ for $k=0,\ldots,119$, and generate observations with the stated covariance. Initialize 100 equally weighted particles from $\mathcal N(\mathbf z^{\rm true}_0,4I_2)$ and process the measurements $k=1,\ldots,119$. Compare the random-walk filter with and without systematic resampling at ESS $<50$, using the same observations and initialization in both runs. Report the position RMSE and the median ESS measured before any resampling. Repeat with several seeds.
:::

:::{dropdown} Solution
1. The model is linear, and the uniform process noise has covariance $(100/3)I_2$. Under the usual independence and second-moment assumptions, the Kalman filter with $Q=(100/3)I_2$ gives the **best linear** estimate. The exact posterior is generally non-Gaussian, and its conditional mean can differ from that linear estimate.
2. Add an independent uniform draw on $[-10,10]^2$ to each particle. Use the weight update of Problem 3 with the likelihood

   $$
   p(\mathbf y_k\mid\mathbf z_k^{(i)})=\mathcal N(\mathbf y_k;\,\mathbf z_k^{(i)},\,\Sigma_v),
   $$

   and compute the weighted position estimate. In the resampling run, apply the systematic rule of Problem 5 when ESS $<50$ and reset the weights to $1/M$.
3. For each trial compute $\sqrt{\frac{1}{119}\sum_{k=1}^{119}\|\hat{\mathbf z}_k-\mathbf z_k^{\rm true}\|^2}$ and the median of the 119 pre-resampling ESS values. For trial $j=0,\ldots,29$ use NumPy's `default_rng` with seed $j$ for the measurements, $1000+j$ for initialization and propagation, and $2000+j$ for systematic resampling; initialize by adding independent $\mathcal N(0,2^2)$ draws to the coordinates. Medians over the 30 paired trials (computed in the cell below):

   | Filter | Position RMSE | Pre-resampling ESS |
   |---|---|---|
   | Without resampling | 35.76 | 1.00 |
   | With systematic resampling | 2.08 | 6.32 |

   The resampling condition triggers at essentially every update. Without resampling, almost all the weight sits on one particle after a few steps, and that particle's random walk soon drifts away from the target. Keep the weights in the log domain: multiplied directly, the weights of the run without resampling underflow to zero within a few steps. The comparison is specific to this trajectory, proposal and particle count.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with code: Problem 6, 30 paired trials
Sv = np.array([[2, 0.5], [0.5, 2]]); Sv_inv = np.linalg.inv(Sv); M, K = 100, 120

def trial(j, resample):
    k = np.arange(K)
    z = 30 * np.stack([np.cos(0.12 * k), np.sin(0.12 * k)], axis=1)
    y = z + np.random.default_rng(j).multivariate_normal(np.zeros(2), Sv, size=K)
    rng_p, rng_r = np.random.default_rng(1000 + j), np.random.default_rng(2000 + j)
    p = z[0] + rng_p.normal(0, 2, (M, 2))
    logw = np.full(M, -np.log(M))
    est, ess_vals = [], []
    for t in range(1, K):
        p = p + rng_p.uniform(-10, 10, (M, 2))                         # propagate
        d = y[t] - p
        w, logw = normalize_log_weights(logw - 0.5 * np.einsum("ij,jk,ik->i", d, Sv_inv, d))
        est.append(w @ p); ess_vals.append(ess(w))
        if resample and ess(w) < 50:
            p = p[systematic_resample(w, rng_r)]; logw = np.full(M, -np.log(M))
    rmse = np.sqrt(np.mean(np.sum((np.array(est) - z[1:]) ** 2, axis=1)))
    return rmse, np.median(ess_vals)

for resample in [False, True]:
    res = np.array([trial(j, resample) for j in range(30)])
    print(f"{'with' if resample else 'without':7s} resampling: median RMSE {np.median(res[:, 0]):6.2f}, "
          f"median pre-resampling ESS {np.median(res[:, 1]):.2f}")
```

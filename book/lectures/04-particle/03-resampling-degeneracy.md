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

# Resampling, degeneracy and the effective sample size

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from bookplot import show, slider_figure, band, C
from particle import ess, normalize_log_weights, multinomial_resample, systematic_resample
from kalman import kf_1d

rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))

def simulate_rw(T, q, r, seed):
    rng = np.random.default_rng(seed)
    z = np.cumsum(rng.normal(0, np.sqrt(q), T))
    return z, z + rng.normal(0, np.sqrt(r), T)

def bootstrap_pf(y, q, r, M, seed, resample="ess", threshold=0.5, record=False):
    """Bootstrap PF for the scalar random walk. resample: 'never', 'ess' or 'always'."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(M)                       # z_0 ~ N(0, 1)
    logw = np.full(M, -np.log(M))
    means, ess_before, history = [], [], []
    for yk in y:
        z = z + rng.normal(0, np.sqrt(q), M)                       # propagate
        w, logw = normalize_log_weights(logw - 0.5 * (yk - z) ** 2 / r)   # weight
        means.append(w @ z); ess_before.append(ess(w))
        if record:
            history.append((z.copy(), w.copy()))
        if resample == "always" or (resample == "ess" and ess(w) < threshold * M):
            z = z[systematic_resample(w, rng)]
            logw = np.full(M, -np.log(M))
    return np.array(means), np.array(ess_before), history
```

## Weight degeneracy

Run sequential importance sampling for a while and a problem appears: the weights are products of many likelihood factors, and small differences multiply. After some steps, **almost all the weight sits on a few particles**, and the rest contribute nothing while still costing computation. This is **weight degeneracy**.

The figure runs SIS on the random walk with $q=r=1$ and $M=100$ particles, without and with resampling. Each particle is a green stem at its position, with height equal to its normalized weight; the dashed line marks the true state. Move the slider through time.

```{code-cell} ipython3
:tags: [hide-input]
T, q, r, M = 30, 1.0, 1.0, 100
z_true, y = simulate_rw(T, q, r, seed=21)
_, ess_sis, hist_sis = bootstrap_pf(y, q, r, M, seed=4, resample="never", record=True)
_, ess_sir, hist_sir = bootstrap_pf(y, q, r, M, seed=4, resample="ess", record=True)

def stems(zs, ws):
    xs = np.column_stack([zs, zs, np.full(len(zs), np.nan)]).ravel()
    ys = np.column_stack([np.zeros(len(zs)), ws, np.full(len(zs), np.nan)]).ravel()
    return xs, ys

def build(k):
    items = []
    for col, (hist, name) in enumerate([(hist_sis, "without resampling"), (hist_sir, "with resampling")], start=1):
        zs, ws = hist[k - 1]
        xs, ys = stems(zs, ws)
        items.append((go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C["post"], width=2),
                                 name="particle weights", showlegend=False), 1, col))
        items.append((go.Scatter(x=[z_true[k - 1]] * 2, y=[0, 1], mode="lines", name="true state",
                                 line=dict(color=C["truth"], dash="dash"), showlegend=False), 1, col))
    return items, (f"step k = {k}:  ESS without resampling = {ess_sis[k - 1]:.1f},  "
                   f"with resampling = {ess_sir[k - 1]:.1f}  (of {M})")

fig = slider_figure([1, 2, 3, 5, 8, 12, 20, 30], build, label="time step k", fmt="{}",
                    rows=1, cols=2, subplot_titles=("Without resampling (SIS)", "With resampling when ESS < M/2"), active=4)
fig.update_yaxes(title_text="normalized weight", range=[0, 1.02], row=1, col=1)
fig.update_yaxes(range=[0, 1.02], row=1, col=2)
fig.update_xaxes(title_text="particle position z_k")
show(fig, height=480)
```

Without resampling, the effective sample size drops to about 1 within a few steps: one particle carries all the weight, and the "cloud" no longer describes the posterior. With resampling, the weights stay spread over many particles.

## Resampling

**Resampling** removes the degeneracy by drawing a new, equally weighted particle set from the weighted one: particles with large weights are **duplicated**, particles with small weights **disappear**, and all weights are reset to $1/M$. The new set $\{\bar{\mathbf z}_k^{(m)}, 1/M\}$ is drawn from the empirical distribution

$$
\sum_{j=1}^{M} w_k^{(j)}\, \delta\big(\mathbf z_k - \mathbf z_k^{(j)}\big).
$$

Two common schemes:

- **Multinomial resampling:** draw $M$ ancestor indices independently, each equal to $j$ with probability $w_k^{(j)}$.
- **Systematic resampling:** draw a single $U\sim\mathcal U[0,1/M)$ and select the ancestors at the points $U + j/M$, $j=0,\dots,M-1$, of the cumulative weights. It costs $O(M)$, uses one random number, and adds less randomness than multinomial resampling.

Both give each particle $M w^{(j)}$ copies **on average**. The difference is in the spread. Here a particle with weight 0.2 among $M=100$ particles is resampled 10,000 times with each scheme:

```{code-cell} ipython3
:tags: [hide-input]
rng = np.random.default_rng(0)
w = np.full(100, 0.8 / 99); w[0] = 0.2                    # particle 0 has weight 0.2
counts = {name: np.array([np.sum(f(w, rng) == 0) for _ in range(10000)])
          for name, f in [("multinomial", multinomial_resample), ("systematic", systematic_resample)]}
for name, c in counts.items():
    print(f"{name:12s}: mean copies {c.mean():5.2f},  standard deviation {c.std():4.2f},  "
          f"range {c.min()}–{c.max()}")
```

Both schemes are unbiased (20 copies on average); systematic resampling makes exactly 20 copies here, while multinomial resampling varies by about ±4.

## The effective sample size

Resampling at every step throws away information (see *sample impoverishment* below), so it is usually done only when the weights have become too uneven. The standard measure is the **effective sample size**

$$
N_{\text{eff}} \approx \frac{1}{\sum_{m=1}^M \big(\tilde w^{(m)}\big)^2},
$$

which is $M$ for equal weights and 1 when a single particle has all the weight. Resampling is triggered when $N_{\text{eff}}$ falls below a threshold $N_T$, often $M/2$.

## The complete particle filter

```{image} ../../images/pf-loop.svg
:alt: Loop of the particle filter. Initialize, then propagate, weight with the observation, normalize, resample if the effective sample size is below the threshold, estimate, and repeat for the next time step.
:width: 100%
:align: center
```

:::{admonition} Particle filter with resampling (bootstrap / SIR filter)
:class: tip
**Initialize:** $\mathbf z_0^{(m)} \sim p(\mathbf z_0)$, $w_0^{(m)}=1/M$. **For $k=1,2,\dots$:**

1. **Propagate:** $\mathbf z_k^{(m)} \sim p(\mathbf z_k \mid \mathbf z_{k-1}^{(m)})$.
2. **Weight:** $w_k^{*(m)} = w_{k-1}^{(m)} \, p(\mathbf y_k \mid \mathbf z_k^{(m)})$.
3. **Normalize:** $w_k^{(m)} = w_k^{*(m)} / \sum_{j} w_k^{*(j)}$.
4. **Resample** if $N_{\text{eff}} < N_T$, and reset the weights to $1/M$.
5. **Estimate:** $\hat{\mathbf z}_k = \sum_m w_k^{(m)} \mathbf z_k^{(m)}$ (computed before resampling).

For a general proposal $q$, sample from $q$ in step 1 and multiply the weight in step 2 by $p(\mathbf z_k\mid\mathbf z_{k-1})/q$.
:::

### How many particles?

The random walk with $q=r=1$ is linear-Gaussian, so the Kalman filter gives the exact posterior mean. Here the particle filter is compared with it over 100 steps. Move the slider to change the number of particles.

```{code-cell} ipython3
:tags: [hide-input]
T2 = 100
z2, y2 = simulate_rw(T2, 1.0, 1.0, seed=33)
kf_mean, kf_var, *_ = kf_1d(y2, q=1.0, r=1.0, mu0=0.0, var0=1.0)
t2 = np.arange(1, T2 + 1)

def build(M):
    pf_mean, ess_b, _ = bootstrap_pf(y2, 1.0, 1.0, M, seed=7)
    traces = [
        band(t2, kf_mean, np.sqrt(kf_var), name="exact posterior ±2σ (Kalman)"),
        go.Scatter(x=t2, y=y2, mode="markers", name="measurements", marker=dict(color=C["meas"], size=5, opacity=0.5)),
        go.Scatter(x=t2, y=kf_mean, name="exact posterior mean (Kalman)", line=dict(color=C["truth"], width=2)),
        go.Scatter(x=t2, y=pf_mean, name="particle filter mean", line=dict(color=C["orange"], width=2.5)),
    ]
    return traces, (f"M = {M}:  RMS difference from the exact mean = {rmse(pf_mean - kf_mean):.3f}  "
                    f"(posterior std ≈ {np.sqrt(kf_var[-1]):.2f})")

fig = slider_figure([5, 10, 30, 100, 300, 1000], build, label="number of particles M", active=2)
fig.update_xaxes(title="time step k")
fig.update_yaxes(title="state")
show(fig, height=500)
```

With a few dozen particles the particle filter is already close to the exact answer here. The Monte Carlo error falls roughly like $1/\sqrt M$, but the number of particles needed grows quickly with the **dimension** of the state and with how informative (peaked) the likelihood is.

## Sample impoverishment

Resampling fixes degeneracy but creates a different problem. Copies of the same particle are identical, so after resampling the cloud contains **fewer distinct states**. The process noise in the next propagation step is the only thing that separates the copies again. If it is small, the cloud keeps collapsing: this is **sample impoverishment**.

The figure filters a nearly static state (the random walk with small process noise $q$, measured with $r=1$), resampling at every step to make the effect visible. The bottom panel counts the distinct particle values; the top panel compares the spread of the particle cloud with the exact posterior standard deviation. Move the slider to change $q$.

```{code-cell} ipython3
:tags: [hide-input]
T3, r3, M3 = 60, 1.0, 100
t3 = np.arange(1, T3 + 1)

def impoverishment_run(q):
    rng_d = np.random.default_rng(12)
    z = np.cumsum(rng_d.normal(0, np.sqrt(q), T3)) if q > 0 else np.zeros(T3)
    y = z + rng_d.normal(0, np.sqrt(r3), T3)
    rng = np.random.default_rng(3)
    parts = rng.standard_normal(M3)
    sd, distinct = [], []
    for yk in y:
        parts = parts + (rng.normal(0, np.sqrt(q), M3) if q > 0 else 0)
        w, _ = normalize_log_weights(-0.5 * (yk - parts) ** 2 / r3)
        parts = parts[systematic_resample(w, rng)]
        sd.append(parts.std()); distinct.append(len(np.unique(np.round(parts, 9))))
    _, var_exact, *_ = kf_1d(y, q, r3, mu0=0.0, var0=1.0)
    return np.array(sd), np.array(distinct), np.sqrt(var_exact)

def build(q):
    sd, distinct, sd_exact = impoverishment_run(q)
    items = [
        (go.Scatter(x=t3, y=sd_exact, name="exact posterior std", line=dict(color=C["truth"], width=2)), 1, 1),
        (go.Scatter(x=t3, y=sd, name="spread of the particle cloud", line=dict(color=C["orange"], width=2.5)), 1, 1),
        (go.Scatter(x=t3, y=distinct, name="distinct particles", line=dict(color=C["gain"], width=2.5)), 2, 1),
    ]
    return items, f"process noise q = {q:g}:  {distinct[-1]} distinct particles out of {M3} at the last step"

fig = slider_figure([0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1], build, label="process noise q", fmt="{:g}",
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, active=0)
fig.update_yaxes(title_text="standard deviation", type="log", row=1, col=1)
fig.update_yaxes(title_text="distinct values", range=[0, 105], row=2, col=1)
fig.update_xaxes(title_text="time step k", row=2, col=1)
show(fig, height=600)
```

- With $q=0$ (a truly static state), the cloud collapses to **a handful of distinct values** within a few steps. Here the few survivors happen to straddle the truth, so their spread still roughly follows the exact posterior standard deviation, but the whole posterior is now carried by a few points: tails and quantiles are crude, and the filter can never explore new values again. In the [bearings-only example](04-bearings-only-tracking.md) the same collapse makes the filter **overconfident**.
- A little process noise lets the copies separate again: almost all particles stay distinct.
- Remedies when the model itself has (almost) no process noise: resample less often, **jitter** (add small noise to resampled particles, as in *regularized particle filters*), use an observation-informed proposal, or add a **resample–move** step with an MCMC kernel that leaves the posterior unchanged.

## Check your understanding

:::{admonition} Problem 1: Multinomial resampling
:class: note
Given $M$ particles $\{\mathbf z^{(i)}, \tilde w^{(i)}\}_{i=1}^M$ with $\sum_i \tilde w^{(i)} = 1$:

1. Explain how multinomial resampling works.
2. If a particle has normalized weight $\tilde w^{(i)} = 0.2$ and we draw $M=100$ resampled particles, what is the expected number of copies of this particle?
3. Show that the resampled distribution $\bar p(\mathbf z) = \sum_{i=1}^M \frac{N^{(i)}}{M}\delta(\mathbf z-\mathbf z^{(i)})$ is an unbiased approximation of $\hat p(\mathbf z) = \sum_{i=1}^M \tilde w^{(i)}\delta(\mathbf z-\mathbf z^{(i)})$.
:::

:::{dropdown} Solution
1. Draw $M$ independent ancestor indices with replacement, using probabilities $\tilde w^{(1)},\ldots,\tilde w^{(M)}$. Copy the selected states and give each copy weight $1/M$. The counts $(N^{(1)},\dots,N^{(M)})$ follow a multinomial distribution with $M$ trials and probabilities $\tilde w^{(i)}$.
2. The count for particle $i$ is binomial with mean $M\tilde w^{(i)}=100 \times 0.2=20$ copies (standard deviation $\sqrt{100 \times 0.2 \times 0.8}=4$, as in the experiment above).
3. Conditional on the weighted particle set, $\E[N^{(i)}/M]=\tilde w^{(i)}$. Therefore, for any bounded test function $g$,

   $$
   \E\!\left[\sum_i\frac{N^{(i)}}{M}g(\mathbf z^{(i)})\right] = \sum_i\tilde w^{(i)}g(\mathbf z^{(i)}).
   $$

   This is unbiasedness relative to the original weighted empirical distribution.
:::

:::{admonition} Problem 4: Effective sample size
:class: note
The effective number of samples is approximated by $N_{\text{eff}} \approx 1 / \sum_{i=1}^M (\tilde w^{(i)})^2$.

1. For what weight distributions is $N_{\text{eff}}$ maximal?
2. If all particles have equal weight $\tilde w^{(i)} = 1/M$, what is $N_{\text{eff}}$?
3. If one particle has weight 1 and the rest have weight 0, what is $N_{\text{eff}}$?
4. Why might one choose $N_T=M/2$ as a resampling threshold?
:::

:::{dropdown} Solution
1. Uniform weights. By Cauchy–Schwarz, $1=\big(\sum_i\tilde w^{(i)}\big)^2\le M\sum_i(\tilde w^{(i)})^2$, with equality only for equal weights, so $N_{\text{eff}} \le M$.
2. The denominator is $M \cdot (1/M)^2 = 1/M$, so $N_{\text{eff}} = M$.
3. The denominator is $1$, so $N_{\text{eff}} = 1$.
4. $M/2$ is a heuristic. Resampling redirects the particle budget towards states with large weights, but resampling too often discards distinct states and ancestors (impoverishment). The threshold balances the two effects and can be adjusted for the model and the proposal.
:::

:::{admonition} Problem 7: Degeneracy versus sample impoverishment
:class: note
1. Define and distinguish weight degeneracy and sample impoverishment.
2. Explain the mechanism by which resampling can cause sample impoverishment.
3. When is sample impoverishment most severe?
:::

:::{dropdown} Solution
1. **Weight degeneracy** means most of the normalized weight lies on very few particles; unequal likelihood factors amplify differences in the relative weights over time. **Sample impoverishment** means the particle states, or their ancestors, have lost diversity.
2. If a particle has weight $0.9$, multinomial resampling with $M=100$ produces 90 copies on average. Every copy then has weight $1/100$, so the weight-based ESS immediately becomes 100 even though many states are identical. The ESS measures how concentrated the **weights** are; the number of distinct states or ancestors reveals the loss of **diversity**.
3. When resampling is frequent, the weights are concentrated, and the process noise is too small to separate the copies during propagation, as in the $q=0$ case of the figure above. An observation-informed proposal can reduce the weight concentration, and a resample–move step with a kernel that preserves the target distribution can restore diversity.
:::

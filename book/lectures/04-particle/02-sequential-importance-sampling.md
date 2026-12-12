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

# Sequential importance sampling and the bootstrap filter

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
import plotly.graph_objects as go
from bookplot import show, slider_figure, gauss_pdf, C
from particle import ess, normalize_log_weights
```

This chapter turns importance sampling into a filter. The result, **sequential importance sampling (SIS)**, updates a weighted particle cloud one measurement at a time. Choosing the motion model as the proposal gives the simplest and most widely used particle filter, the **bootstrap filter**.

## The state space model, in two forms

The latent state $\{\mathbf z_k\}$ is a Markov process observed through noisy measurements:

$$
\textbf{latent state equation:}\quad \mathbf z_k = f_z(\mathbf z_{k-1}, \mathbf u_k),
\qquad\qquad
\textbf{observation equation:}\quad \mathbf y_k = f_y(\mathbf z_k, \mathbf v_k),
$$

where $f_z$ is the state transition function with process noise $\mathbf u_k$, and $f_y$ is the observation function with observation noise $\mathbf v_k$. Neither function has to be linear, and neither noise has to be Gaussian.

The same model can be written with **conditional densities**, which is the form a particle filter uses:

$$
p(\mathbf z_k \mid \mathbf z_{k-1}) \quad \text{(transition, or prior)}, \qquad\qquad p(\mathbf y_k \mid \mathbf z_k) \quad \text{(likelihood)} .
$$

Both densities follow from the functions $f_z$, $f_y$ and the distributions of $\mathbf u_k$ and $\mathbf v_k$.

## The Bayesian filtering objective

We want the posterior of the states given the observations, either over the whole trajectory, $p(\mathbf z_{0:k} \mid \mathbf y_{1:k})$, or for the current state, $p(\mathbf z_k \mid \mathbf y_{1:k})$. Any estimate then follows as an expectation,

$$
\E\big[g(\mathbf z_{0:k})\big] = \int g(\mathbf z_{0:k})\, p(\mathbf z_{0:k} \mid \mathbf y_{1:k})\, d\mathbf z_{0:k} .
$$

The recursion is the [Bayesian filter](../04-kalman/01-bayesian-filtering.md) from the Kalman filter lecture:

$$
\underbrace{p(\mathbf z_k \mid \mathbf y_{1:k-1}) = \int p(\mathbf z_k \mid \mathbf z_{k-1})\, p(\mathbf z_{k-1} \mid \mathbf y_{1:k-1})\, d\mathbf z_{k-1}}_{\text{predictive density (propagate)}},
\qquad
\underbrace{p(\mathbf z_k \mid \mathbf y_{1:k}) = \frac{p(\mathbf y_k \mid \mathbf z_k)\, p(\mathbf z_k \mid \mathbf y_{1:k-1})}{p(\mathbf y_k \mid \mathbf y_{1:k-1})}}_{\text{filtering density (update)}} .
$$

The integrals are tractable only in special cases, chiefly the linear-Gaussian one, which gives the Kalman filter. Otherwise we approximate them with Monte Carlo.

## Sequential importance sampling

Represent the posterior by $M$ particles $\mathbf z_k^{(m)}$ with normalized weights $w_k^{(m)}$:

$$
p(\mathbf z_k \mid \mathbf y_{1:k}) \approx \sum_{m=1}^{M} w_k^{(m)}\, \delta\big(\mathbf z_k - \mathbf z_k^{(m)}\big).
$$

If the proposal is built **sequentially**, one new state at a time,

$$
q(\mathbf z_{0:k}\mid \mathbf y_{1:k}) = q(\mathbf z_k\mid \mathbf z_{0:k-1},\mathbf y_{1:k})\; q(\mathbf z_{0:k-1}\mid \mathbf y_{1:k-1}),
$$

then the importance weights can also be updated one step at a time:

:::{admonition} SIS weight recursion
:class: important
$$
w_k^{(m)} \;\propto\;
w_{k-1}^{(m)}\;
\frac{p(\mathbf y_k\mid \mathbf z_k^{(m)})\; p(\mathbf z_k^{(m)}\mid \mathbf z_{k-1}^{(m)})}
     {q(\mathbf z_k^{(m)}\mid \mathbf z_{0:k-1}^{(m)},\mathbf y_{1:k})} .
$$

The new weight is the old weight times an **incremental weight**: likelihood × transition ÷ proposal.
:::

:::{dropdown} Derivation, step 1: a recursion for the trajectory posterior
Using Bayes' rule, the conditional independence of the observations (CI) and the Markov property,

$$
\begin{aligned}
p(\mathbf z_{0:k}\mid \mathbf y_{1:k})
&\propto p(\mathbf y_{1:k}\mid \mathbf z_{0:k})\,p(\mathbf z_{0:k})\\
&= p(\mathbf y_k\mid \mathbf y_{1:k-1},\mathbf z_{0:k})\,p(\mathbf y_{1:k-1}\mid \mathbf z_{0:k})\,p(\mathbf z_{0:k})\\
&\overset{\text{CI}}{=} p(\mathbf y_k\mid \mathbf z_k)\,p(\mathbf y_{1:k-1}\mid \mathbf z_{0:k-1})\,p(\mathbf z_k\mid \mathbf z_{0:k-1})\,p(\mathbf z_{0:k-1})\\
&\overset{\text{Markov}}{=} p(\mathbf y_k\mid \mathbf z_k)\,p(\mathbf z_k\mid \mathbf z_{k-1})\,\underbrace{p(\mathbf y_{1:k-1}\mid \mathbf z_{0:k-1})\,p(\mathbf z_{0:k-1})}_{\propto\,p(\mathbf z_{0:k-1}\mid \mathbf y_{1:k-1})}\\
&\propto p(\mathbf y_k\mid \mathbf z_k)\,p(\mathbf z_k\mid \mathbf z_{k-1})\,p(\mathbf z_{0:k-1}\mid \mathbf y_{1:k-1}).
\end{aligned}
$$
:::

:::{dropdown} Derivation, step 2: importance weights for trajectories
Draw whole trajectories from a proposal, $\mathbf z_{0:k}^{(m)} \sim q(\mathbf z_{0:k}\mid \mathbf y_{1:k})$, and weight them by target over proposal:

$$
w_k^{(m)} \propto
\frac{p(\mathbf z_{0:k}^{(m)}\mid \mathbf y_{1:k})}{q(\mathbf z_{0:k}^{(m)}\mid \mathbf y_{1:k})}
\propto
\frac{p(\mathbf y_k\mid \mathbf z_k^{(m)})\,p(\mathbf z_k^{(m)}\mid \mathbf z_{k-1}^{(m)})\,p(\mathbf z_{0:k-1}^{(m)}\mid \mathbf y_{1:k-1})}{q(\mathbf z_{0:k}^{(m)}\mid \mathbf y_{1:k})}.
$$
:::

:::{dropdown} Derivation, step 3: the recursion
Insert the sequential factorization of the proposal. The terms for the past trajectory form the previous weight:

$$
w_k^{(m)}
\propto \underbrace{\frac{p(\mathbf z_{0:k-1}^{(m)}\mid \mathbf y_{1:k-1})}{q(\mathbf z_{0:k-1}^{(m)}\mid \mathbf y_{1:k-1})}}_{\propto\,w_{k-1}^{(m)}}
\;\frac{p(\mathbf y_k\mid \mathbf z_k^{(m)})\,p(\mathbf z_k^{(m)}\mid \mathbf z_{k-1}^{(m)})}{q(\mathbf z_k^{(m)}\mid \mathbf z_{0:k-1}^{(m)},\mathbf y_{1:k})}.
$$
:::

:::{admonition} Sequential importance sampling (SIS)
:class: tip
**Initialize:** $\mathbf z_0^{(m)} \sim p(\mathbf z_0)$ and $w_0^{(m)}=1/M$ for $m=1,\dots,M$.

**For $k=1,2,\dots$:**

1. **Propose:** draw $\mathbf z_k^{(m)} \sim q(\mathbf z_k\mid \mathbf z_{0:k-1}^{(m)},\mathbf y_{1:k})$.
2. **Weight:** update $w_k^{(m)}$ with the recursion above.
3. **Normalize:** $\tilde w_k^{(m)} = w_k^{(m)} / \sum_{j=1}^M w_k^{(j)}$.
:::

## The prior proposal and the bootstrap filter

The simplest choice of proposal is the **transition model itself**:

$$
q(\mathbf z_k \mid \mathbf z_{k-1}^{(m)},\mathbf y_k) = p(\mathbf z_k \mid \mathbf z_{k-1}^{(m)}).
$$

Then the transition density cancels in the incremental weight, and only the likelihood remains:

$$
w_k^{*(m)} = w_{k-1}^{(m)}\; p(\mathbf y_k\mid \mathbf z_k^{(m)}) .
$$

:::{admonition} Bootstrap particle filter (prior proposal)
:class: tip
**Initialize:** $\mathbf z_0^{(m)} \sim p(\mathbf z_0)$, $w_0^{(m)}=1/M$.

**For $k=1,2,\dots$:**

1. **Propagate:** simulate each particle through the motion model, $\mathbf z_k^{(m)} \sim p(\mathbf z_k \mid \mathbf z_{k-1}^{(m)})$.
2. **Weight and normalize:** $w_k^{*(m)} = w_{k-1}^{(m)} \, p(\mathbf y_k \mid \mathbf z_k^{(m)})$, $\quad w_k^{(m)} = w_k^{*(m)} / \sum_{j} w_k^{*(j)}$.
3. **Estimate:** $\E[g(\mathbf z_k)\mid \mathbf y_{1:k}] \approx \sum_{m} w_k^{(m)}\, g(\mathbf z_k^{(m)})$, for example the posterior mean with $g(\mathbf z)=\mathbf z$.
:::

All the filter needs is the ability to **simulate** the motion model and to **evaluate** the likelihood. It never needs to linearize anything.

### One update, computed with particles

Take the scalar random walk of Problem 3 below: $z_k = z_{k-1} + u_k$ and $y_k = z_k + v_k$ with $u_k, v_k \sim \mathcal N(0,1)$. Start from the posterior $z_{k-1} \sim \mathcal N(0,1)$ and observe $y_k = 1.5$. This case is linear-Gaussian, so the exact posterior is known (a Kalman update gives $\mathcal N(1.0,\ 0.667)$) and we can check the particles against it. Move the slider to change the number of particles.

```{code-cell} ipython3
:tags: [hide-input]
y_obs = 1.5
exact_mean, exact_var = 2 / 3 * y_obs, 2 / 3          # prediction N(0, 2) combined with N(y, 1)
rng = np.random.default_rng(8)
z_prev_all = rng.standard_normal(10000)
u_all = rng.standard_normal(10000)
x = np.linspace(-4, 5, 400)
bins = np.linspace(-4, 5, 46)

def build(M):
    z = z_prev_all[:M] + u_all[:M]                     # 1. propagate through the motion model
    w, _ = normalize_log_weights(-0.5 * (y_obs - z) ** 2)   # 2. weight by the likelihood
    hist, edges = np.histogram(z, bins=bins, weights=w, density=True)
    centres = 0.5 * (edges[1:] + edges[:-1])
    mean, var = w @ z, w @ (z - w @ z) ** 2
    traces = [
        go.Bar(x=centres, y=hist, width=np.diff(edges), name="weighted particles",
               marker=dict(color="rgba(22,163,74,0.45)")),
        go.Scatter(x=x, y=gauss_pdf(x, 0, 2), name="prediction p(z_k | y_1:k-1)",
                   line=dict(color=C["pred"], dash="dash", width=2)),
        go.Scatter(x=x, y=gauss_pdf(x, exact_mean, exact_var), name="exact posterior",
                   line=dict(color=C["truth"], width=3)),
    ]
    return traces, (f"M = {M}:  particle mean {mean:.3f} (exact 1.000), variance {var:.3f} (exact 0.667), "
                    f"ESS {ess(w):.0f}")

fig = slider_figure([20, 50, 100, 500, 2000, 10000], build, label="number of particles M", active=2)
fig.update_xaxes(title="z_k", range=[-4, 5])
fig.update_yaxes(title="density", range=[0, 0.75])
fig.update_layout(bargap=0)
show(fig, height=500)
```

- The particles are spread like the **prediction**; the weights reshape them into the **posterior**.
- With more particles the weighted histogram matches the exact posterior more closely, and the estimated mean and variance converge to the Kalman values.
- Even after a single update the effective sample size is well below $M$: the weights are unequal. Repeated over many steps this becomes the main weakness of SIS, the subject of the next chapter.

## Check your understanding

:::{admonition} Problem 3: Particle filter with prior proposal
:class: note
For the state-space model with proposal $q(\mathbf z_k\mid\mathbf z_{k-1}, \mathbf y_k) = p(\mathbf z_k\mid\mathbf z_{k-1})$:

1. Derive the weight update in this case.
2. For a simple 1-D random walk $z_k = z_{k-1} + u_k$ with $u_k \sim \mathcal N(0, \sigma_u^2=1)$ and observation $y_k = z_k + v_k$ with $v_k \sim \mathcal N(0, \sigma_v^2=1)$, compute the densities $p(z_k\mid z_{k-1})$ and $p(y_k\mid z_k)$.
:::

:::{dropdown} Solution
1. Draw $\mathbf z_k^{(i)}\sim p(\cdot\mid\mathbf z_{k-1}^{(i)})$. The transition density cancels the prior proposal in the importance ratio, leaving

   $$
   w_k^{*(i)}=\tilde w_{k-1}^{(i)}\,p(\mathbf y_k\mid\mathbf z_k^{(i)}),
   \qquad \tilde w_k^{(i)}=\frac{w_k^{*(i)}}{\sum_jw_k^{*(j)}}.
   $$

2. In the scalar example both densities are Gaussian with unit variance:

   $$
   p(z_k\mid z_{k-1})=\frac{1}{\sqrt{2\pi}}\exp\!\Big[-\frac{(z_k-z_{k-1})^2}{2}\Big],
   \qquad
   p(y_k\mid z_k)=\frac{1}{\sqrt{2\pi}}\exp\!\Big[-\frac{(y_k-z_k)^2}{2}\Big].
   $$

   The likelihood is used as a function of $z_k$ for the observed $y_k$; its constant $1/\sqrt{2\pi}$ cancels when the weights are normalized.
:::

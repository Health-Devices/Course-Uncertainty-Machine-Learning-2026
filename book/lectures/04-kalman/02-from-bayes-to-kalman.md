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

# From the Bayesian filter to the Kalman filter

```{code-cell} ipython3
:tags: [remove-cell]
import sys
sys.path.insert(0, "../../_lib")
import numpy as np
np.set_printoptions(precision=4, suppress=True)
```

The Bayesian filter has two steps, each with an integral. In this chapter we show that in the linear-Gaussian case both integrals can be done exactly, and that every Kalman filter equation is just a known Gaussian identity with its symbols renamed.

## The key property: linear maps keep Gaussians Gaussian

If $\mathbf x \sim \mathcal N(\boldsymbol\mu, \boldsymbol\Sigma)$ and $\mathbf y = \mathbf A\mathbf x + \mathbf b + \mathbf w$ with independent noise $\mathbf w \sim \mathcal N(\mathbf 0, \mathbf W)$, then

$$
\mathbf y \sim \mathcal N\big(\mathbf A\boldsymbol\mu + \mathbf b,\; \mathbf A\boldsymbol\Sigma\mathbf A^\top + \mathbf W\big).
$$

Applied to filtering: if the posterior $p(\mathbf z_{t-1} \mid \mathbf y_{1:t-1})$ is Gaussian, then the prediction $p(\mathbf z_t \mid \mathbf y_{1:t-1})$ is Gaussian, and so is the new posterior $p(\mathbf z_t \mid \mathbf y_{1:t})$.

:::{important}
**The Kalman filter is recursive Gaussian propagation.** We only need to track the means $\boldsymbol\mu_{t|t}$ and the covariances $\boldsymbol\Sigma_{t|t}$ from step to step.
:::

## Notation: $t\mid t$ versus $t\mid t-1$

Read the subscript "$t\mid s$" as **"at time $t$, given data up to time $s$"**.

| Quantity | Definition | Name |
|---|---|---|
| $\boldsymbol\mu_{t\mid t-1}$, $\boldsymbol\Sigma_{t\mid t-1}$ | $\E[\mathbf z_t\mid \mathbf y_{1:t-1}]$, $\Cov(\mathbf z_t\mid \mathbf y_{1:t-1})$ | prediction |
| $\boldsymbol\mu_{t\mid t}$, $\boldsymbol\Sigma_{t\mid t}$ | $\E[\mathbf z_t\mid \mathbf y_{1:t}]$, $\Cov(\mathbf z_t\mid \mathbf y_{1:t})$ | filtered posterior |
| $\hat{\mathbf y}_t$ | $\E[\mathbf y_t\mid \mathbf y_{1:t-1}] = \mathbf H_t\boldsymbol\mu_{t\mid t-1}+\mathbf D_t\mathbf u_t+\mathbf d_t$ | predicted measurement |
| $\tilde{\mathbf y}_t$ | $\mathbf y_t-\hat{\mathbf y}_t$ | innovation |

For a nonlinear measurement function $h$, the predicted measurement becomes $\hat{\mathbf y}_t=\E[h(\mathbf z_t)\mid \mathbf y_{1:t-1}] \approx h(\boldsymbol\mu_{t\mid t-1})$.

## Toolbox: Gaussian identities

Every Kalman filter equation is one entry of this table. Two setups are used:

- **(A) Partitioned Gaussian:** $\begin{pmatrix}\mathbf x\\ \mathbf y\end{pmatrix} \sim \mathcal N\left(\begin{pmatrix}\boldsymbol\mu_x\\ \boldsymbol\mu_y\end{pmatrix}, \begin{pmatrix}\Sigma_{xx}&\Sigma_{xy}\\ \Sigma_{yx}&\Sigma_{yy}\end{pmatrix}\right)$
- **(B) Affine model:** $p(\mathbf x)=\mathcal N(\mathbf x;\boldsymbol\mu_x,\Sigma_x)$ and $p(\mathbf y\mid\mathbf x)=\mathcal N(\mathbf y;\mathbf A\mathbf x+\mathbf b,\,\Sigma_{y|x})$

| Result | Setup | Formula |
|---|---|---|
| **Theorem 1** (marginal) | (A) | $p(\mathbf x) = \mathcal N(\mathbf x;\boldsymbol\mu_x,\Sigma_{xx})$ |
| **Theorem 2** (conditional) | (A) | $\boldsymbol\mu_{x\mid y} = \boldsymbol\mu_x + \Sigma_{xy}\Sigma_{yy}^{-1}(\mathbf y-\boldsymbol\mu_y)$, $\;\Sigma_{x\mid y} = \Sigma_{xx} - \Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}$ |
| **Theorem 3** (affine joint) | (B) | $\begin{pmatrix}\mathbf x\\ \mathbf y\end{pmatrix} \sim \mathcal N\left(\begin{pmatrix}\boldsymbol\mu_x\\ \mathbf A\boldsymbol\mu_x+\mathbf b\end{pmatrix}, \begin{pmatrix}\Sigma_x & \Sigma_x\mathbf A^\top\\ \mathbf A\Sigma_x & \Sigma_{y|x}+\mathbf A\Sigma_x\mathbf A^\top\end{pmatrix}\right)$ |
| **Corollary 1** (posterior) | Thm 2 + Thm 3 | $\Sigma_{x\mid y} = \big(\Sigma_x^{-1}+\mathbf A^\top\Sigma_{y|x}^{-1}\mathbf A\big)^{-1}$, $\;\boldsymbol\mu_{x\mid y} = \Sigma_{x\mid y}\big(\Sigma_x^{-1}\boldsymbol\mu_x+\mathbf A^\top\Sigma_{y|x}^{-1}(\mathbf y-\mathbf b)\big)$ |
| **Corollary 2** (predictive) | Thm 1 + Thm 3 | $p(\mathbf y) = \mathcal N\big(\mathbf y;\mathbf A\boldsymbol\mu_x+\mathbf b,\;\Sigma_{y|x}+\mathbf A\Sigma_x\mathbf A^\top\big)$ |
| **Multiplication** (1-D) | $\mathcal N(x;m_1,\sigma_1^2)\cdot\mathcal N(x;m_2,\sigma_2^2)$ | $\propto\mathcal N(x;m,\sigma^2)$, $\;\sigma^2 = \big(\sigma_1^{-2}+\sigma_2^{-2}\big)^{-1}$, $\;m = \sigma^2\big(m_1/\sigma_1^{2}+m_2/\sigma_2^{2}\big)$ |

## The roadmap: three moves per time step

1. **Predict:** marginalize the old state with **Corollary 2**.
2. **Joint:** attach the sensor model to the prediction with **Theorem 3**.
3. **Update:** condition the joint on the observed measurement with **Theorem 2**.

Bayes' rule is "joint divided by marginal", so the update is exactly "condition the joint Gaussian". The output of step 3 (the posterior at $t$) is the input of step 1 at $t+1$.

### Bridge 1: prediction via Corollary 2

The Chapman–Kolmogorov integral

$$
p(\mathbf z_t\mid\mathbf y_{1:t-1})=\int \underbrace{p(\mathbf z_t\mid\mathbf z_{t-1})}_{\mathcal N(\mathbf z_t;\,\mathbf F_t\mathbf z_{t-1}+\mathbf B_t\mathbf u_t+\mathbf b_t,\ \mathbf Q_t)}\ \underbrace{p(\mathbf z_{t-1}\mid\mathbf y_{1:t-1})}_{\mathcal N(\mathbf z_{t-1};\,\boldsymbol\mu_{t-1|t-1},\ \boldsymbol\Sigma_{t-1|t-1})}\,d\mathbf z_{t-1}
$$

has exactly the form $p(\mathbf y)=\int p(\mathbf y\mid\mathbf x)\,p(\mathbf x)\,d\mathbf x$ of Corollary 2. Rename

| Corollary 2 | $\mathbf x$ | $\mathbf y$ | $\mathbf A$ | $\mathbf b$ | $\Sigma_{y\mid x}$ | $\boldsymbol\mu_x$ | $\Sigma_x$ |
|---|---|---|---|---|---|---|---|
| **Kalman** | $\mathbf z_{t-1}$ | $\mathbf z_t$ | $\mathbf F_t$ | $\mathbf B_t\mathbf u_t+\mathbf b_t$ | $\mathbf Q_t$ | $\boldsymbol\mu_{t-1\mid t-1}$ | $\boldsymbol\Sigma_{t-1\mid t-1}$ |

and read off the **Kalman prediction**:

$$
\boldsymbol\mu_{t|t-1}=\mathbf F_t\boldsymbol\mu_{t-1|t-1}+\mathbf B_t\mathbf u_t+\mathbf b_t,
\qquad
\boldsymbol\Sigma_{t|t-1}=\mathbf F_t\boldsymbol\Sigma_{t-1|t-1}\mathbf F_t^\top+\mathbf Q_t .
$$

### Bridge 2: the joint of state and measurement via Theorem 3

The update combines the sensor model $p(\mathbf y_t\mid\mathbf z_t)=\mathcal N(\mathbf y_t;\mathbf H_t\mathbf z_t+\mathbf D_t\mathbf u_t+\mathbf d_t,\ \mathbf R_t)$ with the prediction $\mathcal N(\mathbf z_t;\boldsymbol\mu_{t|t-1},\boldsymbol\Sigma_{t|t-1})$. With the renaming $\mathbf x\equiv\mathbf z_t$, $\mathbf y\equiv\mathbf y_t$, $\mathbf A\equiv\mathbf H_t$, $\mathbf b\equiv\mathbf D_t\mathbf u_t+\mathbf d_t$, $\Sigma_{y|x}\equiv\mathbf R_t$, $\boldsymbol\mu_x\equiv\boldsymbol\mu_{t|t-1}$, $\Sigma_x\equiv\boldsymbol\Sigma_{t|t-1}$, Theorem 3 gives

$$
\begin{pmatrix}\mathbf z_t\\ \mathbf y_t\end{pmatrix}\Big|\,\mathbf y_{1:t-1}\sim\mathcal N\left(
\begin{pmatrix}\boldsymbol\mu_{t|t-1}\\ \hat{\mathbf y}_t\end{pmatrix},
\begin{pmatrix}\boldsymbol\Sigma_{t|t-1} & \boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top\\ \mathbf H_t\boldsymbol\Sigma_{t|t-1} & \mathbf S_t\end{pmatrix}\right),
$$

where we have named the blocks

$$
\hat{\mathbf y}_t=\mathbf H_t\boldsymbol\mu_{t|t-1}+\mathbf D_t\mathbf u_t+\mathbf d_t,
\qquad
\mathbf S_t=\mathbf H_t\boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top+\mathbf R_t .
$$

$\hat{\mathbf y}_t$ is the predicted measurement and $\mathbf S_t$ its covariance. The off-diagonal block $\Cov(\mathbf z_t,\mathbf y_t)=\boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top$ tells us how strongly the measurement is related to each state component.

### Bridge 3: the update via Theorem 2

Now the measurement $\mathbf y_t$ is observed, so we condition the joint on it. Theorem 2 with $\boldsymbol\mu_x\equiv\boldsymbol\mu_{t|t-1}$, $\boldsymbol\mu_y\equiv\hat{\mathbf y}_t$, $\Sigma_{xx}\equiv\boldsymbol\Sigma_{t|t-1}$, $\Sigma_{xy}\equiv\boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top$, $\Sigma_{yy}\equiv\mathbf S_t$ gives the **Kalman update**. The "regression coefficient" $\Sigma_{xy}\Sigma_{yy}^{-1}$ is given a name, the **Kalman gain**:

$$
\mathbf K_t=\boldsymbol\Sigma_{t|t-1}\mathbf H_t^\top\mathbf S_t^{-1},
\qquad
\boldsymbol\mu_{t|t}=\boldsymbol\mu_{t|t-1}+\mathbf K_t(\mathbf y_t-\hat{\mathbf y}_t),
\qquad
\boldsymbol\Sigma_{t|t}=\boldsymbol\Sigma_{t|t-1}-\mathbf K_t\mathbf S_t\mathbf K_t^\top=(\mathbf I-\mathbf K_t\mathbf H_t)\boldsymbol\Sigma_{t|t-1}.
$$

The last equality uses $\Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}=\mathbf K_t\mathbf H_t\boldsymbol\Sigma_{t|t-1}=\mathbf K_t\mathbf S_t\mathbf K_t^\top$.

## What the equations mean

**Prediction (time update).**

$$
\boldsymbol\mu_{t|t-1}=\underbrace{\mathbf F_t\boldsymbol\mu_{t-1|t-1}}_{\text{move with the model}}+\underbrace{\mathbf B_t\mathbf u_t+\mathbf b_t}_{\text{known inputs}},
\qquad
\boldsymbol\Sigma_{t|t-1}=\underbrace{\mathbf F_t\boldsymbol\Sigma_{t-1|t-1}\mathbf F_t^\top}_{\text{propagated uncertainty}}+\underbrace{\mathbf Q_t}_{\text{new uncertainty}}
$$

- The mean simply follows the motion model; known inputs add no uncertainty.
- $\mathbf F_t$ **reshapes** the uncertainty (stretches, rotates, correlates); $\mathbf Q_t$ **inflates** it.
- Without measurements, prediction alone makes $\boldsymbol\Sigma$ grow step after step.

**Update (measurement update).**

- Compare what we **expected** to measure ($\hat{\mathbf y}_t$) with what we **did** measure ($\mathbf y_t$).
- Move the estimate by a fraction $\mathbf K_t$ of the surprise $\tilde{\mathbf y}_t$.
- $\mathbf K_t$ is large when the prediction is uncertain compared with the sensor.

## The complete algorithm

:::{admonition} Kalman filter
:class: tip
**Initialize** with the prior mean and covariance $\boldsymbol\mu_0$, $\boldsymbol\Sigma_0$. Then for $t = 1, 2, \ldots, T$:

**Predict**

$$
\boldsymbol\mu_{t|t-1} = \mathbf F_t \boldsymbol\mu_{t-1|t-1} + \mathbf B_t \mathbf u_t + \mathbf b_t,
\qquad
\boldsymbol\Sigma_{t|t-1} = \mathbf F_t \boldsymbol\Sigma_{t-1|t-1} \mathbf F_t^\top + \mathbf Q_t
$$

**Update**

$$
\begin{aligned}
\hat{\mathbf y}_t &= \mathbf H_t \boldsymbol\mu_{t|t-1} + \mathbf D_t \mathbf u_t + \mathbf d_t &&\text{predicted measurement}\\
\mathbf S_t &= \mathbf H_t \boldsymbol\Sigma_{t|t-1} \mathbf H_t^\top + \mathbf R_t &&\text{its covariance}\\
\mathbf K_t &= \boldsymbol\Sigma_{t|t-1} \mathbf H_t^\top \mathbf S_t^{-1} &&\text{Kalman gain}\\
\boldsymbol\mu_{t|t} &= \boldsymbol\mu_{t|t-1} + \mathbf K_t (\mathbf y_t - \hat{\mathbf y}_t) &&\text{correct by the innovation}\\
\boldsymbol\Sigma_{t|t} &= (\mathbf I - \mathbf K_t \mathbf H_t) \boldsymbol\Sigma_{t|t-1} &&\text{uncertainty shrinks}
\end{aligned}
$$
:::

## Computational example: the filter in a few lines of NumPy

The algorithm translates almost line by line into code: click **Show code cell source** below to see the two functions, which are used in the rest of the lecture.

```{code-cell} ipython3
:tags: [hide-input]
def kf_predict(mu, Sigma, F, Q, b=None):
    """Time update: push the Gaussian N(mu, Sigma) through z' = F z + b + q."""
    mu_pred = F @ mu + (0 if b is None else b)
    Sigma_pred = F @ Sigma @ F.T + Q
    return mu_pred, Sigma_pred


def kf_update(mu_pred, Sigma_pred, y, H, R, d=None):
    """Measurement update: condition N(mu_pred, Sigma_pred) on y = H z + d + r."""
    y_hat = H @ mu_pred + (0 if d is None else d)    # predicted measurement
    S = H @ Sigma_pred @ H.T + R                     # its covariance
    K = Sigma_pred @ H.T @ np.linalg.inv(S)          # Kalman gain
    mu = mu_pred + K @ (y - y_hat)                   # correct by the innovation
    Sigma = (np.eye(len(mu_pred)) - K @ H) @ Sigma_pred
    return mu, Sigma, K, S
```

A quick sanity check: one step for an object with position and velocity, where only the position is measured.

```{code-cell} ipython3
:tags: [hide-input]
F = np.array([[1.0, 1.0],
              [0.0, 1.0]])          # constant velocity, dt = 1
H = np.array([[1.0, 0.0]])          # we measure position only
Q = 0.1 * np.eye(2)
R = np.array([[0.5]])

mu0, Sigma0 = np.array([0.0, 1.0]), np.eye(2)
mu_p, Sigma_p = kf_predict(mu0, Sigma0, F, Q)
mu_f, Sigma_f, K, S = kf_update(mu_p, Sigma_p, y=np.array([1.6]), H=H, R=R)

print("predicted mean      ", mu_p)
print("Kalman gain         ", K.ravel())
print("posterior mean      ", mu_f)
print("posterior covariance\n", Sigma_f)
```

The gain has a **non-zero velocity component** even though velocity was not measured. The chapter [Understanding the covariance](04-covariance.md) explains why.

### The same update in information form

Corollary 1 gives a second route to the update, in which **precisions (inverse covariances) add**. We can check numerically that both routes agree.

```{code-cell} ipython3
:tags: [hide-input]
Sigma_info = np.linalg.inv(np.linalg.inv(Sigma_p) + H.T @ np.linalg.inv(R) @ H)
mu_info = Sigma_info @ (np.linalg.inv(Sigma_p) @ mu_p + H.T @ np.linalg.inv(R) @ np.array([1.6]))

print("same covariance:", np.allclose(Sigma_info, Sigma_f))
print("same mean:      ", np.allclose(mu_info, mu_f))
```

:::{dropdown} Why the information form gives the same answer
With the renaming of Bridge 2, Corollary 1 reads

$$
\boldsymbol\Sigma_{t|t}=\big(\boldsymbol\Sigma_{t|t-1}^{-1}+\mathbf H_t^\top\mathbf R_t^{-1}\mathbf H_t\big)^{-1},
\qquad
\boldsymbol\mu_{t|t}=\boldsymbol\Sigma_{t|t}\big(\boldsymbol\Sigma_{t|t-1}^{-1}\boldsymbol\mu_{t|t-1}+\mathbf H_t^\top\mathbf R_t^{-1}(\mathbf y_t-\mathbf D_t\mathbf u_t-\mathbf d_t)\big).
$$

- **Covariance (Woodbury identity):** $\big(\boldsymbol\Sigma^{-1}+\mathbf H^\top\mathbf R^{-1}\mathbf H\big)^{-1}=\boldsymbol\Sigma-\boldsymbol\Sigma\mathbf H^\top(\mathbf H\boldsymbol\Sigma\mathbf H^\top+\mathbf R)^{-1}\mathbf H\boldsymbol\Sigma=(\mathbf I-\mathbf K_t\mathbf H_t)\boldsymbol\Sigma_{t|t-1}$.
- **Gain identity:** $\boldsymbol\Sigma_{t|t}\mathbf H_t^\top\mathbf R_t^{-1}=\boldsymbol\Sigma\mathbf H^\top\mathbf R^{-1}-\boldsymbol\Sigma\mathbf H^\top\mathbf S^{-1}\mathbf H\boldsymbol\Sigma\mathbf H^\top\mathbf R^{-1}=\boldsymbol\Sigma\mathbf H^\top\mathbf S^{-1}(\mathbf S-\mathbf H\boldsymbol\Sigma\mathbf H^\top)\mathbf R^{-1}=\mathbf K_t$.
- **Mean:** $\boldsymbol\mu_{t|t}=(\mathbf I-\mathbf K_t\mathbf H_t)\boldsymbol\mu_{t|t-1}+\mathbf K_t(\mathbf y_t-\mathbf D_t\mathbf u_t-\mathbf d_t)=\boldsymbol\mu_{t|t-1}+\mathbf K_t(\mathbf y_t-\hat{\mathbf y}_t)$.

The information form is convenient when there are many measurements or the prior is diffuse (the **information filter**). In one dimension it is the multiplication rule.
:::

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

:::::{container} mcq
$x \sim \mathcal N(2, 9)$ and $y = 3x - 1 + w$ with independent $w \sim \mathcal N(0, 4)$. What is the distribution of $y$?

::::{container} mcq-option
$\mathcal N(5,\ 31)$
:::{container} mcq-why
The variance of $3x$ is $3^2 \times 9 = 81$, not $3 \times 9$. A scale factor enters the variance squared: $\mathbf A\boldsymbol\Sigma\mathbf A^\top$.
:::
::::
::::{container} mcq-option correct
$\mathcal N(5,\ 85)$
:::{container} mcq-why
Right. Mean $3 \times 2 - 1 = 5$; variance $3 \times 9 \times 3 + 4 = 85$. The constant $-1$ moves the mean but adds no uncertainty.
:::
::::
::::{container} mcq-option
$\mathcal N(5,\ 81)$
:::{container} mcq-why
Close, but the independent noise $w$ adds its own variance, $4$.
:::
::::
::::{container} mcq-option
$\mathcal N(6,\ 85)$
:::{container} mcq-why
The offset $-1$ also shifts the mean: $3 \times 2 - 1 = 5$.
:::
::::
:::::

:::{admonition} Problem 1.3 (problem set): Multivariate Gaussian transformation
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

This is the prediction step of the Kalman filter without process noise: $\mathbf F_t \to A$, known input $\to \mathbf b$. Notice that $y_1$ and $y_2$ are correlated (covariance $0.5$) although $z_1$ and $z_2$ were not: $y_1$ contains $0.5\,z_2$.
:::

```{code-cell} ipython3
:tags: [hide-cell]
# Check with code: exact formulas and a Monte Carlo estimate
A = np.array([[2, 0.5], [0, 1]]); b = np.array([1, 2]); mu = np.zeros(2); Sz = np.eye(2)
print("mu_y    =", A @ mu + b)
print("Sigma_y =\n", A @ Sz @ A.T)
samples = np.random.default_rng(0).multivariate_normal(mu, Sz, 200_000) @ A.T + b
print("Monte Carlo covariance =\n", np.round(np.cov(samples.T), 3))
```

## Notation: $t\mid t$ versus $t\mid t-1$

Read the subscript "$t\mid s$" as **"at time $t$, given data up to time $s$"**.

| Quantity | Definition | Name |
|---|---|---|
| $\boldsymbol\mu_{t\mid t-1}$, $\boldsymbol\Sigma_{t\mid t-1}$ | $\E[\mathbf z_t\mid \mathbf y_{1:t-1}]$, $\Cov(\mathbf z_t\mid \mathbf y_{1:t-1})$ | prediction |
| $\boldsymbol\mu_{t\mid t}$, $\boldsymbol\Sigma_{t\mid t}$ | $\E[\mathbf z_t\mid \mathbf y_{1:t}]$, $\Cov(\mathbf z_t\mid \mathbf y_{1:t})$ | filtered posterior |
| $\hat{\mathbf y}_t$ | $\E[\mathbf y_t\mid \mathbf y_{1:t-1}] = \mathbf H_t\boldsymbol\mu_{t\mid t-1}+\mathbf D_t\mathbf u_t+\mathbf d_t$ | predicted measurement |
| $\tilde{\mathbf y}_t$ | $\mathbf y_t-\hat{\mathbf y}_t$ | innovation |

For a nonlinear measurement function $h$, the predicted measurement becomes $\hat{\mathbf y}_t=\E[h(\mathbf z_t)\mid \mathbf y_{1:t-1}] \approx h(\boldsymbol\mu_{t\mid t-1})$.

:::::{container} mcq
What is $\boldsymbol\Sigma_{5\mid 4}$?

::::{container} mcq-option
The covariance of $\mathbf z_4$ given the measurements up to time 5
:::{container} mcq-why
The first index is the time of the state, the second the last measurement used. Read "$t \mid s$" as "at time $t$, given data up to $s$".
:::
::::
::::{container} mcq-option correct
The covariance of $\mathbf z_5$ given $\mathbf y_1, \ldots, \mathbf y_4$: the predicted covariance at time 5
:::{container} mcq-why
Right. It is computed by the prediction step, before $\mathbf y_5$ arrives.
:::
::::
::::{container} mcq-option
The covariance after the update at time 5
:::{container} mcq-why
That is $\boldsymbol\Sigma_{5\mid 5}$, which also uses $\mathbf y_5$.
:::
::::
:::::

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

Bayes' rule is "joint divided by marginal", so the update is exactly "condition the joint Gaussian". The output of step 3 (the posterior at $t$) is the input of step 1 at $t+1$. The diagram shows the three moves; the bridges below go through them one at a time.

```{image} ../../images/kf-roadmap.svg
:alt: Roadmap from the Bayesian filter to the Kalman filter. The prediction step is Corollary 2 with renamed symbols and gives the Kalman prediction. The update step uses Theorem 3 to build the joint of state and measurement, giving the predicted measurement and its covariance, then Theorem 2 to condition on the measurement, giving the gain, the updated mean and the updated covariance.
:class: diagram
:width: 100%
```

:::::{container} mcq
Which Gaussian identity turns the Chapman–Kolmogorov integral into the Kalman prediction?

::::{container} mcq-option
Theorem 2 (conditioning)
:::{container} mcq-why
Conditioning is used in the update, when a measurement is observed. The prediction does not observe anything new.
:::
::::
::::{container} mcq-option correct
Corollary 2 (the predictive distribution)
:::{container} mcq-why
Right. The integral $\int p(\mathbf z_t\mid\mathbf z_{t-1})\,p(\mathbf z_{t-1}\mid\cdot)\,d\mathbf z_{t-1}$ has the form $\int p(\mathbf y\mid\mathbf x)\,p(\mathbf x)\,d\mathbf x$, whose answer Corollary 2 gives.
:::
::::
::::{container} mcq-option
The multiplication rule
:::{container} mcq-why
Multiplying two Gaussians in the same variable is the 1-D *update*. The prediction moves a Gaussian through the dynamics instead.
:::
::::
:::::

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

:::::{container} mcq
A tracker has a 4-dimensional state and a sensor that returns 2 numbers. What are the sizes of $\mathbf S_t$ and $\mathbf K_t$?

::::{container} mcq-option
$\mathbf S_t$ is $4\times4$ and $\mathbf K_t$ is $4\times4$
:::{container} mcq-why
$\mathbf S_t$ is the covariance of the *measurement*, so it has the size of $\mathbf y_t$.
:::
::::
::::{container} mcq-option correct
$\mathbf S_t$ is $2\times2$ and $\mathbf K_t$ is $4\times2$
:::{container} mcq-why
Right. $\mathbf S_t = \mathbf H\boldsymbol\Sigma\mathbf H^\top + \mathbf R$ is $n_y\times n_y$. The gain maps a 2-dimensional innovation to a 4-dimensional state correction, so it is $n_z\times n_y$. Only a $2\times2$ matrix is inverted.
:::
::::
::::{container} mcq-option
$\mathbf S_t$ is $2\times2$ and $\mathbf K_t$ is $2\times4$
:::{container} mcq-why
$\mathbf K_t$ multiplies the innovation (length 2) and must return a correction for the state (length 4), so it is $4\times2$.
:::
::::
:::::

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

The same algorithm as a block diagram of one time step:

```{image} ../../images/kf-one-step.svg
:alt: Block diagram of one Kalman filter time step. The previous posterior enters the prediction block, which also receives the model and process noise. The prediction enters the update block, which also receives the measurement and sensor noise and computes the predicted measurement, its covariance, the gain, and the new mean and covariance. The new posterior feeds back to the next time step.
:class: diagram
:width: 100%
```

:::::{container} mcq
Look at the update block. Which of its outputs **cannot** be computed before the measurement $\mathbf y_t$ arrives?

::::{container} mcq-option
The gain $\mathbf K_t$
:::{container} mcq-why
$\mathbf K_t$ depends on $\boldsymbol\Sigma_{t|t-1}$, $\mathbf H_t$ and $\mathbf R_t$ only. It can be computed in advance.
:::
::::
::::{container} mcq-option
The updated covariance $\boldsymbol\Sigma_{t|t}$
:::{container} mcq-why
$\boldsymbol\Sigma_{t|t} = (\mathbf I-\mathbf K_t\mathbf H_t)\boldsymbol\Sigma_{t|t-1}$ contains no data either. The covariances and gains of a linear-Gaussian filter can be computed before any measurement is taken.
:::
::::
::::{container} mcq-option correct
The updated mean $\boldsymbol\mu_{t|t}$
:::{container} mcq-why
Right. Only the mean uses the measurement, through the innovation $\mathbf y_t - \hat{\mathbf y}_t$.
:::
::::
:::::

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

A quick sanity check: one step for an object with position and velocity, where only the position is measured. Try it by hand first.

:::{admonition} Worked example: one predict–update step by hand
:class: note
State $[\text{position}, \text{velocity}]^\top$ with $\mathbf F = \begin{bmatrix}1&1\\0&1\end{bmatrix}$, $\mathbf Q = 0.1\,\mathbf I$, $\mathbf H = [1\ \ 0]$, $R = 0.5$. The prior is $\boldsymbol\mu_0 = [0, 1]^\top$, $\boldsymbol\Sigma_0 = \mathbf I$, and the measurement is $y_1 = 1.6$. Compute the prediction, the gain, and the updated mean and covariance.
:::

:::{dropdown} Solution
**Predict.** $\boldsymbol\mu_{1|0} = \mathbf F\boldsymbol\mu_0 = [1, 1]^\top$ (the object moves by its velocity), and

$$
\boldsymbol\Sigma_{1|0} = \mathbf F\mathbf F^\top + 0.1\,\mathbf I = \begin{bmatrix}2&1\\1&1\end{bmatrix} + \begin{bmatrix}0.1&0\\0&0.1\end{bmatrix} = \begin{bmatrix}2.1&1\\1&1.1\end{bmatrix}.
$$

**Measurement quantities.** $\hat y_1 = \mathbf H\boldsymbol\mu_{1|0} = 1$; $S_1 = 2.1 + 0.5 = 2.6$; innovation $1.6 - 1 = 0.6$.

**Gain.** $\mathbf K_1 = \boldsymbol\Sigma_{1|0}\mathbf H^\top / S_1 = [2.1, 1]^\top / 2.6 = [0.808,\ 0.385]^\top$.

**Update.**

$$
\boldsymbol\mu_{1|1} = \begin{bmatrix}1\\1\end{bmatrix} + 0.6\begin{bmatrix}0.808\\0.385\end{bmatrix} = \begin{bmatrix}1.485\\1.231\end{bmatrix},
\qquad
\boldsymbol\Sigma_{1|1} = \boldsymbol\Sigma_{1|0} - \mathbf K_1 S_1 \mathbf K_1^\top = \begin{bmatrix}0.404&0.192\\0.192&0.715\end{bmatrix}.
$$

The measurement was larger than predicted, so the filter raises the position **and** the velocity: a target that is further ahead than expected is probably faster than thought.
:::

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

:::::{container} mcq
In the information form, set $\mathbf F_t = \mathbf I$ and $\mathbf Q_t = \mathbf 0$: the state never changes, and each measurement is $\mathbf y_t = \mathbf H_t\mathbf z + \mathbf r_t$. What is the Kalman filter then?

::::{container} mcq-option correct
Bayesian linear regression, processed one data point at a time
:::{container} mcq-why
Right. With $\mathbf z$ playing the role of the weights $\mathbf w$, $\mathbf H_t$ the role of an input row $\mathbf x_t^\top$ and $\mathbf R_t$ the noise variance, each update adds $\mathbf H_t^\top\mathbf R_t^{-1}\mathbf H_t$ to the precision, exactly as each data point does in Bayesian linear regression. A positive $\mathbf Q_t$ is what lets a Kalman filter forget old data.
:::
::::
::::{container} mcq-option
An ordinary least-squares fit that ignores the prior
:::{container} mcq-why
The prior precision $\boldsymbol\Sigma_0^{-1}$ stays in the sum. Only with a flat prior ($\boldsymbol\Sigma_0^{-1} \to \mathbf 0$) would the result be least squares.
:::
::::
::::{container} mcq-option
A filter whose gain stays constant
:::{container} mcq-why
With $\mathbf Q_t=\mathbf 0$ the precision keeps growing, so the gain keeps falling (like $1/t$ in the scalar case).
:::
::::
:::::

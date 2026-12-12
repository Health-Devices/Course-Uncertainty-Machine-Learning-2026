# Applications and summary

## Classic applications

**Tracking and navigation.** GPS receivers fuse satellite range measurements with a motion model. Aircraft and ship trackers combine noisy radar returns with physics-based dynamics.

**Signal processing.** Noise reduction in sensor data; smoothing and interpolation, including filling gaps where samples are missing.

**Control systems.** State estimation for feedback control, where the controller needs states that are not measured directly; model predictive control (MPC), which predicts the state forward with the model to choose the next input.

**Econometrics.** Dynamic factor models; estimating unobserved economic indicators from the series that are published.

The same structure shows up in the engineering case studies of this course: a hidden physical state, a model of how it changes, and sensors that see only part of it, through noise.

## Key takeaways

1. **State space models separate dynamics from observations.** One model describes what we believe happens; the other describes what we see.
2. **Time series to state space.** Adding latent states captures hidden structure. An AR($p$) model is a state space model whose state holds the last $p$ values.
3. **Continuous to discrete.** Use the matrix exponential for principled discretization; Euler is simple but only accurate, and only stable, for small $\Delta t$.
4. **The probabilistic view.** The model is a transition density and a likelihood, and the joint distribution factorizes into one prior term, $T$ transition terms and $T$ likelihood terms.
5. **Inference.** The Kalman filter is the optimal recursive Bayesian solution for the linear-Gaussian case. Extended and unscented Kalman filters, particle filters and deep state space models extend it to the rest.

:::{admonition} Philosophy
:class: important
State space models are about building models with **inductive biases**: using domain knowledge about dynamics and measurement to constrain learning.
:::

## Where next

The next part, [the Kalman filter](../04-kalman/index.md), turns the factorization above into a recursion that computes $p(\mathbf z_t \mid \mathbf y_{1:t})$ one measurement at a time. The part after it, [particle filters](../04-particle/index.md), drops the linear-Gaussian assumption.

## Further reading

- Murphy, K. P., *Probabilistic Machine Learning: Advanced Topics*, MIT Press, 2023, chapter 29 (state space models).
- Särkkä, S. and Svensson, L., *Bayesian Filtering and Smoothing*, 2nd ed., Cambridge University Press, 2023, chapters 1–5. Chapter 4 covers the discretization of continuous-time models, chapter 5 modelling with state space models. A [free PDF](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf) is on the author's page.
- Durbin, J. and Koopman, S. J., *Time Series Analysis by State Space Methods*, 2nd ed., Oxford University Press, 2012, for the time-series view (ARIMA and structural models in state space form).

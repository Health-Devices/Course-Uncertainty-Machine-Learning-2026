"""Kalman filter functions used in the Kalman filter chapters.

The same code is written out and explained in the chapter
"From the Bayesian filter to the Kalman filter".
"""
import numpy as np


def kf_predict(mu, Sigma, F, Q, b=None):
    """Time update: push the Gaussian N(mu, Sigma) through z' = F z + b + q."""
    mu_pred = F @ mu + (0 if b is None else b)
    Sigma_pred = F @ Sigma @ F.T + Q
    return mu_pred, Sigma_pred


def kf_update(mu_pred, Sigma_pred, y, H, R, d=None):
    """Measurement update: condition N(mu_pred, Sigma_pred) on y = H z + d + r."""
    y_hat = H @ mu_pred + (0 if d is None else d)
    S = H @ Sigma_pred @ H.T + R
    K = Sigma_pred @ H.T @ np.linalg.inv(S)
    mu = mu_pred + K @ (y - y_hat)
    Sigma = (np.eye(len(mu_pred)) - K @ H) @ Sigma_pred
    return mu, Sigma, K, S


def kf_1d(y, q, r, mu0, var0, drift=0.0):
    """Scalar Kalman filter for z_t = z_{t-1} + drift + w_t, y_t = z_t + v_t.

    Returns filtered means, filtered variances, gains and innovations.
    """
    n = len(y)
    mu, var = mu0, var0
    means, variances, gains, innov, S_all = (np.empty(n) for _ in range(5))
    for t in range(n):
        mu, var = mu + drift, var + q              # predict
        S = var + r
        K = var / S
        e = y[t] - mu
        mu, var = mu + K * e, (1 - K) * var        # update
        means[t], variances[t], gains[t], innov[t], S_all[t] = mu, var, K, e, S
    return means, variances, gains, innov, S_all

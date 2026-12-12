"""Particle filter building blocks used in the particle filter chapters."""
import numpy as np


def normalize_log_weights(logw):
    """Return normalized weights and normalized log-weights (log-sum-exp trick)."""
    m = np.max(logw)
    log_total = m + np.log(np.sum(np.exp(logw - m)))
    logw = logw - log_total
    return np.exp(logw), logw


def ess(w):
    """Effective sample size estimate 1 / sum(w^2) for normalized weights."""
    return 1.0 / np.sum(np.square(w))


def multinomial_resample(w, rng):
    """Draw M ancestor indices independently with probabilities w."""
    return rng.choice(len(w), size=len(w), p=w)


def systematic_resample(w, rng):
    """One uniform U ~ U[0, 1/M); ancestors at the cumulative weights U + j/M."""
    M = len(w)
    positions = rng.uniform(0, 1 / M) + np.arange(M) / M
    return np.minimum(np.searchsorted(np.cumsum(w), positions), M - 1)


def wrap_angle(a):
    """Wrap angles to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def bearing_loglik(y, particles, R):
    """Log-likelihood of bearing y for particles [sx, vx, sy, vy] (wrapped Gaussian, main term)."""
    h = np.arctan2(particles[:, 2], particles[:, 0])
    d = wrap_angle(y - h)
    return -0.5 * d**2 / R

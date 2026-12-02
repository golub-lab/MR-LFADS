"""Goodness-of-fit metrics against direct NumPy/SciPy references."""
import numpy as np
import pytest
import torch
from scipy.special import gammaln

from mrlfads.utils.torch_utils import Poisson, Gaussian
from mrlfads.evals.metrics import poisson_bits_per_spike, gaussian_bits_per_spike

B, T, N = 40, 50, 6


@pytest.fixture
def poisson_data():
    rng = np.random.default_rng(0)
    rate = np.exp(rng.normal(0, 0.5, (1, T, N)) + rng.normal(0, 0.3, (B, 1, 1))) * np.ones((B, T, N))
    return rng.poisson(rate).astype(float), rate


def _poisson_deviance(y, mu):
    log_term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0)
    return 2 * (log_term - (y - mu))


def test_poisson_pseudo_r2(poisson_data):
    y, rate = poisson_data
    null = y.mean(axis=(0, 1), keepdims=True) * np.ones_like(y)
    expected = 1 - _poisson_deviance(y, rate).sum() / _poisson_deviance(y, null).sum()
    got = Poisson().pseudo_r2(torch.tensor(y), torch.log(torch.tensor(rate)))
    assert got == pytest.approx(expected, rel=1e-5)
    assert Poisson().pseudo_r2(torch.tensor(y), torch.log(torch.tensor(null))) == pytest.approx(0, abs=1e-6)


def test_gaussian_pseudo_r2_is_one_minus_sse_over_sst():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(B, T, N))
    mu = x + 0.5 * rng.normal(size=(B, T, N))
    expected = 1 - ((x - mu) ** 2).sum() / ((x - x.mean(axis=(0, 1), keepdims=True)) ** 2).sum()
    params = torch.cat([torch.tensor(mu), torch.zeros(B, T, N, dtype=torch.float64)], dim=-1)
    assert Gaussian().pseudo_r2(torch.tensor(x), params) == pytest.approx(expected, rel=1e-5)
    assert Gaussian().pseudo_r2(torch.tensor(x), params, reduction="neuron").shape == (N,)


def test_poisson_bits_per_spike(poisson_data):
    y, rate = poisson_data

    def loglik(lam):
        return (y * np.log(lam) - lam - gammaln(y + 1)).sum()

    null = np.nanmean(y, axis=(0, 1), keepdims=True) * np.ones_like(y)
    expected = (loglik(rate) - loglik(null)) / (np.nansum(y) * np.log(2))
    assert poisson_bits_per_spike(y, np.log(rate), log_input=True) == pytest.approx(expected, rel=1e-6)
    assert poisson_bits_per_spike(y, np.log(null), log_input=True) == pytest.approx(0, abs=1e-9)


def test_gaussian_bits_per_spike():
    """The per-neuron Gaussian null scores 0 bits; a close prediction scores > 0."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(B, T, N))

    def params(means, variances):
        return np.concatenate([means, np.log(variances) * np.ones_like(means)], axis=-1)

    null = params(x.mean(axis=(0, 1), keepdims=True) * np.ones_like(x), x.var(axis=(0, 1)))
    assert gaussian_bits_per_spike(x, null) == pytest.approx(0, abs=1e-6)
    good = params(x + 0.1 * rng.normal(size=x.shape), np.full(N, 0.01))
    assert gaussian_bits_per_spike(x, good) > 0

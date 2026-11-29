import numpy as np
import pytest

from spreadarb.ou import fit_ou, rolling_ou, simulate_OU


def test_fit_recovers_ou_parameters():
    lamb, mu, sigma = 0.05, 3.0, 0.8
    X = simulate_OU(mu, 20000, lamb, mu, sigma, N=1, m=20000, seed=3)[0]
    p = fit_ou(X)
    assert p.lamb == pytest.approx(lamb, rel=0.15)
    assert p.mu == pytest.approx(mu, abs=0.2)
    assert p.sigma == pytest.approx(sigma, rel=0.05)
    assert p.half_life == pytest.approx(np.log(2) / lamb, rel=0.15)


def test_exact_simulation_has_correct_moments():
    # E[X_T] = mu + (X0 - mu) e^{-lamb T},  Var[X_T] = sigma^2 (1 - e^{-2 lamb T}) / (2 lamb)
    lamb, mu, sigma, X0, T = 0.1, 2.0, 0.5, 6.0, 10
    X = simulate_OU(X0, T, lamb, mu, sigma, N=200000, m=5, seed=4)[:, -1]
    assert X.mean() == pytest.approx(mu + (X0 - mu) * np.exp(-lamb * T), abs=0.01)
    assert X.var() == pytest.approx(sigma**2 * (1 - np.exp(-2 * lamb * T)) / (2 * lamb), rel=0.02)


def test_fit_rejects_a_random_walk_with_drift_away():
    x = np.exp(np.linspace(0, 3, 300))           # explosive, b > 1
    with pytest.raises(ValueError):
        fit_ou(x)


def test_rolling_matches_direct_fit():
    X = simulate_OU(0, 600, 0.05, 1.0, 0.5, N=1, m=600, seed=5)[0]
    window, t = 126, 400
    r = rolling_ou(X, window)
    p = fit_ou(X[t - window:t])
    assert r["mu"][t] == pytest.approx(p.mu, rel=1e-8)
    assert r["half_life"][t] == pytest.approx(p.half_life, rel=1e-8)
    assert r["sigma_eq"][t] == pytest.approx(p.sigma_eq, rel=1e-8)
    assert r["s_score"][t] == pytest.approx((X[t - 1] - p.mu) / p.sigma_eq, rel=1e-8)


def test_rolling_has_no_look_ahead():
    X = simulate_OU(0, 500, 0.05, 1.0, 0.5, N=1, m=500, seed=6)[0]
    k = 300
    shocked = X.copy()
    shocked[k] += 50.0
    r0, r1 = rolling_ou(X, 126), rolling_ou(shocked, 126)
    # estimates up to and including day k only use data before day k
    np.testing.assert_array_equal(r0["s_score"][:k + 1], r1["s_score"][:k + 1])
    assert r1["s_score"][k + 1] != r0["s_score"][k + 1]


def test_rolling_vectorised_over_paths():
    X = simulate_OU(0, 400, 0.05, 1.0, 0.5, N=3, m=400, seed=7)
    many = rolling_ou(X, 100)
    one = rolling_ou(X[1], 100)
    np.testing.assert_allclose(many["s_score"][1], one["s_score"])

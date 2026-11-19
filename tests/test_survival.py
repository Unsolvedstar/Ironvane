"""Mathematical correctness of the survival primitives."""
import numpy as np
import pandas as pd
import pytest
from fleetpm.survival import WeibullAFT, concordance_index, kaplan_meier


def test_kaplan_meier_textbook_example():
    # times 1,2,3,4,5 ; event at 1,3,5 ; censored at 2,4  -> S = .8, .8, .5333.., .5333.., 0
    km = kaplan_meier([1, 2, 3, 4, 5], [1, 0, 1, 0, 1])
    got = dict(zip(km.time, km.survival))
    assert got[1] == pytest.approx(0.8)
    assert got[3] == pytest.approx(0.8 * (1 - 1 / 3))        # at risk at t=3: units 3,4,5
    assert got[5] == pytest.approx(0.0)


def test_kaplan_meier_ties_and_no_events():
    km = kaplan_meier([2, 2, 2, 5], [1, 1, 0, 1])
    assert km.survival.iloc[0] == pytest.approx(1 - 2 / 4)
    assert kaplan_meier([1, 2, 3], [0, 0, 0]).empty


def test_concordance_perfect_reversed_random():
    t = np.arange(1, 101, dtype=float)
    e = np.ones(100)
    assert concordance_index(-t, t, e) == pytest.approx(1.0)      # risk decreasing in time = perfect
    assert concordance_index(t, t, e) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    assert concordance_index(rng.normal(size=2000), rng.uniform(1, 9, 2000), np.ones(2000)) == pytest.approx(0.5, abs=0.03)


def test_concordance_censoring_pairs_only_use_comparable():
    # censored subject (time 1) can't be ordered against anyone: only pair is (event@2, 3)
    assert concordance_index([5, 1, 0], [2, 1, 3], [1, 0, 0]) == pytest.approx(1.0)


def _weibull_data(n, beta, sigma, b0, censor_frac, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    # log T = b0 + x.beta + sigma * eps, eps ~ standard minimum extreme value = log(Exp(1))
    logt = b0 + x @ beta + sigma * np.log(rng.exponential(size=n))
    t = np.exp(logt)
    c = np.quantile(t, 1 - censor_frac) * rng.uniform(0.3, 1.5, n) if censor_frac else np.full(n, np.inf)
    time, event = np.minimum(t, c), (t <= c).astype(int)
    return pd.DataFrame(dict(a=x[:, 0], b=x[:, 1], time=time, event=event))


@pytest.mark.parametrize("censor", [0.0, 0.5])
def test_weibull_aft_recovers_known_parameters(censor):
    beta, sigma, b0 = np.array([0.8, -0.5]), 0.4, 3.0
    df = _weibull_data(6000, beta, sigma, b0, censor, seed=1)
    m = WeibullAFT(["a", "b"], penalty=0).fit(df)
    assert m.converged_
    assert m.sigma_ == pytest.approx(sigma, rel=0.06)
    assert m.b0_ == pytest.approx(b0, abs=0.06)
    # coefficients are per-SD of the (standardised) feature
    assert m.b_ == pytest.approx(beta * df[["a", "b"]].std().values, abs=0.06)


def test_weibull_probabilities_are_proper():
    df = _weibull_data(2000, np.array([0.5, 0.0]), 0.5, 3.0, 0.3, seed=2)
    m = WeibullAFT(["a", "b"]).fit(df)
    ts = np.array([1, 5, 20, 80, 400, 2000.0])
    S = np.vstack([m.survival(df.iloc[:50], t) for t in ts])
    assert np.all((S >= 0) & (S <= 1))
    assert np.all(np.diff(S, axis=0) <= 1e-12)                    # survival never increases with time
    assert np.allclose(m.prob_fail_within(df.iloc[:50], 20), 1 - m.survival(df.iloc[:50], 20))
    # median: S(median) == 0.5
    med = m.median_rul(df.iloc[:50])
    assert np.allclose(m.survival(df.iloc[:50], med), 0.5, atol=1e-6)


def test_weibull_handles_heavy_censoring_and_tiny_samples():
    df = _weibull_data(60, np.array([0.5, 0.0]), 0.5, 3.0, 0.9, seed=3)   # ~90% censored, n=60
    m = WeibullAFT(["a", "b"]).fit(df)
    assert np.isfinite(m.b_).all() and np.isfinite(m.sigma_)


def test_missing_feature_is_imputed_not_fatal():
    df = _weibull_data(3000, np.array([0.8, -0.5]), 0.4, 3.0, 0.2, seed=4)
    m = WeibullAFT(["a", "b"], penalty=0).fit(df)
    row = df.iloc[:20].copy()
    full = m.median_rul(row)
    row["a"] = np.nan                                              # dead sensor at prediction time
    out = m.median_rul(row)
    assert np.isfinite(out).all() and (out > 0).all()
    assert np.corrcoef(np.log(out), np.log(full))[0, 1] < 0.999    # it did change the answer ...
    # ... and training with NaNs present also works
    df2 = df.copy(); df2.loc[df2.index[::7], "a"] = np.nan
    assert np.isfinite(WeibullAFT(["a", "b"]).fit(df2).b_).all()


def test_dead_sensor_conditional_imputation_beats_mean_fill():
    """Two correlated sensors (like vibration and oil temp, both driven by wear). The informative one
    dies at prediction time. Estimating it from the survivor keeps the risk ranking; mean-filling loses it."""
    rng = np.random.default_rng(7)
    n = 5000
    a = rng.normal(size=n)                                   # informative sensor
    b = 0.9 * a + 0.3 * rng.normal(size=n)                   # correlated sensor, little signal of its own
    logt = 3 - 1.0 * a + 0.3 * np.log(rng.exponential(size=n))
    df = pd.DataFrame(dict(a=a, b=b, time=np.exp(logt), event=1))
    m = WeibullAFT(["a", "b"], penalty=0).fit(df.iloc[:3500])
    te = df.iloc[3500:].copy()
    full = np.log(m.median_rul(te))
    dead = te.assign(a=np.nan)
    mean_fill = te.assign(a=m.mu_[0])
    imp, mf = np.log(m.median_rul(dead)), np.log(m.median_rul(mean_fill))
    # correlation cannot tell them apart (both are linear in the surviving sensor); the LEVEL can
    err_imp, err_mean = np.abs(imp - full).mean(), np.abs(mf - full).mean()
    assert err_imp < 0.5 * err_mean, (err_imp, err_mean)
    # a high-risk unit must stay high-risk: top-decile failures remain in the top third
    hi = full <= np.quantile(full, 0.1)
    rank_dead = pd.Series(np.log(m.median_rul(dead))).rank(pct=True).values
    assert (rank_dead[hi] < 0.34).mean() > 0.9


def test_imputation_handles_every_pattern_without_nans():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    df = pd.DataFrame(X, columns=list("abcd")).assign(time=np.exp(3 - X[:, 0] + 0.3 * np.log(rng.exponential(size=500))), event=1)
    m = WeibullAFT(list("abcd"), penalty=0).fit(df)
    import itertools
    for pat in itertools.product([0, 1], repeat=4):                # all 16 missing-patterns, incl. all-missing
        t = df.iloc[:5].copy()
        for col, dead in zip("abcd", pat):
            if dead:
                t[col] = np.nan
        out = m.median_rul(t)
        assert np.isfinite(out).all() and (out > 0).all(), pat


def test_stratified_concordance_ignores_between_group_differences():
    """Two groups with very different lifetimes; risk ranks them correctly BETWEEN groups but is pure noise
    WITHIN each. Pooled C looks great; stratified C must say 0.5."""
    rng = np.random.default_rng(0)
    n = 1500
    g = np.repeat([0, 1], n)
    t = np.r_[rng.exponential(100, n), rng.exponential(1000, n)]
    risk = np.where(g == 0, 10.0, 0.0) + rng.normal(size=2 * n)      # noise within group, offset between
    e = np.ones(2 * n)
    assert concordance_index(risk, t, e) > 0.7                         # pooled: inflated by group identity
    assert concordance_index(risk, t, e, strata=g) == pytest.approx(0.5, abs=0.03)
    # and a real signal inside the groups survives stratification
    risk2 = -np.log(t) + rng.normal(0, 0.1, 2 * n)
    assert concordance_index(risk2, t, e, strata=g) > 0.95

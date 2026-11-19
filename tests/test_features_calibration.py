import numpy as np
import pandas as pd
import pytest
from fleetpm.calibration import HorizonCalibrator, _pav, calibration_table
from fleetpm.features import HAUL, Schema, build_landmarks, latest_snapshot, window_features


def _unit(n=200, dt=4, nan_frac=0.0, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.DataFrame(dict(hours=(np.arange(n) + 1) * float(dt),
                          vibration_mm_s=2 + 0.01 * np.arange(n), oil_temp_c=80 + 0 * np.arange(n),
                          engine_load=rng.uniform(.4, .8, n)))
    if nan_frac:
        g.loc[rng.random(n) < nan_frac, "vibration_mm_s"] = np.nan
    return g


def test_window_features_known_values():
    g = _unit()
    f = window_features(g, t=400.0, schema=HAUL)
    w = g[(g.hours > 100) & (g.hours <= 400)]
    assert f["age"] == 400.0
    assert f["vibration_mm_s_mean"] == pytest.approx(w.vibration_mm_s.mean())
    # vibration rises 0.01 per 4h => 0.25 per 100h
    assert f["vibration_mm_s_slope"] == pytest.approx(0.25, rel=1e-6)
    assert f["oil_temp_c_max"] == 80
    assert "engine_load_max" not in f


def test_window_features_uses_only_past_data_no_leakage():
    g = _unit()
    f1 = window_features(g, 400.0, HAUL)
    g2 = g.copy()
    g2.loc[g2.hours > 400, ["vibration_mm_s", "oil_temp_c", "engine_load"]] = 9999   # poison the future
    assert window_features(g2, 400.0, HAUL) == f1


def test_window_features_tolerates_nans_and_returns_none_when_sparse():
    f = window_features(_unit(nan_frac=0.3), 400.0, HAUL)
    assert f is not None and np.isfinite(list(f.values())).all()
    assert window_features(_unit(), 8.0, HAUL) is None            # < 5 points in window
    g = _unit(); g["vibration_mm_s"] = np.nan                     # one dead sensor: row survives, feature is NaN
    f = window_features(g, 400.0, HAUL)
    assert f is not None and np.isnan(f["vibration_mm_s_mean"]) and np.isfinite(f["oil_temp_c_mean"])
    g[["vibration_mm_s", "oil_temp_c", "engine_load"]] = np.nan   # everything dead: nothing to predict from
    assert window_features(g, 400.0, HAUL) is None


def test_landmarks_time_to_event_and_censoring():
    tel = _unit(n=300).assign(unit_id="U1", truck_id="T", component="engine")
    for ev in (1, 0):
        units = pd.DataFrame([dict(unit_id="U1", truck_id="T", component="engine", duration=1200.0, event=ev)])
        lm = build_landmarks(tel, units, HAUL)
        assert (lm.time == 1200.0 - lm.landmark).all() and (lm.event == ev).all()
        assert lm.landmark.min() >= HAUL.min_age and lm.landmark.max() < 1200.0


def test_latest_snapshot_skips_failed_and_retired_units():
    tel = pd.concat([_unit().assign(unit_id=u, truck_id="T", component="engine") for u in "ABC"])
    units = pd.DataFrame(dict(unit_id=list("ABC"), truck_id="T", component="engine", duration=800.0,
                              event=[0, 1, 0], retired=[0, 0, 1]))
    assert list(latest_snapshot(tel, units, HAUL).unit_id) == ["A"]


def test_schema_features_follow_sensors():
    s = Schema(sensors=["x", "y"], max_for=("y",))
    assert s.features == ["age", "x_mean", "x_slope", "y_mean", "y_slope", "y_max"]


def test_pav_is_monotone_and_preserves_mean():
    y, w = np.array([.5, .1, .4, .2, .9]), np.array([10, 10, 10, 10, 10])
    out = _pav(y, w)
    assert np.all(np.diff(out) >= -1e-12) and out.mean() == pytest.approx(y.mean())
    assert np.allclose(_pav([.1, .2, .3], [1, 1, 1]), [.1, .2, .3])


def test_calibrator_monotone_bounded_and_fixes_miscalibration():
    rng = np.random.default_rng(0)
    n, h = 6000, 100.0
    p_true = rng.beta(1, 6, n)
    p_pred = np.clip(p_true * 0.5, 0, 1)                           # model systematically under-predicts 2x
    fails = rng.random(n) < p_true
    time = np.where(fails, rng.uniform(1, h, n), h * 3)            # failed within h, else survived past h
    cal = HorizonCalibrator().fit(p_pred, time, fails.astype(int), h)
    grid = np.linspace(0, 1, 200)
    out = cal(grid)
    assert np.all(np.diff(out) >= -1e-12) and out.min() >= 0 and out.max() <= 1
    mid = (p_pred > 0.03) & (p_pred < 0.1)
    assert cal(p_pred[mid]).mean() == pytest.approx(p_true[mid].mean(), rel=0.2)   # ~doubles it back


def test_calibrator_identity_when_data_too_thin():
    c = HorizonCalibrator().fit(np.array([.1, .2]), np.array([5., 6.]), np.array([1, 0]), 10)
    assert c(0.37) == pytest.approx(0.37)


def test_calibration_table_censoring_aware_vs_naive():
    # 1000 landmarks, true fail prob 30% at h=100. Half are censored at 40h (too early to know).
    rng = np.random.default_rng(1)
    n, h = 4000, 100.0
    t_fail = rng.exponential(h / -np.log(1 - 0.3), n)
    cens = np.where(rng.random(n) < 0.5, 40.0, np.inf)
    time, event = np.minimum(t_fail, cens), (t_fail <= cens).astype(int)
    df = pd.DataFrame(dict(p=0.3, time=time, event=event))
    tab, _ = calibration_table(df, h, edges=[0, 1.0001], min_n=10)
    naive = (time <= h)[event == 1].sum() / n                     # treats censored as survivors
    assert tab.observed.iloc[0] == pytest.approx(0.3, abs=0.03)   # KM recovers the truth
    assert naive < 0.25                                           # the naive rate is clearly biased low

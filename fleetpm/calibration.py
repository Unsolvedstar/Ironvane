"""Calibration of P(fail within h): check it, and fix it.

Observed failure rates are censoring-aware: per bin of predicted probability the observed rate
is 1 - KaplanMeier(h) of time-to-event from the landmark, so landmarks still running at the end
of observation count as partial information instead of being treated as survivors.

Recalibration (HorizonCalibrator) is a monotone (isotonic) map predicted -> observed, fitted
separately for each horizon h on out-of-fold predictions. A location/scale re-fit of the Weibull
was tried first and did not help: the error is not a uniform shift (vibration is only informative
near end of life), so the map has to be able to bend.
"""
import numpy as np
import pandas as pd
from .survival import kaplan_meier

EDGES = [0, .02, .05, .10, .20, .40, 1.0001]       # reporting bins
FIT_EDGES = [0, .005, .01, .02, .035, .05, .075, .1, .15, .2, .3, .4, .55, .7, 1.0001]  # map bins


def _km_at(time, event, h):
    km = kaplan_meier(time, event)
    km = km[km.time <= h]
    return 1 - (km.survival.iloc[-1] if len(km) else 1.0)


def _pav(y, w):
    """Weighted pool-adjacent-violators: non-decreasing fit to y."""
    blocks = []
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (y2, w2, n2), (y1, w1, n1) = blocks.pop(), blocks.pop()
            blocks.append([(y1 * w1 + y2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([[b[0]] * b[2] for b in blocks])


class HorizonCalibrator:
    """Monotone map from raw predicted P(fail within h) to the observed failure rate."""

    def fit(self, p, time, event, h, min_n=15):
        p, time, event = map(np.asarray, (p, time, event))
        xs, ys, ws = [], [], []
        for lo, hi in zip(FIT_EDGES[:-1], FIT_EDGES[1:]):
            m = (p >= lo) & (p < hi)
            if m.sum() >= min_n:
                xs.append(p[m].mean()); ys.append(_km_at(time[m], event[m], h)); ws.append(m.sum())
        if not xs:                                    # not enough data: identity
            self.x, self.y = np.array([0., 1.]), np.array([0., 1.])
            return self
        y = _pav(ys, ws)
        self.x = np.r_[0.0, xs, 1.0] if xs[-1] < 1 else np.r_[0.0, xs]
        self.y = np.r_[0.0, y, 1.0] if xs[-1] < 1 else np.r_[0.0, y]
        return self

    def __call__(self, p):
        return np.interp(p, self.x, self.y)


def _folds(df, k):
    fold = {t: i % k for i, t in enumerate(sorted(df.truck_id.unique()))}
    return df.truck_id.map(fold).values


def oof_locations(df, features, penalty=1e-3, k=4):
    """Out-of-fold (location, scale) for one component's landmarks, folds grouped by truck."""
    from .survival import WeibullAFT
    fold, loc, sig = _folds(df, k), np.empty(len(df)), np.empty(len(df))
    for f in range(k):
        m = WeibullAFT(features, penalty).fit(df[fold != f])
        loc[fold == f], sig[fold == f] = m._loc(df[fold == f]), m.sigma_
    return loc, sig


def out_of_fold_predictions(lm, h, k=4, recalibrate=False, schema=None):
    """Every landmark scored by a pipeline that never saw its truck. With recalibrate=True
    the calibration map is fitted (nested) inside each training fold only."""
    from .engine import FleetEngine
    from .features import HAUL
    schema = schema or HAUL
    fold = _folds(lm, k)
    df = lm.assign(fold=fold, p=np.nan)
    for f in range(k):
        eng = FleetEngine(recalibrate=recalibrate, schema=schema)
        eng.fit_landmarks(df[df.fold != f])
        te = df[df.fold == f]
        for comp, g in te.groupby("component"):
            df.loc[g.index, "p"] = eng.prob_fail(g, comp, h)
    return df


def oof_multi(lm, hs, k=4, schema=None):
    """Out-of-fold predictions for many horizons at once (one pipeline fit per fold).
    Adds columns raw_<h> (plain Weibull) and cal_<h> (after recalibration)."""
    from .engine import FleetEngine
    from .features import HAUL
    schema = schema or HAUL
    fold = _folds(lm, k)
    df = lm.assign(fold=fold)
    raw = {h: np.full(len(df), np.nan) for h in hs}
    cal = {h: np.full(len(df), np.nan) for h in hs}
    for f in range(k):
        eng = FleetEngine(recalibrate=True, schema=schema).fit_landmarks(df[df.fold != f])
        for comp, g in df[df.fold == f].groupby("component"):
            pos = df.index.get_indexer(g.index)
            for h in hs:
                raw[h][pos] = eng.models[comp].prob_fail_within(g, h)
                cal[h][pos] = eng.prob_fail(g, comp, h)
    for h in hs:
        df[f"raw_{h}"], df[f"cal_{h}"] = raw[h], cal[h]
    return df


def calibration_table(df, h, edges=EDGES, min_n=15):
    """df: landmark frame with predicted-probability column `p` (see out_of_fold_predictions)."""
    df = df.copy()
    df["bin"] = pd.cut(df.p, edges, right=False)
    rows = []
    for b, g in df.groupby("bin", observed=True):
        if len(g) < min_n:
            continue
        rows.append(dict(bin=str(b), n=len(g), predicted=g.p.mean(),
                         observed=_km_at(g.time, g.event, h)))
    t = pd.DataFrame(rows)
    return t, summary(t)


def summary(t):
    """ECE (n-weighted mean |pred - obs|), ECE over flagged bins (pred >= 2%, the units someone
    acts on; the safe bulk swamps the overall figure), signed bias there, and worst bin gap."""
    if t.empty:
        return dict(ece=np.nan, ece_flagged=np.nan, max_gap=np.nan, bias=np.nan)
    gap = (t.predicted - t.observed).abs()
    f = t.predicted >= 0.02
    ece_f = float((gap[f] * t.n[f]).sum() / t.n[f].sum()) if f.any() else np.nan
    bias = float(((t.predicted - t.observed)[f] * t.n[f]).sum() / t.n[f].sum()) if f.any() else np.nan
    return dict(ece=float((gap * t.n).sum() / t.n.sum()), ece_flagged=ece_f,
                max_gap=float(gap.max()), bias=bias)  # bias < 0: under-predicts risk

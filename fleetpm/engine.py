"""End-to-end engine: ingest -> features -> per-component Weibull AFT -> calibrated fleet risk."""
import numpy as np
import pandas as pd
from .features import HAUL, build_landmarks, latest_snapshot
from .survival import WeibullAFT, concordance_index
from .calibration import HorizonCalibrator, oof_locations


def load_csv(telemetry_path, units_path):
    return pd.read_csv(telemetry_path), pd.read_csv(units_path)


class FleetEngine:
    def __init__(self, horizon_h=250, alert_high=0.5, alert_med=0.2, recalibrate=True, schema=HAUL, min_failures=0):
        self.schema, self.min_failures, self.skipped = schema, min_failures, {}
        self.horizon_h, self.alert_high, self.alert_med = horizon_h, alert_high, alert_med
        self.recalibrate = recalibrate
        self.models, self._oof, self._cals = {}, None, {}

    def fit(self, telemetry, units):
        lm = build_landmarks(telemetry, units, self.schema)
        self.fit_landmarks(lm)
        return lm

    def fit_landmarks(self, lm):
        parts = []
        self.models, self.skipped = {}, {}
        for comp, df in lm.groupby("component"):
            n_fail = df.loc[df.event == 1, "unit_id"].nunique()
            if n_fail < self.min_failures:        # too little evidence to fit a meaningful model
                self.skipped[comp] = int(n_fail)
                continue
            self.models[comp] = WeibullAFT(self.schema.features, self.schema.penalty).fit(df)
            if self.recalibrate:
                loc, sig = oof_locations(df, self.schema.features, self.schema.penalty)
                parts.append(pd.DataFrame(dict(mu=loc, sig=sig, time=df.time.values,
                                               event=df.event.values)))
        self._oof = pd.concat(parts) if parts else None   # pooled across components
        self._cals = {}
        return self

    def _calibrator(self, h):
        key = float(h)
        if key not in self._cals:
            o = self._oof
            p = 1 - np.exp(-np.exp((np.log(h) - o["mu"].values) / o.sig.values))
            self._cals[key] = HorizonCalibrator().fit(p, o.time, o.event, h)
        return self._cals[key]

    def prob_fail(self, df, comp, h):
        """P(component fails within h hours | current condition), calibrated."""
        p = self.models[comp].prob_fail_within(df, h)
        return self._calibrator(h)(p) if self.recalibrate else p

    def cdf(self, df, comp, hs):
        """(n_rows, len(hs)) failure CDF, monotone in h."""
        out = np.column_stack([self.prob_fail(df, comp, h) for h in hs])
        return np.maximum.accumulate(out, axis=1)

    def median_rul(self, df, comp):
        raw = self.models[comp].median_rul(df)
        if not self.recalibrate:
            return raw
        grid = self.schema.grid
        F = self.cdf(df, comp, grid)
        out = raw.copy()
        for i, row in enumerate(F):
            j = np.argmax(row >= 0.5) if (row >= 0.5).any() else None
            if j is not None:
                lo = grid[j - 1] if j else 0.0
                f0 = row[j - 1] if j else 0.0
                out[i] = lo + (0.5 - f0) / max(row[j] - f0, 1e-9) * (grid[j] - lo)
        return out

    def evaluate(self, lm):
        res = {}
        for comp, df in lm.groupby("component"):
            res[comp] = concordance_index(-self.models[comp].median_rul(df), df.time, df.event)
        return pd.Series(res, name="c_index")

    def report(self, telemetry, units):
        snap = latest_snapshot(telemetry, units, self.schema)
        parts = []
        for comp, df in snap.groupby("component"):
            df = df.copy()
            df["p_fail_horizon"] = self.prob_fail(df, comp, self.horizon_h)
            df["median_rul_h"] = self.median_rul(df, comp)
            parts.append(df)
        r = pd.concat(parts)
        r["alert"] = np.select([r.p_fail_horizon >= self.alert_high,
                                r.p_fail_horizon >= self.alert_med], ["HIGH", "WATCH"], "OK")
        return r.sort_values("p_fail_horizon", ascending=False)[
            ["unit_id", "alert", "p_fail_horizon", "median_rul_h", "age",
             "vib_mean", "vib_slope", "oil_mean", "load_mean"]]

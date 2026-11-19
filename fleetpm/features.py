"""Landmark feature engineering, driven by a Schema so any sensor set can be used.

A Schema names the telemetry columns and the windowing (in whatever unit `hours` is: operating
hours for trucks, cycles for the NASA turbofan data). Missing readings (NaN) are tolerated.
"""
import re
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class Schema:
    sensors: list                      # telemetry column names
    labels: dict = field(default_factory=dict)   # sensor -> human label
    units: dict = field(default_factory=dict)    # sensor -> unit string
    max_for: tuple = ()                # sensors that also get a trailing-window max feature
    window: float = 300.0              # trailing window for features
    step: float = 200.0                # spacing of training landmarks
    min_age: float = 300.0
    penalty: float = 1e-3              # ridge strength in the AFT fit
    ranges: dict = field(default_factory=dict)   # sensor -> (lo, hi) plausible range for ingest
    horizon_step: float = 50.0         # planning-window slider: step / max / default
    horizon_max: float = 1000.0
    default_horizon: float = 250.0
    grid_step: float = 50.0            # resolution of calibrated survival curves
    grid_max: float = 4000.0
    tel_span: float = 1200.0           # how much recent telemetry the dashboard plots

    def __post_init__(self):
        for s in self.sensors:     # sensor names become SQL column names
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", str(s)):
                raise ValueError(f"invalid sensor name {s!r}: use letters, digits, underscore")

    @property
    def horizons(self):
        return [float(h) for h in np.arange(self.horizon_step, self.horizon_max + 1e-9, self.horizon_step)]

    @property
    def grid(self):
        return np.arange(self.grid_step, self.grid_max + 1e-9, self.grid_step)

    @property
    def features(self):
        f = ["age"]
        for s in self.sensors:
            f += [f"{s}_mean", f"{s}_slope"] + ([f"{s}_max"] if s in self.max_for else [])
        return f

    def label(self, feature):
        if feature == "age":
            return "Component age"
        for s in self.sensors:
            name = self.labels.get(s, s)
            if feature == f"{s}_mean":
                return f"{name} (level)"
            if feature == f"{s}_slope":
                return f"{name} (trend)"
            if feature == f"{s}_max":
                return f"{name} (peak)"
        return feature


HAUL = Schema(
    sensors=["vibration_mm_s", "oil_temp_c", "engine_load"],
    labels={"vibration_mm_s": "Vibration", "oil_temp_c": "Oil temp", "engine_load": "Engine load"},
    units={"vibration_mm_s": "mm/s", "oil_temp_c": "°C", "engine_load": ""},
    max_for=("oil_temp_c",),
    ranges={"vibration_mm_s": (0, 100), "oil_temp_c": (-20, 250), "engine_load": (0, 1.5)},
)


def window_features(g, t, schema, window=None):
    """Features for one unit's telemetry g (sorted by hours) at time t; None if too little data."""
    window = window or schema.window
    w = g[(g.hours > t - window) & (g.hours <= t)]
    if len(w) < 5:
        return None
    x = w.hours.values.astype(float)
    out = {"age": float(t)}
    usable = 0
    for s in schema.sensors:
        y = w[s].values.astype(float)
        ok = ~np.isnan(y)
        if ok.sum() < 5:     # dead/missing sensor: leave its features NaN (model treats as 'typical')
            out.update({k: np.nan for k in (f"{s}_mean", f"{s}_slope", f"{s}_max") if k in
                        schema.features})
            continue
        usable += 1
        xs, ys = x[ok], y[ok]
        xc = xs - xs.mean()
        denom = (xc ** 2).sum()
        out[f"{s}_mean"] = ys.mean()
        out[f"{s}_slope"] = (xc * (ys - ys.mean())).sum() / denom * 100 if denom > 0 else 0.0
        if s in schema.max_for:
            out[f"{s}_max"] = ys.max()
    return out if usable else None


def build_landmarks(telemetry, units, schema=HAUL):
    """One row per (unit, landmark): features at landmark + time-to-event/censor from landmark."""
    info = units.set_index("unit_id")
    out = []
    for uid, g in telemetry.groupby("unit_id"):
        if uid not in info.index:
            continue
        g = g.sort_values("hours")
        end, ev = info.loc[uid, "duration"], info.loc[uid, "event"]
        for t in np.arange(schema.min_age, end - schema.step / 2, schema.step):
            f = window_features(g, t, schema)
            if f is None:
                continue
            out.append(dict(unit_id=uid, truck_id=info.loc[uid, "truck_id"],
                            component=info.loc[uid, "component"], landmark=t,
                            time=end - t, event=ev, **f))
    return pd.DataFrame(out)


def latest_snapshot(telemetry, units, schema=HAUL):
    """Current features for units still in service (event == 0 and not retired)."""
    info = units.set_index("unit_id")
    out = []
    for uid, g in telemetry.groupby("unit_id"):
        if uid not in info.index or info.loc[uid, "event"] == 1 or info.loc[uid].get("retired", 0):
            continue
        g = g.sort_values("hours")
        f = window_features(g, g.hours.max(), schema)
        if f:
            out.append(dict(unit_id=uid, truck_id=info.loc[uid, "truck_id"],
                            component=info.loc[uid, "component"], **f))
    return pd.DataFrame(out)

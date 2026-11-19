"""Model service: holds the trained engine + a data snapshot, retrains in the background, and
swaps the new model in atomically so the API never serves a half-trained model."""
import threading
import time
import numpy as np
import pandas as pd
from .engine import FleetEngine
from .features import build_landmarks, latest_snapshot
from .calibration import calibration_table, oof_multi

MIN_EVENTS = 15           # total failures before any model is trained
MIN_PER_COMPONENT = 8     # failures needed per component type before that component gets a model


def _clean(x):
    return None if isinstance(x, float) and np.isnan(x) else x


class ModelService:
    def __init__(self, store, schema):
        self.store, self.schema = store, schema
        self.engine, self.cal = None, {}
        self.status = dict(state="untrained", message="No model yet. Ingest data, then POST /api/retrain.")
        self._data, self._dirty = None, True
        self._dlock, self._tlock = threading.Lock(), threading.Lock()

    # ------------------------------------------------------------ data snapshot
    def mark_dirty(self):
        self._dirty = True

    def data(self):
        """(telemetry, units, snapshot-by-unit, telemetry-by-unit); rebuilt after any ingest."""
        with self._dlock:
            if self._dirty or self._data is None:
                tel, units = self.store.frames()
                snap = latest_snapshot(tel, units, self.schema) if len(units) else pd.DataFrame()
                snap = snap.set_index("unit_id") if len(snap) else snap
                by_unit = {u: g.sort_values("hours") for u, g in tel.groupby("unit_id")}
                self._data, self._dirty = (tel, units, snap, by_unit), False
            return self._data

    # ------------------------------------------------------------ training
    def retrain(self, wait=False):
        """Start a background retrain. Returns False if one is already running."""
        if not self._tlock.acquire(blocking=False):
            return False

        def job():
            try:
                self._train()
            finally:
                self._tlock.release()

        t = threading.Thread(target=job, daemon=True)
        t.start()
        if wait:
            t.join()
        return True

    def _train(self):
        t0 = time.time()
        prev = self.status
        self.status = dict(prev, state="training", message="Training on current data…")
        try:
            tel, units = self.store.frames()
            n_ev = int(units.event.sum()) if len(units) else 0
            if n_ev < MIN_EVENTS:
                self.status = dict(state="insufficient_data", failures=n_ev, needed=MIN_EVENTS,
                                   message=f"Need at least {MIN_EVENTS} recorded failures to train; have {n_ev}. "
                                           "Send historical failure events (and 'replaced' events for preventive swaps).")
                return
            eng = FleetEngine(schema=self.schema, min_failures=MIN_PER_COMPONENT)
            lm = eng.fit(tel, units)
            cal = self._calibration(lm)
            if not eng.models:
                self.status = dict(state="insufficient_data", failures=n_ev, message="No component has enough failures "
                                   f"(need {MIN_PER_COMPONENT} each): {eng.skipped}")
                return
            self.engine, self.cal = eng, cal           # atomic swap
            self._dirty = True
            self.status = dict(state="ready", trained_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                               seconds=round(time.time() - t0, 1), units=int(len(units)), failures=n_ev,
                               replaced=int((units.status == "replaced").sum()), snapshots=int(len(lm)),
                               components=sorted(eng.models), skipped=eng.skipped,
                               message="Model ready." + (f" Skipped (too few failures): {eng.skipped}" if eng.skipped else ""))
        except Exception as e:  # keep serving the previous model
            self.status = dict(prev, state="error" if self.engine is None else "ready",
                               message=f"Last retrain failed: {e}")

    def _calibration(self, lm):
        hs = self.schema.horizons
        df = oof_multi(lm, hs, schema=self.schema)
        out = {}
        for h in hs:
            r = dict(n=len(df))
            for kind in ("raw", "cal"):
                t, s = calibration_table(df.assign(p=df[f"{kind}_{h}"]), h)
                r[kind] = dict(bins=[{k: (v if k == "bin" else _clean(float(v))) for k, v in row.items()}
                                     for row in t.to_dict("records")],
                               summary={k: _clean(v) for k, v in s.items()})
            out[h] = r
        return out

    # ------------------------------------------------------------ predictions
    @property
    def ready(self):
        return self.engine is not None

    def predict_all(self, h):
        """{unit_id: (p_fail_within_h, median_rul)} for every active unit with a trained component."""
        _, _, snap, _ = self.data()
        out = {}
        if not self.ready or not len(snap):
            return out
        for comp, g in snap.groupby("component"):
            if comp not in self.engine.models:
                continue
            p, rul = self.engine.prob_fail(g, comp, h), self.engine.median_rul(g, comp)
            out.update({u: (float(a), float(b)) for u, a, b in zip(g.index, p, rul)})
        return out

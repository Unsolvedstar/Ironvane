"""Synthetic haul-truck telemetry with the messiness of real fleets.

Per truck slot and component it simulates successive lives on one calendar:
  * damage-driven failure (load-dependent wear, unit-to-unit frailty)
  * preventive replacements (a unit pulled before it fails is *censored*, not a failure)
  * a replacement is installed after every failure/replacement, so history has many lives
  * ambient temperature (season + day/night) and shift-pattern load that autocorrelates
  * sensor noise, per-life calibration bias, dropouts (NaN) and occasional spike outliers
Output schema (same as historical ingest):
  telemetry: unit_id, truck_id, component, hours (component age), vibration_mm_s, oil_temp_c, engine_load
  units:     unit_id, truck_id, component, duration, event (1=failed), status (failed|replaced|active)
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

COMPONENTS = {
    # mean life (h), vibration baseline, oil temp baseline, load sensitivity of wear
    "engine":       dict(life=6000, vib0=2.0, oil0=85.0, load_k=2.5),
    "transmission": dict(life=5000, vib0=1.5, oil0=75.0, load_k=1.8),
    "final_drive":  dict(life=4000, vib0=2.5, oil0=70.0, load_k=1.2),
}


def _life(rng, p, duty, cal0, max_h, dt, pm_prob):
    n = int(max_h // dt)
    if n < 10:
        return None
    t = cal0 + (np.arange(n) + 1) * dt
    load = np.clip(duty + 0.12 * np.sin(2 * np.pi * t / 24 + 1.0)
                   + lfilter([1], [1, -0.9], rng.normal(0, 0.05, n)), 0.1, 1.0)
    frailty = rng.gamma(8, 1 / 8)
    wear = (1 + p["load_k"] * (load - 0.6)).clip(0.2) * frailty
    D = np.cumsum(wear * dt / p["life"] * rng.gamma(4, 1 / 4, n))
    fail = np.nonzero(D >= 1)[0]
    pm = int(p["life"] * rng.uniform(0.75, 1.0) // dt) if rng.random() < pm_prob else n + 1
    end = min(fail[0] + 1 if fail.size else n + 1, pm, n)
    status = ("failed" if fail.size and fail[0] + 1 <= min(pm, n) else
              "replaced" if pm <= n and pm <= (fail[0] + 1 if fail.size else n + 1) else "active")
    D, load, t = D[:end], load[:end], t[:end]
    ambient = 20 + 8 * np.sin(2 * np.pi * t / 8760) + 4 * np.sin(2 * np.pi * t / 24)
    vib = p["vib0"] + rng.normal(0, 0.15) + 7 * D ** 2.5 + rng.normal(0, 0.25, end)
    oil = p["oil0"] + rng.normal(0, 0.8) + 22 * D ** 2 + 12 * load + 0.35 * (ambient - 20) + rng.normal(0, 1.5, end)
    spikes = rng.random(end) < 0.002
    vib = np.where(spikes, vib * rng.uniform(1.8, 3.0), vib)
    for arr in (vib, oil, load):
        arr[rng.random(end) < 0.02] = np.nan   # dropouts, in place
    return dict(hours=(np.arange(end) + 1) * dt, vibration_mm_s=vib, oil_temp_c=oil,
                engine_load=load, status=status, cal_used=end * dt)


def simulate_fleet(n_trucks=60, horizon_h=7000, dt=4, seed=0, pm_prob=0.3):
    rng = np.random.default_rng(seed)
    rows, units = [], []
    for t in range(n_trucks):
        truck = f"HT{t + 1:03d}"
        duty = rng.uniform(0.45, 0.8)
        for comp, p in COMPONENTS.items():
            remaining = rng.uniform(0.5, 1.0) * horizon_h      # staggered fleet age
            cal, life_no = 0.0, 1
            while True:
                r = _life(rng, p, duty, cal, remaining, dt, pm_prob)
                if r is None:
                    break
                uid = f"{truck}-{comp}" + ("" if life_no == 1 else f"~{life_no}")
                rows.append(pd.DataFrame(dict(unit_id=uid, truck_id=truck, component=comp,
                                              hours=r["hours"], vibration_mm_s=r["vibration_mm_s"],
                                              oil_temp_c=r["oil_temp_c"], engine_load=r["engine_load"])))
                units.append(dict(unit_id=uid, truck_id=truck, component=comp,
                                  duration=float(r["hours"][-1]), event=int(r["status"] == "failed"),
                                  status=r["status"]))
                if r["status"] == "active":
                    break
                cal += r["cal_used"]
                remaining -= r["cal_used"]
                life_no += 1
    return pd.concat(rows, ignore_index=True), pd.DataFrame(units)

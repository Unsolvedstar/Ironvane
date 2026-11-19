"""Score the engine on real data: NASA C-MAPSS turbofan FD001 (train on 100 run-to-failure
engines, test on 100 held-out engines whose true remaining life is known).

    python validate_cmapss.py [path/to/folder/with/train_FD001.txt ...]
"""
import sys
import numpy as np
import pandas as pd
from fleetpm.datasets import load_cmapss, CMAPSS
from fleetpm.engine import FleetEngine
from fleetpm.features import latest_snapshot
from fleetpm.survival import concordance_index
from fleetpm.calibration import calibration_table

folder = sys.argv[1] if len(sys.argv) > 1 else "data/cmapss_raw"
fd = sys.argv[2] if len(sys.argv) > 2 else "FD001"
tr_tel, tr_units, te_tel, te_units, true_rul = load_cmapss(folder, fd)
print(f"{fd}: train {len(tr_units)} engines run to failure, test {len(te_units)} engines with known true RUL")

eng = FleetEngine(recalibrate=True, schema=CMAPSS)
eng.fit(tr_tel, tr_units)

snap = latest_snapshot(te_tel, te_units, CMAPSS).set_index("unit_id")
snap["true_rul"] = true_rul.reindex(snap.index)
snap = snap.dropna(subset=["true_rul"])
snap["pred_rul"] = eng.median_rul(snap, "engine")
raw_rul = eng.models["engine"].median_rul(snap)
err = snap.pred_rul - snap.true_rul
print(f"\nRemaining-life prediction on {len(snap)} test engines (at their last observed cycle):")
print(f"  MAE  {err.abs().mean():5.1f} cycles    RMSE {np.sqrt((err**2).mean()):5.1f} cycles   (raw Weibull RMSE "
      f"{np.sqrt(((raw_rul - snap.true_rul)**2).mean()):.1f})")
print(f"  rank correlation with truth (Spearman) {snap.pred_rul.corr(snap.true_rul, method='spearman'):.3f}")
print(f"  C-index {concordance_index(-snap.pred_rul, snap.true_rul, np.ones(len(snap))):.3f}")
print("  (published deep-learning results on FD001 are roughly RMSE 12-20; a constant guess scores "
      f"{snap.true_rul.std():.1f})")

print("\nCalibration of P(fail within h cycles) on the test engines (true outcome known, no censoring):")
for h in (20, 50):
    p = eng.prob_fail(snap, "engine", h)
    t = pd.DataFrame(dict(p=p, time=snap.true_rul.values, event=1))
    tab, s = calibration_table(t, h, edges=[0, .1, .3, .6, .9, 1.0001], min_n=5)
    print(f"\n  h = {h}   (n={len(t)}, mean predicted {p.mean():.2f}, actual rate {(snap.true_rul <= h).mean():.2f})")
    print(tab.round(3).to_string(index=False))


# ---- baselines on the same 100 test engines: what do the survival model's extras buy?
from fleetpm.features import build_landmarks
from fleetpm.survival import WeibullAFT
lm = build_landmarks(tr_tel, tr_units, CMAPSS)
Xtr, ytr = lm[CMAPSS.features].values, lm.time.values
Xte = snap[CMAPSS.features].values
rmse = lambda pred: float(np.sqrt(((pred - snap.true_rul.values) ** 2).mean()))
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
ols = np.linalg.lstsq(np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd], ytr, rcond=None)[0]
age_only = WeibullAFT(["age"], 1e-3).fit(lm)
print("\nBaselines on the same test engines (RMSE of remaining life, cycles; lower is better):")
print(f"  constant guess (mean of training remaining life)   {rmse(np.full(len(snap), ytr.mean())):6.1f}")
print(f"  cycle count only (Weibull on age)                  {rmse(age_only.median_rul(snap)):6.1f}")
print(f"  linear regression on the same sensor features      {rmse(np.c_[np.ones(len(Xte)), (Xte - mu) / sd] @ ols):6.1f}")
print(f"  this engine (Weibull AFT + calibration)            {rmse(snap.pred_rul.values):6.1f}")
print("  (the regression predicts a point estimate only; the engine also gives P(fail within h), which it calibrates)")

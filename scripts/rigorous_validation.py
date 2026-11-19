"""Statistical validation of the engine. Writes reports/validation_report.md.

  A  repeatability        5 independent simulated fleets, grouped-by-truck 4-fold CV
  B  negative control     outcomes shuffled -> skill must collapse to chance (proves no leakage)
  C  baselines            age-only Weibull and a vibration threshold rule vs. the full model
  D  degraded data        sensor noise, missing readings, a dead sensor
  E  data needed          learning curve: skill vs. number of trucks used for training
  F  condition shift      train on lightly-loaded trucks, test on heavily-loaded ones
  G  alert usefulness     precision / recall / warning time at the alert threshold

All numbers are out-of-sample (trucks never seen in training). Ranking metrics use raw Weibull risk;
calibration metrics use the full pipeline including recalibration (nested inside each fold).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fleetpm.calibration import _folds, calibration_table, oof_locations, oof_multi
from fleetpm.engine import FleetEngine
from fleetpm.features import HAUL, build_landmarks
from fleetpm.simulate import simulate_fleet
from fleetpm.survival import WeibullAFT, concordance_index

H = 250.0
OUT = []


def log(s=""):
    print(s, flush=True)
    OUT.append(s)


def table(df):
    return "```\n" + df.round(3).to_string() + "\n```"


# --------------------------------------------------------------------------- helpers
def oof_risk(lm, features=None, penalty=1e-3, k=4):
    """Out-of-fold raw P(fail within H) per landmark and out-of-fold median life."""
    features = features or HAUL.features
    p, med = np.full(len(lm), np.nan), np.full(len(lm), np.nan)
    for comp, g in lm.groupby("component"):
        loc, sig = oof_locations(g, features, penalty, k)
        pos = lm.index.get_indexer(g.index)
        p[pos] = 1 - np.exp(-np.exp((np.log(H) - loc) / sig))
        med[pos] = np.exp(loc) * np.log(2) ** sig
    return p, med


def known_outcome(lm, h=H):
    """Landmarks whose 'fails within h?' answer is observable: failed within h, or observed past h."""
    pos = (lm.event == 1) & (lm.time <= h)
    neg = lm.time > h
    return (pos | neg).values, pos.values


def auc(p, lm, h=H):
    """AUC for 'fails within h?', computed within each component type and pooled by pair count, so that
    knowing which component is which (different base failure rates) earns no credit."""
    k, y = known_outcome(lm, h)
    comps = lm.component.values
    num = den = 0.0
    for c in np.unique(comps):
        m = k & (comps == c)
        if m.sum() == 0 or y[m].min() == y[m].max():
            continue
        w = y[m].sum() * (~y[m]).sum()
        num, den = num + roc_auc_score(y[m], p[m]) * w, den + w
    return num / den if den else np.nan


def cidx(med, lm):
    """Concordance within component type only (see survival.concordance_index)."""
    return concordance_index(-med, lm.time.values, lm.event.values, strata=lm.component.values)


def flagged(tab_summary):
    return tab_summary["ece_flagged"], tab_summary["bias"]


def sim(n, seed):
    return simulate_fleet(n_trucks=n, seed=seed)


# --------------------------------------------------------------------------- A, G
t0 = time.time()
log("# Validation report\n")
log("All results are on trucks the model never saw (grouped 4-fold CV). Simulated fleets of 60 trucks "
    "(~290 component lives, ~80 failures, ~30 preventive swaps each).\n")
rows, lead_rows, ops = [], [], []
lm0 = None
for seed in range(5):
    tel, units = sim(60, seed)
    lm = build_landmarks(tel, units, HAUL)
    if seed == 0:
        lm0, tel0, units0 = lm, tel, units
    df = oof_multi(lm, [H, 500.0])
    k, y = known_outcome(lm)
    tab_r, s_r = calibration_table(df.assign(p=df[f"raw_{H}"]), H)
    tab_c, s_c = calibration_table(df.assign(p=df[f"cal_{H}"]), H)
    _, med = oof_risk(lm)
    rows.append(dict(seed=seed, failures=int(units.event.sum()), c_index=cidx(med, lm),
                     auc_250h=auc(df[f"cal_{H}"].values, lm),
                     ece_flagged_raw=s_r["ece_flagged"], bias_raw=s_r["bias"],
                     ece_flagged_cal=s_c["ece_flagged"], bias_cal=s_c["bias"]))
    # G: alert usefulness at thr
    for thr in (0.10, 0.25, 0.50):
        a = (df[f"cal_{H}"].values >= thr)
        tp, fp = (a & y & k).sum(), (a & ~y & k).sum()
        fn = (~a & y & k).sum()
        ops.append(dict(seed=seed, thr=thr, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                        alerts_per_1000_snapshots=1000 * a.sum() / len(a)))
    # warning time: for every failed unit, the earliest landmark that crossed the threshold
    fl = df[(df.event == 1)].assign(alert=lambda d: d[f"cal_{H}"] >= 0.25)
    for uid, g in fl.groupby("unit_id"):
        first = g[g.alert].landmark.min() if g.alert.any() else np.nan
        lead_rows.append(dict(seed=seed, caught=not np.isnan(first),
                              warning_h=(g.landmark.max() + g.time[g.landmark.idxmax()] - first) if not np.isnan(first) else np.nan))
A = pd.DataFrame(rows).set_index("seed")
log("## A. Repeatability across 5 independent fleets\n")
log(table(A))
summ = pd.DataFrame(dict(mean=A.mean(), sd=A.std(), min=A.min(), max=A.max())).drop("failures")
log("\nSummary across seeds:\n" + table(summ))
log(f"\n(bias < 0 means the model under-predicts risk; ECE-flagged is the typical error, in probability, "
    f"over units with predicted risk >= 2%.)\n")

log("## G. What an alert is worth (window 250 h, calibrated probabilities)\n")
O = pd.DataFrame(ops).groupby("thr").agg(precision=("precision", "mean"), recall=("recall", "mean"),
                                          alerts_per_1000_snapshots=("alerts_per_1000_snapshots", "mean"))
log(table(O))
L = pd.DataFrame(lead_rows)
log(f"\nFailed components that crossed the 25% alert threshold before failing: {L.caught.mean():.0%}; "
    f"median warning time {L.warning_h.median():.0f} h, 25th percentile {L.warning_h.quantile(.25):.0f} h "
    f"(n={len(L)} failures over 5 fleets).\n")

# --------------------------------------------------------------------------- B
log("## B. Negative control: permutation null\n")
rng = np.random.default_rng(0)
nulls = []
for i in range(30):
    shuf = lm0.copy()
    for comp, g in shuf.groupby("component"):      # permute (time, event) pairs among a component's snapshots
        perm = rng.permutation(len(g))
        shuf.loc[g.index, ["time", "event"]] = g[["time", "event"]].values[perm]
    shuf["event"] = shuf["event"].astype(int)
    p, med = oof_risk(shuf)
    nulls.append((cidx(med, shuf), auc(p, shuf)))
nulls = np.array(nulls)
real_c, real_a = A.c_index.mean(), A.auc_250h.mean()
log(f"30 shuffles of the outcomes (sensors untouched), all out-of-sample: C-index {nulls[:,0].mean():.3f} "
    f"(sd {nulls[:,0].std():.3f}, max {nulls[:,0].max():.3f}); AUC {nulls[:,1].mean():.3f} (sd {nulls[:,1].std():.3f}, "
    f"max {nulls[:,1].max():.3f}). Real data: C-index {real_c:.3f}, AUC {real_a:.3f}, i.e. "
    f"{(real_c - nulls[:,0].mean()) / nulls[:,0].std():.0f} and {(real_a - nulls[:,1].mean()) / nulls[:,1].std():.0f} "
    "null standard deviations above chance. ")
centred = abs(nulls[:, 0].mean() - 0.5) < 0.03 and abs(nulls[:, 1].mean() - 0.5) < 0.05
log(("VERDICT: the null centres on chance (0.5) once units are only compared within their component type, "
     "so skill disappears when the sensor-failure link is broken and the pipeline is not leaking outcome information.\n")
    if centred else
    "VERDICT: **the null does NOT centre on chance. Investigate before trusting any number in this report.**\n")

# --------------------------------------------------------------------------- C
log("## C. Baselines the model has to beat\n")
p_full, med_full = oof_risk(lm0)
p_age, med_age = oof_risk(lm0, features=["age"])
vib = lm0["vibration_mm_s_mean"].values
base = pd.DataFrame({
    "full model": dict(c_index=cidx(med_full, lm0), auc_250h=auc(p_full, lm0)),
    "age only (time-based maintenance)": dict(c_index=cidx(med_age, lm0), auc_250h=auc(p_age, lm0)),
    "vibration threshold rule": dict(c_index=concordance_index(vib, lm0.time.values, lm0.event.values, strata=lm0.component.values),
                                     auc_250h=auc(vib, lm0)),
}).T
log(table(base))
log("\nAge-only is what a calendar/hour-based replacement schedule can know. The gap to the full model "
    "is the value of the telemetry.\n")

# --------------------------------------------------------------------------- D
log("## D. Degraded data (same fleet, telemetry corrupted before training AND testing)\n")


def perturb(tel, kind, seed=0):
    r = np.random.default_rng(seed)
    t = tel.copy()
    S = HAUL.sensors
    if kind.startswith("noise"):
        f = float(kind.split("x")[1])
        for s in S:
            t[s] = t[s] + r.normal(0, f * t[s].std(), len(t))
    elif kind.startswith("drop"):
        frac = float(kind[4:]) / 100
        for s in S:
            t.loc[r.random(len(t)) < frac, s] = np.nan
    elif kind == "oil_temp sensor dead":
        t["oil_temp_c"] = np.nan
    elif kind == "vibration sensor dead":
        t["vibration_mm_s"] = np.nan
    return t


drows = {}
for kind in ["clean", "noise x0.5", "noise x1.0", "drop50", "drop90", "oil_temp sensor dead", "vibration sensor dead"]:
    t = tel0 if kind == "clean" else perturb(tel0, kind)
    lmk = build_landmarks(t, units0, HAUL) if kind != "clean" else lm0
    pk, mk = oof_risk(lmk)
    drows[kind] = dict(snapshots=len(lmk), c_index=cidx(mk, lmk), auc_250h=auc(pk, lmk))
log(table(pd.DataFrame(drows).T))
log("\n(Whole-fleet corruption retrains without the dead sensor. See D2 for a sensor dying after training.)\n")

# --------------------------------------------------------------------------- D2
log("### D2. A sensor dies *after* the model was trained (test-time dead sensor)\n")
log("Model trained normally on live data; at prediction time one sensor's features are missing. "
    "'mean fill' = treat as average; 'estimated' = infer from the other sensors (what the app does); "
    "'oracle' = a model that was trained without that sensor. 'alert kept' = share of units that were alerting (p>=25%) "
    "with all sensors and still alert with the sensor dead.\n")
folds0 = _folds(lm0, 4)
d2 = {}
for sensor in ("oil_temp_c", "vibration_mm_s"):
    fs = [f for f in HAUL.features if f.startswith(sensor + "_")]
    rest = [f for f in HAUL.features if f not in fs]
    store = {k: np.full(len(lm0), np.nan) for k in ("full", "mean", "est", "oracle")}
    meds = {k: np.full(len(lm0), np.nan) for k in store}
    for comp, g in lm0.groupby("component"):
        for f in range(4):
            tr, te = g[folds0[lm0.index.get_indexer(g.index)] != f], g[folds0[lm0.index.get_indexer(g.index)] == f]
            if te.empty:
                continue
            pos = lm0.index.get_indexer(te.index)
            m = WeibullAFT(HAUL.features, HAUL.penalty).fit(tr)
            mo = WeibullAFT(rest, HAUL.penalty).fit(tr)
            dead = te.copy(); dead[fs] = np.nan
            fill = te.copy(); fill[fs] = m.mu_[[HAUL.features.index(x) for x in fs]]
            for k, (mod, d) in dict(full=(m, te), mean=(m, fill), est=(m, dead), oracle=(mo, dead)).items():
                store[k][pos], meds[k][pos] = mod.prob_fail_within(d, H), mod.median_rul(d)
    base_alert = store["full"] >= 0.25
    row = {}
    for k in ("full", "mean", "est", "oracle"):
        row[k] = dict(c_index=cidx(meds[k], lm0), auc_250h=auc(store[k], lm0),
                      alert_kept=(store[k][base_alert] >= 0.25).mean(),
                      mean_abs_log_life_error=np.abs(np.log(meds[k]) - np.log(meds["full"])).mean())
    d2[sensor] = pd.DataFrame(row).T
    log(f"**{sensor} dead**\n" + table(d2[sensor]) + "\n")

# --------------------------------------------------------------------------- E
log("## E. How much data is needed? (trained on N trucks, tested on 25 held-out trucks)\n")
tel_e, units_e = sim(110, 99)
lm_e = build_landmarks(tel_e, units_e, HAUL)
all_t = np.array(sorted(lm_e.truck_id.unique()))
rr = np.random.default_rng(3)
erows = []
for rep in range(4):
    perm = rr.permutation(all_t)
    test_t, pool = perm[:25], perm[25:]
    te = lm_e[lm_e.truck_id.isin(test_t)]
    for n in (5, 10, 20, 40, 85):
        tr = lm_e[lm_e.truck_id.isin(pool[:n])]
        ps, ms, ok = np.full(len(te), np.nan), np.full(len(te), np.nan), True
        for comp, g in tr.groupby("component"):
            if g.event.sum() < 3:
                ok = False
                continue
            m = WeibullAFT(HAUL.features, HAUL.penalty).fit(g)
            gt = te[te.component == comp]
            pos = te.index.get_indexer(gt.index)
            ps[pos], ms[pos] = m.prob_fail_within(gt, H), m.median_rul(gt)
        keep = ~np.isnan(ms)
        if keep.sum() < 50:
            continue
        sub = te[keep]
        erows.append(dict(trucks=n, rep=rep, failures_in_training=int(tr.groupby("unit_id").event.max().sum()),
                          c_index=cidx(ms[keep], sub), auc_250h=auc(ps[keep], sub)))
E = pd.DataFrame(erows).groupby("trucks").agg(failures_in_training=("failures_in_training", "mean"),
                                              c_index=("c_index", "mean"), c_sd=("c_index", "std"),
                                              auc_250h=("auc_250h", "mean"), auc_sd=("auc_250h", "std"))
log(table(E))
log("\n(Each truck contributes ~3 component types; 'failures_in_training' counts failed component lives.)\n")

# --------------------------------------------------------------------------- F
log("## F. Condition shift: train on lightly-loaded trucks, test on heavily-loaded ones\n")
tel_f, units_f = sim(100, 21)
duty = tel_f.groupby("truck_id").engine_load.mean()
low, high = duty[duty <= duty.median()].index, duty[duty > duty.median()].index
lm_f = build_landmarks(tel_f, units_f, HAUL)
frows = {}
for name, tr_t, te_t in [("same conditions (random split)", *np.array_split(np.random.default_rng(1).permutation(duty.index), 2)),
                         ("shifted (light -> heavy duty)", low, high)]:
    tr, te = lm_f[lm_f.truck_id.isin(tr_t)], lm_f[lm_f.truck_id.isin(te_t)]
    eng = FleetEngine(schema=HAUL).fit_landmarks(tr)
    ps, ms = np.full(len(te), np.nan), np.full(len(te), np.nan)
    pc = np.full(len(te), np.nan)
    for comp, g in te.groupby("component"):
        pos = te.index.get_indexer(g.index)
        ps[pos], ms[pos] = eng.models[comp].prob_fail_within(g, H), eng.models[comp].median_rul(g)
        pc[pos] = eng.prob_fail(g, comp, H)
    tab, s = calibration_table(te.assign(p=pc), H)
    frows[name] = dict(test_failure_rate=float(te.groupby("unit_id").event.max().mean()), c_index=cidx(ms, te),
                       auc_250h=auc(pc, te), ece_flagged=s["ece_flagged"], bias=s["bias"])
log(table(pd.DataFrame(frows).T))
log("\nIf the shifted row is much worse, retrain after changing duty cycle, route or load patterns; the "
    "'Can you trust these %?' panel will show the drift.\n")

log(f"_Generated in {time.time() - t0:.0f}s._")
Path(__file__).resolve().parent.parent.joinpath("reports").mkdir(exist_ok=True)
(Path(__file__).resolve().parent.parent / "reports" / "validation_report.md").write_text("\n".join(OUT), encoding="utf-8")

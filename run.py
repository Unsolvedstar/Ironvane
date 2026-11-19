"""Demo / CLI.  Simulated:  python run.py
Historical:  python run.py --telemetry t.csv --units u.csv   (schemas in fleetpm/simulate.py)"""
import argparse
from fleetpm.simulate import simulate_fleet
from fleetpm.engine import FleetEngine, load_csv
from fleetpm.features import build_landmarks
from fleetpm.survival import kaplan_meier

ap = argparse.ArgumentParser()
ap.add_argument("--telemetry")
ap.add_argument("--units")
ap.add_argument("--horizon", type=float, default=250, help="failure-probability horizon (hours)")
ap.add_argument("--out", default="fleet_risk_report.csv")
a = ap.parse_args()

tel, units = load_csv(a.telemetry, a.units) if a.telemetry else simulate_fleet()
print(f"{len(units)} units, {int(units.event.sum())} failures, {len(tel):,} telemetry rows")

# Hold out whole trucks for honest evaluation
test_t = set(sorted(units.truck_id.unique())[::4])
train = lambda d: d[~d.truck_id.isin(test_t)]
eng = FleetEngine(horizon_h=a.horizon)
eng.fit(train(tel), train(units))
test_lm = build_landmarks(tel[tel.truck_id.isin(test_t)], units[units.truck_id.isin(test_t)])
print("\nHeld-out concordance (0.5 = random, 1 = perfect):")
print(eng.evaluate(test_lm).round(3).to_string())

from fleetpm.calibration import calibration_table, out_of_fold_predictions
all_lm = build_landmarks(tel, units)
for h in (a.horizon, 500):
    for recal in (False, True):
        tab, s = calibration_table(out_of_fold_predictions(all_lm, h, recalibrate=recal), h)
        print(f"\nCalibration {'AFTER' if recal else 'BEFORE'} recalibration, P(fail within {h:.0f} h), "
              f"4-fold CV by truck (flagged-only ECE {s['ece_flagged']:.3f}, "
              f"bias {s['bias']:+.3f}; worst gap {s['max_gap']:.3f}):")
        print(tab.round(3).to_string(index=False))

print("\nKaplan-Meier median life by component (h):")
for c, g in units.groupby("component"):
    km = kaplan_meier(g.duration, g.event)
    below = km[km.survival <= 0.5]
    print(f"  {c:13s}", f"{below.time.iloc[0]:.0f}" if len(below) else "not reached")

print("\nWeibull AFT effects (engine), time ratio per +1 SD:")
print(eng.models["engine"].coef_table().round(3).to_string())

eng.fit(tel, units)  # refit on everything for the live report
rep = eng.report(tel, units)
rep.to_csv(a.out, index=False)
print(f"\nTop at-risk units (P fail in next {a.horizon:.0f} h) -> {a.out}")
print(rep.head(10).round(2).to_string(index=False))

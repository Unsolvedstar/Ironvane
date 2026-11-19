"""Independent cross-check: fit the same data with `lifelines` (reference survival library) and with
our Weibull AFT; coefficients, scale and predictions must agree.

    python scripts/crosscheck_lifelines.py <path-to-python-with-lifelines>
(the reference library lives in a separate virtualenv so it never touches the project environment)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fleetpm.features import HAUL, build_landmarks
from fleetpm.simulate import simulate_fleet
from fleetpm.survival import WeibullAFT

ref_py = sys.argv[1]
tel, units = simulate_fleet(n_trucks=40, seed=5)
lm = build_landmarks(tel, units, HAUL)
df = lm[lm.component == "engine"].reset_index(drop=True)
feats = HAUL.features
mine = WeibullAFT(feats, penalty=0).fit(df)

Z = (df[feats] - mine.mu_) / mine.sd_            # same standardisation both sides
Z["time"], Z["event"] = df.time.values, df.event.values
tmp = Path(tempfile.mkdtemp())
Z.to_csv(tmp / "z.csv", index=False)
(tmp / "ours.json").write_text(json.dumps(dict(b0=mine.b0_, b=mine.b_.tolist(), sigma=mine.sigma_, feats=feats)))

ref = r"""
import json, sys, numpy as np, pandas as pd
from lifelines import WeibullAFTFitter
d = pd.read_csv(sys.argv[1]); o = json.load(open(sys.argv[2])); f = o["feats"]
m = WeibullAFTFitter(penalizer=0).fit(d, duration_col="time", event_col="event")
p = m.params_
b = np.array([p[("lambda_", c)] for c in f]); b0 = p[("lambda_", "Intercept")]
sigma = 1 / np.exp(p[("rho_", "Intercept")])
ours_loc = o["b0"] + d[f].values @ np.array(o["b"]); ref_loc = b0 + d[f].values @ b
print(json.dumps(dict(
  n=len(d), events=int(d.event.sum()),
  ll_ref=float(m.log_likelihood_),
  max_abs_coef_diff=float(np.abs(b - np.array(o["b"])).max()),
  intercept_diff=float(abs(b0 - o["b0"])),
  sigma_ref=float(sigma), sigma_ours=o["sigma"],
  max_abs_loc_diff=float(np.abs(ours_loc - ref_loc).max()),
  loc_corr=float(np.corrcoef(ours_loc, ref_loc)[0,1]))))
"""
out = subprocess.run([ref_py, "-c", ref, str(tmp / "z.csv"), str(tmp / "ours.json")], capture_output=True, text=True)
if out.returncode:
    sys.exit(out.stderr[-2000:])
r = json.loads(out.stdout.strip().splitlines()[-1])

# our own log-likelihood at our optimum, same formula as lifelines' objective
y, d = np.log(df.time.values), df.event.values
z = (y - mine._loc(df)) / mine.sigma_
ll_ours = float((d * (-np.log(mine.sigma_) - y + z) - np.exp(z)).sum())
r["ll_ours"] = ll_ours
print(json.dumps(r, indent=1))
ok = (r["max_abs_coef_diff"] < 0.02 and abs(r["sigma_ref"] - r["sigma_ours"]) / r["sigma_ref"] < 0.02
      and r["max_abs_loc_diff"] < 0.05 and abs(r["ll_ref"] - ll_ours) < 1.0)
print("CROSSCHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

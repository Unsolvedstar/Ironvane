# Ironvane

Predictive maintenance for haul truck fleets.

**Live demo:** https://ironvane.vercel.app (simulated fleet, read-only, no login)

Survival analysis (Weibull accelerated-failure-time model + per-horizon probability calibration) on
haul-truck telemetry. For every installed component it answers: **what is the chance it fails in the
next N hours, and how many hours of life are likely left?** Includes a dashboard, an authenticated
ingestion API, a SQLite store, background retraining and a validation suite.

## Quick start
```
pip install -r requirements.txt
python -m fleetpm.cli seed-synthetic        # demo data; skip this and load your own (below)
python app.py                               # dashboard http://127.0.0.1:8765
```
First start creates a login `admin`. Its random password is written to `data/initial_admin_password.txt`
(or set `FLEET_ADMIN_PASSWORD` before the first start). Sign in at `/login`, then delete that file and run
`python -m fleetpm.cli set-password admin`.
Python 3.10+. Tested with numpy 2.x, pandas 2.x, scipy 1.x, fastapi 0.141, uvicorn.

## Using it with your own fleet
1. **Sensors** (optional). Default: `vibration_mm_s`, `oil_temp_c`, `engine_load`. For other sensors copy
   `schemas/cmapss.json`, list your telemetry column names and set `FLEET_SCHEMA_FILE=path`.
2. **Load history**
   - CSV: `python -m fleetpm.cli import-csv --telemetry t.csv --units u.csv`
     (telemetry: `unit_id, truck_id, component, hours, <sensors>`; units: `unit_id, truck_id, component,
     duration, status` where status is `failed | replaced | active`)
   - or HTTP with header `X-API-Key` (key in `data/api_key.txt`, or set `FLEET_API_KEY`):
     `POST /api/ingest/telemetry` `{"records":[{...}]}` and
     `POST /api/ingest/events` `{"events":[{"unit_id","kind":"failure|replaced|active","hours"}]}`
3. **Add dashboard users** (see "Access control"), then **train**: automatic at start-up, `POST /api/retrain`, or `FLEET_RETRAIN_HOURS=24` for a schedule.

### Data rules that decide accuracy
- `hours` = **component age** (operating hours since installed). One *unit* = one installed component life
  (`HT001-engine`, then `HT001-engine~2` after a swap). A truck with 3 component types has 3 live units.
- Record a **preventive replacement as `replaced`, never `failure`**. A part pulled early is a
  censored observation; calling it a failure teaches the model that healthy parts die young.
- Ids may contain letters, digits, space and `_ . ~ # : / -` (max 64); anything else is rejected.
- Minimums enforced: 15 failures overall and 8 per component type before that component gets a model.
  The model tells you which components were skipped and why. More failures = better; see "How much data".
- Readings outside a sane range (configurable per sensor) are blanked, not the whole row.
- A sensor that stops reporting is **estimated from the other sensors** (not treated as "average") and the
  unit shows a warning. Don't rely on that for long: fix the sensor.

## Deploying with Docker
`python scripts/make_env.py --customer acme --domain fleet.acme.com` then `docker compose up -d --build`
brings up the app behind an HTTPS reverse proxy (Caddy) with a persistent volume, health checks, a read-only
non-root container, backup/restore scripts and per-customer secrets. **`DEPLOY.md` is the operator runbook**
(TLS options, data loading, backups, upgrades, hand-over, troubleshooting, and exactly what was and was not
verified).

**Vercel**: this server can't run *on* Vercel (stateless functions, no persistent disk), but Vercel can be the HTTPS front
door with the Docker backend behind it: `make_env.py --front vercel --public-origin https://fleet.acme.com`. See
`DEPLOY.md` ("Putting Vercel in front") and `scripts/smoke_test.py`.

**The live demo** is a static copy of the dashboard. On every deploy Vercel runs `scripts/build_demo.py` (configured in
`vercel.json`), which simulates a fleet, trains the real model on it and saves the read API's answers as files. It has no
login, database or ingestion, and never reads `data/`. Build it locally with `python scripts/build_demo.py`, then
`python -m http.server -d dist/demo`.

## What was tested, and what it showed
Run `python -m pytest tests` (221 tests) and read `reports/validation_report.md`
(regenerate with `python scripts/rigorous_validation.py`, about 2 minutes).

| Check | Result |
|---|---|
| Survival math vs reference library `lifelines` (`scripts/crosscheck_lifelines.py`) | coefficients agree to 6e-5, same log-likelihood |
| Recovers known parameters from simulated Weibull data, 0% and 50% censoring | within 6% |
| Real data: NASA turbofan run-to-failure (`validate_cmapss.py`), 100 held-out engines | RMSE 22 cycles vs 27 (linear regression on the same sensors), 34 (cycle count only), 48 (constant) |
| 5 independent simulated fleets, out-of-sample (trucks never seen) | C-index 0.938 ± 0.003, AUC(250 h) 0.989 ± 0.006 |
| Negative control (outcomes shuffled, 30 times) | C-index 0.493, AUC 0.46: skill vanishes, no leakage |
| Calibration at 250 h (typical error on flagged units) | 3.6 points after calibration, 6.2 before |
| Alert at 25% over a 250 h window | precision 59%, recall 75%; 71% of failures were flagged first, median 252 h notice |
| Sensor dies after training | estimating it keeps 85% (oil temp) / 57% (vibration) of alerts; mean-filling kept 0% |

C-index and AUC are computed **within component type**, because engines and final drives have different
lives and a pooled score rewards merely knowing which is which (it inflated an earlier result).

### How much data
On simulated data skill plateaus at around 40 trucks (~65 failures); with 5 trucks (8 failures) it is only
slightly lower. Real fleets are noisier than the simulator, so treat these as a floor on what you need and
watch the "Can you trust these %?" panel, which re-measures calibration after every retrain.

## Access control
- **Dashboard and read API** need a login: username + password, HttpOnly session cookie, 12 h lifetime and
  2 h idle timeout (`FLEET_SESSION_HOURS`, `FLEET_IDLE_MINUTES`). Integrations may read with `X-API-Key` instead.
- **Roles**: `viewer` (read) and `admin` (read + retrain button / `POST /api/retrain`).
- **Users** are managed from the command line (passwords are prompted, never on the command line):
  `python -m fleetpm.cli add-user alice --role viewer`, `set-password`, `disable-user`, `delete-user`,
  `list-users`, and `auth-log` (every login, failure, lockout and logout). Passwords: 10+ characters, no
  trivially common ones, stored as salted scrypt hashes. Changing a password or removing a user signs
  them out everywhere.
- **Brute force**: 5 failed attempts lock that username+address for 15 minutes; 30 from one address lock the
  address. The lockout state is in memory and resets on restart (the audit log persists).
- **Data ingestion** (`/api/ingest/*`) accepts only the machine key (`X-API-Key`), never a browser session.
- **Hardening**: CSRF header + same-origin check on cookie-authenticated writes, no `/docs` (set
  `FLEET_ENABLE_DOCS=1` to enable), `no-store` caching, CSP, `X-Frame-Options: DENY`, generic login errors,
  equal-cost password checks for unknown usernames.
- **Serve it over HTTPS** (a reverse proxy such as nginx/Caddy) or passwords and cookies cross the network in
  clear text. Behind a proxy set `FLEET_TRUST_PROXY=1` (so the real client address is used for lockouts and
  the cookie gets the `Secure` flag) and make sure the proxy overwrites `X-Forwarded-For`/`-Proto`;
  otherwise set `FLEET_COOKIE_SECURE=1`.

## Limits you should know
- **Simulation is not your fleet.** Synthetic scores come from a generator written for this project, and
  a plain vibration threshold ranks "fails within 250 h" about as well as the model there (AUC 0.994 vs
  0.991). The model's edge is longer horizons (C-index 0.938 vs 0.880), calibrated probabilities, remaining
  life and combining sensors. Expect lower scores on real data and validate on a held-back period of yours.
- **No real haul-truck run-to-failure dataset is public.** The only real-data evidence here is NASA's turbofan
  set, a different machine. Your own failure history is what makes the model accurate.
- **Calibration is estimated from your own failures**, so with few of them it is noisy.
  Top-risk bins are the thinnest.
- **Features are summaries of the last 300 hours** (level, trend, peak). Failure modes that develop faster
  than that, or leave no sensor trace, will be missed.
- **Condition shift.** Training on light duty and testing on heavy duty cost 0.02 C-index in simulation
  and made it more optimistic about risk; retrain after route/duty changes.
- **Security scope.** Single organisation: every signed-in user sees the whole fleet (no per-user or per-site
  data separation). No two-factor login, password-reset email or self-service signup; an administrator uses the
  CLI. Run **one server process**: lockout counters live in memory, so several workers would each keep their own.
  Other API endpoints have no rate limiting beyond login.
- **No timestamps.** Time is operating hours. A unit that stopped reporting still shows its last prediction;
  monitor data freshness yourself.
- The model retrains from the database at start-up (it is not persisted), which takes seconds to a minute.

## Layout
`app.py` API + dashboard | `fleetpm/` engine (`features`, `survival`, `calibration`, `engine`, `store`,
`service`, `simulate`, `datasets`, `cli`) | `static/` dashboard | `schemas/` sensor definitions |
`tests/` | `scripts/` validation | `reports/` last validation run

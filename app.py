"""Ironvane: haul fleet predictive maintenance. API + dashboard.

    python app.py                       # http://127.0.0.1:8765   (API docs at /docs)

Config (environment variables):
    FLEET_DATA_DIR      folder for database + generated keys (default ./data)
    FLEET_DB            SQLite path                     (default <FLEET_DATA_DIR>/fleet.db)
    FLEET_SCHEMA_FILE   JSON describing your sensors    (default: haul-truck vibration/oil temp/load)
    FLEET_API_KEY       machine key for data ingestion  (default: generated into data/api_key.txt)
    FLEET_RETRAIN_HOURS retrain automatically every N hours (default: off)
    FLEET_PORT / FLEET_HOST
    FLEET_SESSION_HOURS  login lifetime in hours        (default 12)
    FLEET_IDLE_MINUTES   sign out after this much inactivity (default 120)
    FLEET_COOKIE_SECURE  1 = always mark the session cookie Secure (use when serving over HTTPS)
    FLEET_TRUST_PROXY    1 = trust X-Forwarded-For / X-Forwarded-Proto from your reverse proxy
    FLEET_ADMIN_PASSWORD password for the first-run `admin` user (default: random, written to a file)
    FLEET_ENABLE_DOCS    1 = serve /docs and /openapi.json (off by default)
    FLEET_PROXY_SECRET   when a front end (Vercel) proxies to this server: every request must carry this value in
                         the X-Fleet-Proxy-Secret header or gets a 403 (except /api/health and /api/ingest/*)
    FLEET_PROXY_SECRET_PREVIOUS  the old value, accepted during a rotation
    FLEET_ALLOWED_ORIGINS  the front end's public address(es), comma separated, e.g. https://fleet.acme.com

Access control
  * Dashboard and read API: sign in at /login (username + password, HttpOnly session cookie), or send
    `X-API-Key` for integrations. Manage users with `python -m fleetpm.cli add-user ...`.
  * Roles: viewer (read) and admin (read + retrain).
  * Data ingestion (POST /api/ingest/*): the machine key only, header `X-API-Key: <key>`.
Serve over HTTPS (reverse proxy) so passwords and cookies are not sent in clear text.
"""
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from fleetpm.auth import AuthStore, LoginLimiter, PolicyError
from fleetpm.features import HAUL, Schema
from fleetpm.service import ModelService
from fleetpm.store import Store

ROOT = Path(__file__).parent
DATA_DIR = Path(os.environ.get("FLEET_DATA_DIR", ROOT / "data"))      # database, keys: mount a volume here in Docker


def load_schema():
    f = os.environ.get("FLEET_SCHEMA_FILE")
    if not f:
        return HAUL
    d = json.loads(Path(f).read_text())
    d["ranges"] = {k: tuple(v) for k, v in d.get("ranges", {}).items()}
    d["max_for"] = tuple(d.get("max_for", ()))
    return Schema(**d)


def load_key():
    if os.environ.get("FLEET_API_KEY"):
        return os.environ["FLEET_API_KEY"]
    p = DATA_DIR / "api_key.txt"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(secrets.token_urlsafe(24))
    return p.read_text().strip()


SCHEMA = load_schema()
STORE = Store(os.environ.get("FLEET_DB", DATA_DIR / "fleet.db"), SCHEMA)
SVC = ModelService(STORE, SCHEMA)
API_KEY = load_key()
AUTH = AuthStore(STORE.path, float(os.environ.get("FLEET_SESSION_HOURS", 12)),
                 float(os.environ.get("FLEET_IDLE_MINUTES", 120)))
LIMITER = LoginLimiter()
COOKIE = "fleet_session"
TRUST_PROXY = os.environ.get("FLEET_TRUST_PROXY") == "1"
DOCS = os.environ.get("FLEET_ENABLE_DOCS") == "1"
# Behind Vercel (or any front end that proxies to us): Vercel adds this secret header to every request it
# forwards; we reject anything without it, so the front end cannot be bypassed.
PROXY_SECRET = os.environ.get("FLEET_PROXY_SECRET", "")
# During a rotation the old value is accepted too, so changing the secret needs no downtime.
PROXY_SECRET_PREVIOUS = os.environ.get("FLEET_PROXY_SECRET_PREVIOUS", "")
# Public origins of the front end(s), e.g. https://fleet.acme.com. Browsers send the page's origin on POSTs,
# and behind a proxy that no longer equals our Host header, so the CSRF check needs this list.
ALLOWED_ORIGINS = {o.strip().rstrip("/").lower() for o in os.environ.get("FLEET_ALLOWED_ORIGINS", "").split(",") if o.strip()}
if (PROXY_SECRET and len(PROXY_SECRET) < 32) or (PROXY_SECRET_PREVIOUS and len(PROXY_SECRET_PREVIOUS) < 32):
    raise SystemExit("FLEET_PROXY_SECRET (and FLEET_PROXY_SECRET_PREVIOUS) must be at least 32 characters (generate with scripts/make_env.py).")
if PROXY_SECRET_PREVIOUS and not PROXY_SECRET:
    raise SystemExit("FLEET_PROXY_SECRET_PREVIOUS is set but FLEET_PROXY_SECRET is not.")
app = FastAPI(title="Ironvane", version="1.0",
              docs_url="/docs" if DOCS else None, redoc_url=None, openapi_url="/openapi.json" if DOCS else None)


# ------------------------------------------------------------------ access control
def _via_proxy(request: Request):
    """True only when the request carries the secret that our front end (Vercel) adds."""
    if not PROXY_SECRET:
        return False
    got = request.headers.get("x-fleet-proxy-secret", "").encode("utf-8", "replace")
    ok = False
    for s in (PROXY_SECRET, PROXY_SECRET_PREVIOUS):         # compare both every time: no early exit to time
        if s:
            ok |= secrets.compare_digest(got, s.encode())
    return ok


def _valid_ip(value):
    import ipaddress
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError:
        return None


def _ip(request: Request):
    """The client address used for lockouts and the audit log. Forwarded-address headers are believed only
    when they come from a party we trust: the front end (proved by the secret), or our own TLS proxy."""
    if _via_proxy(request):
        for h in ("x-real-ip", "x-forwarded-for"):
            ip = _valid_ip(request.headers.get(h, "").split(",")[0])
            if ip:
                return ip
    if TRUST_PROXY and request.headers.get("x-forwarded-for"):
        return _valid_ip(request.headers["x-forwarded-for"].split(",")[0]) or "unknown"
    return request.client.host if request.client else "unknown"


def _is_https(request: Request):
    trusted = TRUST_PROXY or _via_proxy(request)          # our TLS proxy, or the front end proved by the secret
    return request.url.scheme == "https" or (trusted and request.headers.get("x-forwarded-proto") == "https")


def _key_ok(x_api_key: str):
    return bool(x_api_key) and secrets.compare_digest(x_api_key.encode("utf-8", "replace"), API_KEY.encode())


def require_key(x_api_key: str = Header(default="")):
    if not _key_ok(x_api_key):
        raise HTTPException(401, "Missing or invalid X-API-Key header")


def check_csrf(request: Request):
    """State-changing requests authenticated by a cookie must come from our own page: a custom header
    (which a cross-site form cannot set) and, when the browser sends one, a same-host Origin."""
    if request.headers.get("x-requested-with") != "fleet":
        raise HTTPException(403, "Missing X-Requested-With header")
    origin = request.headers.get("origin")
    if origin:
        o = origin.rstrip("/").lower()
        if o not in ALLOWED_ORIGINS and o.split("://", 1)[-1] != request.headers.get("host", "").lower():
            raise HTTPException(403, "Cross-origin request refused")


def principal(request: Request, x_api_key: str = Header(default="")):
    """Who is calling: a signed-in user (session cookie) or an integration holding the machine key."""
    if _key_ok(x_api_key):                      # an explicit credential in the header wins over an ambient cookie
        return dict(username="api-key", role="service", via="key")
    u = AUTH.user_for_token(request.cookies.get(COOKIE))
    if u:
        return dict(**u, via="session")
    raise HTTPException(401, "Not authenticated")


def require_admin(request: Request, p=Depends(principal)):
    if p["via"] == "session":
        check_csrf(request)
        if p["role"] != "admin":
            raise HTTPException(403, "Admin role required")
    return p


class Credentials(BaseModel):
    username: str = Field(..., max_length=64)
    password: str = Field(..., max_length=1024)


@app.post("/api/login")
def login(c: Credentials, request: Request, response: Response):
    check_csrf(request)
    ip = _ip(request)
    wait = LIMITER.retry_after(ip, c.username)
    if wait:
        AUTH.log("locked-out", c.username[:64], ip)
        raise HTTPException(429, f"Too many failed attempts. Try again in {(wait + 59) // 60} minute(s).",
                            headers={"Retry-After": str(wait)})
    user = AUTH.authenticate(c.username, c.password)
    if not user:
        LIMITER.failure(ip, c.username)
        AUTH.log("login-failed", c.username[:64], ip)
        raise HTTPException(401, "Invalid username or password")        # same message for every failure cause
    LIMITER.success(ip, c.username)
    AUTH.revoke(request.cookies.get(COOKIE))                            # never reuse a pre-login session
    token = AUTH.create_session(user["username"])
    response.set_cookie(COOKIE, token, max_age=int(AUTH.session_s), httponly=True, samesite="lax", path="/",
                        secure=_is_https(request) or os.environ.get("FLEET_COOKIE_SECURE") == "1")
    AUTH.log("login", user["username"], ip)
    return user


@app.post("/api/logout")
def logout(request: Request, response: Response):
    check_csrf(request)
    tok = request.cookies.get(COOKIE)
    u = AUTH.user_for_token(tok)
    AUTH.revoke(tok)
    if u:
        AUTH.log("logout", u["username"], _ip(request))
    response.delete_cookie(COOKIE, path="/")
    return dict(ok=True)


@app.get("/api/me")
def me(p=Depends(principal)):
    return dict(username=p["username"], role=p["role"])


DIRECT_OK = ("/api/health", "/api/ingest/")      # reachable without the front end: liveness + machine-key ingestion


@app.middleware("http")
async def proxy_gate(request: Request, call_next):
    """When a front end is configured, refuse direct hits. Ingestion stays reachable on its own address (large
    batches should not go through the front end) and is protected by the machine API key as before."""
    if PROXY_SECRET and not request.url.path.startswith(DIRECT_OK) and not _via_proxy(request):
        return JSONResponse({"detail": "This service is only available through its official address."}, status_code=403)
    return await call_next(request)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    r = await call_next(request)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["X-Frame-Options"] = "DENY"
    r.headers["Referrer-Policy"] = "no-referrer"
    r.headers["Cache-Control"] = "no-store"          # never cache fleet data or authenticated pages
    r.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                            "frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
    if _is_https(request):
        r.headers["Strict-Transport-Security"] = "max-age=31536000"
    return r


# ------------------------------------------------------------------ ingestion (write)
class TelemetryBatch(BaseModel):
    records: list[dict] = Field(..., max_length=50_000,
        description="Rows of {unit_id, truck_id, component, hours, <one key per sensor>}. "
                    "truck_id/component are only required the first time a unit is seen.")


class EventBatch(BaseModel):
    events: list[dict] = Field(..., max_length=10_000,
        description="Rows of {unit_id, kind: failure|replaced|active, hours}.")


@app.post("/api/ingest/telemetry", dependencies=[Depends(require_key)])
def ingest_telemetry(b: TelemetryBatch):
    r = STORE.ingest_telemetry(b.records)
    SVC.mark_dirty()
    return r


@app.post("/api/ingest/events", dependencies=[Depends(require_key)])
def ingest_events(b: EventBatch):
    r = STORE.record_events(b.events)
    SVC.mark_dirty()
    return r


@app.post("/api/retrain", dependencies=[Depends(require_admin)])
def retrain():
    started = SVC.retrain()
    return dict(started=started, message="Retraining in background" if started else "A retrain is already running")


# ------------------------------------------------------------------ read API
@app.get("/api/health")
def health():
    return dict(ok=True)          # liveness only: no fleet data without authentication


@app.get("/api/model", dependencies=[Depends(principal)])
def model():
    return dict(status=SVC.status, data=STORE.stats(),
                schema=dict(sensors=SCHEMA.sensors, labels=SCHEMA.labels, units=SCHEMA.units,
                            horizons=SCHEMA.horizons, default_horizon=SCHEMA.default_horizon))


def horizon_q(h: float | None = Query(None, gt=0, le=SCHEMA.grid_max, allow_inf_nan=False)):
    return h or SCHEMA.default_horizon


def _life_no(uid):
    return int(uid.split("~")[1]) if "~" in uid else 1


@app.get("/api/fleet", dependencies=[Depends(principal)])
def fleet(h: float = Depends(horizon_q)):
    _, units, _, _ = SVC.data()
    if not len(units):
        return []
    pred = SVC.predict_all(h)
    units = units.assign(act=(units.status == "active").astype(int),
                         life=units.unit_id.map(_life_no)).sort_values(["act", "life"])
    cur = units.groupby(["truck_id", "component"]).tail(1)      # latest life of each slot
    out = []
    for r in cur.itertuples():
        d = dict(id=r.unit_id, truck=r.truck_id, component=r.component, status=r.status,
                 failed=r.status != "active", hours=float(r.duration))
        if r.unit_id in pred:
            d["p"], d["rul"] = pred[r.unit_id]
        elif r.status == "active":     # say WHY there is no number instead of a generic 'no model'
            d["note"] = ("no recent data" if SVC.ready and r.component in SVC.engine.models else "no model")
        out.append(d)
    return out


@app.get("/api/unit", dependencies=[Depends(principal)])
def unit(id: str, h: float = Depends(horizon_q)):
    _, units, snap, by_unit = SVC.data()
    if not SVC.ready or id not in snap.index:
        raise HTTPException(404, "No prediction for this unit (not active, or model not trained)")
    eng, comp, row = SVC.engine, snap.loc[id, "component"], snap.loc[[id]]
    p, rul = float(eng.prob_fail(row, comp, h)[0]), float(eng.median_rul(row, comp)[0])
    m = eng.models[comp]
    grid = SCHEMA.grid[SCHEMA.grid <= SCHEMA.grid_max * 0.375]       # curve x-range
    t = np.r_[0.0, grid]
    surv = np.r_[1.0, 1 - eng.cdf(row, comp, grid)[0]]
    vals = row[SCHEMA.features].values[0].astype(float)
    z = m._X(row)[0]                                            # missing sensors estimated from the others
    alld = [dict(name=SCHEMA.label(f), feature=f, effect=float(b * zz), estimated=bool(np.isnan(v)),
                 value=None if np.isnan(v) else float(v))
            for f, b, zz, v in zip(SCHEMA.features, m.b_, z, vals)]
    drivers = sorted(sorted(alld, key=lambda d: -abs(d["effect"]))[:8], key=lambda d: d["effect"])
    # plot the sensors whose features move this unit's life the most (scored over ALL features)
    score = {s: max((abs(d["effect"]) for d in alld if d["feature"].startswith(s + "_")), default=0.0)
             for s in SCHEMA.sensors}
    top = sorted(SCHEMA.sensors, key=score.get, reverse=True)[:3]
    g = by_unit[id]
    g = g[g.hours > g.hours.max() - SCHEMA.tel_span]
    series = [dict(name=SCHEMA.labels.get(s, s), unit=SCHEMA.units.get(s, ""), h=g.hours.tolist(),
                   v=[None if np.isnan(v) else round(float(v), 3) for v in g[s]]) for s in top]
    missing = sorted({s for s in SCHEMA.sensors if np.isnan(row[f"{s}_mean"].values[0])})
    warnings = [f"No recent readings for {SCHEMA.labels.get(s, s)}: its contribution is estimated from "
                "the other sensors, so treat this prediction as less certain." for s in missing]
    return dict(id=id, warnings=warnings, truck=snap.loc[id, "truck_id"], component=comp, p=p, rul=rul,
                age=float(row.age.values[0]), curve=dict(t=t.tolist(), s=np.round(surv, 4).tolist()),
                drivers=drivers, series=series)


@app.get("/api/calibration", dependencies=[Depends(principal)])
def calibration(h: float = Depends(horizon_q)):
    if not SVC.cal:
        return dict(ready=False, state=SVC.status["state"])
    near = min(SVC.cal, key=lambda x: abs(x - h))
    return dict(ready=True, h=near, **SVC.cal[near])


def _signed_in(request: Request):
    return AUTH.user_for_token(request.cookies.get(COOKIE)) is not None


@app.get("/")
def index(request: Request):
    if not _signed_in(request):
        return RedirectResponse("/login", status_code=303)
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/login")
def login_page(request: Request):
    if _signed_in(request):
        return RedirectResponse("/", status_code=303)
    return FileResponse(ROOT / "static" / "login.html")


def bootstrap_admin():
    """First run: create an `admin` user so the dashboard is never reachable without a login."""
    if AUTH.has_users():
        return
    pw = os.environ.get("FLEET_ADMIN_PASSWORD") or secrets.token_urlsafe(14)
    AUTH.add_user("admin", pw, "admin")
    if os.environ.get("FLEET_ADMIN_PASSWORD"):
        print("Created user 'admin' with the password from FLEET_ADMIN_PASSWORD.")
        return
    f = DATA_DIR / "initial_admin_password.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(f"username: admin\npassword: {pw}\n"
                 "Delete this file once you have signed in, and change the password with:\n"
                 "  python -m fleetpm.cli set-password admin\n")
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass
    print(f"Created user 'admin'. Its first-run password is in {f}")


def _auto_retrain(hours):
    while True:
        time.sleep(hours * 3600)
        SVC.retrain()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(line_buffering=True)      # startup notes must reach service logs immediately
    except (AttributeError, ValueError):
        pass
    st = STORE.stats()
    print(f"Ironvane  |  db: {STORE.path}  |  {st['units']} units, {st['readings']:,} readings")
    print(f"API key file: {DATA_DIR / 'api_key.txt'}" if not os.environ.get("FLEET_API_KEY") else "API key from FLEET_API_KEY")
    bootstrap_admin()
    if not any(u["role"] == "admin" and not u["disabled"] for u in AUTH.list_users()):
        print("WARNING: there is no active admin user, so nobody can retrain from the dashboard. "
              "Create one: python -m fleetpm.cli add-user <name> --role admin")
    if st["units"] == 0:
        print("No data yet: `python -m fleetpm.cli seed-synthetic` or POST to /api/ingest/telemetry (see /docs).")
    else:
        SVC.retrain()
    if os.environ.get("FLEET_RETRAIN_HOURS"):
        threading.Thread(target=_auto_retrain, args=(float(os.environ["FLEET_RETRAIN_HOURS"]),), daemon=True).start()
    uvicorn.run(app, host=os.environ.get("FLEET_HOST", "127.0.0.1"), port=int(os.environ.get("FLEET_PORT", 8765)),
                log_level="warning")

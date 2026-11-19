"""Backend behind a front end (Vercel): bypass protection, real client address, cross-origin rules."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from conftest import ADMIN_PW, VIEWER_PW, fresh_app

ROOT = Path(__file__).resolve().parent.parent
SECRET = "proxy-secret-" + "x" * 40
ORIGIN = "https://fleet.acme.com"
CSRF = {"X-Requested-With": "fleet"}
# what Vercel sends on every rewritten request, plus the browser's Origin
VERCEL = {"X-Fleet-Proxy-Secret": SECRET, "X-Real-IP": "203.0.113.7", "X-Forwarded-For": "203.0.113.7",
          "X-Forwarded-Host": "fleet.acme.com", "X-Forwarded-Proto": "https", "Origin": ORIGIN}
KEY = {"X-API-Key": "test-key-123"}


@pytest.fixture()
def px(monkeypatch):
    appmod = fresh_app()
    monkeypatch.setattr(appmod, "PROXY_SECRET", SECRET)
    monkeypatch.setattr(appmod, "ALLOWED_ORIGINS", {ORIGIN})
    return TestClient(appmod.app), appmod


def _login(c, user="admin_t", pw=ADMIN_PW, headers=None):
    return c.post("/api/login", json=dict(username=user, password=pw), headers={**CSRF, **(headers or VERCEL)})


def _req(headers, client=("10.9.9.9", 5555)):
    return Request({"type": "http", "method": "GET", "path": "/", "query_string": b"", "scheme": "http",
                    "server": ("backend", 80), "client": client,
                    "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]})


# ===================================================================== bypass protection
@pytest.mark.parametrize("path", ["/", "/login", "/api/fleet", "/api/model", "/api/me", "/api/calibration"])
def test_direct_access_without_the_secret_is_refused(px, path):
    c, _ = px
    r = c.get(path)
    assert r.status_code == 403 and "official address" in r.json()["detail"]


def test_direct_login_and_retrain_are_refused_even_with_valid_credentials(px):
    c, _ = px
    assert c.post("/api/login", json=dict(username="admin_t", password=ADMIN_PW), headers=CSRF).status_code == 403
    assert c.post("/api/retrain", headers=KEY).status_code == 403          # even the machine key cannot skip the front end here
    assert c.get("/api/fleet", headers=KEY).status_code == 403


def test_refusals_still_carry_the_security_headers(px):
    c, _ = px
    h = c.get("/").headers
    assert h["x-content-type-options"] == "nosniff" and h["cache-control"] == "no-store" and "frame-ancestors 'none'" in h["content-security-policy"]


@pytest.mark.parametrize("secret", ["", "wrong", SECRET[:-1], SECRET + "x", SECRET.upper(), " " + SECRET])
def test_wrong_or_partial_secrets_are_refused(px, secret):
    c, _ = px
    assert c.get("/login", headers={"X-Fleet-Proxy-Secret": secret}).status_code == 403


def test_non_ascii_secret_header_is_a_403_not_a_crash(px):
    c, _ = px
    assert c.get("/login", headers={"X-Fleet-Proxy-Secret": "éÿñ".encode("latin-1")}).status_code == 403


def test_health_and_ingestion_stay_reachable_without_the_front_end(px):
    c, _ = px
    assert c.get("/api/health").json() == {"ok": True}
    body = {"records": [dict(unit_id="U1", truck_id="T1", component="engine", hours=5, vibration_mm_s=2, oil_temp_c=80, engine_load=.5)]}
    assert c.post("/api/ingest/telemetry", json=body, headers=KEY).status_code == 200      # machine key, direct
    assert c.post("/api/ingest/telemetry", json=body).status_code == 401                    # still needs the key
    assert c.post("/api/ingest/events", json={"events": []}, headers={"X-API-Key": "wrong"}).status_code == 401


def test_everything_works_through_the_front_end(px):
    _, appmod = px
    c = TestClient(appmod.app, base_url="https://testserver")           # Secure cookies are only sent back over https
    assert c.get("/login", headers=VERCEL).status_code == 200
    r = _login(c)
    assert r.status_code == 200 and "secure" in r.headers["set-cookie"].lower() and "httponly" in r.headers["set-cookie"].lower()
    assert c.get("/api/me", headers=VERCEL).json()["username"] == "admin_t"
    assert c.get("/", headers=VERCEL).status_code == 200
    assert c.post("/api/retrain", headers={**CSRF, **VERCEL}).status_code == 200


def test_cookie_is_secure_because_the_proven_front_end_says_https(px):
    c, _ = px                                                            # backend itself sees plain http
    r = _login(c)                                                        # VERCEL headers include X-Forwarded-Proto: https
    assert "secure" in r.headers["set-cookie"].lower() and "strict-transport-security" in r.headers
    r2 = _login(c, headers={**VERCEL, "X-Forwarded-Proto": "http"})
    assert "secure" not in r2.headers["set-cookie"].lower()              # front end reported http: do not claim https


def test_a_stolen_cookie_alone_cannot_bypass_the_front_end(px):
    _, appmod = px
    c = TestClient(appmod.app, base_url="https://testserver")
    _login(c)
    cookie = c.cookies.get("fleet_session")
    direct = TestClient(appmod.app)
    direct.cookies.set("fleet_session", cookie)
    assert direct.get("/api/me").status_code == 403                    # valid session, but not via the front end


# ===================================================================== cross-origin (CSRF) behind a proxy
def test_login_needs_an_allowed_origin_when_host_differs(px):
    c, _ = px                                                          # Host is 'testserver'; browser Origin is the public domain
    assert _login(c, headers={**VERCEL, "Origin": ORIGIN}).status_code == 200
    for bad in ("https://evil.example", "http://fleet.acme.com", "https://fleet.acme.com.evil.example",
                "https://FLEET.acme.com.evil.example", "null", "https://acme.com"):
        assert _login(c, headers={**VERCEL, "Origin": bad}).status_code == 403, bad
    assert _login(c, headers={**VERCEL, "Origin": ORIGIN.upper()}).status_code == 200        # origin compare is case-insensitive
    assert _login(c, headers={**VERCEL, "Origin": ORIGIN + "/"}).status_code == 200


def test_missing_allowed_origin_fails_closed_not_open(px, monkeypatch):
    c, appmod = px
    monkeypatch.setattr(appmod, "ALLOWED_ORIGINS", set())              # operator forgot FLEET_ALLOWED_ORIGINS
    assert _login(c).status_code == 403                                 # public Origin != backend Host -> refused
    assert _login(c, headers={**VERCEL, "Origin": "http://testserver"}).status_code == 200   # same-host still fine


def test_csrf_header_still_required_behind_the_proxy(px):
    c, _ = px
    assert c.post("/api/login", json=dict(username="admin_t", password=ADMIN_PW), headers=VERCEL).status_code == 403
    _login(c)
    assert c.post("/api/logout", headers=VERCEL).status_code == 403
    assert c.post("/api/logout", headers={**CSRF, **VERCEL}).status_code == 200


# ===================================================================== the real client address
def test_forwarded_address_is_believed_only_with_the_secret(px):
    _, appmod = px
    assert appmod._ip(_req({"X-Fleet-Proxy-Secret": SECRET, "X-Real-IP": "203.0.113.7"})) == "203.0.113.7"
    assert appmod._ip(_req({"X-Fleet-Proxy-Secret": SECRET, "X-Forwarded-For": "198.51.100.4, 10.0.0.1"})) == "198.51.100.4"
    assert appmod._ip(_req({"X-Real-IP": "203.0.113.7"})) == "10.9.9.9"                              # no secret: ignore it
    assert appmod._ip(_req({"X-Fleet-Proxy-Secret": "nope", "X-Real-IP": "203.0.113.7"})) == "10.9.9.9"


@pytest.mark.parametrize("junk", ["", "not-an-ip", "1.2.3", "203.0.113.7\r\nX-Injected: 1", "a" * 500, "<script>", "999.1.1.1"])
def test_garbage_forwarded_addresses_never_reach_the_audit_log(px, junk):
    _, appmod = px
    ip = appmod._ip(_req({"X-Fleet-Proxy-Secret": SECRET, "X-Real-IP": junk}))
    assert ip == "10.9.9.9"                                            # falls back to the connection's own address


def test_ipv6_clients_are_accepted_and_normalised(px):
    _, appmod = px
    assert appmod._ip(_req({"X-Fleet-Proxy-Secret": SECRET, "X-Real-IP": "2001:DB8::1"})) == "2001:db8::1"


def test_lockout_is_per_real_client_not_per_front_end_address(px):
    """All visitors share the front end's egress address; one attacker must not lock everyone out."""
    c, appmod = px
    attacker = {**VERCEL, "X-Real-IP": "198.51.100.66", "X-Forwarded-For": "198.51.100.66"}
    for _ in range(5):
        assert _login(c, pw="wrong-password-1", headers=attacker).status_code == 401
    assert _login(c, headers=attacker).status_code == 429                                  # attacker is locked out...
    victim = {**VERCEL, "X-Real-IP": "203.0.113.9", "X-Forwarded-For": "203.0.113.9"}
    assert _login(c, headers=victim).status_code == 200                                    # ...the real user is not
    ips = {ip for _, _, ip, ev in appmod.AUTH.recent_log(50) if ev in ("login-failed", "locked-out", "login")}
    assert ips == {"198.51.100.66", "203.0.113.9"}


def test_attacker_cannot_dodge_the_lockout_by_forging_an_address_without_the_secret(px):
    c, _ = px
    for i in range(6):
        r = c.post("/api/login", json=dict(username="admin_t", password="wrong-password-1"),
                   headers={**CSRF, "X-Real-IP": f"10.1.1.{i}", "X-Forwarded-For": f"10.1.1.{i}"})
        assert r.status_code == 403                                    # never even reaches the password check


# ===================================================================== configuration + caching
def test_a_short_proxy_secret_refuses_to_start():
    env = {**os.environ, "FLEET_PROXY_SECRET": "too-short", "FLEET_API_KEY": "k"}
    r = subprocess.run([sys.executable, "-c", "import app"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "at least 32" in (r.stderr + r.stdout)


def test_no_proxy_secret_means_no_gate_and_old_behaviour(monkeypatch):
    appmod = fresh_app()
    monkeypatch.setattr(appmod, "PROXY_SECRET", "")
    c = TestClient(appmod.app)
    assert c.get("/login").status_code == 200
    assert c.post("/api/login", json=dict(username="viewer_t", password=VIEWER_PW), headers=CSRF).status_code == 200


def test_every_response_through_the_proxy_is_uncacheable(px):
    """Vercel's CDN honours upstream Cache-Control on external rewrites; fleet data must never be cached there."""
    _, appmod = px
    c = TestClient(appmod.app, base_url="https://testserver")
    _login(c)
    for path in ("/", "/login", "/api/fleet", "/api/me", "/api/model", "/api/health", "/nope"):
        r = c.get(path, headers=VERCEL)
        assert r.headers["cache-control"] == "no-store", path


# ===================================================================== zero-downtime secret rotation
def test_previous_secret_is_accepted_only_while_configured(px, monkeypatch):
    c, appmod = px
    old = "old-secret-" + "o" * 40
    h_old = {**VERCEL, "X-Fleet-Proxy-Secret": old}
    assert c.get("/login", headers=h_old).status_code == 403                     # not yet known
    monkeypatch.setattr(appmod, "PROXY_SECRET_PREVIOUS", old)
    assert c.get("/login", headers=h_old).status_code == 200                     # rotation window: old still works
    assert c.get("/login", headers=VERCEL).status_code == 200                    # ...and so does the new one
    assert c.get("/login", headers={**VERCEL, "X-Fleet-Proxy-Secret": "x" * 45}).status_code == 403
    monkeypatch.setattr(appmod, "PROXY_SECRET_PREVIOUS", "")
    assert c.get("/login", headers=h_old).status_code == 403                     # window closed: old is dead again


def test_previous_secret_alone_or_too_short_refuses_to_start():
    for env in ({"FLEET_PROXY_SECRET_PREVIOUS": "p" * 40}, {"FLEET_PROXY_SECRET": "s" * 40, "FLEET_PROXY_SECRET_PREVIOUS": "short"}):
        r = subprocess.run([sys.executable, "-c", "import app"], cwd=ROOT, capture_output=True, text=True, timeout=120,
                           env={**os.environ, "FLEET_API_KEY": "k", **env})
        assert r.returncode != 0 and "FLEET_PROXY_SECRET" in (r.stderr + r.stdout), env

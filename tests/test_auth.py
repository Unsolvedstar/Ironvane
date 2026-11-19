"""Login, sessions, roles, throttling and the usual web attacks."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import ADMIN_PW, VIEWER_PW, fresh_app, login
from fleetpm import auth as authmod
from fleetpm.auth import AuthStore, LoginLimiter, PolicyError, hash_password, verify_password

CSRF = {"X-Requested-With": "fleet"}
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def A(tmp_path):
    return AuthStore(tmp_path / "a.db", session_hours=1, idle_minutes=10)


@pytest.fixture()
def web():
    appmod = fresh_app()
    return TestClient(appmod.app), appmod


# ===================================================================== passwords
def test_hash_roundtrip_unique_salts_and_garbage_tolerance():
    h1, h2 = hash_password("s3cret-Passw0rd"), hash_password("s3cret-Passw0rd")
    assert h1 != h2                                                  # per-hash random salt
    assert verify_password("s3cret-Passw0rd", h1) and not verify_password("s3cret-Passw0rd!", h1)
    assert h1.startswith("scrypt$") and "s3cret" not in h1
    for junk in ("", "plain", "scrypt$x$y", "scrypt$1$1$1$zz$zz", None):
        assert verify_password("anything", junk) is False            # malformed hashes never raise or pass


@pytest.mark.parametrize("pw", ["short", "x" * 9, "password123", "aaaaaaaaaaaa", "a" * 300, "", None, 12345678901])
def test_password_policy_rejects(A, pw):
    with pytest.raises(PolicyError):
        A.add_user("alice", pw)


def test_password_may_not_contain_username(A):
    with pytest.raises(PolicyError):
        A.add_user("alice", "my-alice-pass-1")


@pytest.mark.parametrize("name", ["", "ab", "-lead", "has space", "semi;colon", "quote'", "<script>", "x" * 65, "ünï"])
def test_username_rules(A, name):
    with pytest.raises(PolicyError):
        A.add_user(name, "Good-Password-12")


def test_duplicate_usernames_are_case_insensitive(A):
    A.add_user("Alice", "Good-Password-12")
    with pytest.raises(PolicyError):
        A.add_user("alice", "Good-Password-12")


def test_unicode_and_long_passwords_work(A):
    pw = "pässwörd-日本語-🔑-" + "z" * 100
    A.add_user("bob", pw)
    assert A.authenticate("bob", pw)["username"] == "bob"
    assert A.authenticate("bob", pw[:-1]) is None


# ===================================================================== authenticate
def test_authenticate_outcomes(A):
    A.add_user("alice", "Good-Password-12", "admin")
    assert A.authenticate("alice", "Good-Password-12") == dict(username="alice", role="admin")
    assert A.authenticate("ALICE", "Good-Password-12")["role"] == "admin"        # case-insensitive name
    assert A.authenticate("alice", "wrong-password-1") is None
    assert A.authenticate("nobody", "Good-Password-12") is None
    A.set_disabled("alice")
    assert A.authenticate("alice", "Good-Password-12") is None                   # disabled = cannot sign in
    A.set_disabled("alice", False)
    assert A.authenticate("alice", "Good-Password-12") is not None


@pytest.mark.parametrize("u,p", [(None, "x"), ("a", None), (1, 2), ("alice", "x" * 5000), ("alice' OR '1'='1", "x"),
                                 ("alice\x00", "pw"), ("", "")])
def test_authenticate_never_raises_on_hostile_input(A, u, p):
    A.add_user("alice", "Good-Password-12")
    assert A.authenticate(u, p) is None


def test_unknown_user_costs_about_as_much_as_wrong_password(A):
    """Same hashing work either way, so response time does not reveal which usernames exist."""
    A.add_user("alice", "Good-Password-12")

    def t(u):
        t0 = time.perf_counter()
        for _ in range(3):
            A.authenticate(u, "wrong-password-1")
        return time.perf_counter() - t0
    known, unknown = t("alice"), t("nobody")
    assert unknown > 0.5 * known and known > 0.5 * unknown, (known, unknown)


# ===================================================================== sessions
def test_session_lifecycle_and_token_not_stored_in_clear(A):
    A.add_user("alice", "Good-Password-12", "admin")
    tok = A.create_session("alice")
    assert A.user_for_token(tok) == dict(username="alice", role="admin")
    assert tok not in Path(A.path).read_bytes().decode("latin-1")                 # only a hash is stored
    A.revoke(tok)
    assert A.user_for_token(tok) is None
    for bad in (None, "", "x", "a" * 500, 123):
        assert A.user_for_token(bad) is None


def test_session_absolute_and_idle_expiry(A, monkeypatch):
    A.add_user("alice", "Good-Password-12")
    now = [1_000_000.0]
    monkeypatch.setattr(authmod.time, "time", lambda: now[0])
    tok = A.create_session("alice")
    now[0] += 9 * 60
    assert A.user_for_token(tok)                                                   # activity inside idle window...
    now[0] += 9 * 60
    assert A.user_for_token(tok)                                                   # ...keeps sliding it forward
    now[0] += 11 * 60                                                              # then 11 idle minutes
    assert A.user_for_token(tok) is None
    tok2 = A.create_session("alice")
    for _ in range(7):                                                             # stay active past the 1 h cap
        now[0] += 9 * 60
        alive = A.user_for_token(tok2)
    assert alive is None                                                           # absolute lifetime wins


def test_sessions_die_on_password_change_delete_and_disable(A):
    A.add_user("alice", "Good-Password-12")
    t1 = A.create_session("alice"); A.set_password("alice", "Brand-New-Pass-34")
    assert A.user_for_token(t1) is None
    assert A.authenticate("alice", "Good-Password-12") is None and A.authenticate("alice", "Brand-New-Pass-34")
    t2 = A.create_session("alice"); A.set_disabled("alice")
    assert A.user_for_token(t2) is None
    A.set_disabled("alice", False); t3 = A.create_session("alice"); A.delete_user("alice")
    assert A.user_for_token(t3) is None


# ===================================================================== throttling
def test_limiter_locks_pair_then_recovers(monkeypatch):
    now = [0.0]
    L = LoginLimiter(max_pair=3, max_ip=100, window=100, lockout=60, clock=lambda: now[0])
    for _ in range(2):
        L.failure("1.1.1.1", "alice")
    assert L.retry_after("1.1.1.1", "alice") == 0
    L.failure("1.1.1.1", "alice")
    assert 0 < L.retry_after("1.1.1.1", "alice") <= 60
    assert L.retry_after("1.1.1.1", "ALICE") > 0                                   # username case-insensitive
    assert L.retry_after("1.1.1.1", "bob") == 0 and L.retry_after("2.2.2.2", "alice") == 0
    now[0] += 61
    assert L.retry_after("1.1.1.1", "alice") == 0


def test_limiter_ip_wide_lock_and_success_clears_and_window():
    now = [0.0]
    L = LoginLimiter(max_pair=3, max_ip=6, window=100, lockout=60, clock=lambda: now[0])
    for i in range(6):                                                             # spraying many usernames from one ip
        L.failure("9.9.9.9", f"user{i}")
    assert L.retry_after("9.9.9.9", "anyone") > 0
    L2 = LoginLimiter(max_pair=3, window=100, clock=lambda: now[0])
    L2.failure("1.1.1.1", "a"); L2.failure("1.1.1.1", "a"); L2.success("1.1.1.1", "a"); L2.failure("1.1.1.1", "a")
    assert L2.retry_after("1.1.1.1", "a") == 0                                     # success reset the count
    L3 = LoginLimiter(max_pair=3, window=10, clock=lambda: now[0])
    L3.failure("1.1.1.1", "a"); L3.failure("1.1.1.1", "a"); now[0] += 11; L3.failure("1.1.1.1", "a")
    assert L3.retry_after("1.1.1.1", "a") == 0                                     # old failures aged out


# ===================================================================== HTTP: anonymous access
PROTECTED = ["/api/fleet", "/api/model", "/api/calibration", "/api/me", "/api/unit?id=X"]


@pytest.mark.parametrize("path", PROTECTED)
def test_anonymous_cannot_read_anything(web, path):
    c, _ = web
    r = c.get(path)
    assert r.status_code == 401 and "fleet" not in r.text.lower().replace("not authenticated", "")


def test_pages_redirect_and_docs_are_hidden(web):
    c, _ = web
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert c.get("/login").status_code == 200 and "Sign in" in c.get("/login").text
    for p in ("/docs", "/redoc", "/openapi.json"):
        assert c.get(p).status_code == 404
    h = c.get("/api/health")
    assert h.status_code == 200 and h.json() == {"ok": True}                       # liveness only, no counts


def test_dashboard_html_not_served_to_anonymous_even_by_direct_path(web):
    c, _ = web
    for p in ("/static/index.html", "/index.html", "/static/login.html", "/../app.py", "/%2e%2e/app.py"):
        assert c.get(p).status_code == 404


# ===================================================================== HTTP: login / logout
def test_login_success_sets_a_safe_cookie_and_opens_the_dashboard(web):
    c, _ = web
    r = login(c)
    assert r.status_code == 200 and r.json() == dict(username="admin_t", role="admin")
    assert "password" not in r.text.lower() and "hash" not in r.text.lower()
    sc = r.headers["set-cookie"].lower()
    assert "fleet_session=" in sc and "httponly" in sc and "samesite=lax" in sc and "secure" not in sc   # plain http
    assert c.get("/api/me").json()["username"] == "admin_t"
    assert c.get("/").status_code == 200 and "Ironvane" in c.get("/").text
    assert c.get("/login", follow_redirects=False).status_code == 303                    # already in: skip the form


def test_cookie_is_secure_over_https(web):
    _, appmod = web
    c = TestClient(appmod.app, base_url="https://testserver")
    sc = login(c).headers["set-cookie"].lower()
    assert "secure" in sc and "httponly" in sc
    assert "strict-transport-security" in c.get("/api/health").headers


def test_wrong_password_and_unknown_user_are_indistinguishable(web):
    c, _ = web
    a = login(c, "admin_t", "wrong-password-1")
    b = login(c, "no_such_user", "wrong-password-1")
    assert a.status_code == b.status_code == 401 and a.json() == b.json()
    assert "set-cookie" not in a.headers and c.get("/api/me").status_code == 401


@pytest.mark.parametrize("body", [{}, {"username": "a"}, {"username": 1, "password": 2}, {"username": ["x"], "password": "y"},
                                  {"username": "a" * 100, "password": "x"}, {"username": "a", "password": "x" * 5000}])
def test_login_rejects_malformed_bodies(web, body):
    c, _ = web
    assert c.post("/api/login", json=body, headers=CSRF).status_code == 422
    assert c.post("/api/login", content=b"not json", headers={**CSRF, "content-type": "application/json"}).status_code == 422


@pytest.mark.parametrize("user", ["admin_t' OR '1'='1", "admin_t'--", "' OR 1=1 --", 'admin_t"; DROP TABLE users;--'])
def test_sql_injection_in_login_fails_and_changes_nothing(web, user):
    c, appmod = web
    assert login(c, user, "whatever-Pass-1").status_code == 401
    assert len(appmod.AUTH.list_users()) == 2 and login(c).status_code == 200      # table intact, real login works


def test_logout_really_revokes_the_session(web):
    c, _ = web
    login(c)
    stolen = c.cookies.get("fleet_session")
    assert c.post("/api/logout", headers=CSRF).status_code == 200
    assert c.get("/api/me").status_code == 401
    replay = TestClient(web[1].app)
    replay.cookies.set("fleet_session", stolen)
    assert replay.get("/api/fleet").status_code == 401                              # a copied cookie is dead too


def test_new_session_on_every_login_no_fixation(web):
    c, _ = web
    login(c); first = c.cookies.get("fleet_session")
    login(c); second = c.cookies.get("fleet_session")
    assert first != second
    old = TestClient(web[1].app); old.cookies.set("fleet_session", first)
    assert old.get("/api/me").status_code == 401                                    # pre-login session was revoked


def test_forged_cookies_do_not_work(web):
    c, _ = web
    for v in ("", "a", "admin_t", "x" * 43, "x" * 5000, "../../etc/passwd", "' OR 1=1--"):
        k = TestClient(web[1].app); k.cookies.set("fleet_session", v)
        assert k.get("/api/me").status_code == 401


def test_lockout_after_repeated_failures_blocks_even_the_right_password(web):
    c, _ = web
    for _ in range(5):
        assert login(c, "admin_t", "wrong-password-1").status_code == 401
    r = login(c, "admin_t", ADMIN_PW)
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0 and "Too many" in r.json()["detail"]
    assert login(c, "viewer_t", VIEWER_PW).status_code == 200                       # other accounts unaffected
    log = [e for _, _, _, e in web[1].AUTH.recent_log(50)]
    assert "locked-out" in log and log.count("login-failed") == 5


# ===================================================================== HTTP: CSRF
def test_login_logout_retrain_need_the_csrf_header_and_same_origin(web):
    c, _ = web
    assert c.post("/api/login", json=dict(username="admin_t", password=ADMIN_PW)).status_code == 403       # no header
    assert c.post("/api/login", json=dict(username="admin_t", password=ADMIN_PW),
                  headers={**CSRF, "Origin": "https://evil.example"}).status_code == 403                     # cross-site
    assert login(c).status_code == 200
    assert c.post("/api/logout").status_code == 403 and c.get("/api/me").status_code == 200                # still in
    assert c.post("/api/retrain").status_code == 403
    assert c.post("/api/retrain", headers={**CSRF, "Origin": "http://evil.example"}).status_code == 403
    assert c.post("/api/retrain", headers={**CSRF, "Origin": "http://testserver"}).status_code == 200      # own origin ok


# ===================================================================== HTTP: roles and the machine key
def test_viewer_reads_but_cannot_retrain_admin_can(web):
    c, _ = web
    assert login(c, "viewer_t", VIEWER_PW).status_code == 200
    assert c.get("/api/fleet").status_code == 200 and c.get("/api/model").status_code == 200
    assert c.post("/api/retrain", headers=CSRF).status_code == 403
    login(c, "admin_t", ADMIN_PW)
    assert c.post("/api/retrain", headers=CSRF).status_code == 200


def test_machine_key_reads_and_ingests_but_a_session_cannot_ingest(web):
    c, _ = web
    key = {"X-API-Key": "test-key-123"}
    anon = TestClient(web[1].app)
    assert anon.get("/api/fleet", headers=key).status_code == 200                    # integrations can read with the key
    assert anon.get("/api/fleet", headers={"X-API-Key": "wrong"}).status_code == 401
    assert anon.post("/api/retrain", headers=key).status_code == 200                 # key may retrain (no CSRF: not a cookie)
    body = {"records": [dict(unit_id="U1", truck_id="T1", component="engine", hours=5, vibration_mm_s=2, oil_temp_c=80, engine_load=.5)]}
    assert anon.post("/api/ingest/telemetry", json=body, headers=key).status_code == 200
    login(c)                                                                          # ingestion is machine-key only
    assert c.post("/api/ingest/telemetry", json=body, headers=CSRF).status_code == 401


# ===================================================================== HTTP: hardening
def test_security_headers_on_every_kind_of_response(web):
    c, _ = web
    login(c)
    for r in (c.get("/"), c.get("/login"), c.get("/api/fleet"), c.get("/api/health"), c.get("/nope")):
        h = r.headers
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"
        assert h["referrer-policy"] == "no-referrer" and h["cache-control"] == "no-store"
        assert "frame-ancestors 'none'" in h["content-security-policy"] and "default-src 'self'" in h["content-security-policy"]


def test_errors_do_not_leak_internals(web):
    c, _ = web
    login(c)
    for r in (c.get("/api/unit", params=dict(id="zzz")), c.get("/api/fleet", params=dict(h="abc"))):
        assert "Traceback" not in r.text and "sqlite" not in r.text.lower() and str(ROOT) not in r.text


# ===================================================================== bootstrap + CLI
def test_first_run_creates_an_admin_with_a_random_password_in_a_file(tmp_path, monkeypatch):
    appmod = fresh_app()
    appmod.AUTH = AuthStore(tmp_path / "x.db")
    monkeypatch.setattr(appmod, "DATA_DIR", tmp_path / "data")
    monkeypatch.delenv("FLEET_ADMIN_PASSWORD", raising=False)
    appmod.bootstrap_admin()
    f = tmp_path / "data" / "initial_admin_password.txt"
    pw = re.search(r"password: (\S+)", f.read_text()).group(1)
    assert len(pw) >= 16 and appmod.AUTH.authenticate("admin", pw)["role"] == "admin"
    f.unlink(); appmod.bootstrap_admin()                                              # second start: no new admin, no new file
    assert not f.exists() and len(appmod.AUTH.list_users()) == 1


def test_bootstrap_uses_env_password_and_writes_no_file(tmp_path, monkeypatch):
    appmod = fresh_app()
    appmod.AUTH = AuthStore(tmp_path / "y.db")
    monkeypatch.setattr(appmod, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("FLEET_ADMIN_PASSWORD", "From-Env-Password-1")
    appmod.bootstrap_admin()
    assert appmod.AUTH.authenticate("admin", "From-Env-Password-1") and not (tmp_path / "data").exists()


def _cli(tmp_path, *args, pw=None):
    env = {**os.environ, "FLEET_DB": str(tmp_path / "cli.db"), "FLEET_API_KEY": "k", "PYTHONIOENCODING": "utf-8"}
    if pw:
        env["FLEET_NEW_PASSWORD"] = pw
    return subprocess.run([sys.executable, "-m", "fleetpm.cli", *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


def test_cli_user_management_end_to_end(tmp_path):
    assert "Created admin" in _cli(tmp_path, "add-user", "carol", "--role", "admin", pw="Quiet-Harbour-Pass-1").stdout
    bad = _cli(tmp_path, "add-user", "dave", pw="short")
    assert bad.returncode != 0 and "password" in bad.stderr
    assert _cli(tmp_path, "add-user", "carol", pw="Quiet-Harbour-Pass-1").returncode != 0           # duplicate
    out = _cli(tmp_path, "list-users").stdout
    assert "carol" in out and "admin" in out and "Quiet-Harbour" not in out                        # never prints secrets
    assert "changed" in _cli(tmp_path, "set-password", "carol", pw="Brighter-Lantern-Pass-2").stdout
    assert "Done" in _cli(tmp_path, "disable-user", "carol").stdout and "DISABLED" in _cli(tmp_path, "list-users").stdout
    assert "Deleted" in _cli(tmp_path, "delete-user", "carol").stdout


# ===================================================================== front end
def test_dashboard_never_calls_fetch_without_the_auth_wrapper():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    raw = [m.start() for m in re.finditer(r"\bfetch\(", html)]
    allowed = html.count("const r=await fetch(url,") + html.count('await fetch("/api/logout"')
    assert len(raw) == allowed, "every data call must go through api() so a 401 sends the user to /login"
    assert "location.replace(\"/login\")" in html


def test_lockout_message_reports_the_real_wait(web):
    c, _ = web
    for _ in range(5):
        login(c, "admin_t", "wrong-password-1")
    msg = login(c, "admin_t", ADMIN_PW).json()["detail"]
    assert "15 minute" in msg, msg                                   # lock is 900 s; was off by one (16)


def test_dashboard_leaves_quietly_on_401_without_throwing():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert 'throw new Error("signed out")' not in html and "return new Promise(()=>{})" in html

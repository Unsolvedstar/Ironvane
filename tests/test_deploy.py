"""Deployment helpers: per-customer secrets, online backup, schema guard, data directory."""
import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import make_env  # noqa: E402
from fleetpm.auth import AuthStore  # noqa: E402
from fleetpm.cli import backup_database  # noqa: E402
from fleetpm.features import HAUL  # noqa: E402
from fleetpm.store import SCHEMA_VERSION, Store  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = dict(unit_id="U1", truck_id="T1", component="engine", hours=10, vibration_mm_s=2.0, oil_temp_c=80, engine_load=.5)


def _parse(text):
    return dict(l.split("=", 1) for l in text.splitlines() if l and not l.startswith("#"))


# ===================================================================== make_env
def test_generated_env_has_strong_unique_secrets(tmp_path):
    t1, k1, p1, _ = make_env.build_env("acme", "fleet.acme.com")
    t2, k2, p2, _ = make_env.build_env("acme", "fleet.acme.com")
    assert k1 != k2 and p1 != p2 and len(k1) >= 40 and len(p1) >= 20          # never reused between customers
    env = _parse(t1)
    assert env["FLEET_API_KEY"] == k1 and env["FLEET_ADMIN_PASSWORD"] == p1
    assert env["FLEET_CUSTOMER"] == "acme" and env["FLEET_DOMAIN"] == "fleet.acme.com"
    AuthStore(tmp_path / "a.db").add_user("admin", p1, "admin")                # satisfies the app's password policy


@pytest.mark.parametrize("tls,file", [("auto", "./deploy/Caddyfile"), ("internal", "./deploy/Caddyfile.internal"),
                                      ("custom", "./deploy/Caddyfile.custom")])
def test_tls_modes_point_at_real_caddyfiles(tls, file):
    env = _parse(make_env.build_env("acme", "x.example.com", tls)[0])
    assert env["FLEET_CADDYFILE"] == file and (ROOT / file).exists()


@pytest.mark.parametrize("customer", ["", "A", "Acme", "acme corp", "acme\nFLEET_API_KEY=evil", "x" * 60, "-acme", "../x"])
def test_bad_customer_names_rejected(customer):
    with pytest.raises(ValueError):
        make_env.build_env(customer, "x.example.com")


@pytest.mark.parametrize("domain", ["", "https://x.com", "x.com/path", "x.com\nFLEET_API_KEY=evil", "x com", "-x.com",
                                    "x.com:8080", "a" * 300, "x.com;rm -rf /", "$(id).com"])
def test_bad_domains_cannot_inject_into_the_env_file(domain):
    with pytest.raises(ValueError):
        make_env.build_env("acme", domain)


def test_cli_writes_600_file_refuses_overwrite_and_prints_password_once(tmp_path):
    out = tmp_path / ".env"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_env.py"), "--customer", "acme", "--domain",
                        "fleet.acme.com", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0 and out.exists()
    pw = _parse(out.read_text())["FLEET_ADMIN_PASSWORD"]
    assert pw in r.stdout
    if os.name != "nt":
        assert (out.stat().st_mode & 0o777) == 0o600
    again = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_env.py"), "--customer", "acme", "--domain",
                            "fleet.acme.com", "--out", str(out)], capture_output=True, text=True)
    assert again.returncode != 0 and "refusing to overwrite" in again.stderr
    assert _parse(out.read_text())["FLEET_ADMIN_PASSWORD"] == pw                # the original secrets survived


def test_compose_and_dockerfile_hold_the_hardening_we_promise():
    compose = (ROOT / "docker-compose.yml").read_text()
    for needle in ("read_only: true", "cap_drop: [ALL]", "no-new-privileges:true", "expose: [\"8765\"]",
                   "FLEET_API_KEY: ${FLEET_API_KEY:?", "service_healthy"):
        assert needle in compose, needle
    app_block = compose.split("  caddy:")[0]
    assert "ports:" not in app_block, "the app must never publish a port; only caddy does"
    docker = (ROOT / "Dockerfile").read_text()
    assert "USER 10001" in docker and "HEALTHCHECK" in docker and "FLEET_TRUST_PROXY" not in docker
    ignore = (ROOT / ".dockerignore").read_text()
    assert all(x in ignore for x in (".env", "data/", "*.db"))                    # secrets never enter the build context


# ===================================================================== backup / restore
def test_backup_is_a_faithful_restorable_copy(tmp_path):
    st = Store(tmp_path / "live.db", HAUL)
    st.ingest_telemetry([{**R, "hours": h} for h in range(1, 300)])
    st.record_events([dict(unit_id="U1", kind="failure", hours=299)])
    au = AuthStore(tmp_path / "live.db")
    au.add_user("alice", "Quiet-Harbour-Pass-1", "admin")
    msg = backup_database(st.path, tmp_path / "bk" / "b.db")
    assert "Backup written" in msg and not list((tmp_path / "bk").glob("*.partial"))
    restored = Store(tmp_path / "bk" / "b.db", HAUL)
    assert restored.stats() == st.stats()
    assert AuthStore(tmp_path / "bk" / "b.db").authenticate("alice", "Quiet-Harbour-Pass-1")["role"] == "admin"


def test_backup_while_writers_are_active_is_consistent(tmp_path):
    st = Store(tmp_path / "live.db", HAUL)
    stop = threading.Event()

    def writer():
        h = 0
        while not stop.is_set():
            h += 1
            st.ingest_telemetry([{**R, "unit_id": f"W{h % 5}", "hours": h}])
    t = threading.Thread(target=writer); t.start()
    try:
        for i in range(5):
            backup_database(st.path, tmp_path / f"b{i}.db")
    finally:
        stop.set(); t.join()
    for i in range(5):
        c = sqlite3.connect(tmp_path / f"b{i}.db")
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        c.close()


# ===================================================================== schema guard / data dir
def test_database_from_a_newer_release_is_refused(tmp_path):
    p = tmp_path / "f.db"
    Store(p, HAUL)
    c = sqlite3.connect(p); c.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}"); c.commit(); c.close()
    with pytest.raises(RuntimeError, match="newer release"):
        Store(p, HAUL)


def test_new_database_is_stamped_and_reopens(tmp_path):
    p = tmp_path / "f.db"
    Store(p, HAUL); Store(p, HAUL)
    assert sqlite3.connect(p).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_data_dir_env_moves_database_and_keys_together(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("FLEET_DB", "FLEET_API_KEY")}
    env["FLEET_DATA_DIR"] = str(tmp_path / "vol")
    code = "import app; print(app.DATA_DIR); print(app.STORE.path); print((app.DATA_DIR / 'api_key.txt').exists())"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    d, db, key_exists = out.stdout.split("\n")[:3]
    assert out.returncode == 0, out.stderr
    assert Path(d) == tmp_path / "vol" and Path(db) == tmp_path / "vol" / "fleet.db" and key_exists == "True"


# ===================================================================== release package
@pytest.mark.skipif(not (ROOT / "README.md").exists() or not (ROOT / "DEPLOY.md").exists(),
                    reason="needs the full project checkout (the Docker test stage only copies code)")
def test_release_zip_has_deploy_files_executable_scripts_and_no_secrets(tmp_path):
    import zipfile
    out = tmp_path / "r.zip"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "package.py"), str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    z = zipfile.ZipFile(out)
    names = set(z.namelist())
    for need in ("Dockerfile", "docker-compose.yml", ".dockerignore", "DEPLOY.md", "deploy/Caddyfile", "deploy/Caddyfile.internal",
                 "deploy/Caddyfile.custom", "deploy/backup.sh", "deploy/restore.sh", "scripts/make_env.py", "scripts/smoke_test.py",
                 "vercel/README.md", "vercel/public/robots.txt", "app.py"):
        assert f"ironvane/{need}" in names, need
    for n in names:                                           # nothing secret or generated ships
        assert not n.endswith((".db", ".pem", ".key", ".log")) and not n.endswith("/.env") and "api_key" not in n
        assert "initial_admin_password" not in n and "/__pycache__/" not in n and "/backups/" not in n
        assert not n.endswith("vercel/vercel.json"), "vercel.json is generated per customer"
    for sh in ("ironvane/deploy/backup.sh", "ironvane/deploy/restore.sh"):
        assert (z.getinfo(sh).external_attr >> 16) & 0o111, f"{sh} must keep its executable bit"
        assert b"\r\n" not in z.read(sh), f"{sh} must use LF line endings or it will not run on Linux"


@pytest.mark.skipif(subprocess.run(["docker", "compose", "version"], capture_output=True).returncode != 0
                    if __import__("shutil").which("docker") else True, reason="docker compose not available")
def test_compose_file_is_valid_and_fails_fast_without_secrets(tmp_path):
    import shutil
    shutil.copy(ROOT / "docker-compose.yml", tmp_path / "docker-compose.yml")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FLEET_", "COMPOSE_"))}
    bad = subprocess.run(["docker", "compose", "config"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert bad.returncode != 0 and "FLEET_API_KEY" in bad.stderr
    (tmp_path / ".env").write_text("FLEET_API_KEY=abc\nFLEET_CUSTOMER=acme\n")
    ok = subprocess.run(["docker", "compose", "config"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert "published:" in ok.stdout and ok.stdout.count("published:") == 2          # caddy's 80 + 443, nothing for the app


# ===================================================================== Vercel front end
def test_vercel_mode_generates_matching_secrets_and_config():
    t, _, _, secret = make_env.build_env("acme", "api.acme.com", front="vercel", public_origin="https://Fleet.Acme.com/")
    env = _parse(t)
    assert env["FLEET_PROXY_SECRET"] == secret and len(secret) >= 32
    assert env["FLEET_ALLOWED_ORIGINS"] == "https://fleet.acme.com"            # normalised: lower-case, no trailing slash
    assert env["FLEET_DOMAIN"] == "api.acme.com"                                # the backend's own address
    t2 = make_env.build_env("acme", "api.acme.com", front="vercel", public_origin="https://fleet.acme.com")
    assert t2[3] != secret                                                      # fresh secret every time
    assert "FLEET_PROXY_SECRET" not in make_env.build_env("acme", "fleet.acme.com")[0]   # plain mode has no gate


def test_vercel_json_forwards_to_backend_and_never_contains_the_secret():
    import json
    t, _, _, secret = make_env.build_env("acme", "api.acme.com", front="vercel", public_origin="https://fleet.acme.com")
    cfg = make_env.build_vercel_json("api.acme.com")
    text = json.dumps(cfg)
    assert secret not in text and "FLEET_PROXY_SECRET" in text                  # value comes from a Vercel env var
    (route,) = cfg["routes"]
    assert route["src"] == "/(.*)" and route["dest"] == "https://api.acme.com/$1"
    (tr,) = route["transforms"]
    assert tr == {"type": "request.headers", "op": "set", "target": {"key": "x-fleet-proxy-secret"},
                  "args": "$FLEET_PROXY_SECRET", "env": ["FLEET_PROXY_SECRET"]}
    assert cfg["$schema"] == "https://openapi.vercel.sh/vercel.json"
    # the header name Vercel sets is exactly the one the backend checks
    assert 'request.headers.get("x-fleet-proxy-secret"' in (ROOT / "app.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("kwargs", [
    dict(tls="internal", public_origin="https://fleet.acme.com"),               # Vercel cannot trust a private CA
    dict(public_origin=None),                                                   # must say where users will go
    dict(public_origin="http://fleet.acme.com"),                                # https only
    dict(public_origin="https://fleet.acme.com/path"), dict(public_origin="https://fleet.acme.com?x=1"),
    dict(public_origin="https://user:pw@fleet.acme.com"), dict(public_origin="fleet.acme.com"),
    dict(public_origin="https://fleet.acme.com:99999"), dict(public_origin="https://fleet acme.com"),
    dict(public_origin="https://fleet.acme.com\nFLEET_API_KEY=evil"), dict(public_origin=" https://fleet.acme.com"),
    dict(public_origin="https://exa mple.com,https://evil.example"), dict(public_origin="https://*.acme.com"),
])
def test_vercel_mode_rejects_unsafe_or_incomplete_settings(kwargs):
    kw = dict(front="vercel", public_origin="https://fleet.acme.com", tls="auto"); kw.update(kwargs)
    with pytest.raises(ValueError):
        make_env.build_env("acme", "api.acme.com", **kw)


def test_public_origin_without_vercel_is_refused():
    with pytest.raises(ValueError):
        make_env.build_env("acme", "fleet.acme.com", public_origin="https://x.example.com")


def test_vercel_cli_writes_both_files_prints_the_secret_once_and_will_not_overwrite(tmp_path):
    import json
    out, vd = tmp_path / ".env", tmp_path / "vercel"
    cmd = [sys.executable, str(ROOT / "scripts" / "make_env.py"), "--customer", "acme", "--domain", "api.acme.com",
           "--front", "vercel", "--public-origin", "https://fleet.acme.com", "--out", str(out), "--vercel-dir", str(vd)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    secret = _parse(out.read_text())["FLEET_PROXY_SECRET"]
    assert r.stdout.count(secret) == 1                                            # shown once, for the Vercel env var
    assert secret not in (vd / "vercel.json").read_text()
    assert json.loads((vd / "vercel.json").read_text())["routes"][0]["dest"] == "https://api.acme.com/$1"
    out.unlink()                                                                   # .env gone, vercel.json still there
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode != 0 and "refusing to overwrite" in again.stderr
    assert not out.exists()                                                        # and no half-written secrets


def test_checked_in_vercel_project_is_a_safe_shell():
    assert (ROOT / "vercel" / "public" / "robots.txt").exists()
    assert not (ROOT / "vercel" / "vercel.json").exists(), "vercel.json is generated per customer, never committed"
    compose = (ROOT / "docker-compose.yml").read_text()
    assert "FLEET_PROXY_SECRET: ${FLEET_PROXY_SECRET:-}" in compose and "FLEET_ALLOWED_ORIGINS" in compose

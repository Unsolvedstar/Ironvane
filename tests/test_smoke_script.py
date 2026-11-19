"""The operator's smoke test, run for real against a live local backend (so the script itself is trustworthy)."""
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SECRET = "smoke-proxy-secret-" + "z" * 40
ORIGIN = "https://fleet.acme.com"
PW = "Smoke-Test-Pass-12345"
KEY = "smoke-key-abc"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    d = tmp_path_factory.mktemp("smoke")
    port = _free_port()
    env = {**os.environ, "FLEET_PORT": str(port), "FLEET_DATA_DIR": str(d), "FLEET_API_KEY": KEY, "FLEET_ADMIN_PASSWORD": PW,
           "FLEET_PROXY_SECRET": SECRET, "FLEET_ALLOWED_ORIGINS": ORIGIN, "FLEET_TRUST_PROXY": "1"}
    env.pop("FLEET_DB", None)
    p = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(base + "/api/health", timeout=2)
            break
        except Exception:
            time.sleep(0.5)
    else:
        p.kill()
        pytest.fail("backend did not start: " + p.stderr.read().decode()[-500:])
    yield base
    p.kill()


def _run(*args, password=PW):
    env = {**os.environ, "FLEET_SMOKE_PASSWORD": password}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke_test.py"), *args], capture_output=True, text=True, env=env, timeout=180)


def test_smoke_passes_against_a_correctly_configured_backend(backend):
    r = _run("--url", backend, "--simulate-front-end", SECRET, "--origin", ORIGIN, "--backend", backend, "--api-key", KEY)
    out = r.stdout
    # the "direct" client (--backend) sends no secret, so the backend's refusals are exercised in the same run
    assert r.returncode == 0 and "FAIL  " not in out and "23/23 checks passed" in out, out


def test_smoke_catches_a_missing_allowed_origin(backend):
    r = _run("--url", backend, "--simulate-front-end", SECRET, "--origin", "https://forgot-to-configure.example")
    assert r.returncode == 1 and "FAIL  sign-in succeeds" in r.stdout and "FLEET_ALLOWED_ORIGINS" in r.stdout


def test_smoke_catches_a_wrong_proxy_secret(backend):
    r = _run("--url", backend, "--simulate-front-end", "not-the-secret", "--origin", ORIGIN)
    assert r.returncode == 1 and "FAIL" in r.stdout


def test_smoke_reports_a_wrong_password_without_leaking_it(backend):
    r = _run("--url", backend, "--simulate-front-end", SECRET, "--origin", ORIGIN, password="definitely-wrong-pw-1")
    assert r.returncode == 1 and "definitely-wrong-pw-1" not in r.stdout + r.stderr


def test_smoke_reports_an_unreachable_address_clearly():
    r = _run("--url", "http://127.0.0.1:9")
    assert r.returncode != 0 and "Cannot reach" in (r.stdout + r.stderr)

"""The static demo (scripts/build_demo.py) must show exactly what the real API answers, and nothing private."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_demo  # noqa: E402

COMPARE = """
import json, sys
sys.path.insert(0, "scripts")
import build_demo
from pathlib import Path
out = Path(sys.argv[1])
build_demo.build(out, trucks=25)
import app
from fastapi.encoders import jsonable_encoder as enc
read = lambda name: json.loads((out / "data" / name).read_text(encoding="utf-8"))
checked = 0
for h in (50.0, 250.0, 1000.0):
    live = enc(app.fleet(h=h))
    assert read(f"fleet/{h:g}.json") == live
    assert read(f"calibration/{h:g}.json") == enc(app.calibration(h=h))
    for u in [u for u in live if "p" in u][:12]:
        d = read(f"unit/{u['id']}.json")
        p = d.pop("p_by_h")[f"{h:g}"]
        assert dict(d, p=p) == enc(app.unit(id=u["id"], h=h)), (u["id"], h)
        checked += 1
assert checked > 20
assert app.API_KEY not in "".join(f.read_text(encoding="utf-8") for f in out.rglob("*") if f.is_file())
"""


def test_demo_files_match_the_live_api_and_ignore_the_callers_settings(tmp_path):
    other = tmp_path / "customer"                      # a customer's settings in the environment must not be used
    env = dict(os.environ, FLEET_DATA_DIR=str(other), FLEET_DB=str(other / "real.db"), FLEET_API_KEY="customer-key")
    r = subprocess.run([sys.executable, "-c", COMPARE, str(tmp_path / "demo")], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert not other.exists()
    assert (tmp_path / "demo" / "index.html").exists()


def test_demo_page_is_the_real_dashboard_plus_the_banner():
    real = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    page = build_demo.demo_page(real)
    assert "This fleet is simulated" in page and page.index("window.fetch=") < page.index(build_demo.PAGE_SCRIPT)
    assert page.replace(build_demo.BANNER, "<body>").replace(build_demo.SHIM, "") == real.replace("\r\n", "\n")


def test_demo_build_stops_if_the_dashboard_page_changes_shape():
    with pytest.raises(SystemExit, match="static/index.html changed"):
        build_demo.demo_page("<html><body></body></html>")


@pytest.mark.skipif(not (ROOT / "vercel.json").exists(), reason="not shipped in the release zip or image")
def test_vercel_project_serves_the_static_demo_not_the_server():
    cfg = json.loads((ROOT / "vercel.json").read_text())
    assert cfg["framework"] is None and cfg["outputDirectory"] == "dist/demo"
    assert "scripts/build_demo.py" in cfg["buildCommand"]

"""Build dist/demo: a read-only copy of the dashboard on a simulated fleet, as plain static files.

    python scripts/build_demo.py [output folder]

Vercel runs this on every deploy (see vercel.json in the project root). The server itself cannot run on
Vercel (no persistent disk, see DEPLOY.md), but the dashboard only reads. So this seeds a simulated fleet
in a temporary folder, trains the real model, saves what the read API answers, and publishes the real
dashboard page with a small script that answers its /api calls from those files.

It never opens ./data: no customer data, users or keys can end up in the output.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/Unsolvedstar/Ironvane"
PAGE_SCRIPT = "<script>\nconst $=s=>document.querySelector(s);"       # start of the dashboard's own script

SHIM = """<style>
#so{display:none}
.demo{max-width:1700px;margin:0 auto 12px;padding:8px 16px;border-radius:12px;background:var(--card2);color:var(--tx);font-size:13px}
.demo a{color:var(--amber2)}
</style>
<script>
/* Demo only: answer the dashboard's API calls from files saved by scripts/build_demo.py. */
(()=>{
  const real=window.fetch.bind(window);
  const json=(body,status=200)=>new Response(JSON.stringify(body),{status,headers:{"Content-Type":"application/json"}});
  window.fetch=async(url,opts)=>{
    const u=new URL(url,location.href);
    if(u.origin!==location.origin||!u.pathname.startsWith("/api/"))return real(url,opts);
    if(opts?.method&&opts.method!=="GET")return json({detail:"The demo is read-only."},403);
    const h=+u.searchParams.get("h"),name=u.pathname.slice(5);
    if(name==="me")return json({username:"demo",role:"viewer"});
    if(name==="model")return real("/data/model.json");
    if(name==="fleet"||name==="calibration")return real(`/data/${name}/${h}.json`);
    if(name==="unit"){
      const r=await real(`/data/unit/${encodeURIComponent(u.searchParams.get("id"))}.json`);
      if(!r.ok)return r;
      const {p_by_h,...d}=await r.json();
      return json({...d,p:p_by_h[h]});
    }
    return json({detail:"Not found"},404);
  };
})();
</script>
"""
BANNER = ('<body><div class="demo"><b>Demo.</b> This fleet is simulated and the page is read-only. '
          f'Code and setup: <a href="{REPO}">GitHub</a></div>')


def demo_page(html):
    """The real dashboard page + the banner and the script above. Fails loudly if the page changed shape."""
    html = html.replace("\r\n", "\n")
    for marker in ("<body>", PAGE_SCRIPT):
        if html.count(marker) != 1:
            raise SystemExit(f"static/index.html changed: expected exactly one {marker!r}. Update scripts/build_demo.py.")
    return html.replace("<body>", BANNER).replace(PAGE_SCRIPT, SHIM + PAGE_SCRIPT)


def load_app(data_dir):
    """Import the server with every FLEET_* setting replaced, so it can only see the temporary folder."""
    for k in [k for k in os.environ if k.startswith("FLEET_")]:
        del os.environ[k]
    os.environ["FLEET_DATA_DIR"] = str(data_dir)
    sys.path.insert(0, str(ROOT))
    import app
    if Path(app.STORE.path).parent != Path(data_dir):
        raise SystemExit("Refusing to build the demo: the server was already loaded with another database.")
    return app


def build(out, trucks=60, seed=0):
    from fastapi.encoders import jsonable_encoder
    out = Path(out)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        app = load_app(tmp)
        from fleetpm.simulate import simulate_fleet
        app.STORE.load_frames(*simulate_fleet(n_trucks=trucks, seed=seed))
        app.SVC.retrain(wait=True)
        if app.SVC.status["state"] != "ready":
            raise SystemExit(f"Training failed: {app.SVC.status}")

        if out.exists():
            shutil.rmtree(out)

        def save(name, obj):
            f = out / "data" / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(jsonable_encoder(obj), separators=(",", ":"), allow_nan=False), encoding="utf-8")

        save("model.json", app.model())
        p_by_h = {}
        for h in app.SCHEMA.horizons:
            fleet = app.fleet(h=h)
            save(f"fleet/{h:g}.json", fleet)
            save(f"calibration/{h:g}.json", app.calibration(h=h))
            for u in fleet:
                if "p" in u:
                    p_by_h.setdefault(u["id"], {})[f"{h:g}"] = u["p"]
        for uid, ps in p_by_h.items():         # only `p` depends on the planning window; the page picks it
            d = app.unit(id=uid, h=app.SCHEMA.default_horizon)
            del d["p"]
            save(f"unit/{uid}.json", dict(d, p_by_h=ps))
        (out / "index.html").write_text(demo_page((ROOT / "static" / "index.html").read_text(encoding="utf-8")), encoding="utf-8")
    files = [f for f in out.rglob("*") if f.is_file()]
    print(f"{out}: {len(p_by_h)} components, {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else ROOT / "dist" / "demo")

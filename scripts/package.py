"""Build dist/ironvane.zip: code, docs, tests and the validation report. No databases, keys or caches."""
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
include = ["app.py", "run.py", "validate_cmapss.py", "README.md", "DEPLOY.md", "requirements.txt", "requirements-dev.txt",
           "Dockerfile", "docker-compose.yml", ".dockerignore", ".gitattributes", "import/.gitkeep"]
trees = ["fleetpm", "static", "schemas", "tests", "scripts", "reports", "deploy", "vercel"]
skip_parts = {"__pycache__", ".pytest_cache"}
skip_suffix = {".pyc", ".db", ".db-wal", ".db-shm", ".log", ".pem", ".key"}
skip_names = {".env"}
import sys
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "dist" / "ironvane.zip"
out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    def add(path, arc):
        info = zipfile.ZipInfo.from_file(path, arc)
        if path.suffix == ".sh":
            info.external_attr = 0o755 << 16          # keep scripts executable on Linux
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, Path(path).read_bytes())

    for f in include:
        add(root / f, f"ironvane/{f}")
    for t in trees:
        for p in (root / t).rglob("*"):
            if p.is_file() and not (set(p.parts) & skip_parts) and p.suffix not in skip_suffix and p.name not in skip_names:
                add(p, f"ironvane/{p.relative_to(root).as_posix()}")
print(out, f"{out.stat().st_size / 1e3:.0f} kB", len(zipfile.ZipFile(out).namelist()), "files")

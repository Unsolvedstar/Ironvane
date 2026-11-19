import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Isolated DB + key for every test session; set before app.py is imported.
_tmp = tempfile.mkdtemp(prefix="fleettest_")
os.environ["FLEET_DB"] = str(Path(_tmp) / "test.db")
os.environ["FLEET_API_KEY"] = "test-key-123"

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def sim():
    from fleetpm.simulate import simulate_fleet
    return simulate_fleet(n_trucks=40, seed=11)


@pytest.fixture()
def store(tmp_path):
    from fleetpm.features import HAUL
    from fleetpm.store import Store
    return Store(tmp_path / "s.db", HAUL)


def fresh_app():
    """The app module with a brand-new empty database and untrained model service."""
    import app as appmod
    from fleetpm.service import ModelService
    from fleetpm.store import Store
    appmod.STORE = Store(Path(tempfile.mkdtemp(prefix="fleetapp_")) / "t.db", appmod.SCHEMA)
    appmod.SVC = ModelService(appmod.STORE, appmod.SCHEMA)
    from fleetpm.auth import AuthStore, LoginLimiter
    appmod.AUTH = AuthStore(appmod.STORE.path)
    appmod.LIMITER = LoginLimiter()
    appmod.AUTH.add_user("admin_t", ADMIN_PW, "admin")
    appmod.AUTH.add_user("viewer_t", VIEWER_PW, "viewer")
    return appmod


ADMIN_PW, VIEWER_PW = "Correct-Horse-9!", "Another-Pass-77?"


def login(client, user="admin_t", pw=ADMIN_PW):
    """Sign a TestClient in (cookie lands in its jar). Returns the response."""
    return client.post("/api/login", json=dict(username=user, password=pw), headers={"X-Requested-With": "fleet"})

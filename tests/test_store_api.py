"""Ingestion validation, security, API contract, concurrency."""
import threading
import numpy as np
import pytest
from fastapi.testclient import TestClient

R = dict(unit_id="U1", truck_id="T1", component="engine", hours=10, vibration_mm_s=2.0, oil_temp_c=80, engine_load=.5)


# ------------------------------------------------------------------ store
def test_ingest_basic_idempotent_and_overwrite(store):
    assert store.ingest_telemetry([R])["accepted"] == 1
    assert store.ingest_telemetry([R])["accepted"] == 1
    assert store.stats()["readings"] == 1                          # same (unit,hours) -> one row
    store.ingest_telemetry([{**R, "vibration_mm_s": 3.5}])
    tel, _ = store.frames()
    assert tel.vibration_mm_s.iloc[0] == 3.5 and len(tel) == 1


@pytest.mark.parametrize("bad,why", [
    ({**R, "unit_id": ""}, "missing unit_id"),
    ({**R, "hours": -1}, "hours"),
    ({**R, "hours": "abc"}, "hours"),
    ({**R, "hours": float("nan")}, "hours"),
    ({**R, "hours": float("inf")}, "hours"),
    ({"unit_id": "Z", "hours": 5, "vibration_mm_s": 2}, "truck_id"),
    ({**R, "vibration_mm_s": None, "oil_temp_c": "x", "engine_load": None}, "no valid sensor"),
    ({**R, "unit_id": "<script>alert(1)</script>"}, "unit_id"),
    ({**R, "unit_id": "a" * 200}, "unit_id"),
    ({**R, "truck_id": "x'; DROP TABLE units;--"}, "truck_id"),
])
def test_ingest_rejects_bad_rows(store, bad, why):
    r = store.ingest_telemetry([bad])
    assert r["accepted"] == 0 and r["n_rejected"] == 1, r
    assert why in r["rejected"][0]["reason"]
    assert store.stats()["units"] == 0                             # nothing leaked into units either


def test_implausible_values_blanked_not_row_dropped(store):
    r = store.ingest_telemetry([{**R, "vibration_mm_s": 999, "oil_temp_c": -500}])
    assert r["accepted"] == 1 and r["cleaned"] == 2
    tel, _ = store.frames()
    assert np.isnan(tel.vibration_mm_s.iloc[0]) and tel.engine_load.iloc[0] == .5


def test_sql_injection_is_inert(store):
    store.ingest_telemetry([R])
    r = store.record_events([{"unit_id": "U1' OR '1'='1", "kind": "failure", "hours": 5}])
    assert r["recorded"] == 0
    assert store.stats()["units"] == 1


def test_events_semantics_failure_vs_replaced(store):
    store.ingest_telemetry([R, {**R, "unit_id": "U2", "hours": 12}, {**R, "unit_id": "U3", "hours": 14}])
    store.record_events([dict(unit_id="U1", kind="failure", hours=30),
                         dict(unit_id="U2", kind="replaced", hours=40)])
    _, u = store.frames()
    u = u.set_index("unit_id")
    assert (u.loc["U1", "event"], u.loc["U1", "duration"]) == (1, 30)
    assert (u.loc["U2", "event"], u.loc["U2", "duration"]) == (0, 40)      # replaced => censored, never a failure
    assert (u.loc["U3", "event"], u.loc["U3", "retired"]) == (0, 0)        # active: duration = last reading
    assert u.loc["U3", "duration"] == 14
    # un-retire
    store.record_events([dict(unit_id="U1", kind="active")])
    assert store.frames()[1].set_index("unit_id").loc["U1", "event"] == 0


def test_events_reject_unknown_unit_and_kind(store):
    store.ingest_telemetry([R])
    r = store.record_events([dict(unit_id="nope", kind="failure"), dict(unit_id="U1", kind="exploded")])
    assert r["recorded"] == 0 and len(r["errors"]) == 2


def test_empty_store_frames_do_not_crash(store):
    tel, units = store.frames()
    assert len(tel) == 0 and len(units) == 0


def test_schema_rejects_unsafe_column_names():
    from fleetpm.features import Schema
    with pytest.raises(ValueError):
        Schema(sensors=['x"; DROP TABLE units;--'])


def test_concurrent_writers_do_not_corrupt(store):
    def work(k):
        store.ingest_telemetry([{**R, "unit_id": f"U{k}", "hours": h} for h in range(1, 200)])
    ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert store.stats()["readings"] == 8 * 199 and store.stats()["units"] == 8


# ------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def client():
    from conftest import fresh_app
    from conftest import login
    appmod = fresh_app()
    c = TestClient(appmod.app)
    assert login(c).status_code == 200
    return c, appmod


H = {"X-API-Key": "test-key-123"}


def test_writes_require_valid_key(client):
    _, appmod = client
    c = TestClient(appmod.app)                                     # anonymous: no session cookie
    body = {"records": [R]}
    assert c.post("/api/ingest/telemetry", json=body).status_code == 401
    assert c.post("/api/ingest/telemetry", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/api/ingest/telemetry", json=body, headers={"X-API-Key": "éÿñ".encode("latin-1")}).status_code == 401  # non-ascii must not 500
    assert c.post("/api/ingest/events", json={"events": []}).status_code == 401
    assert c.post("/api/retrain").status_code == 401
    assert c.post("/api/ingest/telemetry", json=body, headers=H).status_code == 200


def test_reads_work_on_empty_and_untrained_system(client):
    c, _ = client
    assert c.get("/api/health").json()["ok"] is True
    assert c.get("/api/model").json()["status"]["state"] in ("untrained", "insufficient_data")
    assert isinstance(c.get("/api/fleet").json(), list)
    assert c.get("/api/calibration").json()["ready"] is False
    assert c.get("/api/unit", params=dict(id="U1")).status_code == 404
    assert c.get("/").status_code == 200


def test_retrain_refuses_without_enough_failures(client):
    c, app = client
    assert c.post("/api/retrain", headers=H).json()["started"] in (True, False)
    app.SVC.retrain(wait=True)
    st = c.get("/api/model").json()["status"]
    assert st["state"] == "insufficient_data" and "15" in st["message"]


@pytest.mark.parametrize("h", ["0", "-5", "nan", "inf", "abc", "1e12"])
def test_bad_horizon_is_a_client_error_not_a_crash(client, h):
    c, _ = client
    assert c.get("/api/fleet", params=dict(h=h)).status_code in (400, 422)
    assert c.get("/api/calibration", params=dict(h=h)).status_code in (400, 422)


def test_malformed_json_bodies(client):
    c, _ = client
    for body in ({"records": "nope"}, {"records": [1, 2, 3]}, {}, {"records": [{}] * 3}):
        r = c.post("/api/ingest/telemetry", json=body, headers=H)
        assert r.status_code in (200, 422) and r.status_code != 500
    assert c.post("/api/ingest/telemetry", content=b"{{{", headers={**H, "content-type": "application/json"}).status_code == 422


def test_full_pipeline_through_api(client, sim):
    """Ingest a real simulated fleet through HTTP, train, and get sane predictions back."""
    c, app = client
    tel, units = sim
    tel = tel[tel.truck_id.isin(sorted(tel.truck_id.unique())[:25])]
    units = units[units.truck_id.isin(tel.truck_id.unique())]
    rows = tel.astype(object).where(tel.notna(), None).to_dict("records")   # NaN is not valid JSON
    for i in range(0, len(rows), 20000):
        r = c.post("/api/ingest/telemetry", json={"records": rows[i:i + 20000]}, headers=H).json()
        assert r["n_rejected"] == 0
    ev = [dict(unit_id=u.unit_id, kind={"failed": "failure"}.get(u.status, u.status), hours=u.duration)
          for u in units.itertuples() if u.status != "active"]
    assert c.post("/api/ingest/events", json={"events": ev}, headers=H).json()["recorded"] == len(ev)
    app.SVC.retrain(wait=True)
    st = c.get("/api/model").json()["status"]
    assert st["state"] == "ready", st
    fl = c.get("/api/fleet", params=dict(h=250)).json()
    assert len({(f["truck"], f["component"]) for f in fl}) == len(fl)           # one row per slot
    live = [f for f in fl if f.get("p") is not None]
    assert live and all(0 <= f["p"] <= 1 and f["rul"] > 0 for f in live)
    # monotone in horizon for every unit
    p500 = {f["id"]: f["p"] for f in c.get("/api/fleet", params=dict(h=500)).json() if f.get("p") is not None}
    assert all(p500[f["id"]] >= f["p"] - 1e-9 for f in live)
    u = c.get("/api/unit", params=dict(id=live[0]["id"], h=250)).json()
    assert u["curve"]["s"][0] == 1.0 and all(np.diff(u["curve"]["s"]) <= 1e-9)
    assert len(u["series"]) == 3 and u["drivers"]
    cal = c.get("/api/calibration", params=dict(h=250)).json()
    assert cal["ready"] and cal["cal"]["bins"]


def test_retrain_while_serving_never_returns_errors(client):
    c, app = client
    errs = []
    app.SVC.retrain()

    def hammer():
        for _ in range(25):
            r = c.get("/api/fleet", params=dict(h=250))
            if r.status_code != 200:
                errs.append(r.status_code)
    ts = [threading.Thread(target=hammer) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    app.SVC._tlock.acquire(); app.SVC._tlock.release()            # wait for training to finish
    assert errs == []
    assert c.get("/api/model").json()["status"]["state"] == "ready"

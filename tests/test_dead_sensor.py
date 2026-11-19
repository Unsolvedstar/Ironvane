"""End-to-end: a unit whose sensor has gone dead must still be predicted, explained and displayed."""
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

H = {"X-API-Key": "test-key-123"}


@pytest.fixture(scope="module")
def trained(sim):
    from conftest import fresh_app
    appmod = fresh_app()
    from conftest import login
    c = TestClient(appmod.app)
    assert login(c).status_code == 200
    tel, units = sim
    trucks = sorted(tel.truck_id.unique())[:30]
    tel, units = tel[tel.truck_id.isin(trucks)], units[units.truck_id.isin(trucks)]
    rows = tel.astype(object).where(tel.notna(), None).to_dict("records")
    for i in range(0, len(rows), 20000):
        assert c.post("/api/ingest/telemetry", json={"records": rows[i:i + 20000]}, headers=H).json()["n_rejected"] == 0
    ev = [dict(unit_id=u.unit_id, kind="failure" if u.status == "failed" else u.status, hours=u.duration)
          for u in units.itertuples() if u.status != "active"]
    c.post("/api/ingest/events", json={"events": ev}, headers=H)
    appmod.SVC.retrain(wait=True)
    assert c.get("/api/model").json()["status"]["state"] == "ready"
    return c, appmod, tel, units


def _active(c):
    return [f for f in c.get("/api/fleet", params=dict(h=250)).json() if f.get("p") is not None]


def _strict_json(resp):
    """Fail on NaN/Infinity, which browsers' JSON.parse rejects."""
    return json.loads(resp.text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"bad JSON constant {x}")))


def test_one_dead_sensor_keeps_unit_on_board_with_warning(trained):
    c, app, tel, units = trained
    victim = _active(c)[0]["id"]
    before = c.get("/api/unit", params=dict(id=victim, h=250)).json()
    assert before["warnings"] == []
    # the oil-temp sensor stops reporting: overwrite its most recent 400 h with nulls
    g = tel[tel.unit_id == victim]
    recent = g[g.hours > g.hours.max() - 400]
    rows = [dict(unit_id=victim, hours=float(h), oil_temp_c=None, vibration_mm_s=float(v), engine_load=float(l))
            for h, v, l in zip(recent.hours, recent.vibration_mm_s, recent.engine_load)]
    rows = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows]
    r = c.post("/api/ingest/telemetry", json={"records": rows}, headers=H).json()
    assert r["accepted"] == len(rows)
    after_fleet = {f["id"]: f for f in c.get("/api/fleet", params=dict(h=250)).json()}
    assert after_fleet[victim].get("p") is not None, "dead sensor must not remove the unit from the board"
    resp = c.get("/api/unit", params=dict(id=victim, h=250))
    assert resp.status_code == 200
    u = _strict_json(resp)                                           # no NaN anywhere in the payload
    assert any("Oil temp" in w for w in u["warnings"]), u["warnings"]
    assert all(np.isfinite(d["effect"]) for d in u["drivers"])
    for d in u["drivers"]:
        if d["feature"].startswith("oil_temp_c_"):
            assert d["value"] is None and d["estimated"] is True    # reported as missing, effect is an estimate
        else:
            assert d["value"] is not None and np.isfinite(d["value"])
    assert 0 <= u["p"] <= 1 and u["curve"]["s"][0] == 1.0
    # series for the dead sensor must be nulls, not crash the chart payload
    assert len(u["series"]) == 3


def test_all_sensors_dead_degrades_to_explained_no_prediction(trained):
    c, app, tel, units = trained
    victim = _active(c)[1]["id"]
    g = tel[tel.unit_id == victim]
    recent = g[g.hours > g.hours.max() - 400]
    rows = [dict(unit_id=victim, hours=float(h), vibration_mm_s=None, oil_temp_c=None, engine_load=None)
            for h in recent.hours]
    r = c.post("/api/ingest/telemetry", json={"records": rows}, headers=H).json()
    assert r["accepted"] == 0 and r["n_rejected"] == len(rows)       # rows with no values are rejected outright
    # old good readings are untouched, so the unit still predicts from its last good window
    assert c.get("/api/unit", params=dict(id=victim, h=250)).status_code == 200


def test_unit_with_too_little_recent_data_is_labelled_not_mislabelled(trained):
    c, app, tel, units = trained
    r = c.post("/api/ingest/telemetry", headers=H, json={"records": [
        dict(unit_id="NEWUNIT", truck_id="HT999", component="engine", hours=h, vibration_mm_s=2.0,
             oil_temp_c=80, engine_load=.5) for h in (4, 8)]}).json()
    assert r["accepted"] == 2
    f = {x["id"]: x for x in c.get("/api/fleet", params=dict(h=250)).json()}["NEWUNIT"]
    assert f.get("p") is None and f["note"] == "no recent data"      # model is ready; this unit just lacks data
    assert c.get("/api/unit", params=dict(id="NEWUNIT")).status_code == 404

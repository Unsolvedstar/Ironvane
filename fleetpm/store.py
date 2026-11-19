"""SQLite persistence + validation for fleet telemetry and component life events.

Data model (what a company needs to send):
  telemetry  one row per reading: unit_id, truck_id, component, hours (component age: operating
             hours since this component was installed), and one numeric column per schema sensor.
  events     what happened to a unit: 'failure' (it failed), 'replaced' (pulled preventively -
             treated as censored, NOT a failure), or 'active' (still in service).
A unit is one installed component life (e.g. 'HT001-engine', then 'HT001-engine~2' after a swap).
"""
import math
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import pandas as pd

SAFE_ID = re.compile(r"^[A-Za-z0-9][\w .~#:/\-]{0,63}$")   # ids end up in HTML + logs: no markup/quotes
SCHEMA_VERSION = 1          # bump when a release changes table layouts; see DEPLOY.md (upgrades)
KINDS = {"failure": "failed", "failed": "failed", "replaced": "replaced", "active": "active"}


class Store:
    def __init__(self, path, schema):
        self.path, self.schema = str(path), schema
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        cols = ", ".join(f'"{s}" REAL' for s in schema.sensors)
        with self._c() as c:
            c.executescript(f"""
                CREATE TABLE IF NOT EXISTS units(unit_id TEXT PRIMARY KEY, truck_id TEXT NOT NULL,
                    component TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active', end_hours REAL);
                CREATE TABLE IF NOT EXISTS telemetry(unit_id TEXT NOT NULL, hours REAL NOT NULL, {cols},
                    PRIMARY KEY(unit_id, hours));
            """)
            found = c.execute("PRAGMA user_version").fetchone()[0]
            if found > SCHEMA_VERSION:
                raise RuntimeError(f"{self.path} was written by a newer release (schema {found}, this is "
                                   f"{SCHEMA_VERSION}). Refusing to open it: upgrade the application instead.")
            if found < SCHEMA_VERSION:
                c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _c(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.execute("PRAGMA journal_mode=WAL")
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ---------------------------------------------------------------- ingest
    def ingest_telemetry(self, records):
        """Validate + upsert. Returns dict(accepted, rejected=[{row, reason}], cleaned=n_values_blanked).
        Re-sending the same (unit_id, hours) overwrites it, so uploads are idempotent."""
        sens, rejected, rows, cleaned = self.schema.sensors, [], [], 0
        with self._c() as c:
            known = {r[0] for r in c.execute("SELECT unit_id FROM units")}
            new_units = {}
            for i, r in enumerate(records):
                uid = str(r.get("unit_id", "")).strip()
                hours = _num(r.get("hours"))
                if not uid:
                    rejected.append(dict(row=i, reason="missing unit_id")); continue
                if not SAFE_ID.match(uid):
                    rejected.append(dict(row=i, reason="unit_id has invalid characters or is too long (max 64)")); continue
                if hours is None or hours < 0:
                    rejected.append(dict(row=i, reason="hours must be a number >= 0")); continue
                truck = comp = None
                if uid not in known and uid not in new_units:
                    truck, comp = str(r.get("truck_id") or "").strip(), str(r.get("component") or "").strip()
                    if not truck or not comp:
                        rejected.append(dict(row=i, reason="new unit needs truck_id and component")); continue
                    if not (SAFE_ID.match(truck) and SAFE_ID.match(comp)):
                        rejected.append(dict(row=i, reason="truck_id/component has invalid characters or is too long")); continue
                vals = []
                for s in sens:
                    v = _num(r.get(s))
                    lo, hi = self.schema.ranges.get(s, (-math.inf, math.inf))
                    if v is not None and not lo <= v <= hi:
                        v, cleaned = None, cleaned + 1     # implausible reading: blank it, keep the row
                    vals.append(v)
                if all(v is None for v in vals):
                    rejected.append(dict(row=i, reason="no valid sensor values")); continue
                if truck is not None:
                    new_units[uid] = (truck, comp)         # only registered once the row is accepted
                rows.append((uid, hours, *vals))
            c.executemany("INSERT OR IGNORE INTO units(unit_id, truck_id, component) VALUES (?,?,?)",
                          [(u, t, k) for u, (t, k) in new_units.items()])
            q = ",".join("?" * (2 + len(sens)))
            names = ",".join(['unit_id', 'hours'] + [f'"{s}"' for s in sens])
            c.executemany(f"INSERT OR REPLACE INTO telemetry({names}) VALUES ({q})", rows)
        return dict(accepted=len(rows), rejected=rejected[:50], n_rejected=len(rejected), cleaned=cleaned)

    def record_events(self, events):
        done, errors = 0, []
        with self._c() as c:
            for i, e in enumerate(events):
                kind = KINDS.get(str(e.get("kind", "")).lower())
                uid = str(e.get("unit_id", "")).strip()
                if kind is None:
                    errors.append(dict(row=i, reason="kind must be failure | replaced | active")); continue
                if not c.execute("SELECT 1 FROM units WHERE unit_id=?", (uid,)).fetchone():
                    errors.append(dict(row=i, reason=f"unknown unit_id {uid!r}")); continue
                hrs = _num(e.get("hours"))
                c.execute("UPDATE units SET status=?, end_hours=? WHERE unit_id=?",
                          (kind, None if kind == "active" else hrs, uid))
                done += 1
        return dict(recorded=done, errors=errors)

    # ---------------------------------------------------------------- read
    def frames(self):
        """(telemetry, units) in the engine's schema. Failed units: event=1; replaced: censored."""
        with self._c() as c:
            tel = pd.read_sql("SELECT t.*, u.truck_id, u.component FROM telemetry t "
                              "JOIN units u USING(unit_id)", c)
            units = pd.read_sql("SELECT * FROM units", c)
        for s in self.schema.sensors:                     # an all-NULL column comes back as object
            tel[s] = pd.to_numeric(tel[s], errors="coerce")
        units["end_hours"] = pd.to_numeric(units["end_hours"], errors="coerce")
        if units.empty:
            return tel, units.assign(duration=[], event=[])
        last = tel.groupby("unit_id").hours.max() if len(tel) else pd.Series(dtype=float)
        units["duration"] = units.end_hours.fillna(units.unit_id.map(last))
        units = units.dropna(subset=["duration"])
        units["event"] = (units.status == "failed").astype(int)
        units["retired"] = (units.status != "active").astype(int)
        return tel, units.drop(columns="end_hours")

    def load_frames(self, telemetry, units):
        """Bulk-load DataFrames (seeding / CSV import). `units` needs unit_id, truck_id, component
        and either `status` or `event`; `duration` marks the end hours of finished units."""
        u = units.copy()
        if "status" not in u:
            u["status"] = np.where(u["event"] == 1, "failed", "active")
        u["end_hours"] = np.where(u.status == "active", np.nan, u.get("duration", np.nan))
        cols = ["unit_id", "truck_id", "component", "status", "end_hours"]
        sens = self.schema.sensors
        with self._c() as c:
            c.executemany("INSERT OR REPLACE INTO units VALUES (?,?,?,?,?)",
                          [tuple(None if (isinstance(v, float) and math.isnan(v)) else v for v in row)
                           for row in u[cols].itertuples(index=False)])
            t = telemetry[["unit_id", "hours"] + sens].astype(object).where(telemetry[["unit_id", "hours"] + sens].notna(), None)
            q = ",".join("?" * (2 + len(sens)))
            names = ",".join(['unit_id', 'hours'] + [f'"{s}"' for s in sens])
            c.executemany(f"INSERT OR REPLACE INTO telemetry({names}) VALUES ({q})",
                          t.itertuples(index=False, name=None))

    def stats(self):
        with self._c() as c:
            n_t = c.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
            st = dict(c.execute("SELECT status, COUNT(*) FROM units GROUP BY status").fetchall())
            n_trucks = c.execute("SELECT COUNT(DISTINCT truck_id) FROM units").fetchone()[0]
        return dict(readings=n_t, trucks=n_trucks, units=sum(st.values()), failed=st.get("failed", 0),
                    replaced=st.get("replaced", 0), active=st.get("active", 0))


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None

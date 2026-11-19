"""Data loading commands.

  python -m fleetpm.cli seed-synthetic [--trucks 60] [--seed 0]   realistic synthetic fleet
  python -m fleetpm.cli import-csv --telemetry t.csv --units u.csv  your historical data
  python -m fleetpm.cli import-cmapss data/cmapss_raw               NASA turbofan (real, for demos)
  python -m fleetpm.cli stats

Dashboard users (passwords are prompted for; FLEET_NEW_PASSWORD for scripts):
  python -m fleetpm.cli add-user alice --role viewer|admin
  python -m fleetpm.cli set-password alice | delete-user alice | disable-user alice | enable-user alice
  python -m fleetpm.cli list-users | auth-log -n 50

Backup (safe while running; includes users and audit log):
  python -m fleetpm.cli backup /data/backups/fleet.db

import-csv expects telemetry columns: unit_id, truck_id, component, hours + one column per sensor,
and units columns: unit_id, truck_id, component, duration, and `status` (failed|replaced|active)
or `event` (1 = failed). Use FLEET_DB / FLEET_SCHEMA_FILE (see app.py) to choose db and sensors.
"""
import argparse
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
USER_CMDS = {"add-user", "set-password", "delete-user", "disable-user", "enable-user", "list-users", "auth-log"}


def _ask_password():
    """Prompted (never an argv value, so it stays out of shell history); FLEET_NEW_PASSWORD for scripting."""
    if os.environ.get("FLEET_NEW_PASSWORD"):
        return os.environ["FLEET_NEW_PASSWORD"]
    import getpass
    a, b = getpass.getpass("Password: "), getpass.getpass("Repeat password: ")
    if a != b:
        raise SystemExit("Passwords do not match.")
    return a


def backup_database(src, out):
    """Consistent online copy of the whole database (fleet data, users, sessions, audit log). Safe to run
    while the app is serving: uses SQLite's backup API, not a file copy."""
    import sqlite3
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    s, d = sqlite3.connect(src, timeout=60), sqlite3.connect(tmp)
    try:
        s.backup(d)
    finally:
        d.close(); s.close()
    tmp.replace(out)                       # a half-written backup never carries the final name
    return f"Backup written: {out} ({out.stat().st_size / 1e6:.1f} MB)"


def user_command(a, auth):
    from datetime import datetime
    from fleetpm.auth import PolicyError
    try:
        if a.cmd == "add-user":
            auth.add_user(a.username, _ask_password(), a.role)
            print(f"Created {a.role} {a.username!r}.")
        elif a.cmd == "set-password":
            auth.set_password(a.username, _ask_password())
            print(f"Password changed for {a.username!r}; all of their sessions were signed out.")
        elif a.cmd == "delete-user":
            print("Deleted." if auth.delete_user(a.username) else "No such user.")
        elif a.cmd in ("disable-user", "enable-user"):
            print("Done." if auth.set_disabled(a.username, a.cmd == "disable-user") else "No such user.")
        elif a.cmd == "list-users":
            for r in auth.list_users():
                print(f"{r['username']:<24} {r['role']:<7} {'DISABLED' if r['disabled'] else ''}")
        elif a.cmd == "auth-log":
            for ts, user, ip, ev in auth.recent_log(a.n):
                print(f"{datetime.fromtimestamp(ts):%Y-%m-%d %H:%M:%S}  {ev:<12} {user or '-':<20} {ip or '-'}")
    except PolicyError as e:
        raise SystemExit(f"Error: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed-synthetic"); s.add_argument("--trucks", type=int, default=60); s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("import-csv"); c.add_argument("--telemetry", required=True); c.add_argument("--units", required=True)
    m = sub.add_parser("import-cmapss"); m.add_argument("folder"); m.add_argument("--fd", default="FD001")
    sub.add_parser("stats")
    u = sub.add_parser("add-user"); u.add_argument("username"); u.add_argument("--role", choices=["viewer", "admin"], default="viewer")
    for name in ("set-password", "delete-user", "disable-user", "enable-user"):
        sub.add_parser(name).add_argument("username")
    sub.add_parser("list-users")
    bk = sub.add_parser("backup"); bk.add_argument("out", help="file to write, e.g. /data/backups/fleet-2026-01-01.db")
    lg = sub.add_parser("auth-log"); lg.add_argument("-n", type=int, default=30)
    a = ap.parse_args()

    import app as appmod    # reuses its env-driven schema + store
    store = appmod.STORE
    if a.cmd in USER_CMDS:
        return user_command(a, appmod.AUTH)
    if a.cmd == "backup":
        return print(backup_database(store.path, a.out))
    if a.cmd == "seed-synthetic":
        from fleetpm.simulate import simulate_fleet
        tel, units = simulate_fleet(n_trucks=a.trucks, seed=a.seed)
        store.load_frames(tel, units)
    elif a.cmd == "import-csv":
        store.load_frames(pd.read_csv(a.telemetry), pd.read_csv(a.units))
    elif a.cmd == "import-cmapss":
        from fleetpm.datasets import load_cmapss
        if appmod.SCHEMA.sensors[0] != "s2":
            raise SystemExit("Run with a C-MAPSS schema: FLEET_SCHEMA_FILE=schemas/cmapss.json")
        tel, units, te_tel, te_units, _ = load_cmapss(a.folder, a.fd)
        # training engines ran to failure; the held-out engines are still in service
        store.load_frames(pd.concat([tel, te_tel]), pd.concat([units, te_units]))
    print(store.stats())


if __name__ == "__main__":
    main()

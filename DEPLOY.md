# Ironvane: deploying for a customer (operator runbook)

One stack per customer, on a host you or the customer controls:

```
 users' browsers ──HTTPS──▶  caddy  ──(private docker network)──▶  app  ──▶  volume /data
 customer systems ─HTTPS─▶  (80/443)                         (engine + dashboard)   (database, users,
   (X-API-Key)                                                                        audit log, backups)
```
Only `caddy` publishes ports. The app container has no published port, a read-only filesystem, no Linux
capabilities, and runs as an unprivileged user.

## 1. Host prerequisites
- Linux server, Docker Engine 24+ with the Compose v2 plugin. 2 vCPU / 4 GB RAM is a sensible start.
- A DNS name for the dashboard (e.g. `fleet.customer.com`) and a firewall that allows 80/443 from the users'
  networks only. **Nothing else needs to be open** (no 8765, no database port).
- Disk: the demo fleet (60 trucks, 234k readings) is a 20 MB database. Plan for growth in proportion to
  readings and keep 3x the database size free for backups.
- Reference measurements (Docker 29, one test machine): training took 14 s and peaked at 312 MB for that fleet.
  I have **not** tested fleets beyond that size; if `docker compose ps` shows the app restarting during
  training, raise `FLEET_MEM_LIMIT` in `.env`.

## 2. First deployment
```bash
unzip ironvane.zip && cd ironvane

# one .env per customer, with fresh random secrets (python on the host, or via docker as below)
python3 scripts/make_env.py --customer acme --domain fleet.acme.com            # public domain (Let's Encrypt)
#   --tls internal   private network: Caddy's own CA (browsers warn until its root cert is installed)
#   --tls custom     customer's certificate: copy fullchain.pem + privkey.pem into deploy/certs/ first
# no python on the host?
docker run --rm -v "$PWD":/w -w /w python:3.12-slim python scripts/make_env.py --customer acme --domain fleet.acme.com

docker compose up -d --build
docker compose ps                        # app must show "healthy"
```
`make_env.py` prints the admin login **once**. Then:
1. Open `https://<domain>` and sign in as `admin`.
2. Store the password in the customer's password manager, change it
   (`docker compose exec app python -m fleetpm.cli set-password admin`) and **delete the
   `FLEET_ADMIN_PASSWORD` line from `.env`**. It only matters on the very first start.
3. `chmod 600 .env`. It holds the machine API key. Never commit or email it.

| TLS mode | Needs | Notes |
|---|---|---|
| `auto` | public DNS to this host, 80+443 reachable from the internet | Certificates issue and renew by themselves; keep the `caddy-data` volume or you risk Let's Encrypt rate limits |
| `internal` | nothing public | Install Caddy's root certificate on users' machines: `docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt .` |
| `custom` | the customer's certificate files | Renewal is the customer's job; replace the files and `docker compose restart caddy` |

## Putting Vercel in front (optional)
(The `vercel.json` in the project root is something else: it publishes the public demo, a static page with simulated data.
Customer projects use the `vercel/` folder described here.)

This server cannot run **on** Vercel: Vercel Functions are stateless with no persistent disk (Vercel's own guide says
SQLite is not supported there), and background work such as our model training can be cut off when an instance stops
([Vercel on SQLite](https://vercel.com/guides/is-sqlite-supported-in-vercel)). So Vercel is the **front door** and the
Docker backend stays on a normal host:

```
 browsers ──▶ Vercel (fleet.acme.com) ──proxy + secret header──▶ caddy ──▶ app          customer systems ──X-API-Key──▶ api.acme.com/api/ingest/*
                                         api.acme.com (the backend, publicly trusted certificate)                       (straight to the backend, not through Vercel)
```
Vercel forwards the visitor's address in `x-real-ip` and `x-forwarded-for`, and recommends the origin require a secret
header that Vercel attaches ([Rewrites: restricting your origin to Vercel traffic](https://vercel.com/docs/rewrites)).
We do exactly that: with `FLEET_PROXY_SECRET` set, the backend answers **403 to every request that lacks the secret**
(except `/api/health` and the machine-key `/api/ingest/*`), believes the forwarded client address **only** when the
secret is present (so lockouts are per real visitor, not per Vercel), and accepts the front end's public address
(`FLEET_ALLOWED_ORIGINS`) in its cross-site check.

**Steps**
1. Backend host with DNS for `api.acme.com` and ports 80/443 open (Vercel needs a publicly trusted certificate on the
   origin, so `--tls auto` or `custom`, never `internal`):
   ```bash
   python3 scripts/make_env.py --customer acme --domain api.acme.com --front vercel --public-origin https://fleet.acme.com
   docker compose up -d --build
   ```
   This writes `.env` (with `FLEET_PROXY_SECRET` and `FLEET_ALLOWED_ORIGINS`) and `vercel/vercel.json` (no secret inside),
   and prints the secret once.
2. **Pre-flight the backend before Vercel exists** (it pretends to be the front end):
   ```bash
   FLEET_SMOKE_PASSWORD='<admin password>' python3 scripts/smoke_test.py --url https://api.acme.com --username admin      --simulate-front-end '<FLEET_PROXY_SECRET>' --origin https://fleet.acme.com
   ```
3. **Vercel**: create a project whose *Root Directory* is `vercel/`, Framework "Other", no build command. Add the
   environment variable `FLEET_PROXY_SECRET` with the printed value for **Production only**, add the domain
   `fleet.acme.com`, deploy (`cd vercel && vercel --prod`, or connect the repository).
   Keep preview deployments off or behind Vercel's Deployment Protection: a preview that has the secret is a second
   front door to production data (and would need its own address in `FLEET_ALLOWED_ORIGINS`). Without the secret a
   preview simply gets 403s from the backend, which is the safe failure.
4. **Post-deploy check** (also verifies the backend refuses direct visits):
   ```bash
   FLEET_SMOKE_PASSWORD='<admin password>' python3 scripts/smoke_test.py --url https://fleet.acme.com --username admin      --backend https://api.acme.com --api-key '<FLEET_API_KEY>'
   ```
   Then `docker compose exec app python -m fleetpm.cli auth-log -n 5`: the address shown must be **yours**, not a Vercel
   address. If it is a Vercel address, stop: lockouts would then be shared by all users.
5. Point the customer's systems at **`https://api.acme.com/api/ingest/...`** with their `X-API-Key`, not at Vercel.
6. Optional extra: a Vercel Firewall rate-limit rule on `POST /api/login` (the app's own lockout stays on regardless).

**Rotating the proxy secret with no downtime**: in `.env` set `FLEET_PROXY_SECRET_PREVIOUS=<old>` and
`FLEET_PROXY_SECRET=<new>`, `docker compose up -d`; change the Vercel env var and redeploy; then delete
`FLEET_PROXY_SECRET_PREVIOUS` and `docker compose up -d` again.

**Tell the customer before they agree**: Vercel terminates TLS for the dashboard, so Vercel's infrastructure can see
passwords, session cookies and fleet data in transit, and anyone with access to the Vercel project can read the proxy
secret. If that is not acceptable, use the plain Docker deployment above (it needs no third party).

**Not verified for Vercel specifically** (no Vercel account was available): an actual deployment. What *was* checked:
the generated `vercel.json` validates against Vercel's published schema; the backend's behaviour under the exact headers
Vercel documents (38 tests); the real Docker + Caddy stack passing a simulated Vercel's secret and visitor address
through (23/23 smoke checks, audit log shows the visitor's address). The three things that can only be confirmed on a
real deployment are covered by the post-deploy smoke test: the secret reaching the backend, query strings surviving the
rewrite, and the visitor address arriving in `x-real-ip`.

## 3. Load the customer's data
Rules that decide accuracy are in `README.md` ("Data rules"). The two that matter most: `hours` is
**component age**, and a **preventive replacement is `replaced`, never `failure`**.
- **History from CSV**: put `telemetry.csv` and `units.csv` in `./import/` (mounted read-only), then
  `docker compose exec app python -m fleetpm.cli import-csv --telemetry /import/telemetry.csv --units /import/units.csv`
- **Live feed**: the customer's systems `POST /api/ingest/telemetry` and `/api/ingest/events` with header
  `X-API-Key: <FLEET_API_KEY>` (batches up to 50,000 rows). Re-sending a reading is safe.
- **Other sensors**: add `schemas/<name>.json` (see `schemas/cmapss.json`) and set `FLEET_SCHEMA_FILE=schemas/<name>.json`.
- **Train**: the admin presses *Retrain* in the dashboard, or `docker compose restart app`. It then retrains every
  `FLEET_RETRAIN_HOURS` (24). It needs 15 failures in total and 8 per component type before a component gets a model.
- Check the "Can you trust these %?" panel before telling anyone to act on the percentages.

## 4. Users
```bash
docker compose exec app python -m fleetpm.cli add-user alice --role viewer     # or admin; password is prompted
docker compose exec app python -m fleetpm.cli list-users
docker compose exec app python -m fleetpm.cli disable-user alice               # sign-in blocked, sessions ended
docker compose exec app python -m fleetpm.cli auth-log -n 50                   # who signed in, failures, lockouts
```
Leavers: `disable-user` (or `delete-user`) the same day. Review `auth-log` periodically.

## 5. Day-2 operations
**Backups** (the volume holds everything: readings, users, audit log):
```bash
./deploy/backup.sh                                   # online-safe; writes to the volume and ./backups
# cron: 15 2 * * *  cd /opt/fleet && ./deploy/backup.sh >> backup.log 2>&1
```
Copy `./backups` **off the host, encrypted** (the files contain password hashes and fleet data). Keep 14 days
by default (`KEEP_DAYS`). **Rehearse a restore** before go-live and quarterly after:
```bash
./deploy/restore.sh backups/fleet-2026-01-01-021500.db      # stops app, keeps old db as /data/fleet.db.before-restore
```
**Upgrades**: unzip the new release over the project directory (keep `.env`, `backups/`), set `FLEET_VERSION` in
`.env`, then `docker compose up -d --build`. Data stays in the volume. Take a backup first. **Rollback**: set the
old `FLEET_VERSION` and `up -d`. If the new release changed the database layout, the old release refuses to open it
(on purpose, to avoid silent corruption); in that case restore the pre-upgrade backup.
**Rotate the machine key**: replace `FLEET_API_KEY` in `.env`, `docker compose up -d`, give the new key to the
customer's systems.
**Monitoring**: `docker compose ps` (health), `docker compose logs --tail 100 app caddy`, and an external uptime
check on `https://<domain>/api/health` (returns `{"ok": true}`; it does not prove the model is trained, so also
glance at the status line at the top of the dashboard).
**Host hygiene**: patch the OS, `docker compose pull caddy` periodically, disk encryption on the host, SSH keys only.

## 6. Hand-over or decommission
1. Final `./deploy/backup.sh` and give the customer that file if they are entitled to it.
2. `docker compose down -v` **deletes the data volumes**. Then securely delete `.env`, `./backups` and any copies.
3. Revoke DNS/firewall rules and the customer's API key holders.

## 7. Troubleshooting
| Symptom | Check |
|---|---|
| `required variable FLEET_API_KEY is missing` | no `.env` here: run `scripts/make_env.py` |
| Browser says certificate invalid | `internal` mode: install Caddy's root cert; `auto` mode: DNS not pointing here or 80/443 blocked, see `docker compose logs caddy` |
| Can't sign in, "Too many failed attempts" | 15-minute lockout per username+address; wait, or `docker compose restart app` (the counters are in memory) |
| Everyone appears to come from one address / lockouts hit everyone | something in front of caddy rewrites the client address; the app trusts only caddy |
| Dashboard says "Need at least 15 recorded failures" | not enough failure history yet; load more, or wait for events |
| Some components say "no model" | fewer than 8 failures for that component type; message names them |
| App container keeps restarting | `docker compose logs app`; if killed during training raise `FLEET_MEM_LIMIT` |
| `database ... written by a newer release` | you rolled back across a schema change: restore the pre-upgrade backup |
| Browser works on the backend address but Vercel shows 403 everywhere | `FLEET_PROXY_SECRET` missing/different in the Vercel project, or not redeployed after setting it |
| Sign-in fails only through Vercel (403 "Cross-origin") | `FLEET_ALLOWED_ORIGINS` does not list the exact public address (scheme + host, no path) |
| Admin password lost | `docker compose exec app python -m fleetpm.cli set-password admin` |

## 8. What was verified, and what was not
Verified in this repository (Docker 29.6, Linux engine, Python 3.12 image): the full test suite runs inside the
image (215 tests pass, 2 skip by design); stack start-up and health; HTTPS with HSTS and security headers; the app being unreachable except
through caddy; a forged `X-Forwarded-For` not changing the recorded address or dodging lockout; secure session
cookie through the proxy; non-root user, read-only filesystem, zero capabilities, memory limit; no secrets in the
image or logs; fail-fast without secrets; seeding, training, machine-key ingestion, CSV import; backup and restore
(including a deliberately damaged database); restart persistence; in-place upgrade with rollback tag retained.

**Not verified:** Let's Encrypt issuance (needs public DNS), `--tls custom`, a Linux server host (tested on Docker
Desktop's Linux engine), several customers on one host, fleets larger than the 60-truck demo, high availability.
This is a single-server design: SQLite on one volume, one app process, no automatic failover. Plan restores,
not failovers.

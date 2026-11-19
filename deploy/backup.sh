#!/usr/bin/env bash
# Online backup of the whole database (fleet data, users, audit log). Safe while the app is serving.
#   ./deploy/backup.sh                 # writes into the volume AND to ./backups on the host
#   KEEP_DAYS=30 ./deploy/backup.sh
# Schedule it (cron):  15 2 * * *  cd /opt/fleet && ./deploy/backup.sh >> backup.log 2>&1
# The files hold password hashes and fleet data: store them encrypted and OFF this host.
set -euo pipefail
export MSYS_NO_PATHCONV=1   # Git Bash on Windows would otherwise rewrite /data/... into C:/Program Files/Git/data/...
cd "$(dirname "$0")/.."
KEEP_DAYS="${KEEP_DAYS:-14}"
NAME="fleet-$(date +%Y-%m-%d-%H%M%S).db"

docker compose exec -T app python -m fleetpm.cli backup "/data/backups/$NAME"
mkdir -p backups
docker compose cp "app:/data/backups/$NAME" "backups/$NAME"
chmod 600 "backups/$NAME" 2>/dev/null || true

# retention, inside the volume and on the host
docker compose exec -T app find /data/backups -name 'fleet-*.db' -mtime +"$KEEP_DAYS" -delete
find backups -name 'fleet-*.db' -mtime +"$KEEP_DAYS" -delete 2>/dev/null || true
echo "OK: backups/$NAME"

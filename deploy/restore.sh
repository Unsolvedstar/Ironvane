#!/usr/bin/env bash
# Restore a backup made by backup.sh.  ./deploy/restore.sh backups/fleet-2026-01-01-021500.db
# Stops the app, keeps the current database as /data/fleet.db.before-restore, swaps in the backup, restarts.
set -euo pipefail
export MSYS_NO_PATHCONV=1   # Git Bash on Windows would otherwise rewrite /data/... into C:/Program Files/Git/data/...
cd "$(dirname "$0")/.."
FILE="${1:?usage: restore.sh <backup-file>}"
[ -f "$FILE" ] || { echo "no such file: $FILE" >&2; exit 1; }
ABS="$(cd "$(dirname "$FILE")" && pwd)/$(basename "$FILE")"

docker compose stop app
docker compose run --rm --no-deps -v "$ABS:/restore.db:ro" --entrypoint sh app -c '
  set -e
  [ -f /data/fleet.db ] && cp /data/fleet.db /data/fleet.db.before-restore
  cp /restore.db /data/fleet.db
  rm -f /data/fleet.db-wal /data/fleet.db-shm'
docker compose start app
echo "Restored $FILE. Previous database kept in the volume as /data/fleet.db.before-restore."

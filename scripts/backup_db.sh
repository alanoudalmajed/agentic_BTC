#!/usr/bin/env bash
# Online backup of the trading SQLite DB.
#
# Uses `sqlite3 .backup` (NOT `cp`) so the copy is atomic even if the app is
# writing concurrently — `.backup` takes a read lock for the duration, copies
# pages, and produces a consistent file. That's the only safe way to back up
# a live SQLite DB with WAL mode enabled.
#
# Schedule with launchd or cron, e.g. daily at 03:00:
#   0 3 * * *  /Users/alanoudalmajed/btc_agentic_project/scripts/backup_db.sh
#
# Override DB_PATH / BACKUP_DIR / RETENTION_DAYS via env if you want a
# different setup (e.g. point BACKUP_DIR at an iCloud / Dropbox folder so the
# file is synced off-machine for free).

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DB_PATH="${DB_PATH:-$PROJECT_ROOT/memory/trading.db}"
BACKUP_DIR="${BACKUP_DIR:-$PROJECT_ROOT/memory/backups}"
RETENTION_DAYS="${RETENTION_DAYS:-30}"

if [[ ! -f "$DB_PATH" ]]; then
  echo "ERROR: $DB_PATH not found" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"

stamp="$(date +%Y-%m-%d_%H%M%S)"
out="$BACKUP_DIR/trading-${stamp}.db"

# .backup is the SQLite-recommended way to copy a live DB. It locks for read,
# copies pages, releases — does NOT require the app to stop.
sqlite3 "$DB_PATH" ".backup '$out'"

# Sanity-check the copy: integrity_check should print "ok". Opening a
# WAL-mode DB creates -shm/-wal side-files; we clean them up after so the
# backup folder stays tidy.
result="$(sqlite3 "$out" 'PRAGMA integrity_check;' 2>&1)"
rm -f "${out}-shm" "${out}-wal"
if [[ "$result" != "ok" ]]; then
  echo "ERROR: backup failed integrity check: $result" >&2
  rm -f "$out"
  exit 2
fi

size="$(wc -c < "$out" | tr -d ' ')"
echo "backup ok: $out ($size bytes)"

# Retention: drop backups older than RETENTION_DAYS. -mtime +N matches files
# whose mtime is more than N days old. Use find -delete for safety (no shell
# expansion of filenames).
find "$BACKUP_DIR" -name 'trading-*.db' -type f -mtime "+$RETENTION_DAYS" -delete

# Show what we have on disk now.
ls -lh "$BACKUP_DIR"/trading-*.db 2>/dev/null | tail -10

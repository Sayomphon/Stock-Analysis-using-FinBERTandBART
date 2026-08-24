#!/usr/bin/env bash
# scripts/dev_db.sh — project-local PostgreSQL for V2 development and tests.
#
# Decision D-005: Neon is the primary database; native PostgreSQL (Homebrew)
# is the fallback when the Neon connection strings are absent. Never Docker
# Desktop (ENV-010). The cluster lives in .pgdata/ (gitignored) and listens
# on 127.0.0.1 only, on a non-default port so it cannot collide with a
# system PostgreSQL. Trust auth is acceptable here because the cluster is
# loopback-only, holds no production data, and exists for local tests.
#
# Usage: scripts/dev_db.sh {init|start|stop|status|url}
set -euo pipefail

PG_BIN="${PG_BIN:-/opt/homebrew/opt/postgresql@17/bin}"
PGDATA="$(cd "$(dirname "$0")/.." && pwd)/.pgdata"
PGPORT="${PGPORT:-54329}"
PGHOST=127.0.0.1
PGUSER=eqr
DEV_DB=eqr_v2_dev
TEST_DB=eqr_v2_test

# C locale + UTF8: deterministic sort order for tests, immune to host LANG.
export LC_ALL=C

pg() { "$PG_BIN/$1" "${@:2}"; }

case "${1:-}" in
  init)
    [ -d "$PGDATA" ] && { echo "already initialized: $PGDATA"; exit 0; }
    pg initdb -D "$PGDATA" -U "$PGUSER" -A trust -E UTF8 >/dev/null
    "$0" start
    pg createdb -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" "$DEV_DB"
    pg createdb -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" "$TEST_DB"
    echo "initialized $DEV_DB and $TEST_DB on $PGHOST:$PGPORT"
    ;;
  start)
    pg pg_ctl -D "$PGDATA" -l "$PGDATA/server.log" \
      -o "-p $PGPORT -c listen_addresses=$PGHOST" start
    ;;
  stop)
    pg pg_ctl -D "$PGDATA" stop
    ;;
  status)
    pg pg_ctl -D "$PGDATA" status
    ;;
  url)
    echo "DATABASE_URL_DIRECT=postgresql://$PGUSER@$PGHOST:$PGPORT/$DEV_DB"
    echo "DATABASE_URL_POOLED=postgresql://$PGUSER@$PGHOST:$PGPORT/$DEV_DB"
    echo "DATABASE_URL_TEST=postgresql://$PGUSER@$PGHOST:$PGPORT/$TEST_DB"
    ;;
  *)
    echo "usage: $0 {init|start|stop|status|url}" >&2
    exit 64
    ;;
esac

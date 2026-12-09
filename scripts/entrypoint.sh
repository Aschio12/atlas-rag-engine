#!/bin/sh
# Bring the database up to date, then run the command (by default, the API).
set -e
if [ "${MIGRATE_ON_START:-true}" = "true" ]; then
  alembic upgrade head
fi
exec "$@"

#!/bin/sh
# Back up the database and the uploaded files into ./backups/<time>/. The search index is not
# included: it is rebuilt from the stored text (Re-index on each collection).
set -eu
cd "$(dirname "$0")/.."
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
ENV_FILE="${ENV_FILE:-prod.env}"
OUT="backups/$(date -u +%Y%m%dT%H%M%SZ)"

compose() {
  if [ -f "$ENV_FILE" ]; then
    docker compose -f "$COMPOSE_FILE" --env-file "$ENV_FILE" "$@"
  else
    docker compose -f "$COMPOSE_FILE" "$@"
  fi
}

umask 077
mkdir -p "$OUT"
compose exec -T postgres pg_dump -U atlas -Fc atlas > "$OUT/database.dump"
compose exec -T api tar -C /data -czf - . > "$OUT/files.tar.gz"
echo "Backup written to $OUT"

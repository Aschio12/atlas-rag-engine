# Deploy on a server

One server with Docker, two DNS names pointing at it, and ports 80 and 443 open. With a hosted
model, 2 vCPUs and 4 GB of memory is a sensible start (not load tested at that size).

```bash
git clone https://github.com/Aschio12/atlas-rag-engine
cd atlas-rag-engine
cp deploy/prod.env.example prod.env      # fill it in; secrets: openssl rand -hex 32
docker compose -f docker-compose.prod.yml --env-file prod.env up -d
```

Caddy gets the certificates. The database and Qdrant are not reachable from outside. The engine
applies database migrations when it starts.

## The first account

Sign-up is closed in `prod.env.example`. Either load the sample data, which makes the accounts
([A public demo](hosted-demo.md)), or open it once:

1. Set `REGISTRATION_OPEN=true` and `WORKSPACE_CREATION_OPEN=true`, run `up -d` again.
2. Register in Studio and create your workspace.
3. Set both back to `false` and run `up -d` again.

## Upgrade

```bash
scripts/backup.sh
git pull                 # the compose file names the version to run
docker compose -f docker-compose.prod.yml --env-file prod.env up -d
```

## Back up and restore

`scripts/backup.sh` writes the database and the uploaded files to `backups/<time>/`. Copy that off
the server. To restore into a running stack:

```bash
dc="docker compose -f docker-compose.prod.yml --env-file prod.env"
$dc exec -T postgres pg_restore -U atlas -d atlas --clean --if-exists < database.dump
$dc exec -T api tar -C /data -xzf - < files.tar.gz
```

The search index is not in the backup. On a new server, re-index each collection
(`POST /v1/workspaces/{ws}/collections/{id}/reindex`) to rebuild it from the stored text.

## Not covered

There is no Helm chart: this is a single-server setup. Rate limits are counted per engine process,
and uploads are stored on that server's disk, so running several engines needs shared storage first.

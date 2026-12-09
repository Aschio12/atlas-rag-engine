.PHONY: up demo-fake down logs ps infra seed backup test lint fmt migrate

up:
	docker compose up --build -d
demo-fake:
	docker compose -f docker-compose.yml -f docker-compose.fake.yml up --build -d
down:
	docker compose down
logs:
	docker compose logs -f api
ps:
	docker compose ps
# Start only the data services (lowest RAM): run the API on the host with uvicorn.
infra:
	docker compose up -d postgres qdrant
migrate:
	alembic upgrade head
seed:
	atlas demo seed
backup:
	scripts/backup.sh
test:
	pytest
lint:
	ruff check . && ruff format --check .
fmt:
	ruff check --fix . && ruff format .

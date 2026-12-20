-- Runs once, when the Postgres data volume is first initialised
-- (docker-entrypoint-initdb.d). POSTGRES_DB (default "driftwise") already
-- exists at this point and holds the Driftwise application schema; MLflow gets
-- its own database so the two schemas and their migrations never collide.
--
-- Changing this file has no effect on an existing volume. To add the database
-- to an existing deployment run:
--   docker compose exec postgres psql -U driftwise -c 'CREATE DATABASE mlflow'
CREATE DATABASE mlflow;

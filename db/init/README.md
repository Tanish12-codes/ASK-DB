# db/init

Scripts here are mounted into the Postgres container at `/docker-entrypoint-initdb.d`
and run **once**, on the first start with an empty data volume.
To re-run them: `docker compose down -v && docker compose up -d` (this deletes all data).

`01_roles_and_dbs.sh` creates the `askdb_admin` (loader) and `askdb_ro` (agent,
SELECT-only, `statement_timeout`, `default_transaction_read_only`) roles and the
`olist` and `bird` databases. BIRD databases get one schema each. Default privileges give the read-only role
USAGE on every schema and SELECT on every table that `askdb_admin` creates later,
so loader scripts must create objects as `askdb_admin`.

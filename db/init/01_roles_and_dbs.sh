#!/bin/sh
# First-start init for AskDB (run by the postgres image's entrypoint as superuser).
#
# Creates:
#   askdb_admin  - owns the databases; used by scripts/ to create tables and load data.
#   askdb_ro     - what the agent connects as. SELECT only, plus a default
#                  statement_timeout so a runaway query is killed by Postgres itself.
#   olist        - database for the Olist e-commerce data (public schema).
#   bird         - database for BIRD dev databases (one schema per BIRD db).
#
# The read-only role is the FIRST line of defence; askdb/guard.py is the second.
set -eu

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
  -v admin="$ASKDB_ADMIN_USER" -v admin_pw="$ASKDB_ADMIN_PASSWORD" \
  -v ro="$ASKDB_RO_USER" -v ro_pw="$ASKDB_RO_PASSWORD" \
  -v ro_timeout="$ASKDB_RO_STATEMENT_TIMEOUT" <<'SQL'
CREATE ROLE :"admin" LOGIN PASSWORD :'admin_pw';
CREATE ROLE :"ro" LOGIN PASSWORD :'ro_pw'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS
  CONNECTION LIMIT 20;

-- Role-level defaults, applied on every login of the read-only user.
ALTER ROLE :"ro" SET statement_timeout = :'ro_timeout';
ALTER ROLE :"ro" SET idle_in_transaction_session_timeout = '60s';
ALTER ROLE :"ro" SET default_transaction_read_only = on;  -- writes fail even if a grant slips
ALTER ROLE :"ro" SET work_mem = '16MB';                    -- caps memory per sort/hash
ALTER ROLE :"ro" SET temp_file_limit = '256MB';

CREATE DATABASE olist OWNER :"admin";
CREATE DATABASE bird  OWNER :"admin";

-- Nobody but owners connects by default; then let ro connect explicitly.
REVOKE ALL ON DATABASE olist, bird FROM PUBLIC;
-- The built-in postgres db accepts any login by default; close it too.
REVOKE CONNECT, TEMPORARY ON DATABASE postgres FROM PUBLIC;
GRANT CONNECT ON DATABASE olist, bird TO :"ro";
SQL

# Per-database grants. Must be run inside each database.
for db in olist bird; do
  psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$db" \
    -v admin="$ASKDB_ADMIN_USER" -v ro="$ASKDB_RO_USER" <<'SQL'
-- Lock down the public schema: only the admin may create objects in it.
REVOKE ALL ON SCHEMA public FROM PUBLIC;
ALTER SCHEMA public OWNER TO :"admin";
GRANT USAGE ON SCHEMA public TO :"ro";

-- Functions are executable by PUBLIC by default; ro gets no extras beyond that.
-- Schemas and tables the admin creates LATER (any schema) become readable by ro automatically.
ALTER DEFAULT PRIVILEGES FOR ROLE :"admin" GRANT USAGE ON SCHEMAS TO :"ro";
ALTER DEFAULT PRIVILEGES FOR ROLE :"admin" GRANT SELECT ON TABLES TO :"ro";
ALTER DEFAULT PRIVILEGES FOR ROLE :"admin" GRANT SELECT ON SEQUENCES TO :"ro";
SQL
done

echo "AskDB init done: roles $ASKDB_ADMIN_USER, $ASKDB_RO_USER; databases olist, bird."

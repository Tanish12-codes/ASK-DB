-- Read-only role for a HOSTED Postgres demo database (Neon, Supabase, RDS, ...).
-- The same rules as db/init/01_roles_and_dbs.sh, for providers where you get one
-- database and an owner account instead of a container superuser.
--
-- Run once, connected to the demo database as its owner (the account the provider gave you):
--   psql "$OWNER_URL" -v ro=askdb_ro -v ro_pw='<strong password>' -v ro_timeout=15s -f db/hosted/setup.sql
-- Then load the data AS THE OWNER:
--   python scripts/load_olist.py --database-url "$OWNER_URL"
-- and give the app only the read-only URL (Space secret DATABASE_URL).
\set ON_ERROR_STOP on

CREATE ROLE :"ro" LOGIN PASSWORD :'ro_pw'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION CONNECTION LIMIT 10;

ALTER ROLE :"ro" SET statement_timeout = :'ro_timeout';
ALTER ROLE :"ro" SET idle_in_transaction_session_timeout = '60s';
ALTER ROLE :"ro" SET default_transaction_read_only = on;
ALTER ROLE :"ro" SET work_mem = '16MB';
-- temp_file_limit (set in the Docker init) needs a superuser, which hosted owners are not;
-- statement_timeout and work_mem bound temp usage instead.

-- Only the owner may create objects; the read-only role may read.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE TEMPORARY ON DATABASE :"DBNAME" FROM PUBLIC;
GRANT CONNECT ON DATABASE :"DBNAME" TO :"ro";
GRANT USAGE ON SCHEMA public TO :"ro";
GRANT SELECT ON ALL TABLES IN SCHEMA public TO :"ro";
-- Tables the owner (re)creates later, e.g. on a re-run of load_olist.py, stay readable.
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO :"ro";

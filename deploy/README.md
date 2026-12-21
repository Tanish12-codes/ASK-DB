# Deploying the demo to Hugging Face Spaces

The public demo is two parts:

1. **A hosted Postgres database** holding the Olist data. The app connects to it ONLY as a
   read-only user.
2. **A Hugging Face Space** (Docker SDK) that runs the Streamlit app from this repo's `Dockerfile`.
   Hugging Face retired its built-in Streamlit SDK, so Streamlit apps now run as Docker Spaces on port 8501.

No secret is ever committed. API keys and the database URL live only in the Space's
**Secrets** settings, which reach the container as environment variables.

These steps are done by hand, once.

---

## 1. Provision the hosted database

Any managed Postgres 14+ works (for example Neon, Supabase or AWS RDS). The full Olist load uses
**about 244 MB** (measured), 104 MB of which is the `geolocation` table. Check that this fits your
plan's storage.

1. Create a project/database on the provider. Note the **owner connection string** it gives you
   (call it `OWNER_URL`). Keep it private: it can write.
2. Create the read-only user. Pick a strong password and keep it out of git:
   ```powershell
   psql $env:OWNER_URL -v ro=askdb_ro -v ro_pw='<strong password>' -v ro_timeout=15s -f db/hosted/setup.sql
   ```
   `db/hosted/setup.sql` gives `askdb_ro` CONNECT + SELECT only. It also sets a 15 s statement timeout,
   read-only transactions and a memory cap, and blocks creating tables and temporary tables. Tables
   loaded later stay readable through default privileges.
3. Load the data **as the owner** (CSVs in `data/olist/`, see `scripts/load_olist.py`):
   ```powershell
   python scripts/load_olist.py --database-url $env:OWNER_URL
   ```
4. Build the read-only URL, for example
   `postgresql://askdb_ro:<password>@<host>/<db>?sslmode=require`. This is the only URL the app gets.
5. Optional check that writes fail:
   ```powershell
   python evals/safety_tests.py --db --database-url "<read-only URL>"
   ```

## 2. Create the Space

1. On huggingface.co: **New Space**, choose SDK **Docker** (blank template), then visibility public.
2. Clone it next to this repo (use a Hugging Face access token with write access when git asks):
   ```powershell
   git clone https://huggingface.co/spaces/<your-username>/askdb ../askdb-space
   ```
3. Copy in the deployable files. The script copies only git-tracked files and turns
   `deploy/hf-space/README.md` into the Space's README (its header sets `sdk: docker`, `app_port: 8501`):
   ```powershell
   python scripts/prepare_hf_space.py --out ../askdb-space
   ```

## 3. Set the Space secrets

Space → **Settings → Variables and secrets**. Use **Secrets** for anything sensitive:

| Name | Kind | Value |
|---|---|---|
| `DATABASE_URL` | Secret | the **read-only** URL from step 1.4 (never the owner URL) |
| `GEMINI_API_KEY` | Secret | your Gemini key (or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` for those providers) |
| `LLM_PROVIDER` | Variable | `gemini` (or `openai` / `claude`) |
| `LLM_MODEL` | Variable | optional; empty means the provider default |
| `LLM_PRICE_INPUT_USD_PER_MTOK`, `LLM_PRICE_OUTPUT_USD_PER_MTOK`, `USD_TO_INR` | Variable | from the provider's pricing page; otherwise ₹ shows as unknown |
| `MAX_RETRIES`, `ROW_LIMIT`, `STATEMENT_TIMEOUT_MS`, `APPROVAL_ROW_ESTIMATE`, `APPROVAL_COST_THRESHOLD` | Variable | optional; defaults as in `.env.example` |

A public demo spends the API key on every visitor's question. Set a spending limit or quota on
the key with the provider.

## 4. Deploy

```powershell
cd ../askdb-space
git add -A
git commit -m "Deploy AskDB"
git push
```
The Space builds the image and starts it. Build logs are on the Space page. To redeploy after
changes, re-run `prepare_hf_space.py` and push again.

## Run the same image locally

```powershell
docker build -t askdb-app .
docker run --rm -p 8501:8501 --env-file .env askdb-app
```
Then open http://localhost:8501. If the database runs in this repo's Docker Compose stack, use
`host.docker.internal` instead of `localhost` in `DATABASE_URL`.

## Notes

- The container runs as user 1000 (as Spaces require), with traces in `/tmp/traces`. Spaces have
  no persistent disk by default, so traces are lost on restart.
- `.dockerignore` keeps `.env`, `data/`, tests, evals and scripts out of the image.
- Free Spaces sleep when idle; the first request after that takes a while to wake it.

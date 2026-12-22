# Evals

## BIRD execution accuracy

1. Download the BIRD **dev** set from https://bird-bench.github.io/ (CC BY-SA 4.0) and unzip it
   so `data/bird/dev/dev.json` and `data/bird/dev/dev_databases/<db_id>/<db_id>.sqlite` exist.
   `data/` is gitignored.
2. Pick the fixed 100-question subset (stratified by difficulty, seed 42):
   `python scripts/select_bird_subset.py` → `evals/bird/subset.json`
3. Load the subset's databases into Postgres, one schema per database (lowercased names):
   `python scripts/load_bird.py`
4. Check the harness itself (gold SQL translated to Postgres, no LLM). This should be at or near 100%:
   `python evals/run_bird.py --agent oracle`
5. Run the agent:
   `python evals/run_bird.py --models gemini: --modes single,self --repeats 3`
   Name the model explicitly (for example `gemini:gemini-3.5-flash-lite`): providers may redirect older names.
   Every question is saved as it finishes. If the provider's quota runs out, the run stops and prints the
   `--resume evals/results/raw/bird_<timestamp>.jsonl` option that continues it later.
   Set `LLM_PRICE_*` and `USD_TO_INR` for the model in `.env`, or ₹ shows as n/a.

Results go to `evals/results/bird_<timestamp>.{csv,md}` (committed) and
`evals/results/raw/` (per question, gitignored). Numbers come only from these runs.

Scoring (`evals/compare.py`): gold SQL runs on the original SQLite file, and the agent's SQL
runs on the Postgres copy. `EX (set)` is BIRD's official metric (same set of rows).
`EX (strict)` also requires duplicates to match, and row order when the gold SQL has ORDER BY.
Numbers are compared to 6 significant digits.

Tests: `pytest evals/tests`

# Multi-Agent AI Data Cleaning Agent

A starter project using Python, LangGraph, Pandas, SQLAlchemy, and an optional AI planning agent (Groq by default, or OpenAI). It supports CSV, Excel, SQL SELECT queries, and JSON APIs.

## Architecture

```text
CSV / Excel / SQL / API
          |
      Connector
          |
   Profiling Agent
          |
   Planning Agent  <---- Groq or OpenAI (optional; structured plan)
          |
    Cleaning Agent
          |
   Validation Agent
          |
 Supervisor / retry
          |
   Reporting Agent
          |
 CSV + Parquet + JSON report
```

### Agent responsibilities

- **Profiling agent:** counts rows, columns, nulls, unique values, examples, and exact duplicates.
- **Planning agent:** asks the LLM for a constrained cleaning plan, or uses conservative configured rules when no API key is available.
- **Cleaning agent:** executes deterministic Pandas operations. The LLM never executes code or SQL.
- **Validation agent:** checks schema and row-count invariants and flags newly created nulls.
- **Supervisor:** accepts the result or retries once with a more conservative plan.
- **Reporting agent:** creates an audit-friendly JSON report.

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add `GROQ_API_KEY` to `.env` to enable AI planning. Groq has a free plan; create a key at https://console.groq.com/keys. The default model is `openai/gpt-oss-120b`; if you change `GROQ_MODEL`, choose one that supports structured outputs. To use OpenAI instead, set `AI_PROVIDER=openai` and `OPENAI_API_KEY`. The pipeline still runs without an API key using configured deterministic rules.

Start the web app:

```bash
streamlit run app.py
```

The app reads CSV and Excel files, database queries, and JSON web APIs.

Or use the command line: copy `config.example.json` to `config.json`, adjust the source, then run:

```bash
python run.py --config config.json
```

Relative paths in the settings file start from the folder that file is in. Outputs are written to `data/cleaned/` as CSV, Parquet, a list of changes, and a JSON report.

### Recipes

When you publish a dataset with **Remember this for the next file** switched on, the app saves a recipe: column types, agreed spellings, corrections, settings and your review decisions. The next file like it can then be cleaned the same way.

- A recipe is matched by column names and file name. At least 80% of the columns must agree. The first time a new file name matches, you confirm it; after you publish that file, the rest of the series (`sales_mar.csv`, `sales_apr.csv`) is matched by itself.
- A review decision is reused only while the problem stays similar. You are asked again if it becomes more than twice as common, or if values you kept become much more extreme.
- Only runs that a person approved teach a recipe. Unattended runs use it and never change it.
- The first approved version becomes the baseline for spotting change over time.

Recipes are JSON files in `recipes/`, and you can view, correct or delete them on the Recipes page. They hold no rows of data, but they do contain column names and category values, so check them before sharing the project. `config.json` holds only settings that apply to every dataset.

On the command line, `--recipe NAME` chooses a recipe and `--no-recipe` ignores them.

### Scheduled runs

`--approve` decides what happens when the data is ready:

| Option | What it does |
|---|---|
| `ask` (default) | Asks you to type yes or no. Holds the data if nobody is there. |
| `auto` | Publishes only if the checks pass, the recipe settles every flagged value, and the data has not changed sharply since the baseline. Use this for schedules. |
| `always` | Publishes if the checks pass, even with flagged values. |
| `never` | Prepares the files but does not publish. |

Data that is held is saved as `<table>_pending_review.csv`, with the flagged values in `<table>_review_queue.csv`. The audit history records whether a person approved the data. Add `--no-ai` to use only the built-in rules.

| Exit code | Meaning |
|---|---|
| 0 | Published |
| 1 | Failed, including failed checks |
| 2 | Wrong arguments |
| 3 | Held for review |

For example, to clean every day at 6:00 with Windows Task Scheduler (change both paths):

```bat
schtasks /create /tn "Clean data" /sc daily /st 06:00 /tr "C:\project\.venv\Scripts\python.exe C:\project\run.py --config C:\project\config.json --approve auto"
```

## Source configuration examples

### CSV
```json
"source": {"type": "csv", "path": "data/raw/customers.csv"}
```

### Excel
```json
"source": {"type": "excel", "path": "data/raw/customers.xlsx", "sheet_name": "Customers"}
```

### SQL
```json
"source": {
  "type": "sql",
  "url": "postgresql+psycopg://readonly_user:password@localhost:5432/sales",
  "query": "SELECT customer_id, name, email, created_at FROM customers"
}
```

Install the driver you need, e.g. `pip install psycopg[binary]` for PostgreSQL. Use a read-only account. The connector rejects statements that do not start with SELECT or WITH, but database permissions are the real security boundary.

### JSON API
```json
"source": {
  "type": "api",
  "url": "https://api.example.com/customers",
  "params": {"limit": 500},
  "records_path": "data.items",
  "token_env": "API_BEARER_TOKEN"
}
```

Only call APIs you are authorized to access. Use HTTPS, store credentials in environment variables, and follow the provider's rate limits and terms.

## Configure cleaning

`cleaning` supports:
- `mode`: `auto` (default) studies the data and decides what each column needs. `manual` runs only the operations you list.
- `gap_filling`: `smart` (default) recovers values that other columns prove, then estimates the rest or labels them `Unknown`. `exact` only recovers.
- `leftover_rows`: `keep` (default) or `drop` rows that still have gaps. Names, contact details and IDs are never invented.
- `trim_strings`: strip leading/trailing whitespace.
- `normalize_column_names`: convert headers to snake_case.
- `drop_exact_duplicates`: remove exact duplicate rows.
- `date_columns`: explicitly list date columns to parse.
- `numeric_columns`: explicitly list numeric columns to parse.
- `category_mappings`: explicit exact replacements, e.g. `{"city": {"mum": "Mumbai"}}`.

Example:
```json
"cleaning": {
  "trim_strings": true,
  "normalize_column_names": true,
  "drop_exact_duplicates": true,
  "date_columns": ["created_at"],
  "numeric_columns": ["amount"],
  "category_mappings": {"city": {"mum": "Mumbai", "MUMBAI": "Mumbai"}},
  "gap_filling": "exact"
}
```

Column names in explicit lists should match the source headers after snake_case normalization if normalization is enabled.

## Quality score

The score combines completeness (30%), uniqueness (20%), validity (30%) and consistency (20%). Each version of the table is measured from its own contents, so cleaning does not raise consistency automatically. Consistency falls when a category has competing spellings, or when a column formula such as `total = price x quantity` does not add up. Accuracy is not scored, because it needs trusted reference data.

## Important production safeguards

1. Preserve immutable raw inputs and write outputs to a separate location.
2. Use read-only database credentials and parameterized, reviewed SQL.
3. Restrict API hosts with an allowlist before deploying this as a service.
4. Do not let the LLM generate executable Python, SQL, or shell commands.
5. Keep an audit log and compare row counts, schema, null rates, and business rules.
6. Treat category mapping and type coercion as potentially lossy; review warnings before publishing.
7. Add dataset-specific validation rules (unique keys, ranges, referential integrity, accepted categories).
8. Add authentication, encryption, secrets management, and observability before exposing a web interface.

## Current limitations / next enhancements

- API pagination and rate-limit retry are not implemented.
- SQL connector reads a configured SELECT query; it does not write to a database.
- Validation is a starter set of generic invariants, not domain-specific correctness.
- Retry is conservative and reruns the deterministic cleaning step.
- Estimated values are typical values, not facts; every one is listed in the change log.
- One table at a time: related tables are not checked against each other.
- `quality_rules` affect the score only; a broken rule does not yet stop publishing.

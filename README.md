# Reddit Sentinel Pipeline

A zero-cost Medallion data pipeline that collects Reddit discussions, runs multilingual sentiment analysis, aggregates daily country metrics in DuckDB, and serves an interactive Streamlit dashboard backed exclusively by Gold ZSTD Parquet tables.

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.1+-FFF000.svg)](https://duckdb.org/)
[![Parquet](https://img.shields.io/badge/Parquet-ZSTD-4B8BBE.svg)](https://parquet.apache.org/)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-blue.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Architecture (Medallion + Atomic ZSTD Parquet)

```
Reddit API (PRAW)
  │
  ▼
Bronze Layer  data/bronze/{subreddits,posts,comments}/date=YYYY-MM-DD/*.parquet
  │  • 7-day subreddit eligibility cache (data/state/subreddit_cache.parquet)
  │  • HTTP 429 exponential backoff + Retry-After handling
  │  • Incremental post checkpoints (data/state/checkpoints/*.json)
  ▼
Silver Layer  data/silver/{comments_clean,comments_scored,quarantine}/date=YYYY-MM-DD/*.parquet
  │  • comment_id deduplication & URL/HTML/control stripping
  │  • Preserves emojis, punctuation, casing, and multilingual scripts
  │  • Bot / [deleted] / [removed] / DQ filtering with quarantine audit trail
  │  • DuckDB ANTI JOIN delta scoring (uploads ONLY unscored rows to Kaggle)
  ▼
Gold Layer    data/gold/{country_daily_sentiment,country_latest_snapshot,subreddit_daily_stats}.parquet
  │  • Pure in-memory DuckDB SQL grouped by created_utc::DATE (UTC comment_date)
  │  • happiness_value = AVG(weighted_sentiment) in [-1, 1]
  │  • pos/neu/neg counts & ratios, comment_count, prior-day delta
  │  • DQ validation before atomic temp-file swap
  ▼
Dashboard     src/dashboard/app.py (Streamlit + Plotly)
     • Reads ONLY data/gold/*.parquet via DuckDB (@st.cache_data(ttl=300))
     • Sidebar min_comments, score range, and Top-N filters
```

All Parquet writes are **atomic** (`.<name>.<uuid>.tmp` + `os.replace`) with **ZSTD** compression so the dashboard never reads a partially written file.

---

## Sentiment Models & Scoring Routing

| Key | Hugging Face Model ID | Classes | Notes |
|-----|------------------------|---------|-------|
| `roberta` (default) | `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` | 3-class | Balanced multilingual accuracy |
| `distilbert` | `tabularisai/multilingual-sentiment-analysis` | 5-class (`[-1, -0.5, 0, 0.5, 1]`) | Faster / lighter footprint |

Scoring backend (`[analysis].device_type` in `config/config.ini`):
- `modal_auto` (default): runs **Modal serverless T4 GPU** scoring with **FP16** acceleration and zero queue time using ephemeral containers (`scaledown_window=2`) and a persistent Hugging Face cache volume. Falls back to local CPU when delta rows `< modal.min_rows_fallback_cpu` (default `100`) and `torch` is installed.
- `modal`: always runs on Modal serverless GPU (T4/L4/A10G/A100).
- `kaggle_auto`: uploads only unscored `(comment_id, body_clean)` rows in ZSTD `delta_comments.parquet` to a Kaggle GPU kernel. Falls back to local CPU when delta rows `< kaggle.min_rows_fallback_cpu` (default `100`) and `torch` is installed.
- `gpu`: runs local CUDA GPU inference with FP16 (`torch.float16`).
- `cpu`: runs local CPU inference (PyTorch CPU-only build in the `pipeline` Docker stage).

---

## Project Structure

```
Reddit-Sentinel-Pipeline/
├── assets/
│   └── subreddits.csv.template   # Seed list (auto-copied to assets/subreddits.csv if absent)
├── config/
│   └── config.ini                # Typed pipeline settings
├── data/                         # Generated Medallion layers (gitignored)
│   ├── bronze/
│   ├── silver/
│   ├── gold/
│   ├── state/
│   ├── interchange/
│   └── logs/
├── scripts/
│   ├── smoke_live_api.py         # Manual Reddit/Kaggle auth smoke test
│   └── smoke_live_silver_kaggle.py
├── src/
│   ├── analyzers/                # Sentiment normalizer, Kaggle template, DuckDB Gold SQL
│   ├── checkers/                 # Subreddit validation with 7-day cache
│   ├── core/                     # Settings, paths, logger, retry, timeutils, Reddit client
│   ├── dashboard/                # DuckDB Gold data_loader + Streamlit app
│   ├── pipeline/                 # bronze.py, silver.py, gold.py, runner.py, scheduler.py
│   ├── quality/                  # Silver & Gold DQ validators + quarantine
│   ├── scrapers/                 # Incremental Bronze post & comment scrapers
│   ├── storage/                  # Atomic Parquet I/O, DuckDB store, PyArrow schemas, checkpoints
│   └── utils/                    # Multilingual cleaner & Kaggle Parquet automator
├── tests/                        # Unit, integration, E2E, and dashboard loader tests
├── Dockerfile                    # Multi-stage: base, test, dashboard, pipeline
├── docker-compose.yml            # dashboard (lightweight), pipeline, scheduler
└── main.py                       # CLI entrypoint (--stage, --date, --config)
```

---

## Setup & Configuration

### 1. Environment Secrets (`.env`)

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Required variables:
- `REDDIT_CLIENT_ID`
- `REDDIT_CLIENT_SECRET`
- `REDDIT_USER_AGENT`

Recommended for instant Modal serverless GPU scoring (no queue time):
- `MODAL_TOKEN_ID` (`ak-...` from `https://modal.com/settings/tokens`)
- `MODAL_TOKEN_SECRET` (`as-...` from `https://modal.com/settings/tokens`)

Optional for Kaggle GPU scoring:
- `KAGGLE_API_TOKEN` (`KGAT_...` format, `kaggle>=2.0,<2.3`)
- `KAGGLE_USERNAME` (used for `<username>/<dataset-slug>` metadata)

### 2. Subreddit Seed List

`assets/subreddits.csv` is auto-seeded from `assets/subreddits.csv.template` on the first run. Edit `assets/subreddits.csv` to customize tracked countries and subreddits.

### 3. Pipeline Settings (`config/config.ini`)

Key sections:
- `[global]`: `category`, `comment_max_days`
- `[storage]`: `data_dir`, `parquet_compression`, `subreddit_cache_ttl_days`
- `[check_subreddits]`: `comment_approve_point`, `sub_approve_point`
- `[reddit_post_scraper]`: `post_limit`, `post_comment_approve_limit`
- `[reddit_comment_scraper]`: `comment_link_limit`, `checkpoint_batch_size`, `max_retries`, `retry_base_seconds`
- `[analysis]`: `device_type`, `cpu_cores`, `model_name`, `min_comment_length`
- `[modal]`: `app_name`, `gpu`, `batch_size`, `min_rows_fallback_cpu`, `timeout_seconds`
- `[kaggle]`: `dataset_name`, `min_rows_fallback_cpu`, `poll_interval_seconds`, `timeout_minutes`

---

## CLI Usage

```bash
# Run full Medallion pipeline (Bronze -> Silver -> Gold)
python main.py

# Run individual stages
python main.py --stage bronze --date 2026-12-27
python main.py --stage silver --date 2026-12-27
python main.py --stage gold --date 2026-12-27

# Use a custom config file
python main.py --stage all --config config/config.ini
```

`--stage silver` and `--stage gold` run offline without requiring Reddit API credentials.

### Live Modal T4 GPU Smoke Test

```bash
docker run --rm --env-file .env reddit-sentinel:test python scripts/smoke_live_silver_kaggle.py --backend modal
```

---

## Docker Usage

The `Dockerfile` defines multi-stage targets:
- `test`: core dependencies + `pytest` and `ruff`
- `dashboard`: core + Streamlit/Plotly (no PyTorch)
- `pipeline`: dashboard + CPU-only `torch` and `transformers`

### Compose Services

```bash
# Start lightweight Gold-backed dashboard at http://localhost:8501
docker compose up -d dashboard

# Run pipeline manually (writes to ./data)
docker compose run --rm pipeline

# Run individual stage
docker compose run --rm pipeline python main.py --stage gold

# Start weekly Python scheduler (default: Tuesday 02:00 UTC)
docker compose up -d scheduler
```

Scheduler environment variables (optional): `TZ`, `SCHEDULER_WEEKDAY` (0=Mon..6=Sun), `SCHEDULER_HOUR`, `SCHEDULER_MINUTE`, `SCHEDULER_INTERVAL_SECONDS`, `SCHEDULER_RUN_ON_STARTUP`.

### Verification (Tests & Lint)

```bash
docker build --target test -t reddit-sentinel:test .
docker run --rm reddit-sentinel:test pytest -v
docker run --rm reddit-sentinel:test ruff check src tests scripts main.py
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

# Reddit Sentinel Pipeline

A cost-efficient Medallion data pipeline that collects global Reddit discussions, runs multilingual sentiment analysis on serverless GPUs (**Modal T4 FP16**), aggregates daily country metrics in **DuckDB**, and serves an interactive **Streamlit** dashboard backed exclusively by Gold **ZSTD Parquet** tables.

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.1+-FFF000.svg)](https://duckdb.org/)
[![Parquet](https://img.shields.io/badge/Parquet-ZSTD-4B8BBE.svg)](https://parquet.apache.org/)
[![Serverless GPU](docs/images/t4-gpu-badge.svg)](https://modal.com/)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-blue.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Dashboard & Pipeline Preview

### Interactive World Happiness Map (125 Countries)

![Interactive World Happiness Map](docs/images/dashboard_global_map.jpg)

*Live Gold Parquet snapshot across **125 tracked countries**, **29,637 latest-day comments** (**55,042 total scored comments** across **362 daily country data points**).*

### Country Rankings & Score Distribution

![Country Rankings and Score Distribution](docs/images/dashboard_rankings.png)

*Top 10 happiest and bottom 10 lowest-scoring countries (with `Reds_r` intensity scaling and unclipped labels), score histogram, and daily subreddit breakdown.*

### Historical Trends Analysis (UTC)

![Historical Trends Analysis](docs/images/dashboard_trends.jpg)

*Per-country daily sentiment trends grouped strictly by `created_utc::DATE` in UTC, with overall change metrics and summary statistics.*

### Incremental CLI Execution & Idempotency

![Incremental Subreddit Validation](docs/images/pipeline_incremental_validation.png)

*Live subreddit validation showing 7-day Parquet cache hits (183/187), newly approved subreddits (`r/AskAnAmerican`, `r/brasil`, `r/vzla`, `r/AskARussian`), and per-subreddit post checkpoint skips.*

![Idempotent Pipeline Completion](docs/images/pipeline_gold_complete.png)

*Idempotent re-run demonstrating DuckDB `ANTI JOIN` zero-cost delta skipping (`No unscored Silver clean comments found; skipping scoring stage`) and atomic Gold table materialization (`55,042` scored inputs -> `125` country snapshots).*

---

## Benchmark & Execution Timing

Full from-scratch run measured across **141 approved country subreddits** over a 30-day lookback window using `config/config.ini` defaults and **Modal Tesla T4 (FP16)** serverless GPU scoring (`cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`, `batch_size=128`).

| Stage | Volume | Duration | Notes |
|-------|--------|----------|-------|
| **Bronze — Subreddit Validation** | 187 checked (**141 approved**, 0 cached) | **5m 17.6s** | Cold Reddit API check (cached for 7 days afterward) |
| **Bronze — Post Scraping** | 29,416 posts (**14,067 approved**) | **9m 42.2s** | `post_limit=250`, `comment_max_days=30` |
| **Bronze — Comment Scraping** | **757,440 raw comments** | **145m 50.3s** | `comment_link_limit=0`, incremental 25-post Parquet flushes |
| **Silver — Clean & DQ Filter** | **710,977 valid** / 46,463 quarantined | **1m 07.9s** | URL/HTML strip, bot & `[deleted]` filter, `comment_id` dedupe |
| **Silver — Sentiment Scoring** | **550,000 comments** (`Modal T4 FP16`) | **39m 34.9s** | Warm multi-chunk GPU session (~231 comments/sec, `0ms` warm starts) |
| **Gold — DuckDB Aggregation** | **550,000 comments -> 141 countries** | **0m 01.4s** | Pure in-memory DuckDB SQL + atomic ZSTD Parquet swap |
| **Total Pipeline Duration** | **757,440 raw -> 550,000 scored** | **201m 34.3s** | Follow-up delta run scored remaining **160,977** clean comments (**710,977 total**, **2,526 daily rows**) |

```text
======================================================================
PIPELINE EXECUTION SUMMARY [stage=all, date=2026-12-27]
----------------------------------------------------------------------
[Bronze] Subreddit Validation :   5m 17.6s  (141 approved, 0 cached)
[Bronze] Post Scraping        :   9m 42.2s  (29,416 posts, 14,067 approved)
[Bronze] Comment Scraping     : 145m 50.3s  (757,440 new comments, 0 skipped posts)
[Bronze] Total                : 160m 50.1s
[Silver] Clean & DQ Filter    :   1m 07.9s  (710,977 valid, 46,463 quarantined)
[Silver] Sentiment Scoring    :  39m 34.9s  (550,000 scored via modal)
[Silver] Total                :  40m 42.8s
[Gold]   DuckDB Aggregation   :   0m 01.4s  (550,000 comments -> 141 countries)
----------------------------------------------------------------------
TOTAL PIPELINE DURATION       : 201m 34.3s
======================================================================
```

### Live Execution & Modal Serverless GPU Telemetry

![Pipeline Execution Summary](docs/images/pipeline_execution_summary.png)

*End-of-run stage timing breakdown for the 757,440-comment global ingestion and 550,000-comment Modal T4 scoring pass.*

![Modal T4 Warm Model Reuse](docs/images/modal_warm_reuse.png)

*Single warm Tesla T4 container (`fp16`) reusing the cached XLM-RoBERTa model across consecutive 25,000-row chunks without cold-start reloads.*

![Modal GPU Function Telemetry](docs/images/modal_gpu_dashboard.png)

*Modal serverless dashboard showing single-GPU T4 utilization and `0ms` warm container start latency across sequential chunk calls.*

![Incremental Delta Resume](docs/images/pipeline_delta_resume.png)

*Incremental follow-up run skipping all 14,067 already-scraped posts via checkpoints and sending only the remaining **160,977** unscored Silver comments (7 chunks) to Modal T4 via DuckDB `ANTI JOIN`.*

---

## Architecture (Medallion + Atomic ZSTD Parquet)

```
Reddit API (PRAW)
  │
  ▼
Bronze Layer  data/bronze/{subreddits,posts,comments}/date=YYYY-MM-DD/*.parquet
  │  • 7-day subreddit eligibility cache (data/state/subreddit_cache.parquet)
  │  • HTTP 429 exponential backoff + Retry-After handling
  │  • Incremental 10-post batch checkpoints (data/state/checkpoints/*.json)
  ▼
Silver Layer  data/silver/{comments_clean,comments_scored,quarantine}/date=YYYY-MM-DD/*.parquet
  │  • comment_id deduplication & URL/HTML/control stripping
  │  • Preserves emojis, punctuation, casing, and multilingual scripts
  │  • Bot / [deleted] / [removed] / DQ filtering with quarantine audit trail
  │  • DuckDB ANTI JOIN delta scoring (sends ONLY unscored rows to Modal T4 GPU)
  │  • Balanced cross-country cap (max_delta_rows_per_run = 550000) for budget safety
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

All Parquet writes are **atomic** (`.<name>.<uuid>.tmp` + `os.replace`) with **ZSTD** compression so the dashboard never reads a partially written file. All DuckDB sessions run in-memory (`duckdb.connect(":memory:")`) with `SET TimeZone = 'UTC'` and `hive_partitioning=true, union_by_name=true`.

### Methodology Note

- Each comment receives a sentiment bucket (`NEGATIVE`, `NEUTRAL`, `POSITIVE`), polarity, and model confidence score. `weighted_sentiment = polarity * confidence` lies in `[-1, 1]`.
- National and news subreddit `hot` feeds are heavily skewed toward political, economic, and current-events discussions, while neutral comments contribute `0.0`. As a result, the global country average naturally centers below `0.0` (around `-0.23` across the 141-country / 710,977-comment dataset), reflecting expected social-media discourse dynamics rather than a scoring defect.

---

## Sentiment Models & Scoring Backends

| Key | Hugging Face Model ID | Classes | Notes |
|-----|------------------------|---------|-------|
| `roberta` (default) | `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` | 3-class | Balanced multilingual accuracy |
| `distilbert` | `tabularisai/multilingual-sentiment-analysis` | 5-class (`[-1, -0.5, 0, 0.5, 1]`) | Faster / lighter footprint |

Scoring backend (`[analysis].device_type` in `config/config.ini`):
- `modal_auto` (default): runs **Modal serverless T4 GPU** scoring with **FP16** acceleration, zero queue time, ephemeral containers (`scaledown_window=2`), warm multi-chunk model reuse (`_CLASSIFIER_CACHE`), and a persistent Hugging Face cache Volume (`reddit-sentinel-hf-cache`). Sustained throughput is ~231 comments/sec on a single Tesla T4 (550,000 comments in ~39.5 min). Falls back to local CPU when delta rows `< modal.min_rows_fallback_cpu` (default `100`) and `torch` is installed.
- `modal`: always runs on Modal serverless GPU (`T4` / `L4` / `A10G` / `A100`).
- `kaggle_auto`: legacy backend that uploads only unscored `(comment_id, body_clean)` rows in ZSTD `delta_comments.parquet` to a Kaggle GPU kernel. Falls back to local CPU below `kaggle.min_rows_fallback_cpu` (default `100`).
- `gpu`: runs local CUDA GPU inference with FP16 (`torch.float16`).
- `cpu`: runs local CPU inference (PyTorch CPU-only build in the `pipeline` Docker stage).

---

## Project Structure

```
Reddit-Sentinel-Pipeline/
├── assets/
│   └── subreddits.csv.template   # Global 187-row seed catalog (auto-copied to assets/subreddits.csv)
├── config/
│   └── config.ini                # Typed pipeline & budget configuration
├── docs/
│   └── images/                   # Dashboard & CLI screenshots used in README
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
│   ├── analyzers/                # Sentiment normalizer, Modal remote GPU app, Kaggle template, Gold SQL
│   ├── checkers/                 # Subreddit validation with 7-day Parquet cache & incremental flushes
│   ├── core/                     # Settings, BOM/quote env sanitizer, paths, logger, retry, timeutils, Reddit client
│   ├── dashboard/                # DuckDB Gold data_loader + Streamlit/Plotly app
│   ├── pipeline/                 # bronze.py, silver.py, gold.py, runner.py, scheduler.py
│   ├── quality/                  # Silver & Gold DQ validators + quarantine
│   ├── scrapers/                 # Incremental Bronze post & comment scrapers
│   ├── storage/                  # Atomic Parquet I/O, DuckDB store, PyArrow schemas, checkpoints
│   └── utils/                    # Multilingual cleaner, Modal automator, Kaggle automator, subreddit stats
├── tests/                        # Unit, integration, E2E, CLI, Modal & dashboard tests (103 passing)
├── Dockerfile                    # Multi-stage: base, test, dashboard-deps, dashboard, pipeline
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

Optional for legacy Kaggle GPU scoring:
- `KAGGLE_API_TOKEN` (`KGAT_...` format, `kaggle>=2.0,<2.3`)
- `KAGGLE_USERNAME` (used for `<username>/<dataset-slug>` metadata)

### 2. Subreddit Seed List

`assets/subreddits.csv` is auto-seeded from `assets/subreddits.csv.template` on the first run (includes global coverage across Europe, North/South America, Asia, Africa, and Oceania, e.g. `AskAnAmerican`, `brasil`, `AskARussian`, `vzla`). Edit `assets/subreddits.csv` to customize tracked countries and subreddits.

### 3. Pipeline Settings (`config/config.ini`)

| Section | Key | Default | Purpose |
|---------|-----|---------|---------|
| `[global]` | `category` | `all` | Target region (`all`, `europe`, `asia`, `africa`, `north_america`, `south_america`, `oceania`, `world`) |
| `[global]` | `comment_max_days` | `30` | Lookback window in days |
| `[storage]` | `parquet_compression` | `zstd` | Atomic Parquet codec |
| `[storage]` | `subreddit_cache_ttl_days` | `7` | TTL for subreddit validation cache |
| `[check_subreddits]` | `sub_approve_point` | `10000` | Minimum subscriber count |
| `[check_subreddits]` | `comment_approve_point` | `50` | Minimum recent comments in bounded scan |
| `[reddit_post_scraper]` | `post_limit` | `250` | Max posts scraped per subreddit |
| `[reddit_post_scraper]` | `post_comment_approve_limit` | `12` | Min comments required on a post |
| `[reddit_comment_scraper]` | `comment_link_limit` | `0` | Fast `replace_more` limit |
| `[reddit_comment_scraper]` | `checkpoint_batch_size` | `25` | Posts per incremental Parquet flush |
| `[analysis]` | `device_type` | `modal_auto` | Scoring backend routing |
| `[analysis]` | `model_name` | `roberta` | Multilingual sentiment model key |
| `[modal]` | `gpu` | `T4` | Serverless GPU tier |
| `[modal]` | `batch_size` | `128` | GPU inference batch size |
| `[modal]` | `min_rows_fallback_cpu` | `100` | Local CPU fallback threshold |
| `[modal]` | `max_delta_rows_per_run` | `550000` | Balanced cross-country budget cap (`0` = unlimited) |
| `[modal]` | `timeout_seconds` | `1200` | Timeout per remote scoring call |

---

## Quick Start (Docker Compose)

The `Dockerfile` defines cached multi-stage targets:
- `test`: core dependencies + `pytest` and `ruff`
- `dashboard-deps` / `dashboard`: core + Streamlit/Plotly (no PyTorch)
- `pipeline`: dashboard + CPU-only `torch` and `transformers`

```bash
# 1. Start lightweight Gold-backed dashboard at http://localhost:8501
docker compose up -d dashboard

# 2. Run full Medallion pipeline (Bronze -> Silver Modal T4 -> Gold DuckDB)
docker compose run --rm pipeline

# 3. Run an individual stage offline (no Reddit credentials needed)
docker compose run --rm pipeline python main.py --stage gold

# 4. Optional: start weekly Python scheduler (default: Tuesday 02:00 UTC)
docker compose up -d scheduler
```

Scheduler environment variables (optional): `TZ`, `SCHEDULER_WEEKDAY` (0=Mon..6=Sun), `SCHEDULER_HOUR`, `SCHEDULER_MINUTE`, `SCHEDULER_INTERVAL_SECONDS`, `SCHEDULER_RUN_ON_STARTUP`.

### Local CLI Usage

```bash
python main.py
python main.py --stage bronze --date 2026-12-27
python main.py --stage silver --date 2026-12-27
python main.py --stage gold --date 2026-12-27
python main.py --stage all --config config/config.ini
```

### Live 5-Stage Modal T4 Smoke Test

```bash
docker run --rm --env-file .env reddit-sentinel:test python scripts/smoke_live_silver_kaggle.py --backend modal
```

### Verification (Tests & Lint in Docker)

```bash
docker build --target test -t reddit-sentinel:test .
docker run --rm reddit-sentinel:test pytest -v
docker run --rm reddit-sentinel:test ruff check src tests scripts main.py
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

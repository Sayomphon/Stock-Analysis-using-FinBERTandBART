# DECISIONS.md — V2 decision log

Owner of every decision: project owner (SayomphonK). Status values:

- `OPEN` — no artefact depends on it yet; needs the owner's answer by the deadline.
- `PROVISIONAL` — the plan's recommendation (`V2_IMPLEMENTATION_PLAN.md` §16) was
  adopted so Week 1 work could proceed; encoded in tracked files listed under
  *Where*. **Reversal is cheap now and expensive later** — please confirm or
  overturn before Week 2 starts.
- `ADOPTED` — confirmed by the owner.
- `DEFERRED` — explicitly postponed by the owner to a stated deadline.

Every entry states what changes if the decision is reversed, so nobody has to
re-derive the blast radius.

## Decision gates (D-xxx)

### D-001 · Provider/system error = FAILED, never INSUFFICIENT — `ADOPTED`
- **Deadline:** Phase 0 · **Adopted:** 2026-08-23 · **Confirmed by owner:** 2026-08-24 (governance in `AGENTS.md` is explicit; the rubric table in the HTML was the outlier)
- **Rule:** a provider or model failure (timeout, 5xx, malformed payload, schema failure after bounded retry) is `FAILED` with a `*_FETCH_FAILED` / `LLM_*` / `PIPELINE_ERROR` code. Data that a healthy provider confirms does not exist (no filing for the expected period, no price for the session) is `INSUFFICIENT`.
- **New reason codes:** `PRICE_FETCH_FAILED`, `FINANCIALS_FETCH_FAILED` (searched the design first: only `NEWS_FETCH_FAILED` existed and it was mis-classed). `NEWS_FETCH_FAILED` moves from INSUFFICIENT to FAILED.
- **Where:** `core/models.py` (`REASON_CODE_STATUS`), `domain/stance_rubric.md` §3/§6, `domain/freshness_policy.yaml`, `tests/unit/test_models.py::test_provider_failure_cannot_be_disguised_as_insufficient`
- **If reversed:** change the mapping in one dict, the rubric table and the two yaml reason-code fields; the regression test flips.

### D-002 · LLM provider/model for hosted V2 — `DEFERRED`
- **Deadline:** owner decision **before Week 4 starts** (deferred from Week 1 on 2026-08-24; first consumer is Pass A in Week 4)
- **Recommendation:** one provider, one model for Pass A and Pass B; choose on structured-output reliability, data-retention policy, cost and a Thai/English eval.
- **Where (placeholder):** `domain/licensing_matrix.yaml` → `llm_primary` (`provider: null`, `review_status: UNCONFIRMED`, no production).
- **Needs from owner:** vendor + model id + data-retention terms. Also decide rubric prompt language (Thai rubric as approved vs. English mirror) before Week 4.

### D-003 · Production price/news providers — `ADOPTED`
- **Deadline:** Week 2 · **Confirmed by owner:** 2026-08-24 — **Finnhub** for production price and news; adapters from day one; yfinance stays development-only and exits before Week 8.
- **Production still gated by D-010:** Finnhub terms (`retention_days`, `commercial_display_allowed`) must be reviewed before Week 7 UI work; until then `finnhub_price`/`finnhub_news` remain `UNCONFIRMED` and `core/policies.py` keeps them out of production.
- **Where:** `licensing_matrix.yaml` → `finnhub_price`, `finnhub_news` (`UNCONFIRMED`, no production), `yfinance` (development only); fetcher adapters arrive in Week 3 (`fetchers/`).

### D-004 · Fixed 10-stock universe — `ADOPTED`
- **Deadline:** Week 1 · **Adopted:** 2026-08-23 · **Confirmed by owner:** 2026-08-24 (current 10-instrument set)
- **Universe:** AAPL, MSFT, NVDA, AMZN, GOOGL, META, WMT (XNAS) · JPM, JNJ, PG (XNYS)
- **Evidence (SEC EDGAR `company_tickers.json` + `submissions/CIK##########.json`, fetched 2026-08-23):**

  | Ticker | CIK | SEC exchange | FYE | Filer | Latest 10-Q/10-K (filed) |
  |---|---|---|---|---|---|
  | AAPL | 0000320193 | Nasdaq | 0926 | Large accelerated | 10-Q 2026-06-27 (2026-07-31) |
  | MSFT | 0000789019 | Nasdaq | 0630 | Large accelerated | 10-K 2026-06-30 (2026-07-29) |
  | NVDA | 0001045810 | Nasdaq | 0131 | Large accelerated | 10-Q 2026-04-26 (2026-05-20) |
  | AMZN | 0001018724 | Nasdaq | 1231 | Large accelerated | 10-Q 2026-06-30 (2026-07-31) |
  | GOOGL | 0001652044 | Nasdaq | 1231 | Large accelerated | 10-Q 2026-06-30 (2026-07-23) |
  | META | 0001326801 | Nasdaq | 1231 | Large accelerated | 10-Q 2026-06-30 (2026-07-30) |
  | WMT | 0000104169 | **Nasdaq** | 0131 | Large accelerated | 10-Q 2026-04-30 (2026-05-29) |
  | JPM | 0000019617 | NYSE | 1231 | Large accelerated | 10-Q 2026-06-30 (2026-08-06) |
  | JNJ | 0000200406 | NYSE | 0103 | Large accelerated | 10-Q 2026-06-28 (2026-07-23) |
  | PG | 0000080424 | NYSE | 0630 | Large accelerated | 10-K 2026-06-30 (2026-08-04) |

- **Excluded:** XOM — SEC now maps the ticker to *ExxonMobil Holdings Corp* (CIK 0002115436, one 10-Q); XBRL history sits under predecessor CIK 0000034088. Split history = risk R4. PG substituted (same sector breadth, clean history).
- **Where:** `domain/universe.yaml`, `tests/contract/test_domain_policies.py::TestUniverse`
- **If reversed:** edit one yaml row; golden cases for that ticker need a new case id.

### D-005 · Local database — `ADOPTED`
- **Deadline:** Phase 0 (first consumer: Week 2 migrations) · **Confirmed by owner:** 2026-08-24 — Neon development branch as the primary local database, native PostgreSQL (Homebrew) as the fallback. Never Docker Desktop.
- **Still needed at Week 2 start:** the Neon project/branch connection strings (pooled + direct) as environment variables; migrations fall back to native PostgreSQL when they are absent.
- **2026-08-24:** fallback path in use — `scripts/dev_db.sh` provisions a loopback-only PostgreSQL 17 (Homebrew) cluster in `.pgdata/` (dev + `_test` databases); switching to Neon is just setting the URLs in `.env` (names in `.env.example`).

### D-006 · Beta authentication — `OPEN`
- **Deadline:** Week 6 · **Recommendation:** signed invite + lightweight session; no anonymous public beta.

### D-007 · Checkpoint persistence — `PROVISIONAL`
- **Adopted:** append-only `analysis_checkpoint` table (step name, state version, attempt, state hash, timestamp). Materializes in Week 2 migration.
- **Where (2026-08-24):** `migrations/versions/0002_checkpoint_and_usage.py` — plus a monotonic `seq` identity column, because `now()` is transaction-fixed and cannot order checkpoints written in one transaction; no FK on `run_id` (run row exists only at completion, like `job.run_id`). `infra/repositories.py::CheckpointRepository` exposes append/latest only. Tests: `tests/integration/test_repositories.py`.

### D-008 · Rate-limit storage — `PROVISIONAL`
- **Adopted:** PostgreSQL `usage_bucket` for MVP (fewer moving parts than Redis). Materializes in Week 2.
- **Where (2026-08-24):** `migrations/versions/0002_checkpoint_and_usage.py` (PK `(bucket_key, bucket_date)`, non-negative CHECKs); `infra/repositories.py::UsageRepository.add_usage` increments via `INSERT .. ON CONFLICT DO UPDATE` so counters stay correct across app instances.

### D-009 · Rubric thresholds and weights — `ADOPTED`
- **Deadline:** Week 1 approve / Week 5 calibrate · **Confirmed by owner:** 2026-08-24 as the **baseline**; mandatory re-calibration against the golden corpus in Week 5 (any change bumps `source_policy@v2` / `rubric@v2`)
- **Values adopted as starting assumptions** (all in `domain/source_policy.yaml` / `domain/freshness_policy.yaml`):
  - dominance ratio 0.65; ≥1 material finding on the dominant side
  - materiality HIGH/MEDIUM/LOW = 1.0 / 0.6 / 0.0 (**new** — the design used an enum in the DB but a bare number in the formula; R-007)
  - source reliability 1.00/0.95/0.85/0.70/0.50/0.35; recency 1.00/0.80/0.50/0.25; verification 1.00/0.95/0.80/0
  - single-fact override: guidance cut > 20%, primary source, HIGH only
  - conflict window 48 h for C4 (**new**; the design said "เวลาใกล้กัน")
  - H3 freshness: 10-Q 40 d / 10-K 60 d (SEC deadlines for large accelerated filers) + 5 grace days (**new**), 52/53-week tolerance 7 d (**new**)
  - fuzzy score 88, numeric tolerances — stay in `core/verifier.py` tunables (Week 4)
- **Evidence for the freshness numbers:** every MVP filer's latest 10-Q/10-K landed 24–45 days after period end (table in D-004), inside deadline + grace.
- **Where:** yaml files above, `domain/stance_rubric.md` §4–§5, 10 golden cases in `tests/golden/`.
- **If changed:** bump `source_policy@v2` / `rubric@v2`, re-run `pytest tests/golden` — the traces recompute and any case that flips must be re-reviewed, not silently re-labelled.

### D-010 · Raw source retention per provider — `PROVISIONAL` (kept by owner 2026-08-24: **no production use until Finnhub terms are reviewed**)
- **Adopted (placeholders, conservative):** SEC EDGAR indefinite (public domain); Finnhub news 30 days, headline/summary/url only; yfinance 30 days, development only; LLM: parsed output only, never prompts/raw responses; synthetic fixtures indefinite.
- **Where:** `domain/licensing_matrix.yaml` (`review_status` marks what is still unconfirmed; production requires `CONFIRMED` — enforced by `core/policies.py`).
- **Needs from owner:** confirm Finnhub terms (`retention_days`, `commercial_display_allowed`) before Week 7 UI work.

### D-011 · Hosting region — `OPEN` (Week 7)
### D-012 · Pass C — `OPEN` (Week 9; only after closed beta passes)

## Spec resolution log (R-xxx)

See `SPEC.md` → "Resolution log" for the table. All eight are encoded in tracked files; R-002, R-006, R-007 depend on D-001 / D-009 confirmation.

## Phase 0 record

| Item | Result |
|---|---|
| Baseline commit | `910afe0` (`main`) |
| V1 test baseline | `.venv/bin/pytest tests/v1` → **84 passed in 4.72 s** (2026-08-23, Python 3.12.13; V1 data/UI deps installed, LLM stack — torch/transformers/bitsandbytes — not installed, all mocked). The plan's "67 test functions" were pre-parametrization counts; README's 84 is correct. |
| Branch | `v2` created from `910afe0`; V1 tests moved to `tests/v1/` (git mv) so V2 suites do not inherit the V1 autouse conftest |
| Tag `v1-gemma-local` | **Not created — needs owner approval** (plan §11 Phase 0) |
| Toolchain | `pyproject.toml` (V2 deps + ruff/mypy/coverage config), `.python-version` = 3.12, `uv.lock`, `.venv` via `uv sync --extra dev` |
| CI skeleton | `.github/workflows/ci.yml` — ruff, ruff format, mypy `core`, pytest V2 suites with branch coverage ≥ 85%, `scripts/golden.py --check`, bandit, pip-audit |
| Deferred to their week | candidate `core/verifier.py` (Week 4) and `migrations/versions/0001_initial_schema.py` (Week 2) — must land together with tests; moving `src/llm/{hf,ollama}_local.py` to `examples/local-backend/` (after the V1 tag) |

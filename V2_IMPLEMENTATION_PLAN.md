# AI-Agentic Equity Research — V2 Implementation Plan & Acceptance Checklist

> สถานะ: **Week 3 delivered on branch `v2` (2026-08-24)** — fetchers (price/news/financials) + XBRL mapper + freshness resolver + canonical/dedup ครบ, recorded EDGAR fixtures 10/10 OK; **exit gate รอ owner audit `tests/fixtures/edgar/AUDIT.md`**; Week 2: DB schema/migrations/repositories ครบ; decisions 2026-08-24: D-001/D-004/D-005/D-009 ADOPTED, D-002 DEFERRED (ก่อน Week 4), D-007/D-008 materialized ใน migration 0002, D-010 PROVISIONAL (ห้าม production จนตรวจ Finnhub terms), D-003 ADOPTED (Finnhub; production รอตรวจ terms) — ดู `DECISIONS.md`  
> วันที่จัดทำ: 2026-08-23  
> Baseline commit ที่วิเคราะห์: `910afe0` (`main`)  
> แหล่งอ้างอิงหลัก: `../AI-Agentic-Equity-Research-Redesign-v2.html`, `AGENTS.md`, โค้ดและ tests ปัจจุบัน  
> เป้าหมาย: Closed beta ภายใน 10 สัปดาห์ สำหรับผู้ใช้ 3-5 คน  
> ข้อจำกัดการรัน: Local development ต้องไม่พึ่ง Docker Desktop; เป้าหมายปลายทางเป็น Web application

## 1. Executive summary

V2 ไม่ใช่การเปลี่ยนหน้าตาของระบบ V1 แต่เป็นการเปลี่ยน product contract จากระบบที่สร้างคำแนะนำและวัดผลตอบแทน เป็น **Evidence-Based Equity Research Assistant** ที่ทุก material claim ต้องตรวจย้อนกลับถึง canonical source span ได้ ระบบต้องตอบว่า evidence ไม่พอได้อย่างถูกต้อง และต้องแยก research outcome ออกจาก system failure อย่างเด็ดขาด

แนวทางที่แนะนำคือทำ **controlled rewrite ใน repository เดิมบน branch `v2`** เพื่อรักษา history แต่แยก dependency และ runtime ใหม่ออกจาก V1 ชัดเจน ส่วนที่ reuse ได้จริงคือ provider-wrapper pattern, normalization/indicator utilities บางส่วน, LLM abstraction concept และ test fixtures ที่ mock external boundaries ส่วน Bull/Bear/Judge debate, BUY/HOLD/SELL, backtest, Gradio, local-model production path และ synchronous pipeline จะไม่อยู่ใน V2 runtime

Target runtime มี 4 ส่วน:

1. `web/` — Next.js ทำ Web UI และทำ Backend-for-Frontend (BFF) proxy
2. `app/` — FastAPI รับคำขอ ตรวจสิทธิ์/โควตา และ enqueue งานแบบ asynchronous
3. `worker` — ประมวลผล evidence pipeline พร้อม checkpoint, lease, heartbeat, retry และ dead letter
4. PostgreSQL — เก็บ immutable evidence, findings, runs, manifests, reviews และ jobs

Local development ใช้ Python virtual environment, Node.js และ PostgreSQL แบบ native หรือ Neon development branch โดยไม่ต้องเปิด Docker Desktop ส่วน production สามารถใช้ Vercel + Fly.io + Neon ตาม approved design ได้ การ deploy ไป Fly.io อาจยังมี `Dockerfile` เป็น deployment artifact แต่ใช้ remote builder ของ Fly.io จึงไม่ต้องติดตั้งหรือรัน Docker daemon บนเครื่องผู้พัฒนา

## 2. Product invariants — เงื่อนไขที่ห้ามเปลี่ยนระหว่าง implementation

1. `stance` หมายถึงทิศทางของหลักฐานที่ผ่าน verification ใน run นี้ ไม่ใช่การทำนายราคา
2. V2 output ห้ามมี BUY/HOLD/SELL, price target, fair value, DCF, undervalued/overvalued หรือ portfolio personalization
3. `analysis_status` มี `SUCCEEDED | INSUFFICIENT | FAILED`
4. `stance` มี `BULLISH | NEUTRAL | BEARISH` และต้องเป็น `null` เมื่อ status ไม่ใช่ `SUCCEEDED`
5. `INSUFFICIENT` เป็น research result ที่ถูกต้อง; provider/system failure ต้องไม่ถูกนำเสนอเป็น research conclusion
6. ทุก material claim ต้อง resolve evidence ID และ verified source span ได้ 100%
7. Financial facts จาก XBRL ต้องสร้างด้วย deterministic code โดยไม่ผ่าน LLM
8. LLM ใช้เพียง Pass A extraction และ Pass B assessment ใน MVP
9. Pass B เห็นเฉพาะ accepted findings; rejected findings และ raw source ไม่ถูกส่งเข้า Pass B
10. Verifier, Gate, citation coverage และ Evidence Quality เป็น deterministic code
11. Pass A ห้ามเห็น stance หรือ output จาก run เก่า เพื่อป้องกัน anchoring
12. Reader และ Analyst ไม่มี tool access; source content ต้องถูกปฏิบัติเป็น untrusted data
13. `domain/stance_rubric.md` เป็น runtime source of truth และต้องถูกโหลดเข้า prompt จริง
14. Evidence Quality แสดงเป็นหลาย badge ไม่แสดง scalar เดี่ยวในลักษณะ probability
15. MVP จำกัด 10 หุ้น US แบบ fixed universe; Thai equities เป็น future phase นอก scope
16. ห้ามเพิ่ม backtest, ML forecasting, multi-agent debate, model routing หรือ Pass C ก่อนผ่าน scope gate

## 3. สิ่งที่ตรวจพบจากระบบปัจจุบัน

### 3.1 Baseline ที่ตรวจจริง

- Repository อยู่บน `main` ที่ commit `910afe0`
- มี tracked files 34 ไฟล์ และ Python code รวมประมาณ 3,429 บรรทัด
- พบ test functions 67 รายการใน `tests/`
- README ระบุ 84 tests แต่ยังยืนยันซ้ำบนเครื่องนี้ไม่ได้
- คำสั่ง `pytest -q` ใช้งานไม่ได้เพราะไม่มี executable `pytest`
- คำสั่ง `python3 -m pytest -q` จบด้วย `No module named pytest`
- ณ เวลาวิเคราะห์ working tree เดิมสะอาดก่อนเพิ่มเอกสารแผนนี้

ผลข้างต้นเป็นเพียง baseline inventory ไม่ใช่หลักฐานว่า tests ปัจจุบันผ่าน

### 3.2 Runtime flow ปัจจุบัน

```text
CLI / Gradio / Jupyter widget
          |
          v
src.pipeline.analyze() — synchronous, in-process
          |
          +--> yfinance daily + intraday
          +--> NewsAPI headline/description
          +--> clean + TF-IDF dedup + time decay + technical indicators
          +--> LLM per-news polarity
          +--> deterministic aggregate polarity
          +--> Bull -> Bear -> Judge หรือ single-call synthesis
          +--> BUY/HOLD/SELL + confidence + reasoning
          |
          v
stdout / Plotly / Gradio
```

จุดแข็งของ V1 คือ module separation พอใช้ได้, external calls มี seam ให้ mock, live/backtest ใช้ aggregation ตัวเดียว และ LLM backend ถูกซ่อนหลัง dispatcher อย่างไรก็ตาม contract ปัจจุบันขัดกับ V2 โดยตรง

### 3.3 Gap analysis ระหว่าง V1 กับ V2

| Area | ปัจจุบัน | V2 ที่ต้องเป็น | ผลต่อแผน |
|---|---|---|---|
| Product output | BUY/HOLD/SELL + confidence | status แยกจาก BULLISH/NEUTRAL/BEARISH | Breaking contract; เขียน domain models และ UI ใหม่ |
| Meaning | ทิศทางราคา/คำแนะนำ | ทิศทางของ verified evidence | ยกเลิก backtest และ role-play |
| Data | ราคา + ข่าว | ราคา + ข่าว + latest financials/XBRL | เพิ่ม fetcher และ provenance model |
| Evidence | ไม่มี source span | canonical span + evidence ID 100% | เพิ่ม immutable evidence pack + verifier |
| LLM schema | `dict` จาก JSON parser | Pydantic typed output + reasoned failure | เพิ่ม provider response contract และ validation |
| LLM boundary | Prompt รับ price/news และสร้างคำแนะนำ | Pass A extraction, Pass B accepted findings only | แยก prompts, state และ memory isolation |
| Trust boundary | source text แทรกใน prompt ตรง ๆ | untrusted data, no tools, fixed state machine | เพิ่ม sanitization, limits และ injection tests |
| Financial facts | ไม่มี | XBRL deterministic findings | งานใหม่ที่เป็น critical path |
| Persistence | ไม่มี DB | PostgreSQL + Alembic + manifests | เพิ่ม data/infra layer |
| Orchestration | synchronous function | async job + worker + checkpoint | เขียน pipeline ใหม่ |
| Reliability | broad runtime exceptions | typed failure codes + bounded retry | เพิ่ม error taxonomy และ gate |
| Web | Gradio `share=True` | Next.js + FastAPI | แยก frontend/backend |
| Operations | `print()` | structured logs, metrics, budgets | เพิ่ม observability/cost controls |
| Security | API keys ใน local env; public Gradio | session, BFF, rate limit, quota, CSRF, SSRF guard | ต้องเสร็จก่อน beta |
| Licensing | yfinance + NewsAPI โดยไม่มี policy registry | licensing matrix + retention rules | ย้าย price provider ก่อน launch |
| Testing | offline mocks เน้น V1 happy path | unit + DB + worker recovery + golden + E2E | test suite ส่วนใหญ่ต้องเปลี่ยน contract |

### 3.4 สิ่งที่ reuse, transform และ retire

#### Reuse หลังแยก dependency

- `src/apis.py::_normalise_yfinance_ohlcv` — reuse normalization concept และ test patterns; provider เดิมใช้ได้เฉพาะ development bootstrap
- `src/preprocessing.py::clean_text` — reuse แนวคิด แต่ canonical source text ต้องรักษา span offsets จึงห้ามใช้ cleaning แบบทำลายตำแหน่งก่อน verifier
- `src/preprocessing.py::_rsi` และ `compute_price_features` — ย้ายไป `core/indicators.py`; technical indicators เป็น context ไม่ใช่ material evidence โดยตัวมันเอง
- `src/preprocessing.py::dedup_news` — reuse เป็น baseline; ต้องขยาย classification เป็น `DUPLICATE | SYNDICATED | INDEPENDENT`
- `src/stages.py::_align_scores_to_news` — reuse เป็น safety net แต่ contract ใหม่ต้องอิง stable source/document IDs ไม่ใช่ positional index อย่างเดียว
- `src/llm/__init__.py` — reuse provider abstraction และ bounded JSON retry concept
- `tests/conftest.py` — reuse boundary mocking pattern และ deterministic fixtures

#### Transform

- `src/stages.py::score_news` -> `agents/reader.py` พร้อม typed `Fact` และ `Interpretation`
- `src/agents.py::judge_verdict` -> แนวตั้งต้นของ `agents/analyst.py` แต่รับ accepted findings เท่านั้น
- `src/pipeline.py` -> explicit `State -> State` steps พร้อม checkpoint
- `config.py` -> `pydantic-settings`, environment validation, budgets, timeouts และ database URLs
- `main.py` -> maintenance CLI: `analyze`, `replay`, `backfill`, `metrics`

#### Retire จาก V2 runtime

- `src/backtest.py`
- `aggregate_polarity()` และ `stance_from_polarity()` แบบ BUY/HOLD/SELL
- Bull/Bear/Judge role-play
- `src/stages.py::synthesize`
- `webapp.py`, `demo_ui.py` และ Jupyter rendering path
- Hugging Face/Ollama production dependencies; เก็บตัวอย่างไว้ใน `examples/local-backend/` ได้

ไฟล์ V1 ที่ retire ควรถูก tag ก่อนและลบจาก V2 dependency tree ไม่ควรปล่อยให้ import ได้โดยไม่ตั้งใจ

## 4. ประเด็นขัดกันในเอกสารที่ต้องปิดก่อนเขียน production code

เอกสาร HTML เป็น approved design bundle ไม่ใช่ runnable frontend mockup และมีจุดที่ต้องทำ resolution log ก่อน materialize เป็น `SPEC.md`

1. บทนำใช้คำว่า `INSUFFICIENT_DATA` เสมือนเป็น stance แต่ output contract ภายหลังระบุ `analysis_status=INSUFFICIENT` และ `stance=null` — ให้ยึด output contract และ governance
2. Decision Matrix D0 ระบุ provider error เป็น `FAILED` แต่ reason-code table ระบุ `NEWS_FETCH_FAILED` เป็น `INSUFFICIENT` — governance ระบุ provider/system error ต้องเป็น `FAILED`; ต้องให้มนุษย์ยืนยัน taxonomy สุดท้าย
3. Pipeline กำหนด checkpoint ทุกขั้น แต่ migration appendix ยังไม่มี checkpoint table — ต้องตัดสินใจว่าจะเพิ่ม `analysis_checkpoint` หรือเก็บ checkpoint แบบ append-only ใน object storage/JSONB
4. Guardrail กำหนด rate limit, daily quota และ budget cap แต่ schema appendix ยังไม่มี usage/session tables — ต้องเพิ่ม schema หรือเลือก managed rate-limit store
5. Appendix ระบุว่า migration/verifier ทดสอบแล้ว แต่โค้ดยังฝังอยู่ใน HTML และยังไม่ได้ materialize หรือรันใน repository นี้ — ต้องถือเป็น candidate code จนกว่า tests จริงจะผ่าน
6. Threshold เช่น dominance ratio `0.65`, fuzzy score `88`, numeric tolerance และ materiality cutoffs เป็น starting assumptions ต้อง version และ calibrate ด้วย golden dataset

รายการเหล่านี้อยู่ใน Decision Gates ช่วงท้ายเอกสารและห้ามแก้ด้วยการเดาใน implementation

## 5. Target architecture

```mermaid
flowchart TB
    U["Browser"] --> W["Next.js Web on Vercel"]
    W --> BFF["Next.js Route Handlers / BFF"]
    BFF --> API["FastAPI App on Fly.io"]
    API --> Q["PostgreSQL JobQueue"]
    Q --> WK["Worker process"]
    SCH["Scheduler 06:00 America/New_York"] --> Q
    WK --> PF["Price provider"]
    WK --> NF["Licensed news provider"]
    WK --> XF["SEC EDGAR XBRL"]
    PF --> EP["Immutable Evidence Pack"]
    NF --> EP
    XF --> EP
    EP --> RA["Pass A Reader"]
    RA --> V["Deterministic Verifier"]
    V --> AA["Pass B Analyst"]
    AA --> G["Deterministic Gate + Quality"]
    G --> DB["Neon PostgreSQL"]
    DB --> API
    API --> BFF
```

### 5.1 Boundary rules

- `core/` ต้องเป็น framework-agnostic และไม่มี network/DB/provider SDK imports
- `app/` และ `web/` ห้ามมี research decision logic
- Provider-specific branching อยู่ใน `fetchers/` และ `llm/providers/`
- Clock, filesystem, network, provider และ DB ต้อง inject/mock ได้
- ทุก pipeline step รับ immutable typed state และคืน state/version ใหม่
- API และ worker ต้อง stateless; state ที่ต้อง recovery ได้ต้องอยู่ใน DB/evidence storage
- Source text ที่แสดงใน UI คือ canonical sanitized text เดียวกับที่ verifier ใช้สร้าง offsets

### 5.2 Target repository structure

```text
.
├── SPEC.md
├── V2_IMPLEMENTATION_PLAN.md
├── domain/
│   ├── stance_rubric.md
│   ├── source_policy.yaml
│   ├── freshness_policy.yaml
│   ├── licensing_matrix.yaml
│   └── universe.yaml
├── app/
│   ├── main.py
│   ├── routes/
│   ├── dependencies.py
│   ├── schemas.py
│   └── security.py
├── core/
│   ├── models.py
│   ├── state.py
│   ├── pipeline.py
│   ├── checkpoint.py
│   ├── verifier.py
│   ├── gate.py
│   ├── quality.py
│   ├── citations.py
│   ├── normalize.py
│   ├── dedup.py
│   └── indicators.py
├── agents/
│   ├── reader.py
│   └── analyst.py
├── fetchers/
│   ├── base.py
│   ├── price.py
│   ├── news.py
│   └── financials.py
├── llm/
│   ├── base.py
│   ├── prompt_loader.py
│   └── providers/
├── infra/
│   ├── db.py
│   ├── models.py
│   ├── repositories.py
│   ├── queue.py
│   ├── worker.py
│   ├── scheduler.py
│   └── telemetry.py
├── prompts/
│   ├── reader/v1.md
│   ├── analyst/v1.md
│   ├── snippets/anti_hallucination.md
│   └── CHANGELOG.md
├── migrations/
│   └── versions/
├── scripts/
│   ├── seed_instruments.py
│   ├── replay.py
│   ├── backfill.py
│   └── golden.py
├── tests/
│   ├── unit/
│   ├── contract/
│   ├── integration/
│   ├── resilience/
│   └── golden/
├── examples/local-backend/
└── web/
    ├── app/
    ├── components/
    ├── lib/
    └── tests/
```

## 6. Runtime workflow แบบ Step-by-step

### Step 0 — Request validation และ idempotency

1. Next.js รับ symbol จาก allowlist เท่านั้น
2. BFF สร้าง signed session context และส่ง idempotency key ไป FastAPI
3. FastAPI validate symbol, MIC, request size, session quota และ budget
4. Resolve `(ticker, MIC)` เป็น internal instrument UUID
5. สร้าง deterministic `request_fingerprint`
6. ถ้ามี run เดิม fingerprint เดียวกัน ให้คืน run เดิม; หากไม่มีให้สร้าง job และตอบ `202`

### Step 1 — Resolve และ Fetch ด้วย deterministic code

1. ดึง price พร้อม raw/adjusted close, timestamp, market session และ fetch status
2. ดึง latest expected filing/XBRL ตาม CIK และ fiscal calendar
3. ดึงข่าว 7 วันตาม licensing policy
4. Validate provider response, timestamps, pagination, body size และ content type
5. Sanitize active HTML/script ก่อนสร้าง canonical text
6. คำนวณ hash และสร้าง immutable evidence records
7. แยก “ค้นสำเร็จแต่ไม่พบข่าว” ออกจาก “provider ล้มเหลว”

### Step 2 — Evidence pack

Evidence pack ต้องเป็น immutable snapshot ที่มีอย่างน้อย:

- `document_id`, `instrument_id`, `source_type`, provider
- canonical URL, publisher, title/summary
- `published_at`, `first_seen_at`, `retrieved_at`, `data_period`
- document version, accession number, content hash
- license policy, full-text permission, retention/purge policy
- dedup class/group และ fetch status
- canonical sanitized raw text หรือ explicit policy ว่าเก็บไม่ได้

Replay ต้องอ่าน snapshot นี้โดยไม่ fetch network ใหม่

### Step 3 — Pass A Reader

1. Input มี evidence ของ run ปัจจุบันเท่านั้น
2. ห้ามมี stance, reasoning, history หรือ output เก่า
3. Reader ไม่มี tools และไม่สามารถ fetch URL
4. Output ผ่าน Pydantic schema: `source_id`, `claimed_quote`, `statement`, typed `fact`, `interpretation`
5. Fact แยก `metric`, `value`, `unit`, `period`, `comparison`
6. Interpretation แยก `direction`, `materiality`, `category`
7. Malformed/refusal/truncated output ใช้ bounded retry และ typed failure reason

### Step 4 — Deterministic Verifier

1. L1 Grounding: exact -> normalized exact -> fuzzy fallback
2. Resolve span offsets กลับไปยัง canonical original text
3. L2 Numeric: value, unit, period/comparison และ metric proximity
4. Polarity/sign convention ต้องสอดคล้องกับ source wording
5. L3 Canonicalization: เก็บ source text จาก span จริง ไม่เชื่อ quote ที่ LLM สร้าง
6. Duplicate finding ถูก reject แบบอธิบายได้
7. XBRL findings เข้าผ่าน `STRUCTURED` path โดยไม่ผ่าน LLM
8. ผลลัพธ์แบ่ง accepted/rejected พร้อม reason/detail และ fuzzy fallback rate

### Step 5 — Pass B Analyst

1. โหลด `domain/stance_rubric.md` เข้า prompt จากไฟล์จริง
2. Input มี accepted findings เท่านั้น
3. ทุก material claim ใน reasoning ต้องอ้าง `[F1]`, `[N3]` หรือ evidence handle ที่ resolve ได้
4. ต้องกล่าวถึง opposing evidence เมื่อมี
5. Output เป็น typed assessment; ยังไม่ถือเป็น final จน Gate ผ่าน

### Step 6 — Deterministic Gate และ Evidence Quality

1. ตรวจ status/stance invariant
2. ตรวจ hard requirements, conflicts และ acceptable evidence
3. ตรวจ material claim citation coverage = 100%
4. ตรวจ prohibited terms และ output boundary
5. คำนวณ dominance/override ตาม versioned rubric
6. สร้าง 5 badges: completeness, citation grounding, source quality, freshness, balance
7. เก็บ internal scalar เพื่อ trend เท่านั้น
8. Fail classification ต้อง deterministic และมี reason code

### Step 7 — Persist, manifest และ response

1. Persist run, findings, checkpoints, quality และ manifest ใน transaction ที่เหมาะสม
2. Manifest ต้องมี model, prompt/rubric version, provider, config hash, git SHA, timestamps, latency, tokens และ cost
3. ห้ามเก็บ secret, cookies, raw provider payload หรือ full prompt ใน logs/manifest
4. Job ถูก mark success/failure และ lease ถูกปล่อยอย่างถูกต้อง
5. Frontend poll status แล้ว render success, insufficient และ failed เป็นคนละ state

## 7. Data model และ persistence plan

### 7.1 Core tables จาก approved design

- `instrument` — UUID master; ticker เป็น mutable business attribute
- `source_document` — provenance, hash, licensing, version, dedup และ timestamps
- `source_document_raw` — raw/canonical text แยกตาม retention policy
- `analysis_run` — status, stance, reasoning, quality, manifest, cost และ idempotency
- `finding` — typed fact + interpretation + verified span/rejection
- `job` — queue, lease, heartbeat, retry, reaper และ dead letter
- `review` — human/golden review ระดับ run หรือ finding

### 7.2 Schema additions ที่ต้องตัดสินใจใน Phase 0-2

- `analysis_checkpoint` — แนะนำให้เพิ่มเพื่อเก็บ step name, state version, attempt, state hash และ timestamp แบบ append-only
- `usage_bucket` — แนะนำให้เพิ่มสำหรับ per-session/per-IP daily quota และ budget accounting ที่ใช้ได้หลาย app instances
- `auth_session` — เพิ่มเมื่อ signed session ต้อง revoke/audit; ถ้าใช้ stateless short-lived session อาจไม่ต้องมี
- `provider_call` — อาจเก็บ metadata แยกจาก manifest หากต้อง query cost/latency ราย call; ห้ามเก็บ sensitive payload

### 7.3 Constraints ที่ต้องมี tests

- `stance IS NOT NULL` iff `analysis_status='SUCCEEDED'`
- `reason_code IS NOT NULL` เมื่อ status ไม่สำเร็จ
- request fingerprint unique
- scheduled run unique ตาม instrument + market date + schedule + config version
- finding label unique ต่อ run
- verified finding ต้องมี valid span และ rejected finding ต้องมี reject reason
- span offsets ต้องอยู่ในช่วง canonical text
- review ต้องผูก run หรือ finding อย่างน้อยหนึ่งรายการ
- migrations ต้องมี upgrade, downgrade strategy และ test บน PostgreSQL จริง

## 8. API contract เบื้องต้น

### `POST /v1/analyses`

- Request: `symbol`, `mic`, optional client idempotency key
- Response ใหม่: `202 {run_id, job_id, status_url}`
- Response ซ้ำ fingerprint เดิม: คืน run/job เดิมโดยไม่ enqueue ซ้ำ
- Validation: fixed universe, string lengths, enum, body limit, quota และ budget

### `GET /v1/analyses/{run_id}`

- ระหว่างทำงาน: job/run phase, timestamps และ safe progress message
- สำเร็จ: status, stance, reason code, reasoning, badges, citations, accepted/rejected counts และ manifest subset ที่ปลอดภัย
- Insufficient/failed: stance ต้องเป็น `null`; UI message และ retryability แยกกัน

### `GET /v1/instruments/{instrument_id}/history`

- คืน run history แบบ pagination และ deterministic ordering
- ใช้ internal UUID; ticker เป็น display field

### `GET /v1/evidence/{document_id}`

- ตรวจ authorization และ licensing policy ก่อนคืน text
- คืน canonical text, metadata และ allowed span context เท่านั้น
- ห้ามคืน full text หาก provider policy ไม่อนุญาต

### Operational endpoints

- `GET /health/live`
- `GET /health/ready`
- `GET /v1/metrics` — protected
- OpenAPI schema ต้องถูก snapshot/contract test

## 9. Web UX plan

HTML redesign เป็น design/spec document; UI ที่ต้อง implement สกัดจาก requirements ภายในเอกสารดังนี้

1. Search/Analyze — เลือกได้เฉพาะ fixed universe และแสดงนิยาม stance/disclaimer
2. Pending state — แสดง queued/running/current step โดยไม่เปิดเผย prompt หรือ internal error
3. Result header — instrument, as-of, analysis status, stance และ reason code
4. Evidence Quality — 5 badges แยกกัน พร้อม tooltip ที่ไม่ตีความเป็น probability
5. Reasoning — 3-6 ประโยคและ citations ที่คลิกได้
6. Evidence tab — accepted findings พร้อม fact/interpretation label
7. Rejected tab — สิ่งที่ถูกตัดทิ้งพร้อม reject reason เพื่อ audit
8. Missing information tab — hard requirement/quality signal ที่ขาด
9. History tab — prior runs และ stance markers บน lightweight chart
10. Source viewer — คลิก citation แล้ว highlight exact `span_start:span_end`
11. Error states — `INSUFFICIENT` และ `FAILED` ต้องใช้ข้อความ/สี/CTA ต่างกัน
12. Accessibility — keyboard navigation, semantic status, color-independent labels, responsive layout
13. Security — browser ไม่ถือ provider/API secret; client เรียก BFF same-origin

Polling แบบ bounded exponential backoff เหมาะกับ MVP มากกว่า WebSocket/SSE เพราะ job volume ต่ำและลด moving parts; ค่อยพิจารณา SSE เมื่อ telemetry แสดงว่าจำเป็น

## 10. Local development และ deployment โดยไม่ใช้ Docker Desktop

### 10.1 Local development — recommended path

```text
Terminal 1: Python .venv -> FastAPI/Uvicorn
Terminal 2: Python .venv -> worker loop
Terminal 3: Node.js -> Next.js dev server
Database : Neon development branch (recommended) หรือ native PostgreSQL via Homebrew
```

- Pin Python ใน `.python-version` และ Node ใน `.nvmrc` หลังตรวจ compatibility ของ hosting
- ใช้ `.venv` แยก Python dependencies และ lockfile ที่ reproducible
- ใช้ `npm`/`pnpm` เพียงตัวเดียวและ commit lockfile
- ใช้ `DATABASE_URL_POOLED` สำหรับ app/worker
- ใช้ `DATABASE_URL_DIRECT` สำหรับ Alembic/migration
- หากต้องทำงาน offline ให้ติดตั้ง PostgreSQL แบบ native; ห้ามใช้ SQLite ทดแทน tests ของ enum, constraint, locking และ `SKIP LOCKED`
- เพิ่ม developer commands เช่น `make dev-api`, `make dev-worker`, `make test`, `make migrate` โดย command เหล่านี้ห้ามเรียก Docker Desktop

### 10.2 Environment matrix

| Environment | Web | API/Worker | Database | จุดประสงค์ |
|---|---|---|---|---|
| Local | Next.js dev | native Python processes | Neon dev branch/native Postgres | development |
| Preview/Staging | Vercel Preview | Fly staging app + worker | Neon branch | integration/UAT |
| Production | Vercel | Fly app + worker process groups | Neon production | closed beta/production |

### 10.3 Deployment notes

- Vercel รองรับ Next.js และ Git-based preview deployments
- Fly.io รองรับ FastAPI และ process groups สำหรับ app/worker แยก Machine
- `fly deploy` ใช้ remote builder เป็น default และไม่ต้องมี Docker ติดตั้งบนเครื่อง; หลีกเลี่ยง `--local-only`
- อาจเก็บ `Dockerfile` สำหรับ production build reproducibility แต่ไม่ใช้ Docker Desktop เป็น local runtime
- Worker ต้องตั้ง `min_machines_running=1` หรือ equivalent เพื่อให้ scheduler/queue recovery ทำงานต่อเนื่อง
- เลือก region ใกล้ผู้ใช้ไทยและ database โดยวัด latency จริง; API/DB ควรอยู่ region เดียวกันหรือใกล้กัน

เอกสารทางการที่ตรวจเมื่อ 2026-08-23:

- [Fly.io remote vs local builds](https://fly.io/docs/flyctl/integrating/)
- [Fly.io deploy options](https://fly.io/docs/flyctl/deploy/)
- [Fly.io FastAPI guide](https://fly.io/docs/python/frameworks/fastapi/)
- [Fly.io process groups](https://fly.io/docs/launch/processes/)
- [Neon connection pooling and direct migration connections](https://neon.com/docs/connect/connection-pooling)
- [Next.js on Vercel](https://vercel.com/docs/frameworks/full-stack/nextjs)

## 11. Implementation roadmap — 10 สัปดาห์

### Phase 0 — Baseline, decisions และ repository safety (ก่อนสัปดาห์ 1)

**Objective:** ทำให้ V1 reproducible, ปิด spec conflicts และเตรียม V2 branch โดยไม่ทำลาย history

**Tasks**

- Tag V1 เป็น `v1-gemma-local` หลังมนุษย์อนุมัติ
- สร้าง branch `v2`
- ตั้ง Python virtual environment และติดตั้ง dev dependencies
- รัน/บันทึก test baseline จริง; reconcile ตัวเลข 67 discovered functions กับ README 84 tests
- Materialize `SPEC.md`, `domain/stance_rubric.md` และ candidate verifier/migration จาก HTML
- สร้าง decision log สำหรับข้อขัดกันในหัวข้อ 4
- Pin runtime/dependencies และเพิ่ม CI skeleton
- ย้าย local backend examples ออกจาก V2 dependency tree โดยยังเก็บ history

**Exit gate**

- V1 baseline command และผลถูกบันทึก
- Protected governance files ไม่เปลี่ยน
- Decision D-001 ถึง D-006 มีเจ้าของและกำหนดวันปิด
- Branch/CI พร้อมโดยไม่มี implementation scope เพิ่ม

**สถานะ 2026-08-23:** ทำแล้ว — branch `v2`, `.venv` + `uv.lock` (Python 3.12), V1 baseline `pytest tests/v1` = 84 passed (บันทึกใน `DECISIONS.md`), `SPEC.md`/`domain/stance_rubric.md` materialized, decision log `DECISIONS.md`, CI skeleton `.github/workflows/ci.yml`, V1 tests ย้ายไป `tests/v1/` **ยังไม่ทำ (ต้องการ owner):** tag `v1-gemma-local`, ปิด D-002/D-003/D-005/D-006 (OPEN) และยืนยัน D-001/D-004 (PROVISIONAL) **เลื่อนไปสัปดาห์ที่เกี่ยวข้อง:** candidate `core/verifier.py` (Week 4) และ migration 0001 (Week 2) ต้องมาพร้อม tests; ย้าย local backend ไป `examples/` หลัง tag

### Week 1 — Domain contract และ golden evidence packs

**Objective:** เขียนกติกาก่อนเขียน pipeline

**Deliverables**

- `SPEC.md`
- `domain/stance_rubric.md` (`rubric@v1`)
- `domain/source_policy.yaml`
- `domain/freshness_policy.yaml`
- `domain/licensing_matrix.yaml`
- `domain/universe.yaml`
- Pydantic domain models และ 10 golden evidence packs

**Tasks**

- ยืนยัน 10 US instruments พร้อม ticker, MIC, CIK, currency, timezone และ fiscal calendar
- ยืนยัน materiality, source weights, recency, verification weights, dominance และ override rules
- กำหนด error/reason taxonomy ให้ไม่ขัดกัน
- เขียน golden หมวด complete positive/negative, neutral, insufficient, conflicting, numeric error และ injection
- กำหนด acceptable stance set ไม่บังคับ exact label ในเคสกำกวม

**Exit gate:** มนุษย์ใช้ rubric ตัดสิน 10 เคสได้โดยไม่ต้องเดากติกาเพิ่ม

**สถานะ 2026-08-23: ส่งมอบครบ** — `SPEC.md`, `domain/stance_rubric.md` (`rubric@v1`), `domain/{source_policy,freshness_policy,licensing_matrix,universe}.yaml`, Pydantic models `core/models.py` + loaders `core/policies.py` + golden schema `core/golden.py`, golden 10 เคส (synthetic) ใน `tests/golden/` ครอบคลุม complete_positive ×2 · complete_negative ×2 · balanced ×2 · insufficient · conflicting · numeric_errors · injection Exit gate พิสูจน์ด้วย `tests/golden/test_golden_cases.py::test_rubric_decision_is_unambiguous` (replay decision matrix D0–D6 จาก trace ของทุกเคสตกใน acceptable set) ผลตรวจ: ruff/format ผ่าน · mypy strict ผ่าน · 296 tests ผ่าน · branch coverage 98.6% · bandit ผ่าน · pip-audit (locked set) ไม่มี vulnerability · `scripts/golden.py --check` 10/10 Universe ยืนยันกับ SEC EDGAR (XOM ถูกตัดเพราะ CIK แตก → ใช้ PG; WMT อยู่ XNAS) **Owner ยืนยันแล้ว (2026-08-24):** D-009 thresholds/materiality เป็น baseline (re-calibrate Week 5); D-002 DEFERRED ก่อน Week 4; D-010 ยังห้าม production จนตรวจ Finnhub terms

### Week 2 — PostgreSQL, migrations และ evidence persistence

**Objective:** สร้าง schema ที่บังคับ contract ได้ก่อนต่อ provider/LLM

**Deliverables**

- SQLAlchemy models, Alembic environment และ `0001_initial_schema`
- repositories สำหรับ instrument, source, run, finding, job, checkpoint และ review
- seed script สำหรับ instruments
- migration/constraint tests บน PostgreSQL จริง

**Tasks**

- แยก pooled/direct URLs
- Implement constraints/indexes/idempotency
- สร้าง immutable source persistence และ retention fields
- ตัดสิน/เพิ่ม checkpoint และ usage schema
- Test upgrade/downgrade strategy และ invalid status/stance insert

**Exit gate:** Seed 10 instruments และ persist evidence metadata ครบ; invalid status/stance ถูก DB ปฏิเสธ

**สถานะ 2026-08-24: ส่งมอบครบ** — Alembic environment (`alembic.ini`, `migrations/env.py` บังคับ `DATABASE_URL_DIRECT`), migration `0001_initial_schema` (materialize จาก approved design Appendix A) + `0002_checkpoint_and_usage` (`analysis_checkpoint` แบบ append-only พร้อม monotonic `seq`, `usage_bucket`; ปิด D-007/D-008 ตาม recommendation), `infra/{db,models,repositories}.py` (ORM mirror + repositories 8 ตัว), `scripts/seed_instruments.py` (idempotent), `scripts/dev_db.sh` (native PostgreSQL 17 ตาม D-005 fallback — ยังไม่มี Neon strings), `.env.example`, CI เพิ่ม `integration` job (postgres 17 service + `alembic upgrade head` + one-head check) ผลตรวจ: integration 39 tests ผ่านบน PostgreSQL 17.11 จริง (constraints §7.3 ครบ, downgrade→base→upgrade รอบเต็ม, ORM-vs-schema drift check), infra branch coverage 100%; ruff/format, mypy strict (core+infra), unit/contract/golden 296 ผ่าน (coverage 98.6%), bandit, pip-audit, golden 10/10 ผ่าน Exit gate พิสูจน์ด้วย `test_seed_is_idempotent_for_the_whole_universe` และ `tests/integration/test_constraints.py` **ปิดท้ายสัปดาห์:** D-003 ADOPTED (Finnhub; owner ยืนยัน 2026-08-24, production รอตรวจ terms ตาม D-010) **ยังเปิด:** resume logic ของ checkpoint มากับ pipeline Week 4–5; Neon strings ก่อนเริ่ม Week 6

### Week 3 — Provider interfaces, evidence pack และ XBRL

**Objective:** ได้ trustworthy inputs โดยไม่พึ่ง LLM

**Deliverables**

- Typed `PriceFetcher`, `NewsFetcher`, `FinancialFetcher`
- SEC EDGAR XBRL mapper 8-10 metrics
- canonicalization, content hash, dedup class และ provenance
- recorded provider fixtures สำหรับ offline tests

**Tasks**

- Implement exact instrument resolve
- แยก raw vs adjusted close และ freshness status
- Pin SEC accession/amendment และ fiscal period
- Map units/periods/signs ให้ deterministic
- Enforce licensing/retention ต่อ provider
- เพิ่ม timeout, pagination, rate limits, SSRF-safe URL policy และ content limits

**Exit gate:** Financial metrics ถูกต้อง 10/10 เมื่อเทียบกับ filing fixtures ที่มนุษย์ตรวจ

**สถานะ 2026-08-24: ส่งมอบครบ (exit gate รอ human audit)** — `core/freshness.py` (H2 session calendar XNYS + H3 expected-period resolver ปิดงานค้าง DOM-009; ตรวจกับตาราง filing จริงใน D-004 ทั้ง 10 ตัว), `core/canonical.py` (sanitize deterministic/idempotent + canonical rendering ของ structured facts ตาม R-007), `core/dedup.py` (DUPLICATE/SYNDICATED/INDEPENDENT ด้วย rapidfuzz), `fetchers/base.py` (typed protocols + `SafeHttpClient`: https-only/host-allowlist/no-redirect/size-time caps/rate limit + licensing gate fail-closed), `fetchers/financials.py` (EDGAR companyconcept mapper 9 metrics, pin accession/amendment, duration guard กัน YTD, form-kind pin), `fetchers/price.py` (yfinance dev-only ตาม licence — production/ci ถูกปฏิเสธ, raw/adj close + freshness status), `fetchers/news.py` (Finnhub headline/summary/url เท่านั้น, EMPTY≠FETCH_FAILED, dedup+labels, key ใน header ไม่อยู่ใน URL), `scripts/record_edgar_fixtures.py` + recorded fixtures จริงจาก EDGAR (`tests/fixtures/edgar/`, 364K, public domain) → replay offline 10/10 OK ทุก instrument ผลตรวจ: ruff/format ผ่าน · mypy strict (core+infra+fetchers) ผ่าน · unit/contract/golden **462 ผ่าน** (branch coverage 98.77%; fetchers/base+financials 100%) · integration 39 ผ่านบน PostgreSQL 17 (infra 100%) · bandit ผ่าน · pip-audit ไม่มี vulnerability · `scripts/golden.py --check` 10/10 Dependencies ใหม่: `httpx` (SSRF-guarded client), `rapidfuzz` (SPEC §8 verify stack) **ค้าง:** owner ตรวจ `tests/fixtures/edgar/AUDIT.md` เทียบ filing จริง 10/10 เพื่อปิด exit gate (`DATA-005`); read-edge licensing มากับ API Week 6–7

### Week 4 — Pass A Reader และ Verifier

**Objective:** เปลี่ยน untrusted text เป็น accepted/rejected findings ที่ audit ได้

**Deliverables**

- `agents/reader.py`
- versioned reader prompt/schema
- `core/verifier.py`
- `core/normalize.py`, `core/dedup.py`
- golden set 20-30 cases

**Tasks**

- Implement Pydantic structured output และ typed LLM failure
- Implement exact/normalized/fuzzy span matching
- Implement numeric/unit/metric proximity/polarity guards
- Canonicalize source text จาก span จริง
- Inject structured XBRL findings โดยไม่ผ่าน LLM
- Add Pass A memory isolation and injection tests

**Exit gate:** `numeric_fact_accuracy=100%`, `evidence_id_resolve_rate=100%` บน golden set และ metric-swap case ถูก reject

### Week 5 — Pass B, Gate, Quality และ Replay

**Objective:** สร้าง final research result ที่ deterministic boundary ครบ

**Deliverables**

- `agents/analyst.py`
- runtime rubric loader + fingerprints
- `core/gate.py`, `core/quality.py`, `core/citations.py`
- `scripts/replay.py` และ KPI report

**Tasks**

- Feed accepted findings only
- Implement D0-D6, conflict hierarchy, corroboration และ single-fact override
- Enforce citation coverage/prohibited terms
- Separate status, stance, reason code และ retryability
- Persist run manifest, tokens, latency และ cost
- Replay same snapshot โดยไม่ network

**Exit gate:** `rubric_agreement_rate>80%`, claim coverage 100% และ same-snapshot replay stability >95% บน reporting split

### Week 6 — FastAPI, JobQueue และ worker resilience

**Objective:** เปลี่ยน pipeline เป็น asynchronous web workload ที่ recover ได้

**Deliverables**

- FastAPI routes/schemas/security dependencies
- PostgreSQL `JobQueue` interface/implementation
- worker loop, lease, heartbeat, reaper, retry และ dead letter
- idempotent request flow และ health endpoints

**Tasks**

- Implement API contract ในหัวข้อ 8
- Checkpoint ทุก step และ resume โดยไม่ทำ side effect ซ้ำ
- ใช้ `FOR UPDATE SKIP LOCKED` และ stable priority ordering
- เพิ่ม failure injection tests: crash, timeout, duplicate job, lease expiry
- ทำ OpenAPI contract snapshot

**Exit gate:** Kill worker กลางงานแล้ว job กลับเข้าคิว/ทำต่อได้ และกด Analyze ซ้ำได้ run เดียว

### Week 7 — Next.js core UI

**Objective:** ทำ evidence audit path ให้ผู้ใช้ใช้งานได้จริง

**Deliverables**

- Next.js app, BFF route handlers และ typed API client
- search/pending/result/history/source viewer pages
- evidence-quality badges และ chart
- frontend unit/E2E/accessibility tests

**Tasks**

- Implement UI states 13 ข้อในหัวข้อ 9
- Citation click -> canonical span highlight
- Render fact vs interpretation อย่างชัดเจน
- ป้องกัน secret leakage และ direct browser-to-provider calls
- ทำ responsive/accessibility review

**Exit gate:** ผู้ทดสอบคลิก citation ทุก material claim แล้วเห็นข้อความต้นฉบับที่ตรง span

### Week 8 — Scheduler, security, licensing และ production provider

**Objective:** ปิด launch blockers ด้าน operations และ abuse

**Deliverables**

- Scheduler ที่ timezone-aware และ deduplicate ได้
- signed session, CSRF/origin policy, rate limit, daily quota, concurrent limit และ budget cap
- protected metrics, structured logging และ alert rules
- production price/news providers ที่ผ่าน licensing review
- Fly/Vercel/Neon staging configuration โดยไม่ใช้ Docker Desktop local runtime

**Tasks**

- Schedule 06:00 `America/New_York` และ test DST/deploy restart
- ย้ายออกจาก yfinance ใน production path
- ทำ secret/log/privacy/retention audit
- Run 7-day unattended soak test
- วัด cost/run, queue depth, latency และ provider failure rate

**Exit gate:** Staging รัน scheduled universe 7 วันติดโดยไม่ duplicate, lost job หรือ budget breach

### Week 9 — Closed beta และ golden 40

**Objective:** ตรวจ usability และ correctness ด้วยผู้ใช้จริงโดยยังจำกัดความเสี่ยง

**Deliverables**

- Closed beta 3-5 คน
- Golden dataset 40 cases
- rejection/error review dashboard หรือ report
- prompt/rubric change log จาก evidence-based feedback

**Tasks**

- Review false accept ก่อน false reject
- Classify feedback เป็น wrong read, missed info, overreach, false rejection
- ห้าม tune บน reporting split
- Re-run KPI ทั้ง 6 หลังทุก prompt/rubric change

**Exit gate:** KPI ทั้ง 6 ผ่านและไม่มี unsupported material claim

### Week 10 — Hardening, optional Pass C และ launch review

**Objective:** ปิด defect จาก beta และตัดสิน readiness

**Tasks**

- Implement Pass C เฉพาะเมื่อ beta ผ่านและ scope owner อนุมัติ
- บังคับ Pass C แก้ได้เฉพาะ `change_explanation` ห้ามแก้ stance
- Security, licensing, migration, recovery และ cost review รอบสุดท้าย
- Run launch checklist และ rollback drill
- Freeze config/prompt/rubric/model versions สำหรับ release candidate

**Exit gate:** Launch Blocker Checklist ทุกข้อมีหลักฐานและ owner sign-off

## 12. Test and evaluation strategy

### 12.1 Test layers

1. **Unit tests** — core pure functions, verifier, gate, quality, normalization, fingerprints
2. **Schema/contract tests** — Pydantic, OpenAPI, prompt loader และ provider adapters
3. **Database integration tests** — PostgreSQL enums, constraints, migrations, transactions, locks
4. **Pipeline integration tests** — offline recorded evidence packs และ fake LLM/provider seams
5. **Resilience tests** — worker crash, lease expiry, duplicate scheduler, timeout, dead letter
6. **Golden evaluation** — factual accuracy, citation resolution, rejection และ rubric agreement
7. **Frontend tests** — TypeScript, component, accessibility และ Playwright E2E
8. **Live smoke tests** — แยก manual workflow, ต้องมี explicit authorization/API keys และไม่รันใน default CI

### 12.2 KPI gates

| Metric | Target | Measurement rule |
|---|---:|---|
| `unsupported_material_claim_rate` | 0% | Golden reporting split |
| `numeric_fact_accuracy` | 100% | Typed fact เทียบ expected |
| `evidence_id_resolve_rate` | 100% | Citation -> document/span |
| `false_rejection_rate` | <5% | Human-reviewed accepted evidence |
| `same_snapshot_replay_stability` | >95% | Same immutable pack/config |
| `rubric_agreement_rate` | >80% | Acceptable stance set |

`rejection_rate`, `insufficient_rate`, `failed_rate`, `fallback_fuzzy_rate`, `cost_per_run` และ `latency_p95` เป็น diagnostic ไม่ใช่ optimization target ที่ใช้ลดความเข้มของ verifier

### 12.3 Critical regression cases

- status/stance DB and Pydantic constraints
- Pass A memory isolation
- citation coverage 100%
- exact/normalized/fuzzy span offsets
- revenue/margin metric swap
- numeric value/unit/period/proximity/sign
- XBRL structured path ไม่เรียก LLM
- prompt injection ใน news/filing
- empty news vs news fetch failure
- stale price vs provider timeout
- amended filing และ duplicate/syndicated news
- same request idempotency
- lease recovery/dead letter
- DST scheduler duplication
- secret/log/licensing policy
- source retention/purge behavior

## 13. Security, privacy, licensing และ governance

### Security controls

- Symbol/MIC allowlist และ strict input schema
- Same-origin BFF, signed session, secure/httpOnly/SameSite cookies
- CSRF/origin validation และ restricted CORS
- Per-session/per-IP rate limit, daily quota, concurrent job limit, backend budget cap
- SSRF-safe URL resolution, redirect limit, content-type/size/time limits
- Strip active content; source text เป็น data ไม่ใช่ instruction
- No tool access สำหรับ Reader/Analyst
- Secrets จาก environment/secret manager เท่านั้น
- ห้าม log prompt, raw response, key, token, cookie หรือ full source ที่เกิน policy
- Dependency/security scan และ secret scan ใน CI

### Licensing/privacy controls

- ทุก provider ต้องอยู่ใน `licensing_matrix.yaml` ก่อนใช้งาน
- บังคับ `full_text_allowed`, `storage_policy`, `retention_days`, `purge_after`
- ข่าวเก็บเฉพาะ fields ที่ license อนุญาต
- ไม่ scrape/redistribute เนื้อหาเกินสิทธิ์
- Evidence endpoint ตรวจ policy ก่อนคืน text
- Review retention และ data residency ก่อน closed beta

### Regulatory/product controls

- Disclaimer ทุกหน้า
- ไม่มี BUY/HOLD/SELL หรือราคาเป้าหมายใน runtime outputs
- ไม่ personalize ตามพอร์ต/ความเสี่ยงผู้ใช้
- Copy และ onboarding อธิบายว่า stance คือ evidence direction
- ทำ legal/compliance review ก่อนเปิดเกิน closed beta โดยเฉพาะบริบทผู้ใช้ในประเทศไทย

## 14. Observability และ operations

### Structured log fields

- `request_id`, `run_id`, `job_id`, `instrument_id`
- pipeline step, attempt, duration, status/reason code
- provider/model/prompt/config version แบบไม่รวม secret
- token/cost metadata และ retry count
- verifier match method/reject reason aggregate ไม่ log full sensitive content

### Metrics

- API request/202/error rate และ latency
- queue depth, oldest job age, running leases, reaped/dead-letter jobs
- runs by `SUCCEEDED/INSUFFICIENT/FAILED`
- provider latency/error/freshness
- LLM tokens, cost, timeout, refusal, schema invalid, truncation
- verifier accepted/rejected/fuzzy fallback
- claim coverage และ golden KPI trend
- scheduler success/duplicate prevention

### Alerts

- queue oldest age เกิน threshold
- worker heartbeat หายหรือ reaper ทำงานถี่ผิดปกติ
- daily budget ใกล้ cap
- provider failure spike หรือ data stale
- citation coverage ต่ำกว่า 100%
- scheduled universe รันไม่ครบ
- migration/health readiness fail หลัง deploy

## 15. Risk register

| Risk | Impact | Mitigation | Trigger/Evidence |
|---|---|---|---|
| ผู้ใช้ตีความเป็นคำแนะนำลงทุน | สูง | product language, prohibited-term gate, disclaimer, no personalization | forbidden-term scan/UI review |
| Provider licensing/SLA | สูง | typed adapter, licensing matrix, production provider before beta | provider review + contract |
| Verifier false accept | สูงมาก | exact-first, numeric/proximity/sign, golden numeric errors | unsupported claim >0 |
| Verifier false reject | กลาง | rejection log, golden real filings, controlled lexicon update | false rejection >=5% |
| XBRL taxonomy/amendment | สูง | limit metrics, accession pinning, real filing fixtures | mismatch in 10/10 audit |
| LLM malformed/refusal/timeout | กลาง | Pydantic, bounded retry, typed failure, cost timeout | failure metrics |
| Worker crash/duplicate job | สูง | lease, heartbeat, reaper, idempotency, checkpoints | resilience tests |
| Scheduler duplicate/DST | สูง | unique constraint, timezone-aware clock, restart tests | duplicate scheduled key |
| Prompt injection/SSRF | สูงมาก | no tools, fixed pipeline, sanitization, URL allowlist | injection/security suite |
| Raw-source retention violation | สูง | storage policy + purge job + endpoint enforcement | retention audit |
| Cost เกินงบ | กลาง | one model/provider, async quota, backend cap, token manifest | daily/monthly budget |
| Solo part-time schedule | กลาง | protect critical path, defer Pass C/UI polish | week exit gate slips |
| Spec contradiction ถูกแก้แบบเงียบ | สูง | decision log + contract tests + owner sign-off | D-001/D-002 open |
| Docker Desktop กลับมาเป็น hidden dependency | กลาง | native dev commands + CI check/docs | fresh-machine setup test |

## 16. Decision gates ที่ต้องการคำยืนยันจากเจ้าของโปรเจกต์

| ID | Decision | Recommendation | Deadline |
|---|---|---|---|
| D-001 | Provider/system error เป็น FAILED หรือบางกรณีเป็น INSUFFICIENT | ยึด governance: system/provider failure = FAILED; ข้อมูลที่ไม่มีจริงตาม valid fetch = INSUFFICIENT/NEUTRAL ตาม rubric | Phase 0 |
| D-002 | LLM provider/model สำหรับ hosted V2 | provider เดียว/model เดียวทั้ง Pass A/B; เลือกจาก structured output, data policy, cost และ Thai/English eval | Week 1 |
| D-003 | Production price/news providers | ทำ adapter ตั้งแต่ต้น; เลือก licensed provider และออกจาก yfinance ก่อน Week 8 | Week 2 |
| D-004 | Fixed 10-stock universe | ระบุ ticker+MIC+CIK ที่ coverage ดีและทดสอบ XBRL ได้ | Week 1 |
| D-005 | Local database | Neon development branch เป็น default; native PostgreSQL เป็น offline option | Phase 0 |
| D-006 | Beta authentication | signed invite/session แบบเบา; no public anonymous beta | Week 6 |
| D-007 | Checkpoint persistence | เพิ่ม append-only `analysis_checkpoint` table | Week 2 |
| D-008 | Rate-limit storage | PostgreSQL `usage_bucket` สำหรับ MVP เพื่อลด moving parts | Week 2 |
| D-009 | Rubric thresholds | เริ่ม 0.65/ค่าจาก design แต่ต้อง approve/calibrate ด้วย golden | Week 1/5 |
| D-010 | Raw source retention | กำหนดราย provider ก่อน ingest จริง | Week 1 |
| D-011 | Hosting region | วัด latency Thailand <-> API <-> DB แล้วเลือก API/DB ใกล้กัน | Week 7 |
| D-012 | Pass C | ทำหลัง closed beta ผ่านเท่านั้น; ถ้า schedule เสี่ยงให้เลื่อน | Week 9 |

## 17. Traceability matrix

| Requirement | Implementation area | Required evidence | Phase |
|---|---|---|---|
| Status แยก stance | domain models, DB, API, UI | constraint/schema/UI tests | 1-2, 6-7 |
| Material claim traceability 100% | verifier, citations, evidence endpoint | golden + E2E span test | 4-7 |
| XBRL deterministic | financial fetcher, structured finding | spy test ยืนยัน no LLM call | 3-4 |
| Pass A isolation | reader state builder | memory-isolation test | 4 |
| Pass B accepted-only | analyst input contract | rejected/raw exclusion test | 5 |
| Rubric runtime source | prompt loader/manifest | hash/version test | 5 |
| Deterministic gate/quality | core gate/quality | D0-D6 table tests | 5 |
| Async/idempotent web | API, queue, worker | duplicate/cancellation/crash tests | 6 |
| Evidence UI | Next.js source viewer | Playwright citation highlight | 7 |
| Abuse/cost controls | security/usage/telemetry | rate/quota/budget tests | 8 |
| Scheduler reliability | scheduler/job unique key | DST/restart/7-day soak | 8 |
| No Docker Desktop local runtime | setup scripts/docs | fresh-machine native setup | 0, 8 |

## 18. Master implementation checklist

วิธีใช้: ทุก checkbox ต้องแนบหลักฐานใน PR/issue เช่น test command/output, migration revision, screenshot, metric report หรือ reviewer sign-off ห้ามติ๊กจากความรู้สึกว่า “น่าจะเสร็จแล้ว”

### A. Governance และ scope

- [x] `GOV-001` สร้าง/tag V1 baseline โดยไม่แก้ history — annotated tag `v1-gemma-local` ที่ `910afe0` (owner อนุมัติ 2026-08-24), push แล้ว
- [x] `GOV-002` สร้าง branch `v2` ใน repository เดิม — 2026-08-23 จาก `910afe0`
- [ ] `GOV-003` Materialize `SPEC.md` จาก approved design และแก้ editorial inconsistency ผ่าน human review — *materialized แล้ว (`SPEC.md` + resolution log R-001…R-008); รอ owner review*
- [x] `GOV-004` Materialize `domain/stance_rubric.md` และกำหนด version — `rubric@v1` + changelog; companion `source_policy@v1`
- [ ] `GOV-005` ปิด D-001 ถึง D-006 พร้อมเจ้าของ/เหตุผล — *2026-08-24: D-001/D-003 (Finnhub)/D-004/D-005 ADOPTED, D-002 DEFERRED (ก่อน Week 4); เหลือ D-006 (Week 6)*
- [x] `GOV-006` `AGENTS.md` และ `CLAUDE.md` ยัง byte-for-byte ไม่เปลี่ยน — ไม่ถูกแตะใน Week 1 (ยัง untracked ตาม baseline)
- [ ] `GOV-007` V2 runtime ไม่มี backtest/forecast/multi-agent debate/personalization
- [x] `GOV-008` มี automated forbidden-term scan สำหรับ V2 runtime/prompts/UI — `tests/contract/test_forbidden_terms.py` (core/, domain/*.yaml, golden); ขยายไป prompts/ และ web/ เมื่อมี
- [ ] `GOV-009` ทุก threshold/calibrated constant มี config/version/source — *rubric/freshness thresholds อยู่ใน `domain/*.yaml` พร้อม version + D-009; dedup similarity thresholds (`core/dedup.py`), XBRL metric map + duration windows (`fetchers/financials.py`) เป็น module tunables ที่ documented เป็น starting assumptions แบบเดียวกับ D-009; verifier tunables ตามมา Week 4*
- [ ] `GOV-010` Definition of Done ถูกใช้เป็น PR template/release gate

### B. Reproducible local environment — no Docker Desktop

- [x] `ENV-001` Pin Python version และสร้าง `.venv` workflow — `.python-version` = 3.12, `uv sync --extra dev`
- [ ] `ENV-002` Pin Node version และ package-manager lockfile
- [x] `ENV-003` แยก runtime/dev dependencies และสร้าง reproducible lock — `pyproject.toml` (`dependencies` / `[dev]`) + `uv.lock`; V1 requirements คงเดิมจนกว่าจะ retire
- [ ] `ENV-004` API รัน native ด้วย Uvicorn command
- [ ] `ENV-005` Worker รัน native เป็น process แยก
- [ ] `ENV-006` Next.js รัน native ด้วย dev command
- [x] `ENV-007` Database ใช้ Neon dev branch หรือ native PostgreSQL โดยไม่พึ่ง Docker Desktop — `scripts/dev_db.sh` (PostgreSQL 17 ผ่าน Homebrew, cluster ใน `.pgdata/`, loopback เท่านั้น); Neon primary รอ connection strings จาก owner (D-005)
- [x] `ENV-008` Alembic ใช้ direct URL; app/worker ใช้ pooled URL — `migrations/env.py` อ่าน `DATABASE_URL_DIRECT` เท่านั้น (fail closed เมื่อไม่ตั้ง), `infra/db.py` ใช้ `DATABASE_URL_POOLED`; ตัวอย่างใน `.env.example`
- [ ] `ENV-009` Fresh-machine setup guide ผ่านการทดสอบจริง
- [ ] `ENV-010` ไม่มี dev command ใดเรียก `docker`, `docker compose` หรือ Docker Desktop

### C. Domain contracts

- [x] `DOM-001` `analysis_status` enum ครบ 3 ค่า — `core.models.AnalysisStatus`; `tests/unit/test_models.py`
- [x] `DOM-002` `stance` enum ครบ 3 ค่าและ nullable ตาม contract — `core.models.AnalysisOutcome` validator; `TestAnalysisOutcome`
- [x] `DOM-003` reason codes แยก research insufficiency จาก system failure — `REASON_CODE_STATUS` + `test_provider_failure_cannot_be_disguised_as_insufficient` (D-001)
- [x] `DOM-004` materiality categories และ thresholds ถูก approve — owner ยืนยัน 2026-08-24 เป็น baseline (D-009 ADOPTED); re-calibrate กับ golden ใน Week 5
- [x] `DOM-005` source reliability/recency/verification weights ถูก version — `source_policy@v1`; `tests/contract/test_domain_policies.py::TestSourcePolicy`
- [x] `DOM-006` dominance และ single-fact override มี test cases — golden AAPL/MSFT/PG (dominance), JNJ (override), AMZN (ratio < 0.65) + `test_rubric_decision_is_unambiguous`
- [ ] `DOM-007` conflict C1-C4 และ corroboration rule มี test cases — *C4 (golden META) และ corroboration (`test_secondary_only_material_claims_are_corroborated`, JPM N5, WMT N1) มีแล้ว; C1/C2/C3 cases ตามมาใน Week 4–5*
- [x] `DOM-008` `universe.yaml` มี 10 instruments พร้อม MIC/CIK — verified กับ SEC EDGAR 2026-08-23 (ตารางใน `DECISIONS.md` D-004)
- [x] `DOM-009` `freshness_policy.yaml` รองรับ fiscal calendar/market session — deadline/grace/52-53-week tolerance + price session rule; resolver code ส่งมอบแล้ว Week 3 (`core/freshness.py` + `tests/unit/test_freshness.py`)
- [x] `DOM-010` `licensing_matrix.yaml` ครบทุก provider — sec_edgar, finnhub_news, finnhub_price, yfinance, llm_primary, synthetic_fixture; provider ที่ `UNCONFIRMED` ถูกกันออกจาก production โดย `core/policies.py`

### D. Database และ migrations

- [x] `DB-001` Alembic environment ใช้งาน direct connection — `migrations/env.py` (`DATABASE_URL_DIRECT` เท่านั้น); CI ตรวจ head เดียว
- [x] `DB-002` Initial migration สร้าง core tables ครบ — `0001_initial_schema` (7 ตาราง + 10 enums); `test_upgrade_head_creates_every_table`
- [x] `DB-003` Internal instrument UUID เป็น FK ทุกจุด — FK ทุกตัวชี้ `instrument.id`/`run_id`/`document_id`; `job.run_id`/`analysis_checkpoint.run_id` ไม่มี FK โดยเจตนา (run row เขียนตอนจบ; comment ใน migration)
- [x] `DB-004` Status/stance CHECK constraint ทำงานจริง — `ck_stance_only_when_succeeded`; 4 tests ใน `tests/integration/test_constraints.py` (raw SQL, bypass ORM)
- [x] `DB-005` Non-success reason-code constraint ทำงานจริง — `ck_reason_code_required_on_non_success` + test
- [x] `DB-006` Request fingerprint unique และ deterministic — `uq_run_fingerprint` + `AnalysisRunRepository.record` idempotent (ON CONFLICT DO NOTHING + คืน run เดิม)
- [x] `DB-007` Scheduled job uniqueness ป้องกัน deploy/restart duplicate — partial unique `uq_job_scheduled_once` + `JobRepository.enqueue` dedup; tests ทั้ง SQL และ repository
- [x] `DB-008` Source raw text แยกตารางและรองรับ purge policy — `source_document_raw` + `purge_after` คำนวณจาก `retention_days` ที่ persist edge; licence ไม่อนุญาต full text → ไม่เขียน raw (`test_persist_withholds_raw_text_when_licence_forbids`)
- [x] `DB-009` Finding span/status/reject constraints ครบ — `ck_reject_reason_required`, `ck_numeric_fact_is_typed`, `uq_finding_label_per_run` + tests
- [x] `DB-010` Job lease/heartbeat/retry/dead-letter fields และ indexes ครบ — migration 0001 (`ix_job_claim`, `ix_job_lease_expiry`); claim/lease logic มากับ `infra/queue.py` Week 6
- [ ] `DB-011` Checkpoint persistence ถูก implement และ resume ได้ — *persistence เสร็จ: `analysis_checkpoint` append-only + `seq` monotonic, `CheckpointRepository.append/latest` + tests; "resume ได้" ต้องรอ pipeline Week 4–5*
- [x] `DB-012` Usage/quota persistence รองรับหลาย app instances — `usage_bucket` + `UsageRepository.add_usage` (atomic UPSERT); non-negative CHECK + tests
- [x] `DB-013` Upgrade/downgrade/migration tests ผ่านบน PostgreSQL จริง — `test_downgrade_to_base_removes_everything_then_upgrade_restores` + ORM drift check บน PostgreSQL 17.11; CI ใช้ postgres 17 service
- [x] `DB-014` Seed instruments 10 ตัวแบบ idempotent — `scripts/seed_instruments.py`; `test_seed_is_idempotent_for_the_whole_universe` (UUID คงเดิมหลัง re-seed)

### E. Data providers และ evidence

- [x] `DATA-001` Provider interfaces เป็น typed และ inject/mock ได้ — `fetchers/base.py` (`PriceFetcher`/`NewsFetcher`/`FinancialFetcher` protocols + result containers); ทุก adapter inject transport/clock/downloader/sleep ได้ และ contract tests ทั้งหมด offline
- [x] `DATA-002` Exact instrument resolution ด้วย ticker+MIC — `Universe.resolve` (Week 1) + `InstrumentRepository.resolve_active` (Week 2); fetchers รับ `Instrument` ที่ resolve แล้วเท่านั้น
- [x] `DATA-003` Price มี raw/adjusted close, timestamp และ freshness status — `fetchers/price.py` + `core/freshness.py::price_status` (H2, XNYS calendar); intraday bar ของ session ที่ยังไม่ปิดถูกทิ้ง (`test_partial_session_bars_are_dropped`)
- [x] `DATA-004` Latest expected financial period resolve ตาม fiscal calendar — `core/freshness.py::expected_financial_period` (deadline+grace+52/53-week tolerance; ปิดงานค้าง DOM-009); ตรวจตรงกับ filing จริงทั้ง 10 ตัวในตาราง D-004 (`tests/unit/test_freshness.py`)
- [ ] `DATA-005` XBRL mapper 8-10 metrics ผ่าน human audit 10/10 — *mapper 9 metrics ส่งมอบแล้ว (`fetchers/financials.py::METRIC_CONCEPTS`); replay บน recorded EDGAR fixtures ตรง pinned expectations 10/10 (`test_snapshot_matches_the_pinned_expectation`); **รอ owner ตรวจ `tests/fixtures/edgar/AUDIT.md` เทียบ filing จริง** — ถ้าค่าไหนไม่ใช่ headline figure ให้แก้ concept order แล้ว re-record*
- [x] `DATA-006` XBRL amendments/accession pinning มี tests — per-metric ล่าสุดตาม `(filed, accn)`; snapshot pin filing ที่ form ตรงชนิด period (10-K ที่ re-tag quarterly dividend ไม่แย่ง pin); `test_an_amendment_supersedes_the_original_filing`
- [x] `DATA-007` News “empty successful search” แยกจาก provider failure — `NewsStatus.EMPTY` เมื่อ search สำเร็จ/ไม่มีข่าว; payload ที่ parse ไม่ได้ทั้งหมด = FETCH_FAILED (`test_all_malformed_rows_are_fetch_failed_not_empty`)
- [x] `DATA-008` Canonical source text sanitize แล้ว offsets stable — `core/canonical.py::sanitize_text` deterministic + idempotent (fixed-point strip/unescape กัน `&lt;script&gt;` bypass); hash pin ใน `SourceDocument`
- [x] `DATA-009` Content hash/version ทำให้ snapshot immutable — fetchers เขียน `content_hash` ของ canonical text ทุกฉบับ; `uq_document_hash_version` + idempotent persist (Week 2); news ที่ licence ห้าม full text พิสูจน์ rebuild+hash ได้ (`test_canonical_text_is_rebuildable_from_stored_fields`)
- [x] `DATA-010` Dedup แยก duplicate/syndicated/independent — `core/dedup.py` (hash/URL → DUPLICATE, token-set ≥90 → SYNDICATED, ≥70 ต่าง publisher → INDEPENDENT; thresholds เป็น tunables แบบ D-009, recalibrate Week 5); ใช้จริงใน `fetchers/news.py`
- [ ] `DATA-011` Licensing/retention enforcement อยู่ที่ fetch/persist/read edges — *fetch edge: `require_licence` fail-closed ทุก adapter (UNCONFIRMED ห้าม production — tests); persist edge: Week 2; **read edge มากับ evidence API Week 6–7***
- [x] `DATA-012` Production path ไม่ใช้ yfinance ก่อน closed beta — licence `yfinance` = development เท่านั้น; constructor ปฏิเสธ ci/production (`test_yfinance_is_development_only`); production adapter มากับ Week 8
- [x] `DATA-013` CI tests ใช้ recorded fixtures และไม่ต้องมี network/API key — `tests/fixtures/edgar/` (EDGAR จริง, trimmed, public domain; re-record ด้วย `scripts/record_edgar_fixtures.py`) + synthetic Finnhub/yfinance fakes; contract suite ทั้งหมดวิ่งบน `httpx.MockTransport`

### F. LLM boundary และ prompts

- [ ] `LLM-001` มี provider เดียว/model เดียวใน MVP
- [ ] `LLM-002` `LLMClient -> LLMResponse` เก็บ model/tokens/cost/latency/version
- [ ] `LLM-003` Reader output validate ด้วย Pydantic
- [ ] `LLM-004` Analyst output validate ด้วย Pydantic
- [ ] `LLM-005` Retry bounded และแยก timeout/refusal/truncated/schema invalid
- [ ] `LLM-006` Reader/Analyst ไม่มี tool access
- [ ] `LLM-007` Pass A input ไม่มี history/old stance/output
- [ ] `LLM-008` Pass B input มีเฉพาะ accepted findings
- [ ] `LLM-009` Rubric โหลดจากไฟล์จริงและ manifest เก็บ hash/version
- [ ] `LLM-010` Source prompt-injection cases ไม่เปลี่ยน pipeline behavior
- [ ] `LLM-011` Logs/manifest ไม่มี full prompt/raw response/secret

### G. Verifier, Gate และ Quality

- [ ] `CORE-001` Exact span matching มาก่อน normalized/fuzzy
- [ ] `CORE-002` Fuzzy fallback ถูก log และวัด rate
- [ ] `CORE-003` Canonical text อ่านกลับจาก resolved span
- [ ] `CORE-004` Numeric value/unit/metric proximity/sign checks ครบ
- [ ] `CORE-005` Revenue/margin metric-swap regression test ผ่าน
- [ ] `CORE-006` Unknown metric/short quote/long quote/source missing ถูก reject แบบ typed
- [ ] `CORE-007` Structured XBRL finding path ไม่เรียก LLM
- [ ] `CORE-008` Accepted/rejected duplicate handling deterministic
- [ ] `CORE-009` Gate D0-D6 มี table-driven tests
- [ ] `CORE-010` Material claim citation coverage ต้อง 100%
- [ ] `CORE-011` Prohibited output terms ถูก block/retry/fail ตาม contract
- [ ] `CORE-012` Evidence Quality 5 badges คำนวณ deterministic
- [ ] `CORE-013` UI ไม่แสดง scalar quality เป็น probability/confidence

### H. Pipeline และ manifests

- [ ] `PIPE-001` Pipeline เป็น explicit typed `State -> State` functions
- [ ] `PIPE-002` ทุก step มี checkpoint และ state hash
- [ ] `PIPE-003` Resume ไม่สร้าง side effect/source/run ซ้ำ
- [ ] `PIPE-004` Final persist มี transaction/recovery strategy
- [ ] `PIPE-005` Manifest เก็บ model/prompt/rubric/provider/config/git SHA/timestamps
- [ ] `PIPE-006` Manifest เก็บ latency/tokens/cost โดยไม่เก็บ secret
- [ ] `PIPE-007` Replay ใช้ snapshot เก่าโดยไม่ fetch network
- [ ] `PIPE-008` Deterministic ordering มี stable tie-breaker
- [ ] `PIPE-009` Empty/stale/duplicate/conflicting/malformed paths มี tests

### I. API, queue และ worker

- [ ] `API-001` `POST /v1/analyses` ตอบ 202 และ idempotent
- [ ] `API-002` `GET /v1/analyses/{run_id}` แยก pending/success/insufficient/failed
- [ ] `API-003` History endpoint ใช้ UUID และ pagination
- [ ] `API-004` Evidence endpoint enforce auth/licensing/span
- [ ] `API-005` Live/readiness/metrics endpoints แยกกัน
- [ ] `API-006` OpenAPI schema มี snapshot contract test
- [ ] `JOB-001` Queue claim ใช้ locking/lease อย่างถูกต้อง
- [ ] `JOB-002` Worker heartbeat และ reaper ทำงาน
- [ ] `JOB-003` Retry bounded พร้อม next-attempt policy
- [ ] `JOB-004` Dead letter เก็บ safe error metadata
- [ ] `JOB-005` Kill-worker recovery test ผ่าน
- [ ] `JOB-006` Concurrent Analyze requests สร้าง run เดียว

### J. Web frontend

- [ ] `WEB-001` Browser เรียก BFF same-origin และไม่เห็น backend/provider secret
- [ ] `WEB-002` Search จำกัด fixed universe
- [ ] `WEB-003` Pending/progress UI รองรับ queue/worker states
- [ ] `WEB-004` Status/stance/reason code แสดงตาม contract
- [ ] `WEB-005` Evidence Quality แสดง 5 badges
- [ ] `WEB-006` Reasoning material claims ทุกข้อคลิก citation ได้
- [ ] `WEB-007` Source viewer highlight exact span
- [ ] `WEB-008` Accepted และ rejected findings แยก tabs
- [ ] `WEB-009` History/missing information/chart ทำงาน
- [ ] `WEB-010` Fact และ interpretation แสดง label ต่างกัน
- [ ] `WEB-011` `INSUFFICIENT` และ `FAILED` มี copy/CTA ต่างกัน
- [ ] `WEB-012` Disclaimer และ stance definition ปรากฏทุกหน้าที่เกี่ยวข้อง
- [ ] `WEB-013` Responsive, keyboard และ accessibility checks ผ่าน
- [ ] `WEB-014` Playwright E2E citation-to-span test ผ่าน

### K. Security, licensing และ cost controls

- [ ] `SEC-001` Signed beta session และ secure cookie policy
- [ ] `SEC-002` CSRF/origin validation และ restricted CORS
- [ ] `SEC-003` Symbol/type/length/enum/body-size validation
- [ ] `SEC-004` Rate limit, daily quota, concurrent-job limit
- [ ] `SEC-005` Backend budget cap หยุด enqueue/call ก่อนเกินงบ
- [ ] `SEC-006` SSRF-safe URL allowlist/redirect/content controls — *fetch layer เสร็จ Week 3: `SafeHttpClient` (https-only, exact host allowlist, no userinfo/port/IP-literal, no redirect, content-type/size/time caps, rate limit) + tests; ส่วน API/BFF ตามมา Week 6–7*
- [ ] `SEC-007` Secret scan และ dependency audit ใน CI
- [ ] `SEC-008` Logs ไม่มี keys/tokens/cookies/full prompts/raw sensitive payload
- [ ] `LIC-001` ทุก source มี license/storage/retention policy
- [ ] `LIC-002` Purge job และ evidence-read policy ผ่าน tests
- [ ] `LIC-003` Production providers ผ่าน licensing review
- [ ] `REG-001` Forbidden investment-advice language scan ผ่าน
- [ ] `REG-002` Legal/compliance review ก่อนขยายจาก closed beta

### L. Evaluation และ operations

- [x] `QA-001` Golden 10 cases ก่อน pipeline — `tests/golden/` (synthetic, 7 หมวด) + `scripts/golden.py --check` 10/10
- [ ] `QA-002` Golden 20-30 cases ก่อน/ระหว่าง Verifier+Pass B
- [ ] `QA-003` Golden 40 cases ก่อน launch review
- [ ] `QA-004` Unsupported material claim rate = 0%
- [ ] `QA-005` Numeric fact accuracy = 100%
- [ ] `QA-006` Evidence ID resolve rate = 100%
- [ ] `QA-007` False rejection rate <5%
- [ ] `QA-008` Replay stability >95%
- [ ] `QA-009` Rubric agreement >80%
- [ ] `OPS-001` Structured logs/metrics fields ครบ
- [ ] `OPS-002` Queue/worker/provider/LLM/cost alerts พร้อม
- [ ] `OPS-003` Scheduler DST/restart/idempotency tests ผ่าน
- [ ] `OPS-004` 7-day unattended staging soak ผ่าน
- [ ] `OPS-005` Backup/restore และ rollback drill ผ่าน

### M. Deployment และ launch

- [ ] `DEP-001` Vercel Preview/Production config แยก environment
- [ ] `DEP-002` Fly app/worker process groups แยก scale/health
- [ ] `DEP-003` Fly deploy ใช้ remote builder; local setup ไม่ต้องมี Docker Desktop
- [ ] `DEP-004` Worker มี minimum running capacity สำหรับ scheduler/reaper
- [ ] `DEP-005` Neon staging/production branches และ pooled/direct secrets ถูกต้อง
- [ ] `DEP-006` Migrations รันเป็น controlled release step
- [ ] `DEP-007` API/DB region และ latency ถูกวัดจากประเทศไทย
- [ ] `DEP-008` Release candidate pin git/config/prompt/rubric/model/provider versions
- [ ] `DEP-009` Rollback ไม่ทำลาย evidence/manifests และ schema compatible
- [ ] `LAUNCH-001` Closed beta จำกัด 3-5 users และมี invite control
- [ ] `LAUNCH-002` Launch Blocker Checklist ทุกข้อมี evidence/sign-off
- [ ] `LAUNCH-003` Known limitations, runbook และ incident contacts พร้อม

## 19. Launch blocker checklist — final gate แบบย่อ

- [ ] `stance_rubric.md` ถูก approve, version และโหลดเข้า prompt จริง
- [ ] Status/stance/reason-code contract ถูกบังคับทั้ง Pydantic และ DB
- [ ] Verifier exact span + numeric/unit/proximity/sign ทำงาน
- [ ] Financial facts มาจาก XBRL deterministic path เท่านั้น
- [ ] Gate แยก hard requirements, quality signals และ system failure ถูกต้อง
- [ ] Pass A memory isolation มี automated test
- [ ] Licensing matrix ครบและ production ไม่ใช้ yfinance
- [ ] Internal instrument UUID เป็น FK
- [ ] Lease/heartbeat/reaper/dead letter ผ่าน crash test
- [ ] Idempotency ผ่าน concurrent-click test
- [ ] Rate limit, daily quota, concurrent limit และ budget cap อยู่ backend
- [ ] Golden 40 cases และ KPI 6 ตัวผ่าน
- [ ] Citation-to-span E2E 100%
- [ ] Disclaimer ทุกหน้าและ forbidden language scan ผ่าน
- [ ] Security/licensing/retention review ผ่าน
- [ ] 7-day unattended staging soak ผ่าน
- [ ] Local developer setup รันครบโดยไม่ใช้ Docker Desktop

## 20. Definition of Done สำหรับแต่ละ PR

PR ถือว่าเสร็จเมื่อ:

1. Contract และ invariant ที่เกี่ยวข้องยังถูกต้อง
2. Diff เล็กและ coherent; ไม่มี opportunistic refactor
3. Schema/state/API/config/prompt/docs/tests ที่เกี่ยวข้องเปลี่ยนพร้อมกัน
4. Happy, boundary, negative, timeout/malformed และ recovery paths มี tests ตามความเสี่ยง
5. Tests ที่รายงานถูก run จริง พร้อม command และผล
6. ไม่มี secret, licensing regression หรือ sensitive logging
7. Manifest/observability เพิ่มตาม behavior ใหม่
8. Migration มี upgrade/downgrade strategy และ compatibility note
9. Reviewer สามารถ trace requirement -> code -> test -> evidence ได้
10. `AGENTS.md` และ `CLAUDE.md` ไม่ถูกแก้

## 21. Recommended first execution slice

เริ่มจาก vertical slice ที่เล็กแต่พิสูจน์ invariant สำคัญที่สุด:

1. ปิด D-001 ถึง D-006
2. Materialize SPEC/rubric และสร้าง golden 3 เคสแรก
3. สร้าง typed domain models + `core/verifier.py`
4. รัน verifier กับ static canonical documents โดยยังไม่มี DB/LLM
5. เพิ่ม PostgreSQL schema และ persist verified span
6. ทำ minimal evidence API + minimal Next.js source viewer
7. พิสูจน์ end-to-end ว่า click `[F1]` highlight span จริง

Vertical slice นี้ยังไม่ต้องมี scheduler, full universe หรือ production provider แต่ต้องไม่มี BUY/HOLD/SELL และต้องไม่ใช้ Docker Desktop เมื่อรัน local หาก slice นี้พิสูจน์ citation path ไม่ได้ ให้หยุด feature expansion และแก้ evidence model ก่อน


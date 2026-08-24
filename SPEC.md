# SPEC.md — AI-Agentic Equity Research V2

| | |
|---|---|
| Spec version | v2.0 (materialized 2026-08-23 from `../AI-Agentic-Equity-Research-Redesign-v2.html`) |
| Status | Approved design; editorial conflicts resolved per `DECISIONS.md` (R-001…R-008). D-001/D-004/D-005/D-009 adopted by owner 2026-08-24; D-002 deferred to before Week 4 |
| Repo | `AI-Agentic-Equity-Research` — branch `v2` |
| Constraint | 1 developer · part-time · < 1,500 THB/เดือน · closed beta ภายใน 10 สัปดาห์ · local dev ไม่ใช้ Docker Desktop |
| Companion contracts | `domain/stance_rubric.md` · `domain/*.yaml` · `core/models.py` · `V2_IMPLEMENTATION_PLAN.md` · `DECISIONS.md` |

เอกสารนี้เป็นด่านกัน scope creep: ฟีเจอร์ที่ไม่ช่วยให้ผู้ใช้ **ตรวจสอบสิ่งที่ระบบพูด** ได้ = เลื่อน

## 1. Scope

### 1.1 ระบบนี้ทำอะไร

รวบรวมข้อมูลสาธารณะของหุ้นหนึ่งตัว — ข่าว 7 วัน · งบการเงินรอบล่าสุด (XBRL) · ราคาและ indicator —
ให้ LLM อ่านและสกัดข้อเท็จจริงที่ **ตรวจสอบย้อนกลับได้ทุกข้อด้วยโค้ด** แล้วสรุปเป็นมุมมองเดียว
พร้อมหลักฐานที่ผู้ใช้คลิกดูต้นฉบับได้

### 1.2 นิยามที่ยึดตลอดโปรเจกต์ (เปลี่ยนไม่ได้)

> **stance = "หลักฐานที่ผ่านการตรวจสอบในรอบนี้เอียงไปทางไหน"**
> stance ≠ "ราคาจะขึ้นหรือลง"

ประโยคนี้ต้องปรากฏใน UI ทุกหน้า · ใน system prompt ทุกไฟล์ · ใน README

### 1.3 Output Contract

Output แยกเป็น 2 field ที่ห้ามรวมกัน (บังคับด้วย `core.models.AnalysisOutcome` และ CHECK constraint ใน DB)

```json
{ "analysis_status": "SUCCEEDED",    "stance": "BULLISH", "reason_code": null }
{ "analysis_status": "INSUFFICIENT", "stance": null, "reason_code": "LATEST_FINANCIAL_PERIOD_UNAVAILABLE" }
{ "analysis_status": "FAILED",       "stance": null, "reason_code": "LLM_PROVIDER_TIMEOUT" }
```

- `analysis_status` ∈ `SUCCEEDED | INSUFFICIENT | FAILED`
- `stance` ∈ `BULLISH | NEUTRAL | BEARISH` และมีค่าได้ **ก็ต่อเมื่อ** `analysis_status = SUCCEEDED`
- `reason_code` บังคับเมื่อไม่ใช่ `SUCCEEDED` และผูกกับ status เดียว (รายการใน rubric §6)
- `INSUFFICIENT` เป็นข้อสรุปเชิง research ที่ถูกต้อง; provider/system failure เป็น `FAILED` เสมอ (D-001)
- วิธีตัดสิน stance อยู่ใน `domain/stance_rubric.md` — ไฟล์นั้นคือ source of truth ไม่ใช่ prompt

### 1.4 ระบบนี้ไม่ทำอะไร (ขอบเขตที่ห้ามเลื่อน)

| ไม่ทำ | เหตุผล |
|---|---|
| พยากรณ์ราคา · price target · fair value · DCF | เกิน scope และเป็น over-claim ที่อันตรายที่สุด |
| คำแนะนำซื้อ/ถือ/ขาย | เป็นคำแนะนำการลงทุน มีนัยเชิงกำกับดูแล |
| Backtest / วัดผลตอบแทน | ไม่มีการพยากรณ์ให้วัด |
| ML model ทุกชนิด | เน้นเรียก API ตามข้อกำหนดโปรเจกต์ |
| Multi-agent debate / investment committee | ต้นทุนสูง ผลตอบแทนต่ำกว่า verifier ตัวเดียว |
| Personalization ตามพอร์ตผู้ใช้ | เส้นแบ่งสำคัญทางกฎหมาย |
| หุ้นไทย (MVP) | เลื่อนไป Phase 2 — เริ่มด้วย US เพราะมี EDGAR XBRL ฟรีและ structured |

GOV-008: มี automated scan คำต้องห้ามใน runtime code, policy files และ golden expectations
(`tests/contract/test_forbidden_terms.py`)

### 1.5 MVP Boundary

- Universe: 10 หุ้น US ตาม `domain/universe.yaml` (D-004, verified กับ SEC EDGAR 2026-08-23)
- LLM: provider เดียว โมเดลเดียว ทั้ง Pass A และ Pass B (คนละ prompt) — ยังไม่ทำ model routing (D-002 DEFERRED — owner ตัดสินก่อนเริ่ม Week 4)
- ไม่มี provider สำรอง · ไม่มี Pass C ก่อน beta · ไม่มี pgvector

## 2. เกณฑ์ความสำเร็จ

ไม่ใช่ "ทำนายแม่นแค่ไหน" แต่คือ

> "ทุก material claim ที่ระบบพูด มีหลักฐานในเอกสารต้นฉบับ 100% หรือไม่
> และระบบกล้าตัดสิ่งที่ตรวจไม่ได้ทิ้งหรือไม่"

วัดได้ทุกวันบน golden cases ไม่ต้องรอตลาด

## 3. Architecture

```
Browser → Next.js (Vercel) — UI + BFF route handlers (ซ่อน key, CSRF, no CORS)
       → FastAPI (Fly.io, stateless) — auth เบา · rate limit · quota · budget cap
           POST /v1/analyses → 202 {run_id} · GET /v1/analyses/{run_id}
           GET /v1/instruments/{id}/history · GET /v1/evidence/{doc_id}
           GET /v1/metrics (protected) · GET /health
       → PostgreSQL job table (FOR UPDATE SKIP LOCKED + lease + heartbeat + reaper)
       → Worker (process แยก, min_machines_running=1; APScheduler 06:00 ET → 10 หุ้น)
```

Pipeline = step functions `State → State` + checkpoint ทุกขั้น (LLM อยู่แค่ ② และ ④):

| ขั้น | หน้าที่ | LLM? |
|---|---|---|
| ① RESOLVE + FETCH | instrument resolve (internal UUID) · price raw/adj close + fetch status · financials → XBRL structured facts **สร้าง finding ด้วยโค้ด** · news ตาม licensing matrix | ไม่ |
| EVIDENCE PACK | immutable snapshot + `content_hash` (`core.models.EvidencePack`) — replay อ่านจากตรงนี้เท่านั้น | ไม่ |
| ② PASS A Reader | `prompts/reader/` → finding {`source_id`, `claimed_quote`, typed `fact`, `interpretation`} — fact (ตรวจได้) แยกจาก interpretation (ตรวจไม่ได้) ใน schema | ใช่ |
| ③ VERIFIER | `core/verifier.py` — L1 grounding (exact → normalized → fuzzy fallback) · L2 numeric (value/unit/proximity/polarity) · L3 canonical (เก็บ text จาก span ทิ้ง quote ที่ LLM พิมพ์) → ACCEPTED \| REJECTED | ไม่ |
| ④ PASS B Analyst | `prompts/analyst/` + rubric โหลดจากไฟล์ — เห็นเฉพาะ accepted findings · ไม่เห็น stance เก่า → stance + reasoning อ้าง `[Fn]` ทุก material claim | ใช่ |
| ⑤ GATE | `core/gate.py` — hard requirement → INSUFFICIENT · system failure → FAILED · quality signal → badge · dominance/override ตาม rubric | ไม่ |
| ⑥ EVIDENCE QUALITY | 5 badges + internal scalar | ไม่ |
| ⑦ PASS C (optional, หลัง beta) | อธิบายการเปลี่ยนจาก 3 runs ก่อนหน้า — **ห้ามแก้ stance** | ใช่ |
| ⑧ PERSIST + MANIFEST | models · prompt/rubric versions · providers · config hash · git SHA | ไม่ |

STRUCTURED findings อ้างบรรทัด fact ใน canonical rendering ของ filing document
(`<metric> <period> <comparison>: <value> <unit>`) จึงมี span/`source_text` ให้ UI highlight ได้เหมือน finding อื่น (R-007)

Boundary rules: `core/` framework-agnostic ไม่มี network/DB/provider import · `app/` และ `web/` ไม่มี
research decision logic · provider branching อยู่ใน `fetchers/` และ `llm/providers/` · clock/filesystem/
network/provider/DB inject ได้ · API และ worker stateless

## 4. Data Model (สรุป — รายละเอียดใน migration 0001, Week 2)

| ตาราง | หน้าที่ | จุดที่ห้ามพลาด |
|---|---|---|
| `instrument` | instrument master | `id` UUID เป็น FK ทุกที่ ห้ามใช้ ticker · เก็บ mic, cik, currency, timezone, active_from/to |
| `source_document` | provenance ของทุกเอกสาร | `content_hash` + `document_version` unique · แยก `published_at` / `first_seen_at` / `retrieved_at` · `license_policy` · `data_period` · `dedup_class` |
| `source_document_raw` | raw/canonical text แยกตาราง | archive/purge ตาม retention โดยไม่แตะ query หลัก |
| `analysis_run` | ผลลัพธ์ + manifest | CHECK `stance IS NOT NULL ⟺ status = 'SUCCEEDED'` · reason code บังคับเมื่อไม่สำเร็จ · `request_fingerprint` unique |
| `finding` | fact + interpretation + verification | `span_start/end` · `source_text` (จาก span) vs `claimed_quote` (จาก LLM) · reject reason บังคับเมื่อ REJECTED · numeric fact ต้อง typed |
| `job` | queue + recovery | lease · heartbeat · attempt · dead letter · unique สำหรับ scheduled run |
| `review` | golden/human review | ผูกกับ run หรือ finding · `error_class` |
| `analysis_checkpoint` (D-007) | append-only checkpoint ต่อ step | step name · state version · state hash |
| `usage_bucket` (D-008) | quota/budget accounting | ใช้ได้หลาย app instances |

Pydantic contract ของค่าที่ข้าม trust boundary อยู่ใน `core/models.py`; enum ต้องตรงกับ DB enum

## 5. Guardrails

| ชั้น | กลไก | ป้องกัน | LLM? |
|---|---|---|---|
| G0 Boundary ★ | Reader/Analyst ไม่มี tool access · pipeline เป็น fixed state machine · source text เป็น data เท่านั้น · URL fetcher ใช้ allowlist · strip HTML/script · จำกัด tokens + retries | prompt injection (security boundary จริง) | ไม่ |
| G1 Detection | regex จับ pattern injection → log + flag เท่านั้น | สัญญาณเตือน | ไม่ |
| G2 Schema | Pydantic บังคับ `source_id` + `claimed_quote` + typed fact ทุก finding (`core.models.RawFinding`) | อ้างลอย | ไม่ |
| G3 Verify ★★ | 3 ชั้นใน `core/verifier.py` → ไม่ผ่าน = ตัดทิ้ง ไม่ใช่ flag | หลอนตัวเลข/คำพูด/สลับ metric | ไม่ |
| G4 Prompt | เห็นเฉพาะ accepted findings · ห้ามใช้ความรู้จาก pretraining · ทุก material claim อ้าง `[Fn]` · INSUFFICIENT เป็นคำตอบที่ถูกต้อง | ดึงข้อมูลในโมเดลมาปน | LLM (คุมด้วย G5) |
| G5 Gate | hard requirement บล็อก · quality signal ไม่บล็อก · แยก FAILED ออกจาก INSUFFICIENT | agent มั่นใจเกินหลักฐาน | ไม่ |
| G6 Output | material claim coverage 100% ไม่งั้น reject + retry · ห้ามคำต้องห้าม · disclaimer ทุกหน้า | over-claim + ความเสี่ยงกำกับดูแล | ไม่ |
| G7 Abuse | per-IP rate limit · daily quota · concurrent job limit · symbol allowlist · body size limit · CSRF · budget cap ที่ backend · `/metrics` protected | LLM budget หมดจาก abuse | ไม่ |

## 6. Evidence Quality

แสดงบน UI เป็น **5 badges แยกกัน** ไม่ใช่คะแนนรวมตัวเดียว (ADR 006) vocabulary v1:

| Badge | ค่า |
|---|---|
| Data completeness | `COMPLETE` (hard requirement ครบ) · `INCOMPLETE` |
| Citation grounding | `PASS` (material claim coverage = 100%) · `FAIL` |
| Source quality | `PRIMARY_AND_SECONDARY` · `PRIMARY_ONLY` · `SECONDARY_ONLY` · `NONE` |
| Freshness | `CURRENT` (ทุกแหล่งอยู่ใน threshold ของ `freshness_policy.yaml`) · `STALE` |
| Evidence balance | `MIXED` · `POSITIVE_ONLY` · `NEGATIVE_ONLY` · `NO_MATERIAL_EVIDENCE` |

scalar 0–100 ยังคำนวณและเก็บใน `analysis_run.evidence_quality` JSONB แต่ไม่แสดงเด่นบน UI —
ใช้ sort/filter และ track trend เท่านั้น

## 7. การวัดผล

### 7.1 KPI — วัดบน golden cases เท่านั้น (ADR 007)

| Metric | เป้า |
|---|---|
| `unsupported_material_claim_rate` | 0% |
| `numeric_fact_accuracy` | 100% |
| `evidence_id_resolve_rate` | 100% |
| `false_rejection_rate` | < 5% |
| `same_snapshot_replay_stability` | > 95% |
| `rubric_agreement_rate` (stance อยู่ใน acceptable set) | > 80% |

### 7.2 Diagnostic — ดูอย่างเดียว ห้ามตั้งเป็นเป้า

`rejection_rate` · `insufficient_rate` · `failed_rate` · `fallback_fuzzy_rate` · `cost_per_run` · `latency_p95`
— เป้าแบบ "rejection_rate < 8%" สร้าง perverse incentive ให้ลดความเข้มของ verifier

### 7.3 Golden Dataset

| ช่วง | จำนวน | หมวดที่ต้องมี | สถานะ |
|---|---|---|---|
| สัปดาห์ 1 | 10 | complete_positive · complete_negative · balanced · insufficient · conflicting · numeric_errors · injection | ✅ `tests/golden/` (synthetic) |
| ก่อนเขียน Pass B (สัปดาห์ 4) | 20–30 | + real snapshots · missing_data | |
| ก่อน closed beta (สัปดาห์ 9) | 40 | + ทุกหมวดจากข้อมูลจริง | |

รูปแบบไฟล์: `tests/golden/README.md` · schema: `core/golden.py` · validator: `scripts/golden.py --check`

### 7.4 Improvement Loop

- Rejection log → หา cluster ของ `reject_reason × metric` → แก้ prompt/playbook
- `scripts/replay.py` → รัน prompt ใหม่บน golden + snapshot เก่า → เทียบ KPI ทั้ง 6 → ไม่ผ่าน = ไม่ merge
- Reviewed lessons (หลัง beta) → เก็บเฉพาะบทเรียนที่ human approve เป็น few-shot ไม่ใช่ raw stance เก่า

## 8. Tech Stack + API ภายนอก

| ชั้น | เลือก |
|---|---|
| Frontend | Next.js + TypeScript + Tailwind + shadcn/ui + lightweight-charts |
| Backend | FastAPI + Pydantic v2 + SQLAlchemy 2.0 + Alembic |
| Agent | ไม่มี framework — step functions + provider SDK ตรง (ADR 001) |
| Prompt | `prompts/{reader,analyst}/v*.md` + `playbooks/` + `snippets/` + `CHANGELOG.md` |
| DB | PostgreSQL (Neon) — pooled URL สำหรับ app/worker · direct URL สำหรับ Alembic |
| Queue | Postgres job table + lease/heartbeat/reaper หลัง `JobQueue` interface (ADR 003) |
| Verify | rapidfuzz + re — ไม่มี ML |
| Deploy | Fly.io (web + worker แยก machine, remote builder) + Vercel |
| CI | GitHub Actions — ruff · mypy · pytest + coverage · golden check · bandit · pip-audit |
| Local dev | `uv` + `.venv` (Python 3.12) · Node LTS · Neon dev branch หรือ native PostgreSQL — **ไม่มี Docker Desktop** |

| ใช้ทำอะไร | MVP | ก่อน beta | licensing |
|---|---|---|---|
| ราคา | yfinance (development เท่านั้น) | ต้องย้าย → Finnhub / Twelve Data (D-003) | yfinance = unofficial scraper + personal use → launch blocker R2 |
| งบ (US) | SEC EDGAR XBRL | เหมือนเดิม | public domain · fair-access policy (UA + ≤10 req/s) |
| ข่าว | Finnhub | เหมือนเดิม | headline + summary + url เท่านั้น ห้าม scrape บทความเต็ม |
| LLM | provider เดียว (D-002) | เหมือนเดิม | log token + cost ทุก call ห้ามเก็บ full prompt |

ทุก provider ต้องมีรายการใน `domain/licensing_matrix.yaml`; provider ที่ `review_status: UNCONFIRMED`
ใช้ได้เฉพาะ development/CI ต้นทุนประมาณ: LLM 300–900 ฿/ด. · hosting 200–400 ฿/ด. · DB free tier

## 9. ความเสี่ยง

| # | ความเสี่ยง | มาตรการ |
|---|---|---|
| R1 | ผู้ใช้ตีความเป็นคำแนะนำลงทุน (ก.ล.ต. กำกับ) | ห้ามคำแนะนำซื้อ/ขาย · ไม่ personalize · disclaimer เด่น · ตรวจกับผู้เชี่ยวชาญกฎหมายก่อนเปิดสาธารณะ |
| R2 | yfinance ToS + ไม่มี SLA | launch blocker — ย้าย provider ในสัปดาห์ 8 |
| R3 | Verifier ปล่อยผ่านการตีความผิด | proximity guard + typed fact + golden `numeric_errors` |
| R4 | XBRL taxonomy/amendment ซับซ้อน | จำกัด 8–10 metric · pin accession · ทดสอบเทียบ filing จริง 10/10 · ตัด XOM (CIK แตก) ออกจาก universe |
| R5 | LLM structured output ล้มเหลว | validation + bounded retry + failure classification → `FAILED` ไม่ใช่ `INSUFFICIENT` |
| R6 | Worker ตายกลางงาน | lease + heartbeat + reaper + dead letter |
| R7 | Scheduler รันซ้ำตอน deploy | unique `(instrument_id, market_date, schedule_name, config_version)` |
| R8 | Fly scale-to-zero ฆ่า scheduler | worker แยก machine + `min_machines_running=1` + heartbeat ลง DB |
| R9 | ลิขสิทธิ์ข่าว | licensing matrix + เก็บเฉพาะที่ API อนุญาต + ไม่ scrape |
| R10 | Syndicated news นับเป็นหลายแหล่ง | dedup `ORIGINAL/DUPLICATE/SYNDICATED/INDEPENDENT` + corroboration rule |
| R11 | Anchoring จาก memory | Pass A ไม่เห็นอดีต (บังคับใน code review + test) |
| R12 | Scope creep | เกณฑ์เดียว: feature ที่ไม่ช่วยให้ผู้ใช้ตรวจสอบสิ่งที่ระบบพูด = เลื่อน |

## 10. Roadmap และ 11. Launch Blockers

Roadmap 10 สัปดาห์, master checklist และ launch blocker checklist อยู่ใน `V2_IMPLEMENTATION_PLAN.md`
§11, §18, §19 (แหล่งเดียว ไม่ทำซ้ำที่นี่) เส้นตายที่ห้ามเลื่อน: สัปดาห์ 1 (rubric) · สัปดาห์ 4 (verifier) ·
สัปดาห์ 8 (scheduler + ออกจาก yfinance)

## 12. แผนแปลงจาก Repo เดิม

ทำ controlled rewrite บน branch `v2` ใน repo เดิม (เก็บ history) ตาม `V2_IMPLEMENTATION_PLAN.md` §3.4
และ §12 ของ design: reuse provider-wrapper pattern / normalization / `tests/conftest.py` mocking pattern ·
transform `score_news` → `agents/reader.py`, `judge_verdict` → `agents/analyst.py` · retire backtest,
Bull/Bear/Judge, Gradio, local-model production path V1 tests ถูกย้ายไป `tests/v1/` เพื่อไม่ให้ V2 tests
พึ่ง V1 dependencies; V1 code ยังรันได้จนกว่าจะถูก tag และ retire

## Appendix — Architecture Decision Records

| ADR | ตัดสินใจ | เหตุผล |
|---|---|---|
| 001 | ไม่ใช้ agent framework | pipeline linear · ต้องการ determinism สำหรับ replay · ย้ายไป LangGraph ทีหลังได้ 1–2 ชม. |
| 002 | โมเดลเดียวทั้ง 2 pass ใน MVP | ลด variance + cost · แยกเมื่อ eval พิสูจน์ว่าคุ้ม |
| 003 | Postgres job queue ไม่ใช่ Celery | 30 job/วัน · ลด moving parts · มี `JobQueue` interface กันไว้ |
| 004 | Financial facts ไม่ผ่าน LLM | XBRL เป็น typed fact อยู่แล้ว · ให้ LLM อ่านคือเพิ่มความเสี่ยงโดยไม่ได้อะไร |
| 005 | Two-pass memory (A ตัดสิน / C อธิบาย) | ได้ความต่อเนื่องโดยไม่มี anchoring |
| 006 | Evidence Quality badges แทน composite score เด่น | กัน false precision · ยังเก็บ scalar ไว้ track trend |
| 007 | KPI วัดบน golden ไม่ใช่ production | กัน reward hacking ที่ทำ verifier ให้อ่อน |

## Resolution log (design → spec)

รายละเอียดและสถานะใน `DECISIONS.md` สรุปสิ่งที่ spec ฉบับนี้ต่างจาก HTML:

| # | ประเด็นใน design | Resolution |
|---|---|---|
| R-001 | บทนำใช้ `INSUFFICIENT_DATA` เป็น stance | ยึด output contract: `analysis_status=INSUFFICIENT`, `stance=null` |
| R-002 | `NEWS_FETCH_FAILED` เป็น INSUFFICIENT ใน rubric แต่ governance บอก provider error = FAILED | FAILED (D-001); เพิ่ม `PRICE_FETCH_FAILED`, `FINANCIALS_FETCH_FAILED` |
| R-003 | ไม่มี checkpoint table | เพิ่ม `analysis_checkpoint` append-only (D-007, Week 2) |
| R-004 | ไม่มี usage/session table | เพิ่ม `usage_bucket` (D-008, Week 2) |
| R-005 | verifier/migration ใน HTML "ทดสอบแล้ว" | ถือเป็น candidate code จนกว่า tests ใน repo ผ่าน (Week 2/4) |
| R-006 | thresholds 0.65 / fuzzy 88 / tolerance / grace days | version ใน `domain/*.yaml` · ต้อง approve + calibrate (D-009) |
| R-007 | materiality เป็น enum HIGH/MEDIUM/LOW ใน DB แต่สูตรน้ำหนักใช้ตัวเลข; STRUCTURED finding ไม่มี span | HIGH/MEDIUM/LOW = 1.0/0.6/0 · STRUCTURED อ้าง fact line ใน canonical rendering ของ filing |
| R-008 | ตัวอย่าง rubric เคส A ขัดกับ corroboration rule (ข่าวทั่วไปชิ้นเดียวได้น้ำหนัก) | ตัวอย่างใช้ IR release; แหล่งอิสระที่ตัวเลขไม่ตรง → C4 |

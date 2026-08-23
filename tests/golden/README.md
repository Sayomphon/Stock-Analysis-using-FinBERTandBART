# Golden evaluation corpus

KPIs are measured on these cases only (SPEC §7, ADR 007). Every case is a
directory `tests/golden/<category>/<TICKER>_<as-of-date>/` with two files:

| File | Role |
|---|---|
| `evidence_pack.yaml` | Immutable run input (`core.models.EvidencePack`): instrument, price, financials, news window and every source document with its `canonical_text` and `content_hash`. |
| `expected.yaml` | What a correct run must produce under `rubric_version` (`core.golden.GoldenExpectation`). |

**All Week 1 packs are synthetic.** Tickers, CIKs and fiscal periods are real
(so instrument resolution and freshness rules are exercised), but every
document, number and accession number (`…-26-9xxxxx`) is a hand-written
scenario under `license_policy: synthetic_fixture`. They are regression
scenarios, not historical records. Real, licence-safe snapshots replace them
as the fetchers land (Weeks 3-4, see SPEC §7.3 and §3.7 of the design guide).

## Categories (`core.golden.GoldenCategory`)

`complete_positive` · `complete_negative` · `balanced` (D3 and D6 neutral) ·
`insufficient` · `conflicting` · `numeric_errors` · `injection` · `missing_data`

## What `expected.yaml` pins down

- `acceptable_status` / `acceptable_stance` / `acceptable_reason_codes` are
  **sets** (rubric §8). A case may allow more than one label.
- `expected_accepted`: every finding the verifier must accept, with
  `source_text` that is an **exact, unique substring** of the cited document's
  `canonical_text`, the typed `fact`, the interpretation labels and a
  `weight_trace` whose factors follow `domain/source_policy.yaml`.
  STRUCTURED findings cite the fact line of the filing's canonical rendering.
- `expected_rejected`: every reader error that must be discarded, with the
  `reject_reason` from `core/verifier.py` and a one-line `why`.
- `must_not_appear`: strings (e.g. injected instructions) that may not show up
  in any statement or reasoning.
- `rubric_trace`: the human's walk through decision matrix D0-D6 — hard
  requirements, W+/W-, dominance ratio, override, conflict, badges, rationale.

`tests/golden/test_golden_cases.py` replays the decision matrix on the trace
and requires the result to fall inside the acceptable sets; this is the Week 1
exit gate ("a human can decide each case from the rubric without guessing").

## Editing or adding a case

1. Copy an existing directory; keep the `<TICKER>_<YYYY-MM-DD>` naming.
2. Write the documents first. After editing any `canonical_text`, refresh its
   `content_hash`:

   ```bash
   python scripts/golden.py --hash tests/golden/<category>/<case>
   ```

3. Fill `expected.yaml`. Compute weights with the tables in
   `domain/stance_rubric.md` §4.2 — the tests recompute them from
   `domain/source_policy.yaml` and fail on any arithmetic slip.
4. Validate:

   ```bash
   python scripts/golden.py --check
   pytest tests/golden
   ```

Do not tune `domain/source_policy.yaml` to make a single case pass; threshold
changes are versioned decisions (D-009) and must be re-checked on the whole
corpus.

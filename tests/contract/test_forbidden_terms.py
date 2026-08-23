"""GOV-008 — the V2 runtime vocabulary must never contain investment advice.

Scans V2 code, policy files and golden expectations for the terms SPEC §1.4
forbids in any output (BUY/HOLD/SELL, price targets, valuation verdicts).
Narrative documents (SPEC.md, the rubric) are allowed to *name* the banned
terms in order to forbid them, so they are out of scope here; the runtime
output gate (Week 5) applies the same pattern to model output.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCANNED_GLOBS = ("core/**/*.py", "domain/*.yaml", "tests/golden/**/*.yaml")
FORBIDDEN = re.compile(
    r"\b(BUY|SELL|HOLD)\b"  # uppercase recommendation labels
    r"|\b(price target|target price|fair value|undervalued|overvalued)\b",
    re.IGNORECASE,
)


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    for pattern in SCANNED_GLOBS:
        files.extend(sorted(REPO.glob(pattern)))
    return files


@pytest.mark.parametrize(
    "path", _scanned_files(), ids=lambda p: str(p.relative_to(REPO))
)
def test_no_investment_advice_vocabulary(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    hits = [m.group(0) for m in FORBIDDEN.finditer(text)]
    assert not hits, f"{path.relative_to(REPO)} contains forbidden terms: {hits}"


def test_scan_covers_the_v2_tree() -> None:
    files = _scanned_files()
    assert any(p.name == "models.py" for p in files)
    assert any(p.name == "expected.yaml" for p in files)
    assert any(p.name == "source_policy.yaml" for p in files)

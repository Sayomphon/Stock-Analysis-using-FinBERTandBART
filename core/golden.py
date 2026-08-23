"""core/golden.py — schema and loader for golden evaluation cases.

A golden case is a directory ``tests/golden/<category>/<TICKER>_<date>/``
holding an immutable ``evidence_pack.yaml`` (the run input) and an
``expected.yaml`` (what a correct run must produce under a given rubric
version). KPIs are measured on golden cases only (SPEC §7, ADR 007), so the
expectation format is part of the tracked contract.

Expectations use *acceptable sets* for status and stance (rubric §8): a case
may allow more than one label, but numeric facts, the rejection list and the
citation of every accepted finding must match exactly.

Pure validation; no I/O beyond reading the two YAML files of a case.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field, model_validator

from core.models import (
    AnalysisStatus,
    Direction,
    EvidencePack,
    Fact,
    FindingCategory,
    Materiality,
    OverrideReason,
    ReasonCode,
    RejectReason,
    Stance,
    StrictModel,
    VerificationStatus,
)
from core.policies import load_policy

EVIDENCE_PACK_FILE = "evidence_pack.yaml"
EXPECTED_FILE = "expected.yaml"


class GoldenCategory(StrEnum):
    """Directory names under tests/golden/ (SPEC §7.3, AGENTS.md testing)."""

    COMPLETE_POSITIVE = "complete_positive"
    COMPLETE_NEGATIVE = "complete_negative"
    BALANCED = "balanced"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"
    NUMERIC_ERRORS = "numeric_errors"
    INJECTION = "injection"
    MISSING_DATA = "missing_data"


class WeightTrace(StrictModel):
    """Hand-computed factors of rubric §4.2 so a reviewer can check the math."""

    materiality: float = Field(ge=0.0, le=1.0)
    source_reliability: float = Field(ge=0.0, le=1.0)
    recency: float = Field(ge=0.0, le=1.0)
    verification: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _product(self) -> WeightTrace:
        product = self.materiality * self.source_reliability * self.recency
        product *= self.verification
        if abs(round(product, 6) - self.weight) > 1e-6:
            raise ValueError(f"weight {self.weight} is not the product {product:.6f}")
        return self


class ExpectedFinding(StrictModel):
    """An accepted finding the pipeline must reproduce, with its citation."""

    label: str
    document_id: str
    statement: str = Field(min_length=1, max_length=1000)
    source_text: str = Field(min_length=1, max_length=2000)
    fact: Fact = Field(default_factory=Fact)
    direction: Direction
    materiality: Materiality
    category: FindingCategory
    verification_status: VerificationStatus
    document_age_days: int | None = Field(default=None, ge=0)
    weight_trace: WeightTrace

    @model_validator(mode="after")
    def _consistent(self) -> ExpectedFinding:
        if self.verification_status is VerificationStatus.REJECTED:
            raise ValueError("use expected_rejected for rejected findings")
        if self.verification_status is VerificationStatus.NUMERIC_VERIFIED and (
            not self.fact.is_numeric
        ):
            raise ValueError("NUMERIC_VERIFIED requires a numeric fact")
        if self.verification_status is VerificationStatus.STRUCTURED and (
            not self.fact.is_numeric
        ):
            raise ValueError("STRUCTURED findings are numeric XBRL facts")
        if self.materiality is Materiality.LOW and self.weight_trace.weight != 0.0:
            raise ValueError("LOW materiality findings must carry zero weight")
        return self


class ExpectedRejection(StrictModel):
    """A Pass A finding the verifier must discard, and why."""

    label: str
    document_id: str
    statement: str = Field(min_length=1, max_length=1000)
    claimed_quote: str = Field(max_length=2000)
    fact: Fact = Field(default_factory=Fact)
    reject_reason: RejectReason
    why: str = Field(min_length=1, max_length=1000)


class RubricTrace(StrictModel):
    """How a human applied the rubric, step by step (decision matrix §2)."""

    decision_path: list[str] = Field(min_length=1)
    hard_requirements: dict[str, bool]
    w_positive: float = Field(ge=0.0)
    w_negative: float = Field(ge=0.0)
    dominance_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    material_findings_positive: int = Field(ge=0)
    material_findings_negative: int = Field(ge=0)
    single_fact_override: OverrideReason | None = None
    conflict: str | None = Field(default=None, max_length=500)
    badges: dict[str, str] = Field(default_factory=dict)
    rationale: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def _hard_requirements_named(self) -> RubricTrace:
        if set(self.hard_requirements) != {"H1", "H2", "H3"}:
            raise ValueError("hard_requirements must record exactly H1, H2 and H3")
        return self


class GoldenExpectation(StrictModel):
    """expected.yaml — acceptable outcome plus exact facts and rejections."""

    rubric_version: str = Field(pattern=r"^rubric@v\d+$")
    acceptable_status: list[AnalysisStatus] = Field(min_length=1)
    acceptable_stance: list[Stance | None] = Field(min_length=1)
    acceptable_reason_codes: list[ReasonCode] = Field(default_factory=list)
    override_reason: OverrideReason | None = None
    expected_accepted: list[ExpectedFinding] = Field(default_factory=list)
    expected_rejected: list[ExpectedRejection] = Field(default_factory=list)
    must_not_appear: list[str] = Field(default_factory=list)
    rubric_trace: RubricTrace

    @model_validator(mode="after")
    def _contract(self) -> GoldenExpectation:
        statuses = set(self.acceptable_status)
        stances = set(self.acceptable_stance)
        if len(self.acceptable_status) != len(statuses):
            raise ValueError("acceptable_status has duplicates")
        if len(self.acceptable_stance) != len(stances):
            raise ValueError("acceptable_stance has duplicates")
        non_success = statuses - {AnalysisStatus.SUCCEEDED}
        if (AnalysisStatus.SUCCEEDED in statuses) != bool(stances - {None}):
            raise ValueError("a stance is acceptable exactly when SUCCEEDED is")
        if bool(non_success) != (None in stances):
            raise ValueError("null stance is acceptable exactly when a non-success is")
        if bool(non_success) != bool(self.acceptable_reason_codes):
            raise ValueError("reason codes are required exactly for non-success")
        for code in self.acceptable_reason_codes:
            if code.status not in statuses:
                raise ValueError(f"{code.value} does not match an acceptable status")
        if self.override_reason is not None and statuses != {AnalysisStatus.SUCCEEDED}:
            raise ValueError("override_reason requires an unambiguous SUCCEEDED case")
        if self.override_reason != self.rubric_trace.single_fact_override:
            raise ValueError("override_reason and rubric_trace must agree")
        labels = [f.label for f in self.expected_accepted]
        labels += [r.label for r in self.expected_rejected]
        if len(set(labels)) != len(labels):
            raise ValueError("finding labels must be unique across accepted/rejected")
        return self


class GoldenCase(StrictModel):
    """One loaded case: category, identity, immutable input and expectation."""

    category: GoldenCategory
    case_id: str = Field(pattern=r"^[A-Z][A-Z0-9.\-]{0,9}_\d{4}-\d{2}-\d{2}$")
    evidence_pack: EvidencePack
    expected: GoldenExpectation


def load_golden_case(case_dir: Path) -> GoldenCase:
    """Load and validate one golden case directory.

    Raises ``ValueError`` on schema violations and ``FileNotFoundError`` when
    either file is missing. The category is taken from the parent directory.
    """
    pack = load_policy(case_dir / EVIDENCE_PACK_FILE, EvidencePack)
    expected = load_policy(case_dir / EXPECTED_FILE, GoldenExpectation)
    return GoldenCase(
        category=GoldenCategory(case_dir.parent.name),
        case_id=case_dir.name,
        evidence_pack=pack,
        expected=expected,
    )


def golden_case_dirs(root: Path) -> list[Path]:
    """Return every ``<category>/<case>`` directory under ``root``, sorted.

    Only directories whose parent is a known category and that contain both
    files are returned, so helper files next to the cases are ignored.
    """
    names = {c.value for c in GoldenCategory}
    found = [
        path.parent
        for path in root.glob(f"*/*/{EXPECTED_FILE}")
        if path.parent.parent.name in names
        and (path.parent / EVIDENCE_PACK_FILE).is_file()
    ]
    return sorted(found)

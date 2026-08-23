"""Adverse-path tests for the golden case schema in core/golden.py."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.golden import (
    EVIDENCE_PACK_FILE,
    EXPECTED_FILE,
    ExpectedFinding,
    GoldenCategory,
    GoldenExpectation,
    RubricTrace,
    WeightTrace,
    golden_case_dirs,
    load_golden_case,
)

GOLDEN_ROOT = Path(__file__).resolve().parents[1] / "golden"
SAMPLE_CASE = GOLDEN_ROOT / "balanced" / "AMZN_2026-05-20"


def _trace(**overrides: object) -> dict:
    base: dict = {
        "decision_path": ["D0", "D1"],
        "hard_requirements": {"H1": True, "H2": True, "H3": True},
        "w_positive": 0.0,
        "w_negative": 0.0,
        "material_findings_positive": 0,
        "material_findings_negative": 0,
        "rationale": "no material evidence",
    }
    base.update(overrides)
    return base


def _expectation(**overrides: object) -> dict:
    base: dict = {
        "rubric_version": "rubric@v1",
        "acceptable_status": ["SUCCEEDED"],
        "acceptable_stance": ["NEUTRAL"],
        "rubric_trace": _trace(),
    }
    base.update(overrides)
    return base


def _finding(**overrides: object) -> dict:
    base: dict = {
        "label": "N1",
        "document_id": "doc-1",
        "statement": "s",
        "source_text": "t",
        "direction": "POSITIVE",
        "materiality": "HIGH",
        "category": "earnings",
        "verification_status": "GROUNDED",
        "document_age_days": 1,
        "weight_trace": {
            "materiality": 1.0,
            "source_reliability": 0.7,
            "recency": 1.0,
            "verification": 0.8,
            "weight": 0.56,
        },
    }
    base.update(overrides)
    return base


class TestWeightTrace:
    def test_product_must_match(self) -> None:
        with pytest.raises(ValidationError, match="not the product"):
            WeightTrace(
                materiality=1.0,
                source_reliability=0.7,
                recency=1.0,
                verification=0.8,
                weight=0.5,
            )


class TestExpectedFinding:
    def test_rejected_status_not_allowed(self) -> None:
        with pytest.raises(ValidationError, match="expected_rejected"):
            ExpectedFinding.model_validate(_finding(verification_status="REJECTED"))

    def test_numeric_verified_needs_numeric_fact(self) -> None:
        with pytest.raises(ValidationError, match="numeric fact"):
            ExpectedFinding.model_validate(
                _finding(verification_status="NUMERIC_VERIFIED")
            )

    def test_structured_needs_numeric_fact(self) -> None:
        with pytest.raises(ValidationError, match="XBRL"):
            ExpectedFinding.model_validate(_finding(verification_status="STRUCTURED"))

    def test_low_materiality_has_zero_weight(self) -> None:
        with pytest.raises(ValidationError, match="zero weight"):
            ExpectedFinding.model_validate(_finding(materiality="LOW"))


class TestRubricTrace:
    def test_hard_requirements_must_be_h1_h2_h3(self) -> None:
        with pytest.raises(ValidationError, match="exactly H1, H2 and H3"):
            RubricTrace.model_validate(_trace(hard_requirements={"H1": True}))


class TestGoldenExpectation:
    def test_valid_minimal(self) -> None:
        assert GoldenExpectation.model_validate(_expectation()).override_reason is None

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"acceptable_status": ["SUCCEEDED", "SUCCEEDED"]}, "duplicates"),
            ({"acceptable_stance": ["NEUTRAL", "NEUTRAL"]}, "duplicates"),
            ({"acceptable_stance": [None]}, "exactly when SUCCEEDED"),
            (
                {
                    "acceptable_status": ["INSUFFICIENT"],
                    "acceptable_stance": ["NEUTRAL"],
                },
                "exactly when SUCCEEDED",
            ),
            (
                {"acceptable_status": ["INSUFFICIENT"], "acceptable_stance": [None]},
                "reason codes are required",
            ),
            (
                {"acceptable_reason_codes": ["PRICE_STALE"]},
                "reason codes are required",
            ),
            (
                {
                    "acceptable_status": ["INSUFFICIENT"],
                    "acceptable_stance": [None],
                    "acceptable_reason_codes": ["PIPELINE_ERROR"],
                },
                "does not match an acceptable status",
            ),
            (
                {
                    "acceptable_status": ["SUCCEEDED", "INSUFFICIENT"],
                    "acceptable_stance": ["NEUTRAL", None],
                    "acceptable_reason_codes": ["CONFLICTING_MATERIAL_FACTS"],
                    "override_reason": "DEBT_DEFAULT",
                    "rubric_trace": _trace(single_fact_override="DEBT_DEFAULT"),
                },
                "unambiguous SUCCEEDED",
            ),
            ({"override_reason": "DEBT_DEFAULT"}, "must agree"),
            (
                {"expected_accepted": [_finding(), _finding()]},
                "labels must be unique",
            ),
        ],
        ids=[
            "dup-status",
            "dup-stance",
            "null-without-nonsuccess",
            "stance-without-success",
            "missing-reason",
            "reason-without-nonsuccess",
            "reason-status-mismatch",
            "override-ambiguous",
            "override-trace-mismatch",
            "dup-labels",
        ],
    )
    def test_contract_violations(self, overrides: dict, message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            GoldenExpectation.model_validate(_expectation(**overrides))

    def test_multi_answer_case_allowed(self) -> None:
        expectation = GoldenExpectation.model_validate(
            _expectation(
                acceptable_status=["SUCCEEDED", "INSUFFICIENT"],
                acceptable_stance=["NEUTRAL", None],
                acceptable_reason_codes=["CONFLICTING_MATERIAL_FACTS"],
            )
        )
        assert None in expectation.acceptable_stance


class TestLoader:
    def test_unknown_category_dirs_are_ignored(self, tmp_path: Path) -> None:
        stray = tmp_path / "not_a_category" / "AAPL_2026-05-20"
        stray.mkdir(parents=True)
        shutil.copy(SAMPLE_CASE / EVIDENCE_PACK_FILE, stray / EVIDENCE_PACK_FILE)
        shutil.copy(SAMPLE_CASE / EXPECTED_FILE, stray / EXPECTED_FILE)
        good = tmp_path / GoldenCategory.BALANCED.value / "AMZN_2026-05-20"
        shutil.copytree(SAMPLE_CASE, good)
        assert golden_case_dirs(tmp_path) == [good]

    def test_case_without_pack_is_skipped(self, tmp_path: Path) -> None:
        half = tmp_path / GoldenCategory.BALANCED.value / "AMZN_2026-05-20"
        half.mkdir(parents=True)
        shutil.copy(SAMPLE_CASE / EXPECTED_FILE, half / EXPECTED_FILE)
        assert golden_case_dirs(tmp_path) == []

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_golden_case(tmp_path)

    def test_bad_case_id_rejected(self, tmp_path: Path) -> None:
        target = tmp_path / GoldenCategory.BALANCED.value / "amzn"
        shutil.copytree(SAMPLE_CASE, target)
        with pytest.raises(ValidationError, match="case_id"):
            load_golden_case(target)

    def test_sample_case_loads(self) -> None:
        case = load_golden_case(SAMPLE_CASE)
        assert case.category is GoldenCategory.BALANCED
        assert case.case_id == "AMZN_2026-05-20"

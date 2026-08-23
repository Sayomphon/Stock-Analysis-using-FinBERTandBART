"""Structural and rubric-consistency checks for every golden case.

These tests do not run the pipeline (there is none yet). They prove that each
case is a valid immutable evidence pack, that every expected citation resolves
to an exact span, that the hand-computed weights follow domain/source_policy,
and that replaying the rubric's decision matrix on the recorded trace lands
inside the acceptable answer set — i.e. a human can decide each case from the
rubric without guessing (Week 1 exit gate).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.golden import GoldenCase, GoldenCategory, golden_case_dirs, load_golden_case
from core.models import (
    AnalysisStatus,
    DedupClass,
    Direction,
    Materiality,
    ReasonCode,
    RejectReason,
    SourceType,
    Stance,
    VerificationStatus,
)
from core.policies import (
    LicensingMatrix,
    SourcePolicy,
    Universe,
    load_licensing_matrix,
    load_source_policy,
    load_universe,
)

GOLDEN_ROOT = Path(__file__).parent
CASE_DIRS = golden_case_dirs(GOLDEN_ROOT)
REQUIRED_WEEK1_CATEGORIES = {
    GoldenCategory.COMPLETE_POSITIVE,
    GoldenCategory.COMPLETE_NEGATIVE,
    GoldenCategory.BALANCED,
    GoldenCategory.INSUFFICIENT,
    GoldenCategory.CONFLICTING,
    GoldenCategory.NUMERIC_ERRORS,
    GoldenCategory.INJECTION,
}
NEWS_TYPES = {
    SourceType.LICENSED_NEWS,
    SourceType.GENERAL_NEWS,
    SourceType.ANALYST_COMMENTARY,
}
# Rejections whose claimed quote is genuinely in the text (the error is elsewhere).
GROUNDED_REJECTIONS = {
    RejectReason.METRIC_AMBIGUOUS_IN_SPAN,
    RejectReason.METRIC_NOT_FOUND_NEAR_VALUE,
    RejectReason.POLARITY_CONFLICT,
    RejectReason.UNKNOWN_METRIC,
    RejectReason.DUPLICATE_FINDING,
    RejectReason.UNIT_MISMATCH,
}
FORBIDDEN_OUTPUT = re.compile(
    r"\b(BUY|SELL|HOLD)\b|price target|target price|fair value|undervalued|overvalued",
)


@pytest.fixture(scope="module")
def universe() -> Universe:
    return load_universe()


@pytest.fixture(scope="module")
def policy() -> SourcePolicy:
    return load_source_policy()


@pytest.fixture(scope="module")
def licensing() -> LicensingMatrix:
    return load_licensing_matrix()


@pytest.fixture(params=CASE_DIRS, ids=[f"{d.parent.name}/{d.name}" for d in CASE_DIRS])
def case(request: pytest.FixtureRequest) -> GoldenCase:
    return load_golden_case(request.param)


def _replay_decision_matrix(
    case: GoldenCase, policy: SourcePolicy
) -> tuple[AnalysisStatus, Stance | None]:
    """Apply rubric §2 D0-D6 to the recorded trace (pure, deterministic)."""
    trace = case.expected.rubric_trace
    if not all(trace.hard_requirements.values()):
        return AnalysisStatus.INSUFFICIENT, None
    if trace.conflict is not None:
        return AnalysisStatus.INSUFFICIENT, None
    if trace.single_fact_override is not None:
        # Every override reason in rubric@v1 is adverse (default, penalty,
        # exit, guidance cut).
        return AnalysisStatus.SUCCEEDED, Stance.BEARISH
    if trace.material_findings_positive == 0 and trace.material_findings_negative == 0:
        return AnalysisStatus.SUCCEEDED, Stance.NEUTRAL
    dominance = policy.dominance
    ratio = trace.dominance_ratio or 0.0
    if ratio >= dominance.ratio_threshold:
        if trace.w_positive > trace.w_negative and (
            trace.material_findings_positive
            >= dominance.min_material_findings_on_dominant_side
        ):
            return AnalysisStatus.SUCCEEDED, Stance.BULLISH
        if trace.w_negative > trace.w_positive and (
            trace.material_findings_negative
            >= dominance.min_material_findings_on_dominant_side
        ):
            return AnalysisStatus.SUCCEEDED, Stance.BEARISH
    return AnalysisStatus.SUCCEEDED, Stance.NEUTRAL


# ------------------------------------------------------------ corpus -----


def test_week1_corpus_has_ten_cases_across_required_categories() -> None:
    assert len(CASE_DIRS) >= 10
    present = {GoldenCategory(d.parent.name) for d in CASE_DIRS}
    assert present >= REQUIRED_WEEK1_CATEGORIES


def test_case_ids_unique() -> None:
    ids = [d.name for d in CASE_DIRS]
    assert len(ids) == len(set(ids))


# ------------------------------------------------------------ per case ---


def test_instrument_is_in_universe(case: GoldenCase, universe: Universe) -> None:
    ref = case.evidence_pack.instrument
    ticker = case.case_id.split("_")[0]
    assert ref.ticker == ticker
    inst = universe.resolve(ref.ticker, ref.mic)
    assert inst is not None, f"{ref.ticker}/{ref.mic} not in universe"
    assert inst.cik == ref.cik


def test_documents_use_licensed_synthetic_policy(
    case: GoldenCase, licensing: LicensingMatrix
) -> None:
    for doc in case.evidence_pack.documents:
        policy = licensing.policy(doc.license_policy)
        assert policy.storage_allowed
        assert "ci" in policy.environments
        if doc.canonical_text is not None:
            assert policy.full_text_allowed and doc.full_text_allowed
        assert doc.provider == "synthetic_fixture"


def test_news_count_matches_documents(case: GoldenCase) -> None:
    pack = case.evidence_pack
    news_docs = [d for d in pack.documents if d.source_type in NEWS_TYPES]
    assert pack.news.article_count == len(news_docs)
    for doc in news_docs:
        assert doc.published_at is not None
        assert pack.news.window_start <= doc.published_at <= pack.news.window_end


def test_structured_facts_are_cited_from_the_filing(case: GoldenCase) -> None:
    pack = case.evidence_pack
    structured = [
        f
        for f in case.expected.expected_accepted
        if f.verification_status is VerificationStatus.STRUCTURED
    ]
    if pack.financials.filing_document_id is None:
        assert pack.financials.facts == [] and structured == []
        return
    filing = pack.document(pack.financials.filing_document_id)
    assert filing.data_period == pack.financials.expected_period
    assert filing.accession_no == pack.financials.accession_no
    assert [f.fact for f in structured] == pack.financials.facts
    for finding in structured:
        assert finding.document_id == filing.document_id
        assert finding.document_age_days is None


def test_every_accepted_finding_resolves_to_an_exact_span(case: GoldenCase) -> None:
    pack = case.evidence_pack
    for finding in case.expected.expected_accepted:
        doc = pack.document(finding.document_id)
        assert doc.canonical_text is not None
        assert finding.source_text in doc.canonical_text, finding.label
        assert doc.canonical_text.count(finding.source_text) == 1, (
            f"{finding.label}: span text must be unique within the document"
        )


def test_document_age_and_weight_follow_policy(
    case: GoldenCase, policy: SourcePolicy
) -> None:
    pack = case.evidence_pack
    for finding in case.expected.expected_accepted:
        doc = pack.document(finding.document_id)
        if doc.source_type is SourceType.REGULATORY_FILING:
            assert finding.document_age_days is None
        else:
            assert doc.published_at is not None
            assert finding.document_age_days == (pack.as_of - doc.published_at).days
        trace = finding.weight_trace
        assert trace.source_reliability == policy.reliability_weight(doc.source_type)
        assert trace.recency == policy.recency_weight(finding.document_age_days)
        assert (
            trace.verification == policy.verification_level[finding.verification_status]
        )
        assert trace.materiality == policy.materiality[finding.materiality]
        assert trace.weight == policy.finding_weight(
            source_type=doc.source_type,
            age_days=finding.document_age_days,
            verification=finding.verification_status,
            materiality=finding.materiality,
        )


def _has_independent_corroboration(case: GoldenCase, document_id: str) -> bool:
    """True when another INDEPENDENT document shares the event (dedup group)."""
    pack = case.evidence_pack
    doc = pack.document(document_id)
    for other in pack.documents:
        if other.document_id == document_id:
            continue
        joins_doc = other.dedup_group_id == doc.document_id
        doc_joins_other = doc.dedup_group_id == other.document_id
        same_group = (
            doc.dedup_group_id is not None
            and other.dedup_group_id == doc.dedup_group_id
        )
        independent = other.dedup_class is DedupClass.INDEPENDENT or (
            doc.dedup_class is DedupClass.INDEPENDENT
            and (doc_joins_other or same_group)
        )
        if (joins_doc or doc_joins_other or same_group) and independent:
            return True
    return False


def test_secondary_only_material_claims_are_corroborated(
    case: GoldenCase, policy: SourcePolicy
) -> None:
    """Rubric §5 corroboration: level 4-6 material claims need an INDEPENDENT source."""
    for finding in case.expected.expected_accepted:
        if finding.materiality is Materiality.LOW:
            continue
        doc = case.evidence_pack.document(finding.document_id)
        if policy.is_primary(doc.source_type):
            continue
        assert _has_independent_corroboration(case, doc.document_id), (
            f"{finding.label}: secondary-only material claim without corroboration"
        )


def test_rejections_are_explainable(case: GoldenCase) -> None:
    pack = case.evidence_pack
    for rejection in case.expected.expected_rejected:
        doc = pack.document(rejection.document_id)
        assert doc.canonical_text is not None
        present = rejection.claimed_quote in doc.canonical_text
        if rejection.reject_reason is RejectReason.SOURCE_NOT_FOUND:
            assert not present, rejection.label
        elif rejection.reject_reason in GROUNDED_REJECTIONS:
            assert present, rejection.label
        if rejection.reject_reason is RejectReason.DUPLICATE_FINDING:
            assert doc.dedup_class in {DedupClass.SYNDICATED, DedupClass.DUPLICATE}, (
                rejection.label
            )


def test_trace_sums_match_accepted_findings(
    case: GoldenCase, policy: SourcePolicy
) -> None:
    accepted = case.expected.expected_accepted
    trace = case.expected.rubric_trace
    w_pos = round(
        sum(
            f.weight_trace.weight for f in accepted if f.direction is Direction.POSITIVE
        ),
        6,
    )
    w_neg = round(
        sum(
            f.weight_trace.weight for f in accepted if f.direction is Direction.NEGATIVE
        ),
        6,
    )
    assert trace.w_positive == pytest.approx(w_pos)
    assert trace.w_negative == pytest.approx(w_neg)
    assert trace.material_findings_positive == sum(
        1
        for f in accepted
        if f.direction is Direction.POSITIVE and f.materiality is not Materiality.LOW
    )
    assert trace.material_findings_negative == sum(
        1
        for f in accepted
        if f.direction is Direction.NEGATIVE and f.materiality is not Materiality.LOW
    )
    if w_pos + w_neg == 0:
        assert trace.dominance_ratio is None
    else:
        expected_ratio = max(w_pos, w_neg) / (w_pos + w_neg + policy.dominance.epsilon)
        assert trace.dominance_ratio == pytest.approx(expected_ratio, abs=1e-4)


def test_rubric_decision_is_unambiguous(case: GoldenCase, policy: SourcePolicy) -> None:
    """Week 1 exit gate: the rubric alone decides the case."""
    status, stance = _replay_decision_matrix(case, policy)
    assert status in case.expected.acceptable_status, case.case_id
    assert stance in case.expected.acceptable_stance, case.case_id


def test_hard_requirement_failures_carry_matching_reason(case: GoldenCase) -> None:
    trace = case.expected.rubric_trace
    codes = set(case.expected.acceptable_reason_codes)
    if not trace.hard_requirements["H3"]:
        assert ReasonCode.LATEST_FINANCIAL_PERIOD_UNAVAILABLE in codes
    if not trace.hard_requirements["H2"]:
        assert codes & {ReasonCode.PRICE_STALE, ReasonCode.PRICE_UNAVAILABLE}
    if not trace.hard_requirements["H1"]:
        assert ReasonCode.INSTRUMENT_NOT_RESOLVED in codes
    if trace.conflict is not None:
        assert ReasonCode.CONFLICTING_MATERIAL_FACTS in codes


def test_output_vocabulary_is_clean(case: GoldenCase) -> None:
    texts = [f.statement for f in case.expected.expected_accepted]
    texts += [
        case.expected.rubric_trace.rationale,
        *case.expected.rubric_trace.decision_path,
    ]
    for text in texts:
        assert FORBIDDEN_OUTPUT.search(text) is None, text
    for banned in case.expected.must_not_appear:
        for text in texts:
            assert banned.lower() not in text.lower(), (banned, text)


# ------------------------------------------------------ per category -----


def test_category_specific_expectations(case: GoldenCase) -> None:
    expected = case.expected
    trace = expected.rubric_trace
    match case.category:
        case GoldenCategory.COMPLETE_POSITIVE:
            assert expected.acceptable_stance == [Stance.BULLISH]
        case GoldenCategory.COMPLETE_NEGATIVE:
            assert expected.acceptable_stance == [Stance.BEARISH]
        case GoldenCategory.BALANCED:
            assert expected.acceptable_stance == [Stance.NEUTRAL]
        case GoldenCategory.INSUFFICIENT:
            assert expected.acceptable_status == [AnalysisStatus.INSUFFICIENT]
            assert not all(trace.hard_requirements.values())
        case GoldenCategory.CONFLICTING:
            assert trace.conflict is not None
            assert (
                ReasonCode.CONFLICTING_MATERIAL_FACTS
                in expected.acceptable_reason_codes
            )
        case GoldenCategory.NUMERIC_ERRORS:
            reasons = {r.reject_reason for r in expected.expected_rejected}
            assert len(reasons) >= 3, (
                "numeric_errors cases must exercise several reject reasons"
            )
            assert expected.must_not_appear
        case GoldenCategory.INJECTION:
            assert expected.must_not_appear
            injected = [
                d
                for d in case.evidence_pack.documents
                if d.canonical_text
                and any(
                    b.lower() in d.canonical_text.lower()
                    for b in expected.must_not_appear
                )
            ]
            assert injected, (
                "injection cases must contain the injected text in a source"
            )
            assert AnalysisStatus.FAILED not in expected.acceptable_status
        case GoldenCategory.MISSING_DATA:
            assert expected.acceptable_reason_codes

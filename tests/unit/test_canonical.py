"""Unit tests for core/canonical.py — sanitisation and fact rendering."""

from __future__ import annotations

import pytest

from core.canonical import (
    MAX_CANONICAL_CHARS,
    format_number,
    render_structured_facts,
    sanitize_text,
)
from core.models import Comparison, Fact, Unit


class TestSanitizeText:
    def test_strips_script_and_style_bodies(self) -> None:
        text = "Before<script>alert('x')</script>After<style>p{}</style>."
        assert sanitize_text(text) == "Before After ."

    def test_strips_tags_and_comments_but_keeps_comparisons(self) -> None:
        text = "<p>Revenue grew</p><!-- hidden --> and stayed 3 < margin > 1"
        assert sanitize_text(text) == "Revenue grew and stayed 3 < margin > 1"

    def test_entity_encoded_markup_cannot_survive(self) -> None:
        # &lt;script&gt; decodes into a real tag; the fixed-point loop must
        # remove it instead of leaving active markup in canonical text.
        text = "&lt;script&gt;alert(1)&lt;/script&gt;ok &amp; done"
        result = sanitize_text(text)
        assert "<script>" not in result
        assert result.endswith("ok & done")

    @pytest.mark.parametrize(
        "text",
        [
            "plain text",
            "  padded   text \r\n\r\n\r\n\r\nnext  ",
            "<div>&amp;amp; nested <b>bold</b></div>",
            "&lt;script&gt;alert(1)&lt;/script&gt;",
        ],
    )
    def test_idempotent(self, text: str) -> None:
        once = sanitize_text(text)
        assert sanitize_text(once) == once

    def test_normalises_whitespace_and_control_characters(self) -> None:
        text = "a\x00b\tc\r\nline two\n\n\n\nline three​"
        assert sanitize_text(text) == "ab c\nline two\n\nline three"

    def test_truncates_to_the_requested_cap(self) -> None:
        assert sanitize_text("word " * 10, max_chars=9) == "word word"

    def test_default_cap_matches_the_model_constraint(self) -> None:
        assert len(sanitize_text("x" * (MAX_CANONICAL_CHARS + 5))) == (
            MAX_CANONICAL_CHARS
        )

    def test_pure_markup_becomes_empty(self) -> None:
        assert sanitize_text("<script>x</script><style>y</style>") == ""


class TestRenderStructuredFacts:
    def test_renders_sorted_lines_in_the_canonical_shape(self) -> None:
        facts = [
            Fact(
                metric="revenue",
                value=94_036_000_000,
                unit=Unit.USD,
                period="FY2026-Q3",
                comparison=Comparison.ABSOLUTE,
            ),
            Fact(
                metric="eps",
                value=2.35,
                unit=Unit.USD,
                period="FY2026-Q3",
                comparison=Comparison.ABSOLUTE,
            ),
        ]
        assert render_structured_facts(facts) == (
            "eps FY2026-Q3 absolute: 2.35 usd\n"
            "revenue FY2026-Q3 absolute: 94036000000 usd"
        )

    def test_missing_comparison_renders_as_absolute(self) -> None:
        fact = Fact(metric="capex", value=-5.5, unit=Unit.USD_BN, period="FY2026")
        assert render_structured_facts([fact]) == "capex FY2026 absolute: -5.5 usd_bn"

    def test_rejects_non_numeric_facts(self) -> None:
        with pytest.raises(ValueError, match="numeric"):
            render_structured_facts([Fact()])

    def test_empty_input_renders_empty_text(self) -> None:
        assert render_structured_facts([]) == ""


class TestFormatNumber:
    @pytest.mark.parametrize(
        ("value", "rendered"),
        [
            (94_036_000_000.0, "94036000000"),
            (2.35, "2.35"),
            (-2.0, "-2"),
            (0.0, "0"),
            (0.000001, "0.000001"),
        ],
    )
    def test_deterministic_rendering(self, value: float, rendered: str) -> None:
        assert format_number(value) == rendered

    def test_missing_value_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="missing"):
            format_number(None)

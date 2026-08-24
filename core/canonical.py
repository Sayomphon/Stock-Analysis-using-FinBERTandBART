"""core/canonical.py — canonical source text for span grounding (DATA-008).

Fetchers build every document's ``canonical_text`` here, exactly once, at
ingest. The verifier resolves spans against that string, the UI highlights
it and ``content_hash`` pins it, so offsets stay stable for the lifetime of
the snapshot. Input is untrusted data: active HTML/script is stripped, and
the strip/unescape loop runs to a fixed point so entity-encoded markup
(``&lt;script&gt;``) cannot smuggle tags past a single pass — sanitising is
therefore also idempotent. Whatever survives is inert text; renderers must
still escape it as data.

Also owns the canonical rendering of structured XBRL facts (SPEC §3,
R-007): one ``<metric> <period> <comparison>: <value> <unit>`` line per
fact, so STRUCTURED findings carry a real span like every other finding.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Sequence

from core.models import Fact

MAX_CANONICAL_CHARS = 200_000  # mirrors core.models.CanonicalText

# Tags need a letter (or /) after "<" so financial text like "a < b > c"
# is never eaten. Script/style/comment bodies are dropped whole.
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL
)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MAX_SANITIZE_ROUNDS = 5


def sanitize_text(text: str, *, max_chars: int = MAX_CANONICAL_CHARS) -> str:
    """Return the canonical form of untrusted source text.

    Deterministic and idempotent: ``sanitize_text(sanitize_text(x)) ==
    sanitize_text(x)``. Strips script/style/comment blocks and markup tags,
    unescapes HTML entities (repeating until stable so nested encodings
    collapse), removes control characters, normalises newlines and
    horizontal whitespace, and truncates to ``max_chars``. The result may
    be empty when the input carried no text content.
    """
    cleaned = text
    for _ in range(_MAX_SANITIZE_ROUNDS):
        previous = cleaned
        cleaned = _SCRIPT_STYLE_RE.sub(" ", cleaned)
        cleaned = _COMMENT_RE.sub(" ", cleaned)
        cleaned = _TAG_RE.sub(" ", cleaned)
        cleaned = html.unescape(cleaned)
        if cleaned == previous:
            break

    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Keep \t for the whitespace collapse below — deleting it outright
    # would glue adjacent words together.
    cleaned = "".join(
        ch for ch in cleaned if ch in "\n\t" or unicodedata.category(ch)[0] != "C"
    )
    cleaned = _HORIZONTAL_WS_RE.sub(" ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))
    cleaned = _BLANK_LINES_RE.sub("\n\n", cleaned).strip()
    return cleaned[:max_chars].rstrip()


def render_structured_facts(facts: Sequence[Fact]) -> str:
    """Canonical rendering of a filing's structured facts (R-007).

    One line per fact — ``<metric> <period> <comparison>: <value> <unit>``
    — sorted by metric name so the text (and therefore the content hash and
    every span) is independent of fetch order. Raises ``ValueError`` on a
    non-numeric fact: only fully typed facts may become STRUCTURED
    findings.
    """
    lines = []
    for fact in sorted(facts, key=lambda f: f.metric or ""):
        if (
            fact.value is None
            or fact.metric is None
            or fact.unit is None
            or fact.period is None
        ):
            raise ValueError("structured rendering requires numeric facts")
        comparison = fact.comparison.value if fact.comparison else "absolute"
        lines.append(
            f"{fact.metric} {fact.period} {comparison}: "
            f"{format_number(fact.value)} {fact.unit.value}"
        )
    return "\n".join(lines)


def format_number(value: float | None) -> str:
    """Deterministic decimal rendering: no exponent, no trailing zeros.

    ``94036000000.0`` renders as ``94036000000`` and ``2.350000`` as
    ``2.35``, matching how the figure reads in a filing.
    """
    if value is None:
        raise ValueError("cannot render a missing value")
    rendered = f"{value:.6f}".rstrip("0").rstrip(".")
    return rendered if rendered not in ("", "-") else "0"

"""scripts/golden.py — maintain and validate the golden evaluation corpus.

Offline only: reads tests/golden/ and the domain policies, never the network.

Usage
-----
    python scripts/golden.py --check            # validate every case, exit 1 on error
    python scripts/golden.py --hash CASE_DIR    # print content hashes for a pack

``--hash`` is for editing: after changing a document's ``canonical_text``,
paste the printed SHA-256 into ``content_hash`` so the snapshot stays
provably immutable. ``--offline`` replay against the pipeline arrives with
Week 5 (scripts/replay.py + Gate); it is reserved here so CI commands do not
change.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.golden import golden_case_dirs, load_golden_case  # noqa: E402
from core.models import content_hash  # noqa: E402

GOLDEN_ROOT = REPO / "tests" / "golden"


def check(root: Path) -> int:
    """Validate every case; print one line per case and return the exit code."""
    dirs = golden_case_dirs(root)
    if not dirs:
        print(f"no golden cases found under {root}", file=sys.stderr)
        return 1
    failures = 0
    for case_dir in dirs:
        try:
            case = load_golden_case(case_dir)
        except (ValueError, FileNotFoundError) as err:
            failures += 1
            print(f"FAIL {case_dir.relative_to(root)}: {err}")
            continue
        trace = case.expected.rubric_trace
        stances = case.expected.acceptable_stance
        print(
            f"ok   {case.category.value:18} {case.case_id:18} "
            f"status={[s.value for s in case.expected.acceptable_status]} "
            f"stance={[s.value if s else None for s in stances]} "
            f"W+={trace.w_positive} W-={trace.w_negative}"
        )
    print(f"{len(dirs) - failures}/{len(dirs)} cases valid")
    return 1 if failures else 0


def print_hashes(case_dir: Path) -> int:
    """Print the SHA-256 of each document's canonical_text in a pack."""
    pack_path = case_dir / "evidence_pack.yaml"
    with pack_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    documents = data.get("documents", []) if isinstance(data, dict) else []
    for document in documents:
        text = document.get("canonical_text")
        if not isinstance(text, str):
            continue
        current = document.get("content_hash")
        digest = content_hash(text)
        marker = "" if current == digest else "  (differs from content_hash in file)"
        print(f"{document.get('document_id')}: {digest}{marker}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--check", action="store_true", help="validate every golden case"
    )
    group.add_argument(
        "--hash", metavar="CASE_DIR", type=Path, help="print document hashes"
    )
    group.add_argument(
        "--offline", action="store_true", help="replay (not yet available)"
    )
    parser.add_argument(
        "--root", type=Path, default=GOLDEN_ROOT, help="golden corpus root"
    )
    args = parser.parse_args(argv)

    if args.offline:
        print("offline replay arrives in Week 5 (Gate + replay.py); use --check")
        return 2
    if args.hash is not None:
        return print_hashes(args.hash)
    return check(args.root)


if __name__ == "__main__":
    raise SystemExit(main())

"""Read-only CLI entry point for PRPilot."""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
from collections.abc import Callable, Sequence
from typing import TextIO

from prpilot.github.issue_discovery import DEFAULT_LIMIT, IssueDiscovery
from prpilot.workflows.candidate_pipeline import (
    CandidatePipeline,
    CandidatePipelineError,
)
from prpilot.workflows.human_review import HumanReviewInterface, ReviewSessionResult

_SENSITIVE_PATTERN = re.compile(
    r"(?:"
    r"gh[pousr]_[A-Za-z0-9_]+"
    r"|github_pat_[A-Za-z0-9_]+"
    r"|Bearer\s+[A-Za-z0-9._-]+"
    r"|Authorization:\s*\S+(?:\s+\S+)?"
    r"|token\s+[A-Za-z0-9._-]+"
    r")",
    re.IGNORECASE,
)


def _sanitize_message(text: str) -> str:
    """Redact any token or authorization patterns before printing to stderr."""
    return _SENSITIVE_PATTERN.sub("[REDACTED]", text.strip())


def _error_hint(message: str) -> str | None:
    """Return an actionable remediation hint for common GitHub CLI failures."""
    lowered = message.lower()
    if any(marker in lowered for marker in ("not authenticated", "gh auth login", "401", "403")):
        return "Hint: Run 'gh auth login' and verify your session with 'gh auth status'."
    if "not installed" in lowered:
        return "Hint: Install the GitHub CLI ('gh') and ensure it is available on your PATH."
    if any(marker in lowered for marker in ("rate limit", "429", "too many requests")):
        return (
            "Hint: Wait for the GitHub API rate limit to reset or lower "
            "'--limit' / '--max-conflict-checks'."
        )
    return None


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser for the `prpilot` CLI."""
    parser = argparse.ArgumentParser(
        prog="prpilot",
        description=(
            "PRPilot: read-only open-source issue discovery, evaluation, "
            "conflict detection, and human review."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    review_parser = subparsers.add_parser(
        "review",
        help="Discover, evaluate, conflict-check, and interactively review candidate issues.",
    )
    review_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Maximum number of issues to discover (1-100, default: {DEFAULT_LIMIT}).",
    )
    review_parser.add_argument(
        "--query",
        default=None,
        help="Optional GitHub search query string.",
    )
    review_parser.add_argument(
        "--language",
        default=None,
        help="Optional repository language filter (e.g. python).",
    )
    review_parser.add_argument(
        "--repo",
        action="append",
        dest="repos",
        default=None,
        help="Filter by repository in 'owner/repo' format (repeatable).",
    )
    review_parser.add_argument(
        "--label",
        action="append",
        dest="labels",
        default=None,
        help="Filter by issue label (repeatable).",
    )
    review_parser.add_argument(
        "--max-conflict-checks",
        type=int,
        default=None,
        help="Optional maximum number of eligible issues to check for comment conflicts.",
    )
    review_parser.add_argument(
        "--include-rejected",
        action="store_true",
        default=False,
        help="Include pipeline-rejected issues in the interactive review session.",
    )

    return parser


def _print_session_footer(
    session: ReviewSessionResult,
    output_stream: TextIO,
) -> None:
    """Print an in-memory review summary and read-only confirmation."""
    if session.approved:
        approved_refs = ", ".join(
            f"{item.issue.repository}#{item.issue.number}" for item in session.approved
        )
        output_stream.write(f"Approved in-memory for this session: {approved_refs}\n")
    output_stream.write(
        "Note: Decisions are held in memory for this session only; "
        "no GitHub or git actions were performed.\n"
    )
    output_stream.flush()


def main(
    argv: Sequence[str] | None = None,
    *,
    pipeline_factory: Callable[..., CandidatePipeline] = CandidatePipeline,
    review_factory: Callable[..., HumanReviewInterface] = HumanReviewInterface,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
    error_stream: TextIO | None = None,
) -> int:
    """Run the PRPilot CLI and return a POSIX exit code."""
    out = output_stream if output_stream is not None else sys.stdout
    err = error_stream if error_stream is not None else sys.stderr
    inp = input_stream if input_stream is not None else sys.stdin

    parser = build_parser()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2
    except argparse.ArgumentError as exc:
        err.write(f"Error: {_sanitize_message(str(exc))}\n")
        err.flush()
        return 2

    if args.command != "review":
        err.write(f"Error: Unsupported command '{args.command}'.\n")
        err.flush()
        return 2

    try:
        IssueDiscovery.validate_limit(args.limit)
        if args.max_conflict_checks is not None and (
            isinstance(args.max_conflict_checks, bool)
            or not isinstance(args.max_conflict_checks, int)
            or args.max_conflict_checks < 0
        ):
            raise ValueError("max_conflict_checks must be a non-negative integer.")
        pipeline = pipeline_factory(max_conflict_checks=args.max_conflict_checks)
    except (TypeError, ValueError) as exc:
        err.write(f"Invalid argument: {_sanitize_message(str(exc))}\n")
        err.flush()
        return 2

    try:
        pipeline_result = pipeline.run(
            limit=args.limit,
            query=args.query,
            labels=args.labels,
            language=args.language,
            repos=args.repos,
        )
    except CandidatePipelineError as exc:
        sanitized = _sanitize_message(str(exc))
        err.write(f"Error: {sanitized}\n")
        hint = _error_hint(sanitized)
        if hint is not None:
            err.write(f"{hint}\n")
        err.flush()
        return 1
    except (TypeError, ValueError) as exc:
        err.write(f"Invalid argument: {_sanitize_message(str(exc))}\n")
        err.flush()
        return 2

    review_ui = review_factory(input_stream=inp, output_stream=out)
    session_result = review_ui.review(
        pipeline_result,
        include_rejected=args.include_rejected,
    )
    _print_session_footer(session_result, out)
    return 0

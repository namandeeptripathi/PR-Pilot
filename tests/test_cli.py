"""Offline unit and integration tests for the PRPilot CLI entry point."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

from prpilot.cli import build_parser, main
from prpilot.github.issue_discovery import DEFAULT_LIMIT, GitHubIssue
from prpilot.github.issue_evaluator import (
    EligibilityStatus,
    IssueEvaluation,
    Recommendation,
)
from prpilot.workflows.candidate_pipeline import (
    CandidateAssessment,
    CandidateDecision,
    CandidatePipeline,
    CandidatePipelineError,
    CandidatePipelineResult,
)
from prpilot.workflows.human_review import HumanReviewInterface, ReviewSessionResult


def _make_ready_pipeline_result(number: int = 42) -> CandidatePipelineResult:
    """Create a minimal `CandidatePipelineResult` containing one ready candidate."""
    issue = GitHubIssue(
        number=number,
        title="Fix crash on empty config file",
        url=f"https://github.com/octocat/example/issues/{number}",
        repository="octocat/example",
        state="open",
        author="alice",
        labels=["bug", "good first issue"],
        assignees=[],
        created_at="2026-11-01T00:00:00Z",
        updated_at="2026-12-01T00:00:00Z",
        body="See `src/config.py` with `pytest`.",
    )
    evaluation = IssueEvaluation(
        issue=issue,
        score=90,
        recommendation=Recommendation.STRONG_CANDIDATE,
        positive_signals=["Clear, descriptive issue title"],
        risk_flags=[],
        explanation="Scored 90/100 (strong_candidate).",
        eligibility=EligibilityStatus.ELIGIBLE,
        rejection_reasons=[],
    )
    assessment = CandidateAssessment(
        issue=issue,
        evaluation=evaluation,
        conflict=None,
        decision=CandidateDecision.READY_FOR_REVIEW,
        decision_reasons=["Eligible strong candidate with no detected conflicts"],
        warnings=[],
        summary="Ready for review.",
        requires_human_approval=True,
    )
    return CandidatePipelineResult(
        candidates=[assessment],
        discovered_count=1,
        eligible_count=1,
        conflict_checked_count=1,
        ready_count=1,
        needs_review_count=0,
        rejected_count=0,
    )


def test_build_parser_defaults_and_all_review_options() -> None:
    parser = build_parser()

    default_args = parser.parse_args(["review"])
    assert default_args.command == "review"
    assert default_args.limit == DEFAULT_LIMIT
    assert default_args.query is None
    assert default_args.language is None
    assert default_args.repos is None
    assert default_args.labels is None
    assert default_args.max_conflict_checks is None
    assert default_args.include_rejected is False

    parsed = parser.parse_args(
        [
            "review",
            "--limit",
            "15",
            "--query",
            "memory leak",
            "--language",
            "python",
            "--repo",
            "octocat/hello-world",
            "--repo",
            "cli/cli",
            "--label",
            "bug",
            "--label",
            "good first issue",
            "--max-conflict-checks",
            "5",
            "--include-rejected",
        ]
    )
    assert parsed.limit == 15
    assert parsed.query == "memory leak"
    assert parsed.language == "python"
    assert parsed.repos == ["octocat/hello-world", "cli/cli"]
    assert parsed.labels == ["bug", "good first issue"]
    assert parsed.max_conflict_checks == 5
    assert parsed.include_rejected is True


@pytest.mark.parametrize(
    ("argv", "expected_code"),
    [
        ([], 2),
        (["review", "--unknown-flag"], 2),
        (["review", "--limit", "not-an-int"], 2),
        (["--help"], 0),
        (["review", "--help"], 0),
    ],
)
def test_main_handles_argparse_exits_without_uncaught_system_exit(
    argv: list[str],
    expected_code: int,
) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()

    exit_code = main(argv, output_stream=stdout, error_stream=stderr)

    assert exit_code == expected_code
    if expected_code == 0:
        assert "prpilot" in stdout.getvalue().lower()
    else:
        assert stderr.getvalue().strip()


@pytest.mark.parametrize(
    "argv",
    [
        ["review", "--limit", "0"],
        ["review", "--limit", "101"],
        ["review", "--max-conflict-checks", "-1"],
    ],
)
def test_main_validates_limit_and_max_conflict_checks(argv: list[str]) -> None:
    pipeline = MagicMock(spec=CandidatePipeline)
    stderr = io.StringIO()

    exit_code = main(
        argv,
        pipeline_factory=lambda **_: pipeline,
        output_stream=io.StringIO(),
        error_stream=stderr,
    )

    assert exit_code == 2
    assert "Invalid argument:" in stderr.getvalue()
    pipeline.run.assert_not_called()


def test_main_wires_pipeline_run_to_human_review_interface() -> None:
    pipeline_result = _make_ready_pipeline_result(42)
    pipeline = MagicMock(spec=CandidatePipeline)
    pipeline.run.return_value = pipeline_result

    captured_pipeline_kwargs: dict[str, object] = {}

    def _pipeline_factory(**kwargs: object) -> CandidatePipeline:
        captured_pipeline_kwargs.update(kwargs)
        return pipeline

    stdin = io.StringIO("a\nLooks clean\n")
    stdout = io.StringIO()
    stderr = io.StringIO()

    exit_code = main(
        [
            "review",
            "--limit",
            "12",
            "--query",
            "empty config",
            "--language",
            "python",
            "--repo",
            "octocat/example",
            "--label",
            "bug",
            "--max-conflict-checks",
            "4",
            "--include-rejected",
        ],
        pipeline_factory=_pipeline_factory,
        review_factory=lambda **kw: HumanReviewInterface(**kw),
        input_stream=stdin,
        output_stream=stdout,
        error_stream=stderr,
    )

    assert exit_code == 0
    assert stderr.getvalue() == ""
    assert captured_pipeline_kwargs == {"max_conflict_checks": 4}
    pipeline.run.assert_called_once_with(
        limit=12,
        query="empty config",
        labels=["bug"],
        language="python",
        repos=["octocat/example"],
    )
    output_text = stdout.getvalue()
    assert "Approved in-memory for this session: octocat/example#42" in output_text
    assert "no GitHub or git actions were performed" in output_text


def test_main_end_to_end_with_mocked_subprocess_only() -> None:
    search_payload = [
        {
            "number": 7,
            "title": "Fix crash when parsing empty YAML config",
            "url": "https://github.com/octocat/example/issues/7",
            "repository": {"nameWithOwner": "octocat/example"},
            "state": "open",
            "author": {"login": "alice"},
            "labels": [{"name": "bug"}, {"name": "good first issue"}],
            "assignees": [],
            "createdAt": "2026-11-10T00:00:00Z",
            "updatedAt": "2026-12-01T00:00:00Z",
            "body": (
                "Steps to reproduce:\n"
                "1. Call `load_config()` in `src/config.py`.\n"
                "2. Run `pytest`.\nExpected: defaults returned."
            ),
        }
    ]
    graphql_payload = {
        "data": {
            "repository": {
                "issue": {
                    "comments": {
                        "totalCount": 0,
                        "pageInfo": {"hasPreviousPage": False, "startCursor": None},
                        "nodes": [],
                    }
                }
            }
        }
    }
    responses = [
        subprocess.CompletedProcess(
            args=["gh"], returncode=0, stdout=json.dumps(search_payload), stderr=""
        ),
        subprocess.CompletedProcess(
            args=["gh"], returncode=0, stdout=json.dumps(graphql_payload), stderr=""
        ),
    ]

    stdin = io.StringIO("a\nReady to inspect locally\n")
    stdout = io.StringIO()
    stderr = io.StringIO()

    with patch("subprocess.run", side_effect=responses) as mock_run:
        exit_code = main(
            ["review", "--limit", "5"],
            input_stream=stdin,
            output_stream=stdout,
            error_stream=stderr,
        )

    assert exit_code == 0
    assert mock_run.call_count == 2
    assert stderr.getvalue() == ""
    assert "octocat/example#7" in stdout.getvalue()
    assert "Approved in-memory for this session: octocat/example#7" in stdout.getvalue()


@pytest.mark.parametrize(
    ("error_msg", "expected_hint"),
    [
        (
            (
                "Issue discovery failed: GitHub CLI is not authenticated. "
                "Details: token ghp_secret999 Bearer abc.def"
            ),
            "gh auth login",
        ),
        (
            "Issue discovery failed: GitHub CLI ('gh') is not installed or not found in PATH.",
            "Install the GitHub CLI",
        ),
        (
            "Issue discovery failed: GitHub CLI command failed: HTTP 429 API rate limit exceeded",
            "rate limit",
        ),
    ],
)
def test_main_handles_pipeline_errors_with_hints_and_redacts_tokens(
    error_msg: str,
    expected_hint: str,
) -> None:
    pipeline = MagicMock(spec=CandidatePipeline)
    pipeline.run.side_effect = CandidatePipelineError(error_msg)
    review_ui = MagicMock(spec=HumanReviewInterface)
    stderr = io.StringIO()

    exit_code = main(
        ["review"],
        pipeline_factory=lambda **_: pipeline,
        review_factory=lambda **_: review_ui,
        input_stream=io.StringIO(""),
        output_stream=io.StringIO(),
        error_stream=stderr,
    )

    assert exit_code == 1
    review_ui.review.assert_not_called()
    err_text = stderr.getvalue()
    assert "ghp_secret999" not in err_text
    assert "Bearer abc.def" not in err_text
    if "ghp_secret999" in error_msg:
        assert "[REDACTED]" in err_text
    assert expected_hint in err_text


def test_main_early_quit_review_exits_cleanly() -> None:
    pipeline = MagicMock(spec=CandidatePipeline)
    pipeline.run.return_value = _make_ready_pipeline_result(99)

    stdout = io.StringIO()
    exit_code = main(
        ["review"],
        pipeline_factory=lambda **_: pipeline,
        input_stream=io.StringIO("q\n"),
        output_stream=stdout,
        error_stream=io.StringIO(),
    )

    assert exit_code == 0
    assert "Approved in-memory" not in stdout.getvalue()
    assert "no GitHub or git actions were performed" in stdout.getvalue()


def test_main_does_not_print_approved_line_when_none_approved() -> None:
    pipeline = MagicMock(spec=CandidatePipeline)
    pipeline.run.return_value = _make_ready_pipeline_result(1)
    review_ui = MagicMock(spec=HumanReviewInterface)
    review_ui.review.return_value = ReviewSessionResult(
        records=(),
        approved=(),
        rejected=(),
        skipped=(),
        aborted_early=False,
    )
    stdout = io.StringIO()

    exit_code = main(
        ["review"],
        pipeline_factory=lambda **_: pipeline,
        review_factory=lambda **_: review_ui,
        output_stream=stdout,
        error_stream=io.StringIO(),
    )

    assert exit_code == 0
    assert "Approved in-memory" not in stdout.getvalue()
    assert "no GitHub or git actions were performed" in stdout.getvalue()


def test_python_module_entrypoint_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "prpilot", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "prpilot" in result.stdout.lower()
    assert "review" in result.stdout.lower()

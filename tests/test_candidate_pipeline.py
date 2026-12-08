"""Mocked unit and integration tests for PRPilot CandidatePipeline."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from prpilot.github.conflict_detector import (
    ConflictConfidence,
    ConflictDetectionResult,
    ConflictDetector,
    ConflictStatus,
    DetectedSignal,
    IssueReference,
)
from prpilot.github.issue_discovery import GitHubIssue, IssueDiscovery, IssueDiscoveryError
from prpilot.github.issue_evaluator import (
    EligibilityStatus,
    IssueEvaluator,
    Recommendation,
)
from prpilot.workflows.candidate_pipeline import (
    CandidateDecision,
    CandidatePipeline,
    CandidatePipelineError,
    CandidatePipelineResult,
)

REFERENCE_TIME = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def _make_issue(**overrides: object) -> GitHubIssue:
    """Create a strong-candidate `GitHubIssue` fixture by default."""
    defaults: dict[str, object] = {
        "number": 1,
        "title": "Fix crash when loading empty YAML config",
        "url": "https://github.com/octocat/example/issues/1",
        "repository": "octocat/example",
        "state": "open",
        "author": "alice",
        "labels": ["bug", "good first issue"],
        "assignees": [],
        "created_at": "2026-10-10T00:00:00Z",
        "updated_at": "2026-11-11T00:00:00Z",
        "body": (
            "Steps to reproduce:\n"
            "1. Pass an empty `config.yaml` file to `load_config()` in `src/config.py`.\n"
            "2. Run `pytest`.\n\n"
            "Expected: returns default settings.\n"
            "Actual: raises TypeError with traceback."
        ),
    }
    defaults.update(overrides)
    return GitHubIssue(**defaults)  # type: ignore[arg-type]


def _make_conflict_result(
    issue: GitHubIssue,
    *,
    status: ConflictStatus = ConflictStatus.NO_DETECTED_CONFLICT,
    confidence: ConflictConfidence = ConflictConfidence.MEDIUM,
    explanation: str = "No conflicts detected.",
    is_history_complete: bool = True,
    inspected_comment_count: int = 2,
    total_comment_count: int | None = 2,
    detected_signals: list[DetectedSignal] | None = None,
    related_references: list[IssueReference] | None = None,
) -> ConflictDetectionResult:
    """Create a `ConflictDetectionResult` fixture."""
    return ConflictDetectionResult(
        issue=issue,
        status=status,
        confidence=confidence,
        detected_signals=detected_signals or [],
        related_references=related_references or [],
        explanation=explanation,
        inspected_comment_count=inspected_comment_count,
        total_comment_count=total_comment_count,
        is_history_complete=is_history_complete,
    )


def test_happy_path_end_to_end_across_all_three_components_with_mocked_subprocess() -> None:
    search_payload = [
        {
            "number": 10,
            "title": "Fix crash when loading empty YAML config",
            "url": "https://github.com/octocat/example/issues/10",
            "repository": {"nameWithOwner": "octocat/example"},
            "state": "open",
            "author": {"login": "alice"},
            "labels": [{"name": "bug"}, {"name": "good first issue"}],
            "assignees": [],
            "createdAt": "2026-10-10T00:00:00Z",
            "updatedAt": "2026-11-11T00:00:00Z",
            "body": (
                "Steps to reproduce:\n"
                "1. Pass an empty `config.yaml` file to `load_config()` in `src/config.py`.\n"
                "2. Run `pytest`.\n\n"
                "Expected: returns default settings.\n"
                "Actual: raises TypeError with traceback."
            ),
        },
        {
            "number": 20,
            "title": "Add JSON format option for CLI report command",
            "url": "https://github.com/octocat/example/issues/20",
            "repository": {"nameWithOwner": "octocat/example"},
            "state": "open",
            "author": {"login": "bob"},
            "labels": [{"name": "enhancement"}],
            "assignees": [],
            "createdAt": "2026-11-01T00:00:00Z",
            "updatedAt": "2026-11-15T00:00:00Z",
            "body": (
                "We should support a JSON output flag on the CLI report command "
                "so automation scripts can consume output cleanly."
            ),
        },
        {
            "number": 30,
            "title": "Help",
            "url": "https://github.com/octocat/example/issues/30",
            "repository": {"nameWithOwner": "octocat/example"},
            "state": "open",
            "author": {"login": "charlie"},
            "labels": [],
            "assignees": [],
            "createdAt": "2026-11-01T00:00:00Z",
            "updatedAt": "2026-11-15T00:00:00Z",
            "body": "",
        },
    ]
    graphql_empty = {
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
            args=["gh"], returncode=0, stdout=json.dumps(graphql_empty), stderr=""
        ),
        subprocess.CompletedProcess(
            args=["gh"], returncode=0, stdout=json.dumps(graphql_empty), stderr=""
        ),
    ]

    pipeline = CandidatePipeline(
        discovery=IssueDiscovery(),
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=ConflictDetector(reference_time=REFERENCE_TIME),
    )

    with patch("subprocess.run", side_effect=responses) as mock_run:
        result = pipeline.run(limit=10, labels=["bug"])

    assert mock_run.call_count == 3  # 1 discovery + 2 conflict checks (issue #30 skipped)
    assert isinstance(result, CandidatePipelineResult)
    assert result.discovered_count == 3
    assert result.eligible_count == 3
    assert result.conflict_checked_count == 2
    assert result.ready_count == 1
    assert result.needs_review_count == 1
    assert result.rejected_count == 1

    assert [c.issue.number for c in result.candidates] == [10, 20, 30]
    assert result.candidates[0].decision == CandidateDecision.READY_FOR_REVIEW
    assert result.candidates[1].decision == CandidateDecision.NEEDS_REVIEW
    assert result.candidates[2].decision == CandidateDecision.REJECTED
    assert result.candidates[2].conflict is None
    assert all(c.requires_human_approval is True for c in result.candidates)


def test_empty_discovery_results() -> None:
    discovery = MagicMock(spec=IssueDiscovery)
    discovery.discover.return_value = []
    detector = MagicMock(spec=ConflictDetector)

    pipeline = CandidatePipeline(
        discovery=discovery,
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
    )
    result = pipeline.run(limit=5)

    assert result == CandidatePipelineResult(
        candidates=[],
        discovered_count=0,
        eligible_count=0,
        conflict_checked_count=0,
        ready_count=0,
        needs_review_count=0,
        rejected_count=0,
    )
    detector.detect.assert_not_called()


def test_discovery_failure_raises_candidate_pipeline_error() -> None:
    discovery = MagicMock(spec=IssueDiscovery)
    discovery.discover.side_effect = IssueDiscoveryError("GitHub CLI not installed")
    detector = MagicMock(spec=ConflictDetector)

    pipeline = CandidatePipeline(
        discovery=discovery,
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
    )

    with pytest.raises(CandidatePipelineError, match="Issue discovery failed"):
        pipeline.run()

    detector.detect.assert_not_called()


def test_ineligible_and_reject_recommendation_issues_skip_conflict_detection() -> None:
    closed_issue = _make_issue(number=1, state="closed")
    assigned_issue = _make_issue(number=2, assignees=["bob"])
    wontfix_issue = _make_issue(number=3, labels=["bug", "wontfix"])
    maintainer_issue = _make_issue(
        number=4,
        title="Prepare v2.0.0 release checklist",
        body="Publish package to PyPI and update version in `pyproject.toml`.",
    )
    unknown_state_issue = _make_issue(number=5, state="")
    low_quality_reject = _make_issue(number=6, title="Help", body="", labels=[])

    detector = MagicMock(spec=ConflictDetector)
    pipeline = CandidatePipeline(
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
    )

    result = pipeline.assess_issues(
        [
            closed_issue,
            assigned_issue,
            wontfix_issue,
            maintainer_issue,
            unknown_state_issue,
            low_quality_reject,
        ]
    )

    detector.detect.assert_not_called()
    assert result.discovered_count == 6
    assert result.eligible_count == 1
    assert result.conflict_checked_count == 0
    assert result.rejected_count == 6
    assert all(c.decision == CandidateDecision.REJECTED for c in result.candidates)
    assert all(c.conflict is None for c in result.candidates)
    assert all(c.requires_human_approval is True for c in result.candidates)


def test_conflict_classifications_and_evidence_preservation() -> None:
    strong_clean = _make_issue(number=101)
    strong_confirmed = _make_issue(number=102)
    strong_possible = _make_issue(number=103)
    strong_unverified = _make_issue(number=104)
    review_clean = _make_issue(
        number=105,
        title="Add CSV export flag to report CLI",
        labels=["enhancement"],
        body="Allow users to pass `--format csv` to export results in a simple table.",
    )

    signal = DetectedSignal(
        kind="explicit_claim",
        matched_text="i'm working on this",
        comment_author="contributor",
        comment_created_at="2026-12-07T00:00:00Z",
        excerpt="I'm working on this.",
    )
    ref = IssueReference(kind="pr", number=555, repository="octocat/example")

    conflict_map = {
        101: _make_conflict_result(strong_clean, status=ConflictStatus.NO_DETECTED_CONFLICT),
        102: _make_conflict_result(
            strong_confirmed,
            status=ConflictStatus.CONFIRMED_CONFLICT,
            confidence=ConflictConfidence.HIGH,
            detected_signals=[signal],
            related_references=[ref],
            explanation="Detected explicit claim.",
        ),
        103: _make_conflict_result(
            strong_possible,
            status=ConflictStatus.POSSIBLE_CONFLICT,
            confidence=ConflictConfidence.MEDIUM,
            explanation="Tentative WIP comment.",
        ),
        104: _make_conflict_result(
            strong_unverified,
            status=ConflictStatus.UNABLE_TO_VERIFY,
            confidence=ConflictConfidence.LOW,
            explanation="Unable to verify conflicts: CLI timed out.",
        ),
        105: _make_conflict_result(review_clean, status=ConflictStatus.NO_DETECTED_CONFLICT),
    }

    detector = MagicMock(spec=ConflictDetector)
    detector.detect.side_effect = lambda issue: conflict_map[issue.number]

    pipeline = CandidatePipeline(
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
    )
    result = pipeline.assess_issues(
        [strong_clean, strong_confirmed, strong_possible, strong_unverified, review_clean]
    )

    by_num = {c.issue.number: c for c in result.candidates}

    assert by_num[101].decision == CandidateDecision.READY_FOR_REVIEW
    assert by_num[102].decision == CandidateDecision.REJECTED
    assert by_num[102].decision_reasons == ["active_contributor_conflict"]
    # Original evaluator score and recommendation remain untouched
    assert by_num[102].evaluation.score == 100
    assert by_num[102].evaluation.recommendation == Recommendation.STRONG_CANDIDATE
    assert by_num[102].conflict is not None
    assert by_num[102].conflict.detected_signals == [signal]
    assert by_num[102].conflict.related_references == [ref]

    assert by_num[103].decision == CandidateDecision.NEEDS_REVIEW
    assert by_num[103].warnings == ["Tentative WIP comment."]

    assert by_num[104].decision == CandidateDecision.NEEDS_REVIEW
    assert by_num[104].warnings == ["Unable to verify conflicts: CLI timed out."]

    assert by_num[105].decision == CandidateDecision.NEEDS_REVIEW
    assert by_num[105].evaluation.recommendation == Recommendation.REVIEW_REQUIRED

    assert result.ready_count == 1
    assert result.needs_review_count == 3
    assert result.rejected_count == 1
    assert all(c.requires_human_approval is True for c in result.candidates)


def test_incomplete_comment_history_downgrades_to_needs_review() -> None:
    issue = _make_issue(number=77)
    detector = MagicMock(spec=ConflictDetector)
    detector.detect.return_value = _make_conflict_result(
        issue,
        status=ConflictStatus.NO_DETECTED_CONFLICT,
        is_history_complete=False,
        inspected_comment_count=25,
        total_comment_count=120,
    )

    pipeline = CandidatePipeline(
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
    )
    result = pipeline.assess_issues([issue])

    candidate = result.candidates[0]
    assert candidate.decision == CandidateDecision.NEEDS_REVIEW
    assert candidate.decision_reasons == ["Comment history is incomplete"]
    assert any("incomplete" in warning.lower() for warning in candidate.warnings)


def test_rate_limit_stops_further_conflict_checks_and_defers_remaining() -> None:
    issue1 = _make_issue(number=1)
    issue2 = _make_issue(number=2)
    issue3 = _make_issue(number=3)

    detector = MagicMock(spec=ConflictDetector)
    detector.detect.return_value = _make_conflict_result(
        issue1,
        status=ConflictStatus.UNABLE_TO_VERIFY,
        confidence=ConflictConfidence.LOW,
        explanation=(
            "Unable to verify conflicts: GitHub API rate limit reached while retrieving "
            "issue comments."
        ),
    )

    pipeline = CandidatePipeline(
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
    )
    result = pipeline.assess_issues([issue1, issue2, issue3])

    assert detector.detect.call_count == 1
    assert result.conflict_checked_count == 1
    assert result.needs_review_count == 3
    assert result.candidates[0].conflict is not None
    assert result.candidates[1].conflict is None
    assert result.candidates[2].conflict is None
    assert any("rate limit" in w.lower() for w in result.candidates[1].warnings)
    assert any("rate limit" in w.lower() for w in result.candidates[2].warnings)


def test_unexpected_detector_exception_continues_safely() -> None:
    issue1 = _make_issue(number=1)
    issue2 = _make_issue(number=2)

    detector = MagicMock(spec=ConflictDetector)
    detector.detect.side_effect = [
        RuntimeError("unexpected socket error"),
        _make_conflict_result(issue2, status=ConflictStatus.NO_DETECTED_CONFLICT),
    ]

    pipeline = CandidatePipeline(
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
    )
    result = pipeline.assess_issues([issue1, issue2])

    assert detector.detect.call_count == 2
    assert result.conflict_checked_count == 2

    by_num = {c.issue.number: c for c in result.candidates}
    assert by_num[1].decision == CandidateDecision.NEEDS_REVIEW
    assert by_num[1].conflict is None
    assert any("RuntimeError" in w for w in by_num[1].warnings)
    assert by_num[2].decision == CandidateDecision.READY_FOR_REVIEW


def test_max_conflict_checks_limit_defers_remaining_to_needs_review() -> None:
    issues = [_make_issue(number=1), _make_issue(number=2), _make_issue(number=3)]

    detector = MagicMock(spec=ConflictDetector)
    detector.detect.side_effect = lambda issue: _make_conflict_result(
        issue, status=ConflictStatus.NO_DETECTED_CONFLICT
    )

    pipeline = CandidatePipeline(
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
        max_conflict_checks=1,
    )
    result = pipeline.assess_issues(issues)

    assert detector.detect.call_count == 1
    assert result.conflict_checked_count == 1
    assert result.ready_count == 1
    assert result.needs_review_count == 2

    by_num = {c.issue.number: c for c in result.candidates}
    assert by_num[1].decision == CandidateDecision.READY_FOR_REVIEW
    assert by_num[2].decision == CandidateDecision.NEEDS_REVIEW
    assert by_num[2].conflict is None
    assert any("max_conflict_checks" in w for w in by_num[2].warnings)


def test_max_conflict_checks_zero_and_invalid_values() -> None:
    detector = MagicMock(spec=ConflictDetector)
    pipeline = CandidatePipeline(
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
        max_conflict_checks=0,
    )
    result = pipeline.assess_issues([_make_issue(number=1)])

    detector.detect.assert_not_called()
    assert result.conflict_checked_count == 0
    assert result.needs_review_count == 1

    with pytest.raises(ValueError, match="non-negative"):
        CandidatePipeline(max_conflict_checks=-1)

    with pytest.raises(TypeError, match="integer"):
        CandidatePipeline(max_conflict_checks=True)  # type: ignore[arg-type]


def test_deterministic_ordering_with_duplicate_numbers_across_repositories() -> None:
    # Same score (100) and same issue number (5) across two repositories
    repo_b_issue5 = _make_issue(number=5, repository="org/beta")
    repo_a_issue5 = _make_issue(number=5, repository="org/alpha")
    repo_a_issue3 = _make_issue(number=3, repository="org/alpha")
    needs_review_issue = _make_issue(
        number=1,
        repository="org/alpha",
        title="Add option for JSON output format",
        labels=["enhancement"],
        body="Allow `--json` output on the report command for easier automation.",
    )
    rejected_unknown = _make_issue(number=2, repository="org/alpha", state="")
    rejected_ineligible = _make_issue(number=4, repository="org/alpha", state="closed")

    detector = MagicMock(spec=ConflictDetector)
    detector.detect.side_effect = lambda issue: _make_conflict_result(
        issue, status=ConflictStatus.NO_DETECTED_CONFLICT
    )

    pipeline = CandidatePipeline(
        evaluator=IssueEvaluator(reference_time=REFERENCE_TIME),
        conflict_detector=detector,
    )
    result = pipeline.assess_issues(
        [
            rejected_ineligible,
            repo_b_issue5,
            needs_review_issue,
            rejected_unknown,
            repo_a_issue5,
            repo_a_issue3,
        ]
    )

    ordered_keys = [(c.decision, c.evaluation.eligibility, c.issue.repository, c.issue.number) for c in result.candidates]
    assert ordered_keys == [
        (CandidateDecision.READY_FOR_REVIEW, EligibilityStatus.ELIGIBLE, "org/alpha", 3),
        (CandidateDecision.READY_FOR_REVIEW, EligibilityStatus.ELIGIBLE, "org/alpha", 5),
        (CandidateDecision.READY_FOR_REVIEW, EligibilityStatus.ELIGIBLE, "org/beta", 5),
        (CandidateDecision.NEEDS_REVIEW, EligibilityStatus.ELIGIBLE, "org/alpha", 1),
        (CandidateDecision.REJECTED, EligibilityStatus.UNKNOWN, "org/alpha", 2),
        (CandidateDecision.REJECTED, EligibilityStatus.INELIGIBLE, "org/alpha", 4),
    ]

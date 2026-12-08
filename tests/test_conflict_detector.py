"""Mocked unit tests for PRPilot contribution conflict detection."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from prpilot.github.conflict_detector import (
    DEFAULT_TIMEOUT_SECONDS,
    ConflictConfidence,
    ConflictDetectionResult,
    ConflictDetector,
    ConflictStatus,
    IssueReference,
)
from prpilot.github.issue_discovery import GitHubIssue

REFERENCE_TIME = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def _make_issue(**overrides: object) -> GitHubIssue:
    """Build a `GitHubIssue` fixture for conflict detection tests."""
    defaults: dict[str, object] = {
        "number": 42,
        "title": "Fix crash when loading empty config",
        "url": "https://github.com/octocat/example/issues/42",
        "repository": "octocat/example",
        "state": "open",
        "author": "alice",
        "labels": ["bug"],
        "assignees": [],
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
        "body": "Steps to reproduce...",
    }
    defaults.update(overrides)
    return GitHubIssue(**defaults)  # type: ignore[arg-type]


def _gh_graphql_process(
    comments: list[dict[str, object]],
    *,
    total_count: int | None = None,
    has_previous_page: bool = False,
    start_cursor: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Return a mocked `gh api graphql` response for issue comments."""
    resolved_total = len(comments) if total_count is None else total_count
    payload = {
        "data": {
            "repository": {
                "issue": {
                    "comments": {
                        "totalCount": resolved_total,
                        "pageInfo": {
                            "hasPreviousPage": has_previous_page,
                            "startCursor": start_cursor,
                        },
                        "nodes": comments,
                    }
                }
            }
        }
    }
    return subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout=json.dumps(payload),
        stderr="",
    )


@pytest.mark.parametrize(
    ("comment_body", "expected_kind"),
    [
        ("I'm working on this right now.", "explicit_claim"),
        ("I'll take this!", "explicit_claim"),
        ("I'm implementing a fix for this edge case.", "implementation_commitment"),
        ("PR coming shortly.", "pr_coming"),
        ("I've opened a PR to resolve this.", "pr_submitted"),
        ("I've submitted a PR for review.", "pr_submitted"),
    ],
)
def test_detect_explicit_wip_signals_confirmed_conflict(
    comment_body: str,
    expected_kind: str,
) -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "contributor1"},
                "body": comment_body,
                "createdAt": "2026-12-05T10:00:00Z",
                "isMinimized": False,
            }
        ]
    )

    detector = ConflictDetector(reference_time=REFERENCE_TIME)
    with patch("subprocess.run", return_value=completed) as mock_run:
        result = detector.detect(issue)

    mock_run.assert_called_once()
    cmd = mock_run.call_args.args[0]
    assert cmd[:3] == ["gh", "api", "graphql"]
    assert "owner=octocat" in cmd
    assert "repo=example" in cmd
    assert "number=42" in cmd
    assert "last=25" in cmd
    assert mock_run.call_args.kwargs["timeout"] == DEFAULT_TIMEOUT_SECONDS
    assert mock_run.call_args.kwargs["stdin"] is subprocess.DEVNULL
    assert mock_run.call_args.kwargs["env"]["GH_PROMPT_DISABLED"] == "1"

    assert isinstance(result, ConflictDetectionResult)
    assert result.status == ConflictStatus.CONFIRMED_CONFLICT
    assert result.confidence == ConflictConfidence.HIGH
    assert result.inspected_comment_count == 1
    assert result.total_comment_count == 1
    assert result.is_history_complete is True
    assert any(sig.kind == expected_kind for sig in result.detected_signals)
    assert result.detected_signals[0].comment_author == "contributor1"


@pytest.mark.parametrize(
    "comment_body",
    [
        "I'm looking into this to see what causes it.",
        "Can I work on this?",
        "I'd like to take this if nobody else is.",
    ],
)
def test_detect_ambiguous_or_tentative_signals_possible_conflict(comment_body: str) -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "curious_dev"},
                "body": comment_body,
                "createdAt": "2026-12-05T10:00:00Z",
            }
        ]
    )

    detector = ConflictDetector(reference_time=REFERENCE_TIME)
    with patch("subprocess.run", return_value=completed):
        result = detector.detect(issue)

    assert result.status == ConflictStatus.POSSIBLE_CONFLICT
    assert result.confidence == ConflictConfidence.MEDIUM
    assert any(sig.kind == "tentative_wip" for sig in result.detected_signals)


@pytest.mark.parametrize(
    "comment_body",
    [
        "Is anyone working on this?",
        "Have you opened a PR?",
        "I haven't opened a PR yet.",
        "If someone opened a PR, we could test it right away.",
        "PR #12 was closed and didn't fix this; we still need a fix for this.",
        "PR 2 in the roadmap mentions a draft spec for this.",
    ],
)
def test_false_positive_questions_negations_hypotheticals_and_closed_prs(
    comment_body: str,
) -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "commenter"},
                "body": comment_body,
                "createdAt": "2026-12-05T10:00:00Z",
            }
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.NO_DETECTED_CONFLICT
    assert not any(
        sig.kind in {"pr_submitted", "pr_coming", "implementation_commitment", "explicit_claim"}
        for sig in result.detected_signals
    )


def test_negated_clause_followed_by_genuine_commitment_preserves_commitment() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "dev1"},
                "body": "I haven't opened a PR yet, but I'm working on this.",
                "createdAt": "2026-12-05T10:00:00Z",
            }
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.CONFIRMED_CONFLICT
    assert [sig.kind for sig in result.detected_signals] == ["explicit_claim"]


def test_released_claim_clears_only_that_authors_claim() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "alice"},
                "body": "I'm working on this.",
                "createdAt": "2026-12-01T10:00:00Z",
            },
            {
                "author": {"login": "bob"},
                "body": "I'll take this too.",
                "createdAt": "2026-12-02T10:00:00Z",
            },
            {
                "author": {"login": "alice"},
                "body": "Actually I'm no longer working on this, feel free to take it.",
                "createdAt": "2026-12-03T10:00:00Z",
            },
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.CONFIRMED_CONFLICT
    assert len(result.detected_signals) == 1
    assert result.detected_signals[0].comment_author == "bob"


def test_same_author_abandoning_opened_pr_clears_pr_conflict() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "alice"},
                "body": "I've opened PR #105 to fix this.",
                "createdAt": "2026-12-01T10:00:00Z",
            },
            {
                "author": {"login": "alice"},
                "body": "Closed my PR #105, I'm no longer working on this.",
                "createdAt": "2026-12-04T10:00:00Z",
            },
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.NO_DETECTED_CONFLICT
    assert result.detected_signals == []
    assert IssueReference(kind="pr", number=105, repository="octocat/example") in (
        result.related_references
    )


def test_anonymous_deleted_author_claim_handled_conservatively() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": None,
                "body": "I'm working on this.",
                "createdAt": "2026-12-05T10:00:00Z",
            },
            {
                "author": {"login": "other_user"},
                "body": "I'm no longer working on this.",
                "createdAt": "2026-12-06T10:00:00Z",
            },
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.CONFIRMED_CONFLICT
    assert result.detected_signals[0].comment_author == ""


def test_old_commitments_downgrade_to_possible_conflict_and_never_disappear() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "old_claimer"},
                "body": "I'm working on this.",
                "createdAt": "2026-08-01T10:00:00Z",
            }
        ]
    )

    detector = ConflictDetector(stale_claim_days=30, reference_time=REFERENCE_TIME)
    with patch("subprocess.run", return_value=completed):
        result = detector.detect(issue)

    assert result.status == ConflictStatus.POSSIBLE_CONFLICT
    assert result.confidence == ConflictConfidence.MEDIUM
    assert [sig.kind for sig in result.detected_signals] == ["stale_commitment"]
    assert "stale" in result.explanation.lower()


def test_detect_pr_submission_and_references() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "dev2"},
                "body": (
                    "I've opened PR #105 at https://github.com/octocat/example/pull/105. "
                    "Related to #12 and other-org/other-repo#99, see also #42."
                ),
                "createdAt": "2026-12-06T12:00:00Z",
            }
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.CONFIRMED_CONFLICT
    assert result.confidence == ConflictConfidence.HIGH
    assert IssueReference(
        kind="pr",
        number=105,
        repository="octocat/example",
        url="https://github.com/octocat/example/pull/105",
    ) in result.related_references
    assert IssueReference(kind="issue", number=12, repository="octocat/example") in (
        result.related_references
    )
    assert IssueReference(kind="issue", number=99, repository="other-org/other-repo") in (
        result.related_references
    )
    assert all(ref.number != 42 for ref in result.related_references)


def test_neutral_pr_reference_gives_possible_conflict() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "triager"},
                "body": "Similar pattern appeared in PR #77.",
                "createdAt": "2026-12-06T12:00:00Z",
            }
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.POSSIBLE_CONFLICT
    assert result.confidence == ConflictConfidence.MEDIUM
    assert [ref.number for ref in result.related_references] == [77]


def test_related_issue_reference_alone_does_not_flag_conflict() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "triager"},
                "body": "See also issue #18 for context.",
                "createdAt": "2026-12-06T12:00:00Z",
            }
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.NO_DETECTED_CONFLICT
    assert [ref.number for ref in result.related_references] == [18]


def test_empty_comments_does_not_claim_guaranteed_no_conflict() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process([])

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.NO_DETECTED_CONFLICT
    assert result.confidence == ConflictConfidence.MEDIUM
    assert result.inspected_comment_count == 0
    assert result.is_history_complete is True
    assert "does not guarantee" in result.explanation.lower()


def test_more_than_100_comments_with_recent_wip_signal_via_pagination() -> None:
    issue = _make_issue()
    newer_page = [
        {
            "author": {"login": f"user{idx}"},
            "body": "Thanks for reporting." if idx < 99 else "I'm working on this.",
            "createdAt": "2026-12-07T00:00:00Z",
        }
        for idx in range(100)
    ]
    older_page = [
        {
            "author": {"login": f"old_user{idx}"},
            "body": "Old discussion.",
            "createdAt": "2026-11-01T00:00:00Z",
        }
        for idx in range(20)
    ]

    detector = ConflictDetector(recent_comments_limit=120, reference_time=REFERENCE_TIME)
    with patch(
        "subprocess.run",
        side_effect=[
            _gh_graphql_process(
                newer_page,
                total_count=120,
                has_previous_page=True,
                start_cursor="CURSOR_21",
            ),
            _gh_graphql_process(
                older_page,
                total_count=120,
                has_previous_page=False,
                start_cursor=None,
            ),
        ],
    ) as mock_run:
        result = detector.detect(issue)

    assert mock_run.call_count == 2
    second_cmd = mock_run.call_args_list[1].args[0]
    assert "before=CURSOR_21" in second_cmd
    assert "last=20" in second_cmd
    assert result.status == ConflictStatus.CONFIRMED_CONFLICT
    assert result.inspected_comment_count == 120
    assert result.total_comment_count == 120
    assert result.is_history_complete is True


def test_incomplete_comment_history_with_no_signals_returns_unable_to_verify() -> None:
    issue = _make_issue()
    recent_25 = [
        {
            "author": {"login": f"user{idx}"},
            "body": "Following along.",
            "createdAt": "2026-12-06T00:00:00Z",
        }
        for idx in range(25)
    ]
    completed = _gh_graphql_process(
        recent_25,
        total_count=150,
        has_previous_page=True,
        start_cursor="CURSOR_126",
    )

    detector = ConflictDetector(recent_comments_limit=25, reference_time=REFERENCE_TIME)
    with patch("subprocess.run", return_value=completed):
        result = detector.detect(issue)

    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert result.confidence == ConflictConfidence.LOW
    assert result.is_history_complete is False
    assert result.total_comment_count == 150
    assert "25 most recent of 150" in result.explanation


def test_recent_comments_limit_and_signal_prioritization() -> None:
    issue = _make_issue()
    recent_comments = [
        {
            "author": {"login": "reviewer"},
            "body": "Mentioning PR #200 as background.",
            "createdAt": "2026-12-01T00:00:00Z",
        },
        {
            "author": {"login": "maybe_dev"},
            "body": "I'm looking into this.",
            "createdAt": "2026-12-02T00:00:00Z",
        },
        {
            "author": {"login": "claimer"},
            "body": "I've submitted a PR for this.",
            "createdAt": "2026-12-03T00:00:00Z",
        },
    ]

    detector = ConflictDetector(recent_comments_limit=3, reference_time=REFERENCE_TIME)
    with patch(
        "subprocess.run",
        return_value=_gh_graphql_process(
            recent_comments,
            total_count=8,
            has_previous_page=True,
            start_cursor="CURSOR_6",
        ),
    ):
        result = detector.detect(issue)

    assert result.inspected_comment_count == 3
    assert result.is_history_complete is False
    assert result.status == ConflictStatus.CONFIRMED_CONFLICT
    assert [sig.kind for sig in result.detected_signals] == [
        "pr_submitted",
        "tentative_wip",
        "pr_reference",
    ]
    assert "incomplete" in result.explanation.lower()


def test_missing_timestamps_preserve_response_order_and_timezone_offsets_sort_correctly() -> None:
    issue = _make_issue()

    # 1. Mixed timezone offsets: +05:30 comment at 12:00 is 06:30Z (earlier than 08:00Z)
    tz_comments = _gh_graphql_process(
        [
            {
                "author": {"login": "tz_user"},
                "body": "I'm working on this.",
                "createdAt": "2026-12-05T12:00:00+05:30",
            },
            {
                "author": {"login": "utc_user"},
                "body": "I'm no longer working on this.",
                "createdAt": "2026-12-05T08:00:00Z",
            },
        ]
    )
    with patch("subprocess.run", return_value=tz_comments):
        tz_result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)
    assert tz_result.status == ConflictStatus.CONFIRMED_CONFLICT

    # 2. Missing timestamps: preserve API order so trailing undated comment is NOT dropped
    undated_comments = _gh_graphql_process(
        [
            {
                "author": {"login": "early"},
                "body": "Early note.",
                "createdAt": "2026-12-01T00:00:00Z",
            },
            {
                "author": {"login": "latest_undated"},
                "body": "I'm working on this.",
                "createdAt": "",
            },
        ],
        total_count=2,
    )
    detector = ConflictDetector(recent_comments_limit=1, reference_time=REFERENCE_TIME)
    with patch("subprocess.run", return_value=undated_comments):
        undated_result = detector.detect(issue)
    assert undated_result.status == ConflictStatus.CONFIRMED_CONFLICT
    assert undated_result.detected_signals[0].comment_author == "latest_undated"


def test_null_author_fields_and_null_is_minimized_handled_safely() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": None, "name": None},
                "body": "Just a benign observation.",
                "createdAt": "2026-12-06T12:00:00Z",
                "isMinimized": None,
            }
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.NO_DETECTED_CONFLICT
    assert result.inspected_comment_count == 1


def test_minimized_comments_are_ignored() -> None:
    issue = _make_issue()
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "spammer"},
                "body": "I'm working on this!",
                "createdAt": "2026-12-06T12:00:00Z",
                "isMinimized": True,
            }
        ]
    )

    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.NO_DETECTED_CONFLICT
    assert result.inspected_comment_count == 0


def test_github_enterprise_repository_identifier_supported() -> None:
    issue = _make_issue(repository="github.corp.example.com/platform/core-service")
    completed = _gh_graphql_process(
        [
            {
                "author": {"login": "corp_dev"},
                "body": "I'm working on this.",
                "createdAt": "2026-12-06T12:00:00Z",
            }
        ]
    )

    with patch("subprocess.run", return_value=completed) as mock_run:
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    cmd = mock_run.call_args.args[0]
    assert "--hostname=github.corp.example.com" in cmd
    assert "owner=platform" in cmd
    assert "repo=core-service" in cmd
    assert result.status == ConflictStatus.CONFIRMED_CONFLICT


def test_gh_cli_missing_returns_unable_to_verify() -> None:
    issue = _make_issue()
    with patch("subprocess.run", side_effect=FileNotFoundError("gh not found")):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert result.confidence == ConflictConfidence.LOW
    assert "not installed" in result.explanation


def test_gh_cli_timeout_returns_unable_to_verify() -> None:
    issue = _make_issue()
    exc = subprocess.TimeoutExpired(cmd=["gh"], timeout=30)
    with patch("subprocess.run", side_effect=exc):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert result.confidence == ConflictConfidence.LOW
    assert "timed out" in result.explanation


def test_gh_cli_os_error_returns_unable_to_verify() -> None:
    issue = _make_issue()
    with patch("subprocess.run", side_effect=OSError("permission denied")):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert result.confidence == ConflictConfidence.LOW
    assert "failed to execute" in result.explanation


def test_gh_cli_rate_limit_returns_unable_to_verify() -> None:
    issue = _make_issue()
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=1,
        stdout="",
        stderr="gh: API rate limit exceeded for user",
    )
    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert result.confidence == ConflictConfidence.LOW
    assert "rate limit" in result.explanation.lower()


def test_gh_cli_permission_failure_redacts_tokens() -> None:
    issue = _make_issue()
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=4,
        stdout="",
        stderr="HTTP 403 Forbidden: resource not accessible (token ghp_supersecret123)",
    )
    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert result.confidence == ConflictConfidence.LOW
    assert "permissions" in result.explanation.lower()
    assert "ghp_supersecret123" not in result.explanation
    assert "[REDACTED]" in result.explanation


def test_gh_cli_generic_failure_returns_unable_to_verify() -> None:
    issue = _make_issue()
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=1,
        stdout="",
        stderr="GraphQL: Could not resolve to an issue",
    )
    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert "exit code 1" in result.explanation


@pytest.mark.parametrize(
    "raw_stdout",
    [
        "{not valid json",
        "[]",
        "{}",
        json.dumps({"errors": [{"message": "API rate limit exceeded"}]}),
        json.dumps({"data": {"repository": None}}),
        json.dumps({"data": {"repository": {"issue": None}}}),
        json.dumps({"comments": "not-a-list"}),
        json.dumps({"comments": ["not-a-dict"]}),
        json.dumps({"comments": [{"body": 123}]}),
        json.dumps({"comments": [{"body": "hi", "isMinimized": "no"}]}),
        json.dumps({"comments": [{"body": "hi", "author": 42}]}),
        json.dumps({"comments": [{"body": "hi", "author": {"login": 123}}]}),
    ],
)
def test_malformed_json_and_graphql_errors_return_unable_to_verify(raw_stdout: str) -> None:
    issue = _make_issue()
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout=raw_stdout,
        stderr="",
    )
    with patch("subprocess.run", return_value=completed):
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert result.confidence == ConflictConfidence.LOW


@pytest.mark.parametrize(
    ("repository", "number"),
    [
        ("", 42),
        ("invalid-repo", 42),
        ("a/b/c/d", 42),
        ("not-a-host/org/repo", 42),
        ("octocat/example", 0),
        ("octocat/example", -5),
    ],
)
def test_invalid_issue_metadata_skips_cli_and_returns_unable_to_verify(
    repository: str,
    number: int,
) -> None:
    issue = _make_issue(repository=repository, number=number)
    with patch("subprocess.run") as mock_run:
        result = ConflictDetector(reference_time=REFERENCE_TIME).detect(issue)

    mock_run.assert_not_called()
    assert result.status == ConflictStatus.UNABLE_TO_VERIFY
    assert result.confidence == ConflictConfidence.LOW


def test_no_caching_invokes_cli_on_every_call() -> None:
    issue = _make_issue()
    first_response = _gh_graphql_process([])
    second_response = _gh_graphql_process(
        [{"author": {"login": "dev"}, "body": "I'll take this.", "createdAt": "2026-12-07T00:00:00Z"}]
    )

    detector = ConflictDetector(reference_time=REFERENCE_TIME)
    with patch("subprocess.run", side_effect=[first_response, second_response]) as mock_run:
        first_result = detector.detect(issue)
        second_result = detector.detect(issue)

    assert mock_run.call_count == 2
    assert first_result.status == ConflictStatus.NO_DETECTED_CONFLICT
    assert second_result.status == ConflictStatus.CONFIRMED_CONFLICT


def test_invalid_detector_configuration_raises_value_error() -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        ConflictDetector(timeout_seconds=0)

    with pytest.raises(ValueError, match="recent_comments_limit"):
        ConflictDetector(recent_comments_limit=0)

    with pytest.raises(ValueError, match="stale_claim_days"):
        ConflictDetector(stale_claim_days=0)

    with pytest.raises(ValueError, match="max_pages"):
        ConflictDetector(max_pages=0)

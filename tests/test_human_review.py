"""Deterministic unit tests for the PRPilot terminal human review interface."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from prpilot.github.conflict_detector import (
    ConflictConfidence,
    ConflictDetectionResult,
    ConflictStatus,
    DetectedSignal,
    IssueReference,
)
from prpilot.github.issue_discovery import GitHubIssue
from prpilot.github.issue_evaluator import (
    EligibilityStatus,
    IssueEvaluation,
    Recommendation,
)
from prpilot.workflows.candidate_pipeline import (
    CandidateAssessment,
    CandidateDecision,
    CandidatePipelineResult,
)
from prpilot.workflows.human_review import (
    HumanReviewInterface,
    ReviewAction,
    ReviewSessionResult,
)

FIXED_CLOCK_TIME = datetime(2026, 12, 8, 14, 0, 0, tzinfo=UTC)


def _fixed_clock() -> datetime:
    """Return a deterministic UTC timestamp for review tests."""
    return FIXED_CLOCK_TIME


def _make_issue(number: int = 1, **overrides: object) -> GitHubIssue:
    """Create a `GitHubIssue` test fixture."""
    defaults: dict[str, object] = {
        "number": number,
        "title": f"Fix parser edge case #{number}",
        "url": f"https://github.com/octocat/example/issues/{number}",
        "repository": "octocat/example",
        "state": "open",
        "author": "alice",
        "labels": ["bug", "good first issue"],
        "assignees": [],
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
        "body": "Short body explaining the bug in `src/parser.py`.",
    }
    defaults.update(overrides)
    return GitHubIssue(**defaults)  # type: ignore[arg-type]


def _make_assessment(
    number: int = 1,
    *,
    decision: CandidateDecision = CandidateDecision.READY_FOR_REVIEW,
    score: int = 90,
    recommendation: Recommendation = Recommendation.STRONG_CANDIDATE,
    eligibility: EligibilityStatus = EligibilityStatus.ELIGIBLE,
    with_conflict: bool = True,
    conflict_status: ConflictStatus = ConflictStatus.NO_DETECTED_CONFLICT,
    warnings: list[str] | None = None,
    signals: list[DetectedSignal] | None = None,
    references: list[IssueReference] | None = None,
    body: str | None = None,
) -> CandidateAssessment:
    """Create a `CandidateAssessment` test fixture."""
    issue = _make_issue(
        number=number,
        **(
            {"body": body}
            if body is not None
            else {}
        ),
    )
    evaluation = IssueEvaluation(
        issue=issue,
        score=score,
        recommendation=recommendation,
        positive_signals=["Clear, descriptive issue title", "References code, files, or symbols"],
        risk_flags=["Minimal warning"] if decision == CandidateDecision.NEEDS_REVIEW else [],
        explanation=f"Scored {score}/100 ({recommendation.value}).",
        eligibility=eligibility,
        rejection_reasons=(
            ["Issue state is 'closed' rather than 'open'"]
            if eligibility == EligibilityStatus.INELIGIBLE
            else []
        ),
    )
    conflict = (
        ConflictDetectionResult(
            issue=issue,
            status=conflict_status,
            confidence=ConflictConfidence.MEDIUM,
            detected_signals=signals or [],
            related_references=references or [],
            explanation="Checked recent comments.",
            inspected_comment_count=2,
            total_comment_count=2,
            is_history_complete=True,
        )
        if with_conflict
        else None
    )
    return CandidateAssessment(
        issue=issue,
        evaluation=evaluation,
        conflict=conflict,
        decision=decision,
        decision_reasons=["Test reason"],
        warnings=warnings or [],
        summary="Test summary",
        requires_human_approval=True,
    )


def _make_pipeline_result(assessments: list[CandidateAssessment]) -> CandidatePipelineResult:
    """Create a `CandidatePipelineResult` from assessments."""
    return CandidatePipelineResult(
        candidates=assessments,
        discovered_count=len(assessments),
        eligible_count=sum(
            1 for a in assessments if a.evaluation.eligibility == EligibilityStatus.ELIGIBLE
        ),
        conflict_checked_count=sum(1 for a in assessments if a.conflict is not None),
        ready_count=sum(
            1 for a in assessments if a.decision == CandidateDecision.READY_FOR_REVIEW
        ),
        needs_review_count=sum(
            1 for a in assessments if a.decision == CandidateDecision.NEEDS_REVIEW
        ),
        rejected_count=sum(1 for a in assessments if a.decision == CandidateDecision.REJECTED),
    )


def test_review_approve_reject_skip_and_no_subprocess_calls() -> None:
    c1 = _make_assessment(1, decision=CandidateDecision.READY_FOR_REVIEW)
    c2 = _make_assessment(
        2,
        decision=CandidateDecision.NEEDS_REVIEW,
        recommendation=Recommendation.REVIEW_REQUIRED,
        score=60,
        conflict_status=ConflictStatus.POSSIBLE_CONFLICT,
        warnings=["Possible conflict in comment #2"],
    )
    c3 = _make_assessment(3, decision=CandidateDecision.READY_FOR_REVIEW)
    pipeline_result = _make_pipeline_result([c1, c2, c3])

    # 1: approve with prompted note, 2: reject with inline note, 3: skip
    stdin = io.StringIO("a\nLooks well-scoped\nr Needs upstream clarification\ns\n")
    stdout = io.StringIO()

    ui = HumanReviewInterface(
        input_stream=stdin,
        output_stream=stdout,
        clock=_fixed_clock,
    )

    with patch("subprocess.run") as mock_run:
        session = ui.review(pipeline_result)

    mock_run.assert_not_called()
    assert isinstance(session, ReviewSessionResult)
    assert isinstance(session.records, tuple)
    assert isinstance(session.approved, tuple)
    assert isinstance(session.rejected, tuple)
    assert isinstance(session.skipped, tuple)
    assert session.aborted_early is False
    assert session.approved == (c1,)
    assert session.rejected == (c2,)
    assert session.skipped == (c3,)
    assert session.approved_count == 1
    assert session.rejected_count == 1
    assert session.skipped_count == 1
    assert session.total_reviewed == 3

    assert session.records[0].action == ReviewAction.APPROVED
    assert session.records[0].note == "Looks well-scoped"
    assert session.records[0].decided_at == "2026-12-08T14:00:00+00:00"
    assert session.records[1].action == ReviewAction.REJECTED
    assert session.records[1].note == "Needs upstream clarification"
    assert session.records[2].action == ReviewAction.SKIPPED

    output_text = stdout.getvalue()
    assert "octocat/example#1" in output_text
    assert "score=90/100" in output_text
    assert "WARNING: Possible conflict in comment #2" in output_text


def test_rejected_candidates_hidden_by_default_and_shown_when_included() -> None:
    ready = _make_assessment(10, decision=CandidateDecision.READY_FOR_REVIEW)
    rejected = _make_assessment(
        11,
        decision=CandidateDecision.REJECTED,
        eligibility=EligibilityStatus.INELIGIBLE,
        with_conflict=False,
    )
    pipeline_result = _make_pipeline_result([ready, rejected])

    # Default include_rejected=False: only #10 is reviewed
    stdin_default = io.StringIO("a\n\n")
    stdout_default = io.StringIO()
    session_default = HumanReviewInterface(
        input_stream=stdin_default,
        output_stream=stdout_default,
        clock=_fixed_clock,
    ).review(pipeline_result)

    assert session_default.approved == (ready,)
    assert session_default.total_reviewed == 1
    assert "Hiding 1 rejected candidate(s)" in stdout_default.getvalue()
    assert "octocat/example#11" not in stdout_default.getvalue()

    # include_rejected=True: both #10 and #11 are reviewed
    stdin_all = io.StringIO("a\n\nr Confirmed closed\n")
    stdout_all = io.StringIO()
    session_all = HumanReviewInterface(
        input_stream=stdin_all,
        output_stream=stdout_all,
        clock=_fixed_clock,
    ).review(pipeline_result, include_rejected=True)

    assert session_all.approved == (ready,)
    assert session_all.rejected == (rejected,)
    assert session_all.total_reviewed == 2
    assert "octocat/example#11" in stdout_all.getvalue()
    assert "Not checked (skipped)" in stdout_all.getvalue()


def test_details_command_shows_full_body_signals_references_and_reprompts() -> None:
    long_body = "Line start. " + ("detailed context " * 25) + "END_OF_FULL_BODY"
    signals = [
        DetectedSignal(
            kind="tentative_wip",
            matched_text="looking into this",
            comment_author="",
            comment_created_at="2026-12-01T00:00:00Z",
            excerpt=f"Comment {idx} excerpt",
        )
        for idx in range(4)
    ]
    refs = [
        IssueReference(
            kind="pr",
            number=99,
            repository="octocat/example",
            url="https://github.com/octocat/example/pull/99",
        )
    ]
    candidate = _make_assessment(
        20,
        decision=CandidateDecision.NEEDS_REVIEW,
        conflict_status=ConflictStatus.POSSIBLE_CONFLICT,
        signals=signals,
        references=refs,
        body=long_body,
    )
    pipeline_result = _make_pipeline_result([candidate])

    stdin = io.StringIO("d\na\nApproved after reading details\n")
    stdout = io.StringIO()
    session = HumanReviewInterface(
        input_stream=stdin,
        output_stream=stdout,
        clock=_fixed_clock,
        body_preview_length=60,
    ).review(pipeline_result)

    output = stdout.getvalue()
    assert "[use 'd' for full body]" in output
    assert "1 more signal(s); use 'd' for details" in output
    assert "@anonymous" in output
    assert "END_OF_FULL_BODY" in output
    assert "Comment 3 excerpt" in output
    assert "pr: octocat/example#99 -> https://github.com/octocat/example/pull/99" in output
    assert session.approved == (candidate,)
    assert session.records[0].note == "Approved after reading details"


def test_quit_marks_remaining_candidates_skipped_with_aborted_early() -> None:
    c1 = _make_assessment(1)
    c2 = _make_assessment(2)
    c3 = _make_assessment(3)
    pipeline_result = _make_pipeline_result([c1, c2, c3])

    stdin = io.StringIO("a\n\nq\n")
    stdout = io.StringIO()
    session = HumanReviewInterface(
        input_stream=stdin,
        output_stream=stdout,
        clock=_fixed_clock,
    ).review(pipeline_result)

    assert session.aborted_early is True
    assert session.approved == (c1,)
    assert session.skipped == (c2, c3)
    assert session.total_reviewed == 3
    assert session.records[1].action == ReviewAction.SKIPPED
    assert session.records[2].action == ReviewAction.SKIPPED


def test_eof_at_action_prompt_and_note_prompt_marks_remaining_skipped() -> None:
    c1 = _make_assessment(1)
    c2 = _make_assessment(2)
    pipeline_result = _make_pipeline_result([c1, c2])

    # EOF immediately on first prompt
    session_eof_action = HumanReviewInterface(
        input_stream=io.StringIO(""),
        output_stream=io.StringIO(),
        clock=_fixed_clock,
    ).review(pipeline_result)

    assert session_eof_action.aborted_early is True
    assert session_eof_action.skipped == (c1, c2)
    assert session_eof_action.approved == ()

    # EOF while waiting for optional note after 'a'
    session_eof_note = HumanReviewInterface(
        input_stream=io.StringIO("a\n"),
        output_stream=io.StringIO(),
        clock=_fixed_clock,
    ).review(pipeline_result)

    assert session_eof_note.aborted_early is True
    assert session_eof_note.skipped == (c1, c2)
    assert session_eof_note.approved == ()


def test_keyboard_interrupt_handled_gracefully() -> None:
    c1 = _make_assessment(1)
    c2 = _make_assessment(2)
    pipeline_result = _make_pipeline_result([c1, c2])

    class _InterruptStream(io.StringIO):
        def readline(self, size: int = -1) -> str:
            raise KeyboardInterrupt

    stdout = io.StringIO()
    session = HumanReviewInterface(
        input_stream=_InterruptStream(),
        output_stream=stdout,
        clock=_fixed_clock,
    ).review(pipeline_result)

    assert session.aborted_early is True
    assert session.skipped == (c1, c2)
    assert "Review aborted early" in stdout.getvalue()


def test_invalid_and_empty_inputs_reprompt_without_losing_state() -> None:
    c1 = _make_assessment(1)
    pipeline_result = _make_pipeline_result([c1])

    stdin = io.StringIO("\n   \ninvalid\nmaybe\ns defer\n")
    stdout = io.StringIO()
    session = HumanReviewInterface(
        input_stream=stdin,
        output_stream=stdout,
        clock=_fixed_clock,
    ).review(pipeline_result)

    assert session.aborted_early is False
    assert session.skipped == (c1,)
    assert session.records[0].note == "defer"
    assert stdout.getvalue().count("Invalid choice.") == 4


def test_empty_candidate_queue_and_all_rejected_queue() -> None:
    empty_result = _make_pipeline_result([])
    stdout_empty = io.StringIO()
    session_empty = HumanReviewInterface(
        input_stream=io.StringIO(""),
        output_stream=stdout_empty,
        clock=_fixed_clock,
    ).review(empty_result)

    assert session_empty == ReviewSessionResult(
        records=(),
        approved=(),
        rejected=(),
        skipped=(),
        aborted_early=False,
    )
    assert "No candidates available for review." in stdout_empty.getvalue()

    all_rejected = _make_pipeline_result(
        [_make_assessment(1, decision=CandidateDecision.REJECTED, with_conflict=False)]
    )
    stdout_rejected = io.StringIO()
    session_rejected = HumanReviewInterface(
        input_stream=io.StringIO(""),
        output_stream=stdout_rejected,
        clock=_fixed_clock,
    ).review(all_rejected)

    assert session_rejected.total_reviewed == 0
    assert session_rejected.aborted_early is False
    assert "No candidates available for review." in stdout_rejected.getvalue()


def test_preserves_original_pipeline_result_and_handles_edge_cases() -> None:
    candidate = _make_assessment(5, body="")
    pipeline_result = _make_pipeline_result([candidate])

    # Naive datetime clock should be normalized to UTC
    def _naive_clock() -> datetime:
        return datetime(2026, 12, 8, 9, 30, 0)

    stdin = io.StringIO("approve\n\n")
    stdout = io.StringIO()

    ui = HumanReviewInterface(
        input_stream=stdin,
        output_stream=stdout,
        clock=_naive_clock,
        body_preview_length=3,
    )
    session = ui.review(pipeline_result)

    assert session.records[0].assessment is candidate
    assert session.records[0].decided_at == "2026-12-08T09:30:00+00:00"
    assert "Body Preview: (empty)" in stdout.getvalue()

    with pytest.raises(ValueError, match="body_preview_length"):
        HumanReviewInterface(body_preview_length=0)

    with pytest.raises(ValueError, match="body_preview_length"):
        HumanReviewInterface(body_preview_length=True)  # type: ignore[arg-type]

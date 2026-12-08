"""Read-only terminal interface for human review of candidate GitHub issues."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import TextIO

from prpilot.workflows.candidate_pipeline import (
    CandidateAssessment,
    CandidateDecision,
    CandidatePipelineResult,
)

DEFAULT_BODY_PREVIEW_LENGTH = 240
DEFAULT_SUMMARY_SIGNAL_LIMIT = 3


class ReviewAction(StrEnum):
    """Human review decision recorded during an interactive session."""

    APPROVED = "approved"
    REJECTED = "rejected"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class ReviewDecisionRecord:
    """Immutable in-memory record of a human reviewer's decision on one candidate."""

    assessment: CandidateAssessment
    action: ReviewAction
    note: str = ""
    decided_at: str = ""


@dataclass(frozen=True)
class ReviewSessionResult:
    """Immutable summary of all decisions made during a terminal review session."""

    records: tuple[ReviewDecisionRecord, ...]
    approved: tuple[CandidateAssessment, ...]
    rejected: tuple[CandidateAssessment, ...]
    skipped: tuple[CandidateAssessment, ...]
    aborted_early: bool = False

    @property
    def approved_count(self) -> int:
        """Return the number of approved candidates."""
        return len(self.approved)

    @property
    def rejected_count(self) -> int:
        """Return the number of rejected candidates."""
        return len(self.rejected)

    @property
    def skipped_count(self) -> int:
        """Return the number of skipped candidates."""
        return len(self.skipped)

    @property
    def total_reviewed(self) -> int:
        """Return the total number of records in the session."""
        return len(self.records)


def _normalize_clock_timestamp(clock: Callable[[], datetime]) -> str:
    """Return an ISO-8601 UTC timestamp string from the injected clock."""
    current = clock()
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    else:
        current = current.astimezone(UTC)
    return current.isoformat()


def _truncate_text(text: str, max_length: int) -> tuple[str, bool]:
    """Return `(snippet, was_truncated)` for a block of text."""
    stripped = text.strip()
    if not stripped:
        return "(empty)", False
    if len(stripped) <= max_length:
        return stripped, False
    if max_length <= 3:
        return stripped[:max_length], True
    return f"{stripped[: max_length - 3].rstrip()}...", True


def _parse_action_input(raw_line: str) -> tuple[str | None, str]:
    """Parse user input into `(normalized_command, inline_note)` or `(None, '')`."""
    stripped = raw_line.strip()
    if not stripped:
        return None, ""

    parts = stripped.split(maxsplit=1)
    token = parts[0].lower()
    inline_note = parts[1].strip() if len(parts) > 1 else ""

    command_map = {
        "a": "approve",
        "approve": "approve",
        "r": "reject",
        "reject": "reject",
        "s": "skip",
        "skip": "skip",
        "d": "details",
        "details": "details",
        "i": "details",
        "inspect": "details",
        "q": "quit",
        "quit": "quit",
    }
    command = command_map.get(token)
    if command is None:
        return None, ""
    return command, inline_note


def format_batch_summary(
    result: CandidatePipelineResult,
    *,
    queue_count: int,
    include_rejected: bool,
) -> str:
    """Format the top-level pipeline batch overview for terminal display."""
    lines = [
        "=== PRPilot Human Review Session ===",
        (
            f"Discovered: {result.discovered_count} | "
            f"Eligible: {result.eligible_count} | "
            f"Conflict-checked: {result.conflict_checked_count}"
        ),
        (
            f"Ready for review: {result.ready_count} | "
            f"Needs review: {result.needs_review_count} | "
            f"Rejected: {result.rejected_count}"
        ),
        f"Queued for review: {queue_count}",
    ]
    if not include_rejected and result.rejected_count > 0:
        lines.append(
            f"Note: Hiding {result.rejected_count} rejected candidate(s) "
            "(pass include_rejected=True to include them)."
        )
    return "\n".join(lines)


def format_candidate_summary(
    assessment: CandidateAssessment,
    *,
    index: int,
    total: int,
    body_preview_length: int = DEFAULT_BODY_PREVIEW_LENGTH,
) -> str:
    """Format a concise candidate review card with evaluation, conflict, and warnings."""
    issue = assessment.issue
    evaluation = assessment.evaluation
    conflict = assessment.conflict

    labels_text = ", ".join(issue.labels) if issue.labels else "(none)"
    lines = [
        "",
        f"--- Candidate [{index}/{total}] {issue.repository}#{issue.number} ---",
        f"Title: {issue.title or '(untitled)'}",
        f"URL: {issue.url or '(unavailable)'}",
        (
            f"Issue Meta: state={issue.state or 'unknown'} | "
            f"author={issue.author or 'unknown'} | "
            f"labels={labels_text}"
        ),
        f"Timestamps: created={issue.created_at or 'n/a'} | updated={issue.updated_at or 'n/a'}",
        (
            f"Pipeline Decision: {assessment.decision.value} | "
            f"Human Approval Required: {assessment.requires_human_approval}"
        ),
    ]
    if assessment.decision_reasons:
        lines.append(f"Decision Reasons: {'; '.join(assessment.decision_reasons)}")

    lines.extend(
        [
            (
                f"Evaluation: score={evaluation.score}/100 | "
                f"recommendation={evaluation.recommendation.value} | "
                f"eligibility={evaluation.eligibility.value}"
            ),
            f"Evaluation Explanation: {evaluation.explanation}",
        ]
    )
    if evaluation.positive_signals:
        lines.append(f"Positive Signals: {'; '.join(evaluation.positive_signals)}")
    if evaluation.risk_flags:
        lines.append(f"Risk Flags: {'; '.join(evaluation.risk_flags)}")
    if evaluation.rejection_reasons:
        lines.append(f"Eligibility Rejection Reasons: {'; '.join(evaluation.rejection_reasons)}")

    if conflict is None:
        lines.append("Conflict Status: Not checked (skipped)")
    else:
        total_comments = (
            str(conflict.total_comment_count)
            if conflict.total_comment_count is not None
            else "unknown"
        )
        lines.append(
            f"Conflict Status: {conflict.status.value} "
            f"(confidence: {conflict.confidence.value}) | "
            f"comments: {conflict.inspected_comment_count}/{total_comments} "
            f"(complete: {conflict.is_history_complete})"
        )
        lines.append(f"Conflict Explanation: {conflict.explanation}")
        if conflict.detected_signals:
            lines.append("Detected Signals:")
            for signal in conflict.detected_signals[:DEFAULT_SUMMARY_SIGNAL_LIMIT]:
                author = signal.comment_author or "anonymous"
                timestamp = signal.comment_created_at or "n/a"
                lines.append(
                    f"  - [{signal.kind}] @{author} ({timestamp}): {signal.excerpt}"
                )
            remaining_signals = len(conflict.detected_signals) - DEFAULT_SUMMARY_SIGNAL_LIMIT
            if remaining_signals > 0:
                lines.append(f"  ... ({remaining_signals} more signal(s); use 'd' for details)")
        if conflict.related_references:
            refs_text = ", ".join(
                f"{ref.kind}:{ref.repository}#{ref.number}"
                + (f" ({ref.url})" if ref.url else "")
                for ref in conflict.related_references[:DEFAULT_SUMMARY_SIGNAL_LIMIT]
            )
            lines.append(f"Related References: {refs_text}")

    if assessment.warnings:
        lines.append("Warnings:")
        for warning in assessment.warnings:
            lines.append(f"  WARNING: {warning}")

    preview, truncated = _truncate_text(issue.body or "", body_preview_length)
    preview_suffix = " [use 'd' for full body]" if truncated else ""
    lines.append(f"Body Preview{preview_suffix}: {preview}")

    return "\n".join(lines)


def format_candidate_details(assessment: CandidateAssessment) -> str:
    """Format full untruncated details for a single candidate issue."""
    issue = assessment.issue
    evaluation = assessment.evaluation
    conflict = assessment.conflict

    lines = [
        "",
        f"=== Full Details: {issue.repository}#{issue.number} ===",
        f"Title: {issue.title or '(untitled)'}",
        f"URL: {issue.url or '(unavailable)'}",
        "Full Issue Body:",
        (issue.body or "").strip() or "(empty)",
        "",
        f"Evaluation Score: {evaluation.score}/100 ({evaluation.recommendation.value})",
        f"Eligibility: {evaluation.eligibility.value}",
        f"Positive Signals: {'; '.join(evaluation.positive_signals) or '(none)'}",
        f"Risk Flags: {'; '.join(evaluation.risk_flags) or '(none)'}",
    ]
    if evaluation.rejection_reasons:
        lines.append(f"Rejection Reasons: {'; '.join(evaluation.rejection_reasons)}")

    if conflict is None:
        lines.append("Conflict Check: Not checked (skipped)")
    else:
        lines.extend(
            [
                f"Conflict Status: {conflict.status.value} ({conflict.confidence.value})",
                f"Conflict Explanation: {conflict.explanation}",
            ]
        )
        if conflict.detected_signals:
            lines.append("All Detected Signals:")
            for signal in conflict.detected_signals:
                author = signal.comment_author or "anonymous"
                timestamp = signal.comment_created_at or "n/a"
                lines.append(
                    f"  - [{signal.kind}] @{author} ({timestamp}): "
                    f"matched='{signal.matched_text}' | {signal.excerpt}"
                )
        else:
            lines.append("All Detected Signals: (none)")

        if conflict.related_references:
            lines.append("All Related References:")
            for ref in conflict.related_references:
                url_part = f" -> {ref.url}" if ref.url else ""
                lines.append(f"  - {ref.kind}: {ref.repository}#{ref.number}{url_part}")
        else:
            lines.append("All Related References: (none)")

    return "\n".join(lines)


class HumanReviewInterface:
    """Interactive read-only terminal review loop for `CandidatePipelineResult`.

    All approval, rejection, and skip decisions are recorded strictly in memory.
    This interface never performs GitHub writes, git operations, or issue claims.
    """

    def __init__(
        self,
        *,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
        clock: Callable[[], datetime] | None = None,
        body_preview_length: int = DEFAULT_BODY_PREVIEW_LENGTH,
    ) -> None:
        """Initialize the review interface with injectable I/O streams and clock."""
        if (
            isinstance(body_preview_length, bool)
            or not isinstance(body_preview_length, int)
            or body_preview_length <= 0
        ):
            raise ValueError("body_preview_length must be a positive integer.")

        self._input_stream: TextIO = input_stream if input_stream is not None else sys.stdin
        self._output_stream: TextIO = output_stream if output_stream is not None else sys.stdout
        self._clock: Callable[[], datetime] = (
            clock if clock is not None else lambda: datetime.now(UTC)
        )
        self.body_preview_length = body_preview_length

    def _write_line(self, text: str) -> None:
        """Write a line to the output stream and flush immediately."""
        self._output_stream.write(f"{text}\n")
        self._output_stream.flush()

    def _prompt(self, prompt_text: str) -> str:
        """Display a prompt and read one line, raising `EOFError` on stream end."""
        self._output_stream.write(prompt_text)
        self._output_stream.flush()
        line = self._input_stream.readline()
        if line == "":
            raise EOFError("End of input stream reached.")
        return line.rstrip("\r\n")

    def _read_optional_note(self, inline_note: str) -> str:
        """Return inline note if provided, otherwise prompt once for an optional note."""
        if inline_note:
            return inline_note
        return self._prompt("Optional reviewer note (press Enter to skip): ").strip()

    def review(
        self,
        result: CandidatePipelineResult,
        *,
        include_rejected: bool = False,
    ) -> ReviewSessionResult:
        """Interactively review candidates from `result` and return in-memory decisions."""
        queue = tuple(
            assessment
            for assessment in result.candidates
            if include_rejected or assessment.decision != CandidateDecision.REJECTED
        )

        self._write_line(
            format_batch_summary(
                result,
                queue_count=len(queue),
                include_rejected=include_rejected,
            )
        )

        if not queue:
            self._write_line("No candidates available for review.")
            return ReviewSessionResult(
                records=(),
                approved=(),
                rejected=(),
                skipped=(),
                aborted_early=False,
            )

        records: list[ReviewDecisionRecord] = []
        approved: list[CandidateAssessment] = []
        rejected: list[CandidateAssessment] = []
        skipped: list[CandidateAssessment] = []
        aborted_early = False

        total = len(queue)
        for idx, assessment in enumerate(queue, start=1):
            self._write_line(
                format_candidate_summary(
                    assessment,
                    index=idx,
                    total=total,
                    body_preview_length=self.body_preview_length,
                )
            )

            while True:
                try:
                    raw_choice = self._prompt(
                        "Action ([a]pprove / [r]eject / [s]kip / [d]etails / [q]uit): "
                    )
                except (EOFError, KeyboardInterrupt):
                    aborted_early = True
                    self._write_line("\nReview aborted early; marking remaining items skipped.")
                    break

                command, inline_note = _parse_action_input(raw_choice)
                if command is None:
                    self._write_line(
                        "Invalid choice. Enter 'a' (approve), 'r' (reject), "
                        "'s' (skip), 'd' (details), or 'q' (quit)."
                    )
                    continue

                if command == "details":
                    self._write_line(format_candidate_details(assessment))
                    continue

                if command == "quit":
                    aborted_early = True
                    self._write_line("Exiting review early; marking remaining items skipped.")
                    break

                if command == "skip":
                    record = ReviewDecisionRecord(
                        assessment=assessment,
                        action=ReviewAction.SKIPPED,
                        note=inline_note,
                        decided_at=_normalize_clock_timestamp(self._clock),
                    )
                    records.append(record)
                    skipped.append(assessment)
                    break

                try:
                    note = self._read_optional_note(inline_note)
                except (EOFError, KeyboardInterrupt):
                    aborted_early = True
                    self._write_line("\nReview aborted early; marking remaining items skipped.")
                    break

                if command == "approve":
                    record = ReviewDecisionRecord(
                        assessment=assessment,
                        action=ReviewAction.APPROVED,
                        note=note,
                        decided_at=_normalize_clock_timestamp(self._clock),
                    )
                    records.append(record)
                    approved.append(assessment)
                    break

                if command == "reject":
                    record = ReviewDecisionRecord(
                        assessment=assessment,
                        action=ReviewAction.REJECTED,
                        note=note,
                        decided_at=_normalize_clock_timestamp(self._clock),
                    )
                    records.append(record)
                    rejected.append(assessment)
                    break

            if aborted_early:
                exit_timestamp = _normalize_clock_timestamp(self._clock)
                for remaining_assessment in queue[idx - 1 :]:
                    records.append(
                        ReviewDecisionRecord(
                            assessment=remaining_assessment,
                            action=ReviewAction.SKIPPED,
                            note="Skipped on early session exit",
                            decided_at=exit_timestamp,
                        )
                    )
                    skipped.append(remaining_assessment)
                break

        self._write_line(
            f"\nSession complete: approved={len(approved)}, "
            f"rejected={len(rejected)}, skipped={len(skipped)}, "
            f"aborted_early={aborted_early}."
        )

        return ReviewSessionResult(
            records=tuple(records),
            approved=tuple(approved),
            rejected=tuple(rejected),
            skipped=tuple(skipped),
            aborted_early=aborted_early,
        )

"""Read-only candidate pipeline integrating discovery, evaluation, and conflict detection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from prpilot.github.conflict_detector import (
    ConflictDetectionResult,
    ConflictDetector,
    ConflictStatus,
)
from prpilot.github.issue_discovery import (
    DEFAULT_LIMIT,
    GitHubIssue,
    IssueDiscovery,
    IssueDiscoveryError,
)
from prpilot.github.issue_evaluator import (
    EligibilityStatus,
    IssueEvaluation,
    IssueEvaluator,
    Recommendation,
)

_DECISION_PRIORITY = {
    "ready_for_review": 0,
    "needs_review": 1,
    "rejected": 2,
}

_ELIGIBILITY_PRIORITY = {
    EligibilityStatus.ELIGIBLE: 0,
    EligibilityStatus.UNKNOWN: 1,
    EligibilityStatus.INELIGIBLE: 2,
}

_RATE_LIMIT_EXPLANATION_MARKERS = (
    "rate limit",
    "http 429",
    "too many requests",
)


class CandidateDecision(StrEnum):
    """Final human-in-the-loop triage decision for a candidate issue."""

    READY_FOR_REVIEW = "ready_for_review"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class CandidatePipelineError(Exception):
    """Raised when the candidate discovery stage fails."""


@dataclass(frozen=True)
class CandidateAssessment:
    """Combined assessment preserving discovery, evaluation, and conflict evidence."""

    issue: GitHubIssue
    evaluation: IssueEvaluation
    conflict: ConflictDetectionResult | None
    decision: CandidateDecision
    decision_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: str = ""
    requires_human_approval: bool = True


@dataclass(frozen=True)
class CandidatePipelineResult:
    """Structured batch output from `CandidatePipeline`."""

    candidates: list[CandidateAssessment]
    discovered_count: int
    eligible_count: int
    conflict_checked_count: int
    ready_count: int
    needs_review_count: int
    rejected_count: int


def _is_rate_limit_conflict(conflict: ConflictDetectionResult) -> bool:
    """Return True if an `UNABLE_TO_VERIFY` result reflects an API rate limit.

    `ConflictDetectionResult` currently exposes no structured error code field,
    so inspecting `explanation` when `status == UNABLE_TO_VERIFY` is the only
    mechanism available without modifying `conflict_detector.py`.
    """
    if conflict.status != ConflictStatus.UNABLE_TO_VERIFY:
        return False
    lowered = (conflict.explanation or "").lower()
    return any(marker in lowered for marker in _RATE_LIMIT_EXPLANATION_MARKERS)


def _format_summary(
    *,
    evaluation: IssueEvaluation,
    conflict: ConflictDetectionResult | None,
    decision: CandidateDecision,
    decision_reasons: Sequence[str],
    warnings: Sequence[str],
) -> str:
    """Build a concise human-readable summary combining all pipeline stages."""
    score_line = (
        f"Score: {evaluation.score}/100 ({evaluation.recommendation.value}, "
        f"eligibility: {evaluation.eligibility.value})."
    )
    parts = [
        f"Decision: {decision.value} (human approval required).",
        score_line,
    ]
    if conflict is not None:
        parts.append(
            f"Conflict: {conflict.status.value} (confidence: {conflict.confidence.value})."
        )
    if decision_reasons:
        parts.append(f"Reasons: {'; '.join(decision_reasons[:3])}.")
    if warnings:
        parts.append(f"Warnings: {'; '.join(warnings[:2])}.")
    return " ".join(parts)


class CandidatePipeline:
    """Coordinate read-only issue discovery, evaluation, and conflict detection."""

    def __init__(
        self,
        discovery: IssueDiscovery | None = None,
        evaluator: IssueEvaluator | None = None,
        conflict_detector: ConflictDetector | None = None,
        *,
        max_conflict_checks: int | None = None,
    ) -> None:
        """Initialize the pipeline with optional injected components.

        Args:
            discovery: `IssueDiscovery` instance used by `run()`.
            evaluator: `IssueEvaluator` instance used to evaluate and rank issues.
            conflict_detector: `ConflictDetector` instance used for eligible candidates.
            max_conflict_checks: Optional cap on how many issues undergo conflict
                detection per run; deferred eligible candidates become `NEEDS_REVIEW`.
        """
        if max_conflict_checks is not None:
            if isinstance(max_conflict_checks, bool) or not isinstance(max_conflict_checks, int):
                raise TypeError("max_conflict_checks must be an integer or None.")
            if max_conflict_checks < 0:
                raise ValueError("max_conflict_checks must be non-negative.")

        self.discovery = discovery if discovery is not None else IssueDiscovery()
        self.evaluator = evaluator if evaluator is not None else IssueEvaluator()
        self.conflict_detector = (
            conflict_detector if conflict_detector is not None else ConflictDetector()
        )
        self.max_conflict_checks = max_conflict_checks

    def run(
        self,
        *,
        limit: int = DEFAULT_LIMIT,
        query: str | None = None,
        labels: Sequence[str] | None = None,
        language: str | None = None,
        repos: Sequence[str] | None = None,
    ) -> CandidatePipelineResult:
        """Discover open unassigned issues and assess them without mutating GitHub."""
        try:
            issues = self.discovery.discover(
                limit=limit,
                query=query,
                labels=labels,
                language=language,
                repos=repos,
            )
        except IssueDiscoveryError as exc:
            raise CandidatePipelineError(f"Issue discovery failed: {exc}") from exc

        return self.assess_issues(issues)

    def assess_issues(self, issues: Sequence[GitHubIssue]) -> CandidatePipelineResult:
        """Evaluate, filter, conflict-check, and classify a sequence of issues."""
        ranked_evaluations = self.evaluator.rank_issues(issues)
        assessments: list[CandidateAssessment] = []

        conflict_checked_count = 0
        rate_limited = False

        for evaluation in ranked_evaluations:
            issue = evaluation.issue
            if (
                evaluation.eligibility != EligibilityStatus.ELIGIBLE
                or evaluation.recommendation == Recommendation.REJECT
            ):
                reasons = (
                    list(evaluation.rejection_reasons)
                    if evaluation.rejection_reasons
                    else ["Evaluator recommendation is reject"]
                )
                assessments.append(
                    self._build_assessment(
                        evaluation=evaluation,
                        conflict=None,
                        decision=CandidateDecision.REJECTED,
                        reasons=reasons,
                        warnings=[],
                    )
                )
                continue

            if rate_limited:
                assessments.append(
                    self._build_assessment(
                        evaluation=evaluation,
                        conflict=None,
                        decision=CandidateDecision.NEEDS_REVIEW,
                        reasons=["Conflict check deferred after GitHub API rate limit"],
                        warnings=[
                            "Conflict detection halted after API rate limit; manual check required."
                        ],
                    )
                )
                continue

            if (
                self.max_conflict_checks is not None
                and conflict_checked_count >= self.max_conflict_checks
            ):
                limit_reason = (
                    "Conflict check deferred by max_conflict_checks limit "
                    f"({self.max_conflict_checks})"
                )
                limit_warning = (
                    "Conflict detection skipped because max_conflict_checks limit was reached; "
                    "manual check required."
                )
                assessments.append(
                    self._build_assessment(
                        evaluation=evaluation,
                        conflict=None,
                        decision=CandidateDecision.NEEDS_REVIEW,
                        reasons=[limit_reason],
                        warnings=[limit_warning],
                    )
                )
                continue

            conflict_checked_count += 1
            try:
                conflict = self.conflict_detector.detect(issue)
            except Exception as exc:  # noqa: BLE001 - isolate unexpected per-issue failures
                failure_warning = (
                    f"Conflict detection failed ({type(exc).__name__}: {exc}); "
                    "manual check required."
                )
                assessments.append(
                    self._build_assessment(
                        evaluation=evaluation,
                        conflict=None,
                        decision=CandidateDecision.NEEDS_REVIEW,
                        reasons=["Conflict check raised an unexpected exception"],
                        warnings=[failure_warning],
                    )
                )
                continue

            decision, reasons, warnings = self._classify_with_conflict(evaluation, conflict)
            if _is_rate_limit_conflict(conflict):
                rate_limited = True

            assessments.append(
                self._build_assessment(
                    evaluation=evaluation,
                    conflict=conflict,
                    decision=decision,
                    reasons=reasons,
                    warnings=warnings,
                )
            )

        sorted_candidates = sorted(
            assessments,
            key=lambda item: (
                _DECISION_PRIORITY[item.decision.value],
                _ELIGIBILITY_PRIORITY[item.evaluation.eligibility],
                -item.evaluation.score,
                (item.issue.repository or "").lower(),
                item.issue.repository or "",
                item.issue.number,
            ),
        )

        eligible_count = sum(
            1 for ev in ranked_evaluations if ev.eligibility == EligibilityStatus.ELIGIBLE
        )
        ready_count = sum(
            1 for item in sorted_candidates if item.decision == CandidateDecision.READY_FOR_REVIEW
        )
        needs_review_count = sum(
            1 for item in sorted_candidates if item.decision == CandidateDecision.NEEDS_REVIEW
        )
        rejected_count = sum(
            1 for item in sorted_candidates if item.decision == CandidateDecision.REJECTED
        )

        return CandidatePipelineResult(
            candidates=sorted_candidates,
            discovered_count=len(issues),
            eligible_count=eligible_count,
            conflict_checked_count=conflict_checked_count,
            ready_count=ready_count,
            needs_review_count=needs_review_count,
            rejected_count=rejected_count,
        )

    @staticmethod
    def _build_assessment(
        *,
        evaluation: IssueEvaluation,
        conflict: ConflictDetectionResult | None,
        decision: CandidateDecision,
        reasons: list[str],
        warnings: list[str],
    ) -> CandidateAssessment:
        """Create a `CandidateAssessment` with mandatory human approval."""
        return CandidateAssessment(
            issue=evaluation.issue,
            evaluation=evaluation,
            conflict=conflict,
            decision=decision,
            decision_reasons=reasons,
            warnings=warnings,
            summary=_format_summary(
                evaluation=evaluation,
                conflict=conflict,
                decision=decision,
                decision_reasons=reasons,
                warnings=warnings,
            ),
            requires_human_approval=True,
        )

    @staticmethod
    def _classify_with_conflict(
        evaluation: IssueEvaluation,
        conflict: ConflictDetectionResult,
    ) -> tuple[CandidateDecision, list[str], list[str]]:
        """Classify an eligible issue using its evaluator recommendation and conflict result."""
        warnings: list[str] = []

        if conflict.status == ConflictStatus.CONFIRMED_CONFLICT:
            return (
                CandidateDecision.REJECTED,
                ["active_contributor_conflict"],
                warnings,
            )

        if conflict.status == ConflictStatus.POSSIBLE_CONFLICT:
            warnings.append(conflict.explanation)
            return (
                CandidateDecision.NEEDS_REVIEW,
                ["Possible contributor conflict detected"],
                warnings,
            )

        if conflict.status == ConflictStatus.UNABLE_TO_VERIFY:
            warnings.append(conflict.explanation)
            return (
                CandidateDecision.NEEDS_REVIEW,
                ["Conflict status could not be verified"],
                warnings,
            )

        if not conflict.is_history_complete:
            warnings.append(
                "Comment history is incomplete "
                f"({conflict.inspected_comment_count} of {conflict.total_comment_count} comments "
                "inspected); manual review required."
            )
            return (
                CandidateDecision.NEEDS_REVIEW,
                ["Comment history is incomplete"],
                warnings,
            )

        if evaluation.recommendation == Recommendation.STRONG_CANDIDATE:
            return (
                CandidateDecision.READY_FOR_REVIEW,
                ["Eligible strong candidate with no detected conflicts"],
                warnings,
            )

        return (
            CandidateDecision.NEEDS_REVIEW,
            ["Evaluator recommendation requires human review"],
            warnings,
        )

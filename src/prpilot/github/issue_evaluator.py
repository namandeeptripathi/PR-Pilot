"""Deterministic GitHub issue evaluation, eligibility filtering, and ranking for PRPilot."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum

from prpilot.github.issue_discovery import GitHubIssue

MIN_SCORE = 0
MAX_SCORE = 100

DEFAULT_STRONG_CANDIDATE_THRESHOLD = 70
DEFAULT_REVIEW_REQUIRED_THRESHOLD = 40
DEFAULT_STALE_DAYS_THRESHOLD = 365
DEFAULT_VERY_STALE_DAYS_THRESHOLD = 730

_ACTIONABLE_PATTERN = re.compile(
    r"\b(?:add|fix|update|remove|support|prevent|handle|validate|return|raise|"
    r"crash|crashes|fail|fails|failing|failure|error|errors|exception|broken|"
    r"typo|incorrect|missing|should)\b|instead of|\bexpected\b|\bactual\b"
)

_NEGATED_REPRO_PATTERN = re.compile(
    r"\b(?:cannot|can't|could not|couldn't|unable to|failed to|not)\s+"
    r"(?:reproduce|reproducible)\b|\bno\s+reproduction\b"
)

_REPRO_AND_EVIDENCE_PATTERN = re.compile(
    r"\b(?:steps to reproduce|how to reproduce|reproduction steps|reproduce|"
    r"reproduction|expected behavior|actual behavior|traceback|stack\s*trace|"
    r"stacktrace|stderr|pytest|unittest|npm test|cargo test|go test|"
    r"python version|os version)\b|"
    r"\b(?:expected|actual|command|output|environment)\s*:"
)

_BROAD_SCOPE_PATTERN = re.compile(
    r"\b(?:rewrite|redesign|overhaul|architecture|architectural|"
    r"entire codebase|whole codebase|all modules|breaking change|"
    r"migrate to|full migration|roadmap|epic|multi-repo|ecosystem|"
    r"refactor everything)\b"
)

_DOCS_OR_TEST_HELPER_CONTEXT_PATTERN = re.compile(
    r"\b(?:docs?|documentation|readme|docstring|tutorial|guide|typo|"
    r"test\s+helpers?|test\s+fixtures?|unit\s+tests?|conftest\.py)\b|\.(?:md|rst)\b"
)

_SEVERE_OVERHAUL_PATTERN = re.compile(
    r"\b(?:entire codebase|whole codebase|all modules|refactor everything|multi-repo)\b"
)

_DISQUALIFYING_LABELS = frozenset(
    {
        "duplicate",
        "invalid",
        "wontfix",
        "won't fix",
        "blocked",
    }
)

_COMPLEXITY_OR_RISK_LABELS = frozenset(
    {
        "epic",
        "breaking",
        "breaking change",
        "rfc",
        "needs design",
        "needs more info",
        "more info needed",
        "question",
    }
)

_MAINTAINER_LABELS = frozenset(
    {
        "release",
        "release prep",
        "release checklist",
    }
)

_MAINTAINER_TASK_PATTERN = re.compile(
    r"(?:"
    r"\b(?:publish|cut|prepare|tag|ship)\s+(?:a\s+|the\s+|new\s+|v?\d+\.\d+(?:\.\d+)?\s+)?releases?\b"
    r"|\brelease\s+(?:v?\d+\.\d+(?:\.\d+)?|checklist|preparation)\b"
    r"|\b(?:publish|upload)\s+(?:package\s+|release\s+)?to\s+(?:pypi|npm|crates\.io|docker\s*hub|rubygems|maven)\b"
    r"|\bbump\s+(?:package\s+)?version\s+(?:for|and)\s+release\b"
    r"|\b(?:rotate|manage|provision|revoke)\s+"
    r"(?:ci|github(?:\s+actions)?|repo(?:sitory)?|org(?:anization)?|prod(?:uction)?|deploy(?:ment)?|signing)?\s*"
    r"(?:secrets?|credentials?|signing\s+keys?|deploy\s+keys?|tokens?|api\s+keys?)\b"
    r"|\b(?:configure|update|set|add)\s+"
    r"(?:ci|github(?:\s+actions)?|repo(?:sitory)?|org(?:anization)?|prod(?:uction)?|deploy(?:ment)?|signing)\s+"
    r"(?:secrets?|credentials?|signing\s+keys?|deploy\s+keys?|tokens?)\b"
    r"|\bproduction\s+(?:credentials?|secrets?|api\s+keys?|signing\s+keys?|access)\b"
    r"|\b(?:pypi|npm|docker|signing)\s+(?:token|secret|key|trusted\s+publisher)\b"
    r"|\b(?:github|org(?:anization)?|repo(?:sitory)?|account|cloud)\s+billing\b"
    r"|\b(?:manage|update|configure)\s+billing(?:\s+(?:settings?|plan|account|method))?\b"
    r"|\b(?:repo(?:sitory)?|org(?:anization)?|branch\s+protection|admin(?:istrative)?)\s+"
    r"(?:settings?|permissions?|configuration|access\s+control)\b"
    r"|\b(?:enable|configure|update)\s+branch\s+protection\b"
    r"|\bmanage\s+(?:collaborators|maintainers|webhooks|deploy\s+keys)\b"
    r")"
)

_URL_PATTERN = re.compile(r"https?://[^\s<>)\]]+")
_FENCED_CODE_PATTERN = re.compile(r"```[\s\S]+?```")
_INLINE_CODE_PATTERN = re.compile(r"`([^`\n]+)`")
_FILE_WITH_EXT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+"
    r"\.(?:py|pyi|js|jsx|ts|tsx|go|rs|java|kt|c|cc|cpp|h|hpp|cs|rb|php|"
    r"sh|bash|zsh|sql|html|css|scss|md|rst|yml|yaml|json|toml|ini|cfg|xml)\b"
)
_REPO_ROOT_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:\./|\.\./|(?:src|lib|app|pkg|cmd|internal|tests?|docs?|scripts?|config|bin)/)"
    r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*"
)
_SYMBOL_CALL_PATTERN = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\(\)")
_CHECKLIST_ITEM_PATTERN = re.compile(r"^\s*[-*]\s+\[[ xX]\]", re.MULTILINE)
_NON_ASCII_WORD_CHAR_PATTERN = re.compile(r"[^\x00-\x7F]")


class Recommendation(StrEnum):
    """Triage recommendation for a discovered GitHub issue."""

    STRONG_CANDIDATE = "strong_candidate"
    REVIEW_REQUIRED = "review_required"
    REJECT = "reject"


class EligibilityStatus(StrEnum):
    """Hard eligibility status separate from the numerical quality score."""

    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class EvaluationWeights:
    """Configurable weights, penalties, and thresholds for issue scoring."""

    title_clarity: int = 10
    body_clarity_rich: int = 15
    body_clarity_moderate: int = 9
    body_clarity_minimal: int = 3

    label_good_first_issue: int = 15
    label_help_wanted: int = 12
    label_bug: int = 10
    label_enhancement: int = 8
    label_documentation: int = 8
    label_tests: int = 8
    label_typo: int = 8
    label_accessibility: int = 8
    label_ui: int = 6
    max_label_score: int = 25

    actionable_problem: int = 15
    concrete_scope: int = 10

    technical_context: int = 13
    reproduction_details: int = 12

    broad_scope_penalty: int = 20
    complexity_label_penalty: int = 20
    large_body_penalty: int = 10
    stale_penalty: int = 5
    very_stale_penalty: int = 10

    stale_days_threshold: int = DEFAULT_STALE_DAYS_THRESHOLD
    very_stale_days_threshold: int = DEFAULT_VERY_STALE_DAYS_THRESHOLD

    strong_candidate_threshold: int = DEFAULT_STRONG_CANDIDATE_THRESHOLD
    review_required_threshold: int = DEFAULT_REVIEW_REQUIRED_THRESHOLD

    def __post_init__(self) -> None:
        for field_name, value in self.__dict__.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Weight '{field_name}' must be an integer.")
            if value < 0:
                raise ValueError(f"Weight '{field_name}' must be non-negative.")

        if self.strong_candidate_threshold > MAX_SCORE:
            raise ValueError("strong_candidate_threshold must be <= 100.")
        if self.review_required_threshold > self.strong_candidate_threshold:
            raise ValueError(
                "review_required_threshold must be <= strong_candidate_threshold."
            )
        if self.very_stale_days_threshold < self.stale_days_threshold:
            raise ValueError(
                "very_stale_days_threshold must be >= stale_days_threshold."
            )


@dataclass(frozen=True)
class IssueEvaluation:
    """Structured evaluation result for a GitHub issue."""

    issue: GitHubIssue
    score: int
    recommendation: Recommendation
    positive_signals: list[str]
    risk_flags: list[str]
    explanation: str
    eligibility: EligibilityStatus = EligibilityStatus.ELIGIBLE
    rejection_reasons: list[str] = field(default_factory=list)


def _normalize_label(label: str) -> str:
    """Normalize label text for consistent matching across hyphen/underscore styles."""
    collapsed = re.sub(r"[-_]+", " ", label.strip().lower())
    return re.sub(r"\s+", " ", collapsed)


def _has_clear_title(title: str) -> bool:
    """Return True if the title is descriptive enough to convey intent."""
    if len(title) < 12:
        return False
    words = [word for word in re.split(r"\s+", title) if word]
    if len(words) >= 3:
        return True
    # Non-ASCII scripts (e.g., CJK) often omit ASCII spaces between words.
    return bool(_NON_ASCII_WORD_CHAR_PATTERN.search(title))


def _has_technical_context(text: str) -> bool:
    """Detect code blocks, file paths, or symbol calls while ignoring URLs and dates."""
    if _FENCED_CODE_PATTERN.search(text):
        return True

    for inline_match in _INLINE_CODE_PATTERN.finditer(text):
        snippet = inline_match.group(1).strip()
        if snippet and not _URL_PATTERN.fullmatch(snippet):
            return True

    text_without_urls = _URL_PATTERN.sub(" ", text)
    if _FILE_WITH_EXT_PATTERN.search(text_without_urls):
        return True
    if _REPO_ROOT_PATH_PATTERN.search(text_without_urls):
        return True
    return bool(_SYMBOL_CALL_PATTERN.search(text_without_urls))


def _has_reproduction_details(body_lower: str) -> bool:
    """Detect reproduction steps, tracebacks, or test evidence with word boundaries."""
    sanitized = _NEGATED_REPRO_PATTERN.sub(" ", body_lower)
    return bool(_REPRO_AND_EVIDENCE_PATTERN.search(sanitized))


def _is_maintainer_only_task(
    title: str,
    body: str,
    normalized_labels: Sequence[str],
) -> bool:
    """Return True if the issue requires maintainer-only permissions or release ops."""
    if any(label in _MAINTAINER_LABELS for label in normalized_labels):
        return True

    combined_lower = f"{title}\n{body}".lower()
    if _MAINTAINER_TASK_PATTERN.search(combined_lower):
        # Allow pure documentation tasks such as documenting a release workflow.
        is_pure_doc = (
            any(label in {"documentation", "docs"} for label in normalized_labels)
            or bool(re.match(r"^\s*(?:document|docs?:)\b", title.lower()))
        )
        if not is_pure_doc:
            return True
    return False


def _parse_iso_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime if valid."""
    if not value or not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized:
        return None
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _normalize_reference_time(reference_time: datetime | None) -> datetime:
    """Return a UTC-aware reference timestamp."""
    if reference_time is None:
        return datetime.now(UTC)
    if reference_time.tzinfo is None:
        return reference_time.replace(tzinfo=UTC)
    return reference_time.astimezone(UTC)


def _format_explanation(
    score: int,
    recommendation: Recommendation,
    eligibility: EligibilityStatus,
    rejection_reasons: Sequence[str],
    positive_signals: Sequence[str],
    risk_flags: Sequence[str],
) -> str:
    """Build a concise human-readable summary of the evaluation."""
    if eligibility == EligibilityStatus.ELIGIBLE:
        summary_parts = [f"Scored {score}/100 ({recommendation.value})."]
    else:
        summary_parts = [
            f"Scored {score}/100 ({recommendation.value}; eligibility: {eligibility.value})."
        ]
        if rejection_reasons:
            summary_parts.append(f"Ineligible: {'; '.join(rejection_reasons[:2])}.")

    if positive_signals:
        top_positives = "; ".join(positive_signals[:2])
        summary_parts.append(f"Strengths: {top_positives}.")
    if risk_flags:
        top_risks = "; ".join(risk_flags[:2])
        summary_parts.append(f"Risks: {top_risks}.")
    return " ".join(summary_parts)


class IssueEvaluator:
    """Evaluate, gate eligibility, and rank GitHub issues deterministically."""

    def __init__(
        self,
        weights: EvaluationWeights | None = None,
        *,
        reference_time: datetime | None = None,
        **weight_overrides: int,
    ) -> None:
        """Initialize the evaluator with optional custom weights or reference time.

        Args:
            weights: Base `EvaluationWeights` configuration. Uses defaults if omitted.
            reference_time: Reference UTC timestamp used to evaluate issue staleness
                deterministically. Defaults to the current UTC time at instantiation.
            **weight_overrides: Individual fields on `EvaluationWeights` to override.
        """
        base_weights = weights if weights is not None else EvaluationWeights()
        if weight_overrides:
            unknown = set(weight_overrides) - set(EvaluationWeights.__dataclass_fields__)
            if unknown:
                unknown_list = ", ".join(sorted(unknown))
                raise ValueError(f"Unknown weight parameter(s): {unknown_list}")
            base_weights = replace(base_weights, **weight_overrides)
        self.weights = base_weights
        self.reference_time = _normalize_reference_time(reference_time)

    def _evaluate_eligibility(
        self,
        *,
        title: str,
        body: str,
        state: str,
        normalized_labels: Sequence[str],
        assignees: Sequence[str],
    ) -> tuple[EligibilityStatus, list[str]]:
        """Determine hard eligibility independent of the numerical score."""
        rejection_reasons: list[str] = []
        is_ineligible = False
        has_unknown_state = False

        if not state:
            has_unknown_state = True
            rejection_reasons.append("Issue state is missing or unknown")
        elif state != "open":
            is_ineligible = True
            rejection_reasons.append(f"Issue state is '{state}' rather than 'open'")

        if assignees:
            is_ineligible = True
            rejection_reasons.append("Issue already has assignees")

        disqualifying_labels: list[str] = []
        seen_disqualifying: set[str] = set()
        for label in normalized_labels:
            if label in _DISQUALIFYING_LABELS and label not in seen_disqualifying:
                seen_disqualifying.add(label)
                disqualifying_labels.append(label)

        if disqualifying_labels:
            is_ineligible = True
            rejection_reasons.append(
                f"Disqualifying labels present: {', '.join(disqualifying_labels)}"
            )

        if _is_maintainer_only_task(title, body, normalized_labels):
            is_ineligible = True
            rejection_reasons.append(
                "Appears to be a maintainer-only operational or administrative task"
            )

        if is_ineligible:
            return EligibilityStatus.INELIGIBLE, rejection_reasons
        if has_unknown_state:
            return EligibilityStatus.UNKNOWN, rejection_reasons
        return EligibilityStatus.ELIGIBLE, rejection_reasons

    def evaluate(self, issue: GitHubIssue) -> IssueEvaluation:
        """Score a single `GitHubIssue`, evaluate hard eligibility, and classify it."""
        title = (issue.title or "").strip()
        body = (issue.body or "").strip()
        state = (issue.state or "").strip().lower()
        raw_labels = [
            label for label in (issue.labels or []) if isinstance(label, str) and label.strip()
        ]
        normalized_labels = [_normalize_label(label) for label in raw_labels]
        assignees = [a for a in (issue.assignees or []) if isinstance(a, str) and a.strip()]

        eligibility, rejection_reasons = self._evaluate_eligibility(
            title=title,
            body=body,
            state=state,
            normalized_labels=normalized_labels,
            assignees=assignees,
        )

        combined_text = f"{title}\n{body}"
        combined_lower = combined_text.lower()
        body_lower = body.lower()

        score = 0
        positive_signals: list[str] = []
        risk_flags: list[str] = []

        if not state:
            risk_flags.append("Issue state is missing or unknown")
        elif state != "open":
            risk_flags.append(f"Issue state is '{state}' rather than 'open'")

        if assignees:
            risk_flags.append("Issue already has assignees")

        # 1. Title and body clarity
        if _has_clear_title(title):
            score += self.weights.title_clarity
            positive_signals.append("Clear, descriptive issue title")
        elif title:
            score += self.weights.title_clarity // 3
            risk_flags.append("Title is brief or vague")
        else:
            risk_flags.append("Missing issue title")

        body_lines = [line for line in body.splitlines() if line.strip()]
        if len(body) >= 150 or (len(body_lines) >= 3 and len(body) >= 80):
            score += self.weights.body_clarity_rich
            positive_signals.append("Detailed issue description")
        elif len(body) >= 50:
            score += self.weights.body_clarity_moderate
            positive_signals.append("Moderately detailed issue description")
        elif body:
            score += self.weights.body_clarity_minimal
            risk_flags.append("Minimal issue description")
        else:
            risk_flags.append("Missing issue body")

        # 2. Useful labels
        label_weights = {
            "good first issue": (self.weights.label_good_first_issue, "good first issue"),
            "help wanted": (self.weights.label_help_wanted, "help wanted"),
            "bug": (self.weights.label_bug, "bug"),
            "enhancement": (self.weights.label_enhancement, "enhancement"),
            "documentation": (self.weights.label_documentation, "documentation"),
            "docs": (self.weights.label_documentation, "documentation"),
            "tests": (self.weights.label_tests, "tests"),
            "test": (self.weights.label_tests, "tests"),
            "testing": (self.weights.label_tests, "tests"),
            "typo": (self.weights.label_typo, "typo"),
            "accessibility": (self.weights.label_accessibility, "accessibility"),
            "a11y": (self.weights.label_accessibility, "accessibility"),
            "ui": (self.weights.label_ui, "ui"),
        }
        label_score = 0
        matched_helpful_labels: list[str] = []
        seen_display_labels: set[str] = set()
        for norm_label in normalized_labels:
            if norm_label in label_weights:
                points, display_name = label_weights[norm_label]
                if display_name not in seen_display_labels:
                    seen_display_labels.add(display_name)
                    label_score += points
                    matched_helpful_labels.append(display_name)

        if matched_helpful_labels:
            capped_label_score = min(label_score, self.weights.max_label_score)
            score += capped_label_score
            positive_signals.append(f"Helpful labels: {', '.join(matched_helpful_labels)}")

        # 3. Clear, actionable problem
        has_actionable_language = bool(_ACTIONABLE_PATTERN.search(combined_lower))
        if has_actionable_language and title:
            score += self.weights.actionable_problem
            positive_signals.append("Clear, actionable problem statement")
        elif title and not title.endswith("?"):
            score += self.weights.actionable_problem // 3

        raw_broad_matches = _BROAD_SCOPE_PATTERN.findall(combined_lower)
        is_docs_or_test_helper = bool(_DOCS_OR_TEST_HELPER_CONTEXT_PATTERN.search(combined_lower)) or any(
            label in {"documentation", "docs", "tests", "test", "testing", "typo"}
            for label in normalized_labels
        )
        has_severe_overhaul = bool(_SEVERE_OVERHAUL_PATTERN.search(combined_lower))
        broad_matches = (
            raw_broad_matches if (has_severe_overhaul or not is_docs_or_test_helper) else []
        )

        complexity_labels = [
            label for label in normalized_labels if label in _COMPLEXITY_OR_RISK_LABELS
        ]

        if has_actionable_language and not broad_matches and not complexity_labels and body:
            score += self.weights.concrete_scope
            positive_signals.append("Focused, bounded scope")

        # 4. Investigation readiness
        has_technical_context = _has_technical_context(combined_text)
        has_repro_details = _has_reproduction_details(body_lower)

        if has_technical_context:
            score += self.weights.technical_context
            positive_signals.append("References code, files, or symbols")

        if has_repro_details:
            score += self.weights.reproduction_details
            positive_signals.append("Includes reproduction, error, or test context")

        if not has_technical_context and not has_repro_details and len(body) < 50:
            risk_flags.append("Insufficient information to begin investigating")

        # 5. Breadth, complexity, and staleness penalties
        if broad_matches:
            score -= self.weights.broad_scope_penalty
            risk_flags.append("Appears overly broad or architecturally complex")

        if complexity_labels:
            score -= self.weights.complexity_label_penalty
            risk_flags.append(
                f"Complexity or risk labels present: {', '.join(complexity_labels)}"
            )

        checklist_count = len(_CHECKLIST_ITEM_PATTERN.findall(body))
        if len(body) > 4000 or checklist_count > 10:
            score -= self.weights.large_body_penalty
            risk_flags.append("Large multi-part scope may require decomposition")

        if title.endswith("?") and not has_technical_context and not matched_helpful_labels:
            risk_flags.append("Reads like a support question rather than a code task")

        last_activity = _parse_iso_timestamp(issue.updated_at) or _parse_iso_timestamp(
            issue.created_at
        )
        if last_activity is not None:
            age_days = (self.reference_time - last_activity).days
            if age_days >= self.weights.very_stale_days_threshold:
                score -= self.weights.very_stale_penalty
                risk_flags.append(
                    f"Issue appears stale (no updates in {age_days} days)"
                )
            elif age_days >= self.weights.stale_days_threshold:
                score -= self.weights.stale_penalty
                risk_flags.append(
                    f"Issue has had no recent updates ({age_days} days)"
                )

        clamped_score = max(MIN_SCORE, min(MAX_SCORE, score))
        if eligibility == EligibilityStatus.ELIGIBLE:
            recommendation = self._classify_score(clamped_score)
        else:
            recommendation = Recommendation.REJECT

        explanation = _format_explanation(
            clamped_score,
            recommendation,
            eligibility,
            rejection_reasons,
            positive_signals,
            risk_flags,
        )

        return IssueEvaluation(
            issue=issue,
            score=clamped_score,
            recommendation=recommendation,
            positive_signals=positive_signals,
            risk_flags=risk_flags,
            explanation=explanation,
            eligibility=eligibility,
            rejection_reasons=rejection_reasons,
        )

    def _classify_score(self, score: int) -> Recommendation:
        """Map a numeric score (0-100) to a triage recommendation."""
        if score >= self.weights.strong_candidate_threshold:
            return Recommendation.STRONG_CANDIDATE
        if score >= self.weights.review_required_threshold:
            return Recommendation.REVIEW_REQUIRED
        return Recommendation.REJECT

    def evaluate_many(self, issues: Sequence[GitHubIssue]) -> list[IssueEvaluation]:
        """Evaluate multiple issues while preserving their input order."""
        return [self.evaluate(issue) for issue in issues]

    def rank_issues(self, issues: Sequence[GitHubIssue]) -> list[IssueEvaluation]:
        """Evaluate and sort issues deterministically with eligible issues first."""
        eligibility_priority = {
            EligibilityStatus.ELIGIBLE: 0,
            EligibilityStatus.UNKNOWN: 1,
            EligibilityStatus.INELIGIBLE: 2,
        }
        evaluations = self.evaluate_many(issues)
        return sorted(
            evaluations,
            key=lambda item: (
                eligibility_priority[item.eligibility],
                -item.score,
                item.issue.number,
            ),
        )

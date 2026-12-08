"""Contribution conflict detection via recent GitHub issue comments."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from prpilot.github.issue_discovery import GitHubIssue

DEFAULT_RECENT_COMMENTS_LIMIT = 25
DEFAULT_STALE_CLAIM_DAYS = 30
DEFAULT_TIMEOUT_SECONDS = 30
MAX_GRAPHQL_PAGE_SIZE = 100
DEFAULT_MAX_PAGES = 5

_ISSUE_COMMENTS_GRAPHQL_QUERY = """
query($owner: String!, $repo: String!, $number: Int!, $last: Int!, $before: String) {
  repository(owner: $owner, name: $repo) {
    issue(number: $number) {
      comments(last: $last, before: $before) {
        totalCount
        pageInfo {
          hasPreviousPage
          startCursor
        }
        nodes {
          author {
            login
          }
          body
          createdAt
          url
          isMinimized
        }
      }
    }
  }
}
""".strip()

_TOKEN_PATTERN = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|Bearer\s+[A-Za-z0-9._-]+)"
)
_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_HOST_PATTERN = re.compile(r"^[A-Za-z0-9.-]+(?::\d+)?$")

_RATE_LIMIT_MARKERS = (
    "rate limit",
    "api rate limit exceeded",
    "secondary rate limit",
    "http 429",
    "too many requests",
)
_PERMISSION_OR_AUTH_MARKERS = (
    "gh auth login",
    "not logged",
    "authentication",
    "authenticate",
    "bad credentials",
    "http 401",
    "401 unauthorized",
    "http 403",
    "forbidden",
    "resource not accessible",
    "permission",
    "saml",
)

_INTERROGATIVE_PREFIX_PATTERN = re.compile(
    r"^(?:is|are|was|were|do|does|did|have|has|had|can|could|may|might|will|would|should)\b"
)
_PERMISSION_REQUEST_PATTERN = re.compile(
    r"\b(?:can|could|may)\s+i\s+(?:work\s+on|take|fix)\s+this\b"
)

_NEGATION_PATTERN = re.compile(
    r"\b(?:"
    r"haven['’]?t|have\s+not|hasn['’]?t|has\s+not|didn['’]?t|did\s+not"
    r"|don['’]?t|do\s+not|doesn['’]?t|does\s+not|won['’]?t|will\s+not"
    r"|can['’]?t|cannot|couldn['’]?t|could\s+not|never|not\s+yet"
    r"|no\s+pr|no\s+pull\s+request"
    r"|(?:nobody|no\s+one)\s+(?:has|is|was|opened|submitted|working|taking)"
    r")\b"
)

_HYPOTHETICAL_PATTERN = re.compile(
    r"(?:^\s*(?:if|unless|whether|suppose|assuming|in\s+case|whenever|should\s+(?:anyone|someone))\b"
    r"|\b(?:would\s+have\s+to|might\s+have|if\s+(?:anyone|someone|you|we|i)\s+"
    r"(?:opened|submitted|open|submit|worked|work|took|take))\b)"
)

_RELEASE_OR_ABANDON_PATTERN = re.compile(
    r"\b(?:"
    r"(?:no\s+longer|not)\s+working\s+on(?:\s+this)?"
    r"|stopped\s+working\s+on(?:\s+this)?"
    r"|(?:cannot|can['’]?t|won['’]?t\s+be\s+able\s+to)\s+(?:work\s+on|finish|continue|take)(?:\s+this)?"
    r"|feel\s+free\s+to\s+take(?:\s+this)?"
    r"|anyone\s+(?:else\s+)?can\s+take(?:\s+this)?"
    r"|up\s+for\s+grabs"
    r"|unassigning\s+myself"
    r"|(?:closed|closing|abandoned|withdrew)\s+(?:my\s+)?(?:pr|pull\s+request)(?:\s*#\d+)?"
    r")\b"
)

_INACTIVE_PR_CLAUSE_PATTERN = re.compile(
    r"\b(?:was|is|got|already)?\s*(?:closed|merged|reverted|abandoned|stale|superseded|"
    r"unrelated|not\s+related|didn['’]?t\s+fix|did\s+not\s+fix|doesn['’]?t\s+fix|does\s+not\s+fix)\b"
)

_PR_SUBMISSION_PATTERN = re.compile(
    r"\b(?:"
    r"(?:i['’]?ve|i\s+have|i)\s+(?:opened|submitted|created|raised)\s+"
    r"(?:a\s+|my\s+)?(?:draft\s+)?(?:pr|pull\s+request)(?:\s*#\d+)?"
    r"|(?:i['’]?ve|i\s+have|i)\s+(?:opened|submitted|created|raised)\s+"
    r"(?:pr|pull\s+request)\s*#\d+"
    r"|my\s+(?:draft\s+)?(?:pr|pull\s+request)(?:\s*#\d+)?\s+(?:is\s+)?(?:up|ready|open|opened|submitted)"
    r"|here(?:'s|\s+is)\s+(?:a\s+|my\s+|the\s+)?(?:draft\s+)?(?:pr|pull\s+request)(?:\s*#\d+)?"
    r")\b"
)

_PR_COMING_PATTERN = re.compile(
    r"\b(?:"
    r"(?:pr|pull\s+request)\s+(?:coming|incoming|on\s+the\s+way|is\s+on\s+the\s+way|soon)"
    r"|i(?:'ll|\s+will)\s+(?:open|submit|send|create|raise)\s+(?:a\s+)?(?:pr|pull\s+request)\b"
    r"|i(?:'m|\s+am)\s+(?:opening|preparing|drafting)\s+(?:a\s+)?(?:pr|pull\s+request)\b"
    r")\b"
)

_IMPLEMENTATION_COMMITMENT_PATTERN = re.compile(
    r"\b(?:"
    r"(?:i(?:'m|\s+am)?\s+)?(?:currently\s+)?implementing\s+(?:a\s+fix|this|it|a\s+patch)"
    r"|(?:i(?:'m|\s+am)?\s+)?working\s+on\s+(?:a\s+fix|a\s+patch|fixing\s+this)"
    r"|(?:i(?:'m|\s+am)?\s+)?putting\s+together\s+(?:a\s+fix|a\s+pr|a\s+patch)"
    r")\b"
)

_EXPLICIT_CLAIM_PATTERN = re.compile(
    r"\b(?:"
    r"(?:i(?:'m|\s+am)?\s+)?(?:currently\s+)?working\s+on\s+(?:this|it)\b"
    r"|i(?:'ll|\s+will)\s+(?:take|handle|fix|work\s+on)\s+(?:this|it)\b"
    r"|i(?:'m|\s+am)\s+(?:taking\s+this|on\s+it)\b"
    r"|let\s+me\s+(?:take|fix|handle)\s+this\b"
    r"|assigning\s+myself\b"
    r"|count\s+me\s+in\b"
    r")"
)

_TENTATIVE_WIP_PATTERN = re.compile(
    r"\b(?:"
    r"(?:can|could|may)\s+i\s+(?:work\s+on|take|fix)\s+this\b"
    r"|i(?:'d|\s+would)\s+like\s+to\s+(?:work\s+on|take|fix)\s+this\b"
    r"|interested\s+in\s+(?:working\s+on|taking)\s+this\b"
    r"|(?:i(?:'ll|\s+will)?\s+)?(?:look|looking)\s+into\s+this\b"
    r"|taking\s+a\s+look(?:\s+at\s+this)?\b"
    r"|(?:i(?:'m|\s+am)?\s+)?investigating\s+this\b"
    r"|planning\s+to\s+work\s+on\s+this\b"
    r"|might\s+(?:open\s+a\s+pr|work\s+on\s+this)\b"
    r")"
)

_GITHUB_URL_REF_PATTERN = re.compile(
    r"https?://[^/\s]+/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(pull|issues)/([1-9]\d*)\b"
)
_CROSS_REPO_REF_PATTERN = re.compile(
    r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#([1-9]\d*)\b"
)
_EXPLICIT_PR_NUMBER_PATTERN = re.compile(
    r"\b(?:pr|pull\s+request|mr)\s*#([1-9]\d*)\b", re.IGNORECASE
)
_HASH_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_/&#])#([1-9]\d{0,6})\b")

_SIGNAL_PRIORITY = {
    "pr_submitted": 0,
    "pr_coming": 1,
    "implementation_commitment": 2,
    "explicit_claim": 3,
    "stale_commitment": 4,
    "tentative_wip": 5,
    "pr_reference": 6,
    "issue_reference": 7,
}

_CONFIRMED_SIGNAL_KINDS = frozenset(
    {
        "pr_submitted",
        "pr_coming",
        "implementation_commitment",
        "explicit_claim",
    }
)


class ConflictStatus(StrEnum):
    """Contribution conflict assessment status."""

    CONFIRMED_CONFLICT = "confirmed_conflict"
    POSSIBLE_CONFLICT = "possible_conflict"
    NO_DETECTED_CONFLICT = "no_detected_conflict"
    UNABLE_TO_VERIFY = "unable_to_verify"


class ConflictConfidence(StrEnum):
    """Confidence level associated with a conflict detection result."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class IssueComment:
    """Normalized representation of a GitHub issue comment."""

    author: str
    body: str
    created_at: str = ""
    url: str = ""
    is_minimized: bool = False


@dataclass(frozen=True)
class DetectedSignal:
    """A detected work-in-progress signal or reference inside a comment."""

    kind: str
    matched_text: str
    comment_author: str
    comment_created_at: str
    excerpt: str


@dataclass(frozen=True)
class IssueReference:
    """A PR or issue reference found in issue comments."""

    kind: str
    number: int
    repository: str
    url: str = ""


@dataclass(frozen=True)
class ConflictDetectionResult:
    """Structured result returned by `ConflictDetector`."""

    issue: GitHubIssue
    status: ConflictStatus
    confidence: ConflictConfidence
    detected_signals: list[DetectedSignal] = field(default_factory=list)
    related_references: list[IssueReference] = field(default_factory=list)
    explanation: str = ""
    inspected_comment_count: int = 0
    total_comment_count: int | None = None
    is_history_complete: bool = True


@dataclass(frozen=True)
class _ParsedCommentsPage:
    """Parsed page of GraphQL or legacy comment output."""

    comments: list[IssueComment]
    total_count: int | None
    has_previous_page: bool
    start_cursor: str | None


@dataclass(frozen=True)
class _ParsedRepoTarget:
    """Normalized repository coordinates for GitHub CLI invocation."""

    hostname: str | None
    owner: str
    repo: str

    @property
    def name_with_owner(self) -> str:
        return f"{self.owner}/{self.repo}"


def _parse_repository_target(repository: object) -> _ParsedRepoTarget | None:
    """Parse `owner/repo` or `host/owner/repo` into validated components."""
    if not isinstance(repository, str):
        return None
    stripped = repository.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        return None

    parts = stripped.split("/")
    if len(parts) == 2:
        owner, repo = parts
        if _SEGMENT_PATTERN.match(owner) and _SEGMENT_PATTERN.match(repo):
            return _ParsedRepoTarget(hostname=None, owner=owner, repo=repo)
        return None

    if len(parts) == 3:
        host, owner, repo = parts
        if (
            _HOST_PATTERN.match(host)
            and ("." in host or ":" in host)
            and _SEGMENT_PATTERN.match(owner)
            and _SEGMENT_PATTERN.match(repo)
        ):
            return _ParsedRepoTarget(hostname=host, owner=owner, repo=repo)
        return None

    return None


def _sanitize_error_text(text: str) -> str:
    """Redact credential or token patterns from CLI output."""
    return _TOKEN_PATTERN.sub("[REDACTED]", text.strip())


def _classify_cli_failure(returncode: int, raw_error: str) -> str:
    """Map a non-zero `gh` CLI failure into a safe, human-readable message."""
    sanitized = _sanitize_error_text(raw_error)
    lowered = raw_error.lower()

    if any(marker in lowered for marker in _RATE_LIMIT_MARKERS):
        detail = f" Details: {sanitized}" if sanitized else ""
        return f"GitHub API rate limit reached while retrieving issue comments.{detail}"

    if any(marker in lowered for marker in _PERMISSION_OR_AUTH_MARKERS):
        detail = f" Details: {sanitized}" if sanitized else ""
        return (
            "GitHub CLI lacks authentication or permissions to inspect issue comments."
            f"{detail}"
        )

    detail = f": {sanitized}" if sanitized else ""
    return f"GitHub CLI failed with exit code {returncode}{detail}"


def _make_excerpt(text: str, max_length: int = 120) -> str:
    """Return a single-line bounded excerpt from comment text."""
    collapsed = re.sub(r"\s+", " ", text.strip())
    if len(collapsed) <= max_length:
        return collapsed
    return f"{collapsed[: max_length - 3].rstrip()}..."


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


def _parse_comment_author(raw_author: object) -> str:
    """Extract author login safely from a comment author field."""
    if raw_author is None:
        return ""
    if isinstance(raw_author, str):
        return raw_author
    if isinstance(raw_author, dict):
        for key in ("login", "name"):
            value = raw_author.get(key)
            if isinstance(value, str):
                return value
            if value is not None:
                raise TypeError(f"Unexpected comment author '{key}' type.")
        return ""
    raise TypeError("Unexpected comment 'author' structure.")


def _parse_comment_entries(raw_comments: Any) -> list[IssueComment]:
    """Validate and convert a list of comment JSON dicts into `IssueComment` objects."""
    if not isinstance(raw_comments, list):
        raise TypeError("Unexpected JSON response structure: 'comments' must be a list.")

    comments: list[IssueComment] = []
    for entry in raw_comments:
        if not isinstance(entry, dict):
            raise TypeError("Unexpected comment entry structure: expected JSON object.")

        body = entry.get("body", "")
        if body is None:
            body = ""
        elif not isinstance(body, str):
            raise TypeError("Unexpected comment 'body' type: expected string or null.")

        created_at = entry.get("createdAt", "")
        if created_at is None:
            created_at = ""
        elif not isinstance(created_at, str):
            raise TypeError("Unexpected comment 'createdAt' type: expected string or null.")

        url = entry.get("url", "")
        if url is None:
            url = ""
        elif not isinstance(url, str):
            raise TypeError("Unexpected comment 'url' type: expected string or null.")

        is_minimized = entry.get("isMinimized", False)
        if is_minimized is None:
            is_minimized = False
        elif not isinstance(is_minimized, bool):
            raise TypeError("Unexpected comment 'isMinimized' type: expected boolean or null.")

        author = _parse_comment_author(entry.get("author"))
        comments.append(
            IssueComment(
                author=author,
                body=body,
                created_at=created_at,
                url=url,
                is_minimized=is_minimized,
            )
        )

    return comments


def _parse_comments_payload(raw_output: str) -> _ParsedCommentsPage:
    """Parse `gh api graphql` (or legacy `gh issue view`) comments JSON output."""
    try:
        payload = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON response from GitHub CLI: {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise TypeError("Unexpected JSON response structure: expected JSON object.")

    if payload.get("errors"):
        errors = payload["errors"]
        first_msg = ""
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            msg = errors[0].get("message")
            if isinstance(msg, str):
                first_msg = _sanitize_error_text(msg)
        detail = f": {first_msg}" if first_msg else ""
        raise ValueError(f"GitHub GraphQL API returned errors{detail}")

    # Primary GraphQL structure: data.repository.issue.comments
    if "data" in payload:
        data = payload["data"]
        if not isinstance(data, dict):
            raise TypeError("Unexpected GraphQL response structure: 'data' must be an object.")
        repository = data.get("repository")
        if not isinstance(repository, dict):
            raise ValueError("Repository not found or inaccessible in GitHub GraphQL response.")
        issue_obj = repository.get("issue")
        if not isinstance(issue_obj, dict):
            raise ValueError("Issue not found or inaccessible in GitHub GraphQL response.")
        comments_conn = issue_obj.get("comments")
        if not isinstance(comments_conn, dict) or "nodes" not in comments_conn:
            raise ValueError("Unexpected GraphQL response structure: missing 'comments.nodes'.")

        total_count = comments_conn.get("totalCount")
        if total_count is not None and (isinstance(total_count, bool) or not isinstance(total_count, int)):
            raise TypeError("Unexpected GraphQL 'totalCount' type: expected integer.")

        page_info = comments_conn.get("pageInfo") or {}
        if not isinstance(page_info, dict):
            raise TypeError("Unexpected GraphQL 'pageInfo' type: expected object.")

        has_previous = page_info.get("hasPreviousPage", False)
        if not isinstance(has_previous, bool):
            raise TypeError("Unexpected GraphQL 'hasPreviousPage' type: expected boolean.")

        start_cursor = page_info.get("startCursor")
        if start_cursor is not None and not isinstance(start_cursor, str):
            raise TypeError("Unexpected GraphQL 'startCursor' type: expected string or null.")

        comments = _parse_comment_entries(comments_conn["nodes"])
        return _ParsedCommentsPage(
            comments=comments,
            total_count=total_count,
            has_previous_page=has_previous,
            start_cursor=start_cursor,
        )

    # Fallback flat structure: {"comments": [...]}
    if "comments" in payload:
        comments = _parse_comment_entries(payload["comments"])
        return _ParsedCommentsPage(
            comments=comments,
            total_count=None,
            has_previous_page=False,
            start_cursor=None,
        )

    raise ValueError(
        "Unexpected JSON response structure: expected GraphQL 'data' or 'comments' field."
    )


def _extract_references(
    body: str,
    *,
    default_repo: str,
    self_issue_number: int,
) -> list[tuple[IssueReference, bool]]:
    """Extract PR/issue references and whether each PR mention is marked inactive."""
    references: list[tuple[IssueReference, bool]] = []
    seen_keys: set[tuple[str, str, int]] = set()
    consumed_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= c_start or start >= c_end) for c_start, c_end in consumed_spans)

    def _clause_is_inactive(start: int, end: int) -> bool:
        clause_start = max(
            body.rfind("\n", 0, start),
            body.rfind(".", 0, start),
            body.rfind(";", 0, start),
        )
        clause_end_candidates = [
            idx
            for idx in (
                body.find("\n", end),
                body.find(".", end),
                body.find(";", end),
            )
            if idx != -1
        ]
        clause_end = min(clause_end_candidates) if clause_end_candidates else len(body)
        clause = body[clause_start + 1 : clause_end].lower()
        return bool(_INACTIVE_PR_CLAUSE_PATTERN.search(clause))

    def _add_ref(
        kind: str,
        number: int,
        repo: str,
        span: tuple[int, int],
        url: str = "",
    ) -> None:
        if kind != "pr" and repo == default_repo and number == self_issue_number:
            return
        key = (kind, repo, number)
        if key not in seen_keys:
            seen_keys.add(key)
            is_inactive = kind == "pr" and _clause_is_inactive(*span)
            references.append(
                (IssueReference(kind=kind, number=number, repository=repo, url=url), is_inactive)
            )

    for match in _GITHUB_URL_REF_PATTERN.finditer(body):
        repo, path_kind, num_str = match.group(1), match.group(2), match.group(3)
        kind = "pr" if path_kind == "pull" else "issue"
        _add_ref(kind, int(num_str), repo, match.span(), url=match.group(0))
        consumed_spans.append(match.span())

    for match in _CROSS_REPO_REF_PATTERN.finditer(body):
        if _overlaps(*match.span()):
            continue
        repo, num_str = match.group(1), match.group(2)
        prefix = body[max(0, match.start() - 16) : match.start()].lower()
        kind = "pr" if re.search(r"\b(?:pr|pull\s+request|mr)\s*$", prefix) else "issue"
        _add_ref(kind, int(num_str), repo, match.span())
        consumed_spans.append(match.span())

    for match in _EXPLICIT_PR_NUMBER_PATTERN.finditer(body):
        if _overlaps(*match.span()):
            continue
        _add_ref("pr", int(match.group(1)), default_repo, match.span())
        consumed_spans.append(match.span())

    for match in _HASH_NUMBER_PATTERN.finditer(body):
        if _overlaps(*match.span()):
            continue
        _add_ref("issue", int(match.group(1)), default_repo, match.span())
        consumed_spans.append(match.span())

    return references


def _split_clauses(body: str) -> list[str]:
    """Split a comment body into sentence-level and contrast clauses."""
    clauses: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
        stripped = sentence.strip()
        if not stripped:
            continue
        parts = re.split(r";|\s*,\s*(?=(?:but|however|though)\b)", stripped, flags=re.IGNORECASE)
        for part in parts:
            part_stripped = part.strip()
            if part_stripped:
                clauses.append(part_stripped)
    return clauses


def _analyze_comment_clauses(
    comment: IssueComment,
) -> tuple[list[DetectedSignal], bool, bool]:
    """Extract WIP signals, general claim release, and PR abandonment flags."""
    signals: list[DetectedSignal] = []
    released_claim = False
    abandoned_pr = False

    for clause in _split_clauses(comment.body):
        lowered = clause.lower()
        if _RELEASE_OR_ABANDON_PATTERN.search(lowered):
            released_claim = True
            if re.search(
                r"\b(?:closed|closing|abandoned|withdrew)\s+(?:my\s+)?(?:pr|pull\s+request)\b",
                lowered,
            ):
                abandoned_pr = True
            continue

        is_question = clause.endswith("?") or bool(_INTERROGATIVE_PREFIX_PATTERN.match(lowered))
        if is_question:
            perm_match = _PERMISSION_REQUEST_PATTERN.search(lowered)
            if perm_match is not None and not _NEGATION_PATTERN.search(lowered):
                signals.append(
                    DetectedSignal(
                        kind="tentative_wip",
                        matched_text=perm_match.group(0),
                        comment_author=comment.author,
                        comment_created_at=comment.created_at,
                        excerpt=_make_excerpt(clause),
                    )
                )
            continue

        if _NEGATION_PATTERN.search(lowered):
            continue

        if _HYPOTHETICAL_PATTERN.search(lowered):
            tentative_hyp = _TENTATIVE_WIP_PATTERN.search(lowered)
            if tentative_hyp is not None:
                signals.append(
                    DetectedSignal(
                        kind="tentative_wip",
                        matched_text=tentative_hyp.group(0),
                        comment_author=comment.author,
                        comment_created_at=comment.created_at,
                        excerpt=_make_excerpt(clause),
                    )
                )
            continue

        excerpt = _make_excerpt(clause)
        matched_confirmed = False
        for kind, pattern in (
            ("pr_submitted", _PR_SUBMISSION_PATTERN),
            ("pr_coming", _PR_COMING_PATTERN),
            ("implementation_commitment", _IMPLEMENTATION_COMMITMENT_PATTERN),
            ("explicit_claim", _EXPLICIT_CLAIM_PATTERN),
        ):
            match = pattern.search(lowered)
            if match is not None:
                signals.append(
                    DetectedSignal(
                        kind=kind,
                        matched_text=match.group(0),
                        comment_author=comment.author,
                        comment_created_at=comment.created_at,
                        excerpt=excerpt,
                    )
                )
                matched_confirmed = True
                break

        if matched_confirmed:
            continue

        tentative_match = _TENTATIVE_WIP_PATTERN.search(lowered)
        if tentative_match is not None:
            signals.append(
                DetectedSignal(
                    kind="tentative_wip",
                    matched_text=tentative_match.group(0),
                    comment_author=comment.author,
                    comment_created_at=comment.created_at,
                    excerpt=excerpt,
                )
            )

    return signals, released_claim, abandoned_pr


def _order_comments_chronologically(comments: list[IssueComment]) -> list[IssueComment]:
    """Sort comments by UTC timestamp if all are valid; otherwise keep response order."""
    parsed_times = [_parse_iso_timestamp(comment.created_at) for comment in comments]
    if all(dt is not None for dt in parsed_times):
        paired = list(zip(parsed_times, range(len(comments)), comments, strict=True))
        paired.sort(key=lambda item: (item[0], item[1]))  # type: ignore[arg-type]
        return [item[2] for item in paired]
    return list(comments)


class ConflictDetector:
    """Detect active contribution conflicts via recent `gh` issue comments.

    Results are intentionally not cached because GitHub comments can be added,
    edited, or deleted externally without a reliable local invalidation signal.
    """

    def __init__(
        self,
        gh_executable: str = "gh",
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        recent_comments_limit: int = DEFAULT_RECENT_COMMENTS_LIMIT,
        stale_claim_days: int = DEFAULT_STALE_CLAIM_DAYS,
        reference_time: datetime | None = None,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> None:
        """Initialize the conflict detector.

        Args:
            gh_executable: Name or path of the GitHub CLI binary.
            timeout_seconds: Maximum time in seconds to wait for `gh`.
            recent_comments_limit: Maximum number of recent comments to inspect.
            stale_claim_days: Age threshold (in days) after which an unconfirmed/older
                commitment downgrades from confirmed to `possible_conflict`.
            reference_time: Reference UTC timestamp used to evaluate claim staleness
                deterministically. Defaults to current UTC time at instantiation.
            max_pages: Maximum backward GraphQL pages to fetch when retrieving more
                than 100 comments.
        """
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive number.")
        if isinstance(recent_comments_limit, bool) or recent_comments_limit <= 0:
            raise ValueError("recent_comments_limit must be a positive integer.")
        if isinstance(stale_claim_days, bool) or stale_claim_days <= 0:
            raise ValueError("stale_claim_days must be a positive integer.")
        if isinstance(max_pages, bool) or max_pages <= 0:
            raise ValueError("max_pages must be a positive integer.")

        self.gh_executable = gh_executable
        self.timeout_seconds = timeout_seconds
        self.recent_comments_limit = recent_comments_limit
        self.stale_claim_days = stale_claim_days
        self.reference_time = _normalize_reference_time(reference_time)
        self.max_pages = max_pages

    def build_command(
        self,
        issue: GitHubIssue,
        *,
        limit: int | None = None,
        before_cursor: str | None = None,
    ) -> list[str]:
        """Build the read-only `gh api graphql` command for recent comment retrieval."""
        target = _parse_repository_target(issue.repository)
        if target is None:
            raise ValueError("Issue is missing a valid repository ('owner/repo' or 'host/owner/repo').")
        if isinstance(issue.number, bool) or not isinstance(issue.number, int) or issue.number <= 0:
            raise ValueError("Issue number must be a positive integer.")

        effective_limit = min(
            limit if limit is not None else self.recent_comments_limit,
            MAX_GRAPHQL_PAGE_SIZE,
        )
        command = [
            self.gh_executable,
            "api",
            "graphql",
        ]
        if target.hostname is not None:
            command.append(f"--hostname={target.hostname}")

        command.extend(
            [
                "-f",
                f"query={_ISSUE_COMMENTS_GRAPHQL_QUERY}",
                "-f",
                f"owner={target.owner}",
                "-f",
                f"repo={target.repo}",
                "-F",
                f"number={issue.number}",
                "-F",
                f"last={effective_limit}",
            ]
        )
        if before_cursor:
            command.extend(["-f", f"before={before_cursor}"])
        return command

    def _run_gh_command(self, command: list[str]) -> tuple[str | None, str | None]:
        """Execute a `gh` CLI command safely without interactive prompts."""
        env = dict(os.environ)
        env["GH_PROMPT_DISABLED"] = "1"
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                timeout=self.timeout_seconds,
                check=False,
                env=env,
            )
        except FileNotFoundError:
            return None, (
                f"Unable to verify conflicts: GitHub CLI ('{self.gh_executable}') "
                "is not installed or not found in PATH."
            )
        except subprocess.TimeoutExpired:
            return None, (
                "Unable to verify conflicts: GitHub CLI command timed out after "
                f"{self.timeout_seconds} seconds."
            )
        except OSError as exc:
            return None, f"Unable to verify conflicts: failed to execute GitHub CLI ({exc})."

        if completed.returncode != 0:
            raw_error = completed.stderr or completed.stdout or ""
            return None, f"Unable to verify conflicts: {_classify_cli_failure(completed.returncode, raw_error)}"

        return completed.stdout, None

    def detect(self, issue: GitHubIssue) -> ConflictDetectionResult:
        """Fetch recent issue comments via `gh` and assess contribution conflicts."""
        target = _parse_repository_target(issue.repository)
        if (
            target is None
            or isinstance(issue.number, bool)
            or not isinstance(issue.number, int)
            or issue.number <= 0
        ):
            return ConflictDetectionResult(
                issue=issue,
                status=ConflictStatus.UNABLE_TO_VERIFY,
                confidence=ConflictConfidence.LOW,
                explanation=(
                    "Unable to verify conflicts: issue is missing a valid repository "
                    "('owner/repo' or 'host/owner/repo') or positive issue number."
                ),
            )

        collected_pages: list[list[IssueComment]] = []
        total_count: int | None = None
        before_cursor: str | None = None
        has_more_older = False
        remaining = self.recent_comments_limit

        for _ in range(self.max_pages):
            page_limit = min(remaining, MAX_GRAPHQL_PAGE_SIZE)
            command = self.build_command(issue, limit=page_limit, before_cursor=before_cursor)
            stdout, error_msg = self._run_gh_command(command)
            if error_msg is not None or stdout is None:
                return ConflictDetectionResult(
                    issue=issue,
                    status=ConflictStatus.UNABLE_TO_VERIFY,
                    confidence=ConflictConfidence.LOW,
                    explanation=error_msg or "Unable to verify conflicts: empty CLI output.",
                )

            try:
                page = _parse_comments_payload(stdout)
            except (ValueError, TypeError) as exc:
                return ConflictDetectionResult(
                    issue=issue,
                    status=ConflictStatus.UNABLE_TO_VERIFY,
                    confidence=ConflictConfidence.LOW,
                    explanation=f"Unable to verify conflicts: {exc}",
                )

            collected_pages.append(page.comments)
            if total_count is None:
                total_count = page.total_count
            has_more_older = page.has_previous_page
            remaining -= len(page.comments)

            if not page.has_previous_page or not page.start_cursor or remaining <= 0:
                break
            before_cursor = page.start_cursor

        # Backward GraphQL pages arrive newest-page-first; reverse pages to chronological order.
        all_fetched_comments: list[IssueComment] = []
        for page_comments in reversed(collected_pages):
            all_fetched_comments.extend(page_comments)

        is_history_complete = not has_more_older
        if total_count is not None and len(all_fetched_comments) < total_count:
            is_history_complete = False

        return self.analyze_comments(
            issue,
            all_fetched_comments,
            total_comment_count=total_count,
            is_history_complete=is_history_complete,
        )

    def analyze_comments(
        self,
        issue: GitHubIssue,
        comments: list[IssueComment],
        *,
        total_comment_count: int | None = None,
        is_history_complete: bool | None = None,
    ) -> ConflictDetectionResult:
        """Analyze retrieved comments deterministically for claims and references."""
        active_comments = [comment for comment in comments if not comment.is_minimized]
        ordered_comments = _order_comments_chronologically(active_comments)

        truncated_by_limit = len(ordered_comments) > self.recent_comments_limit
        recent_comments = ordered_comments[-self.recent_comments_limit :]

        effective_total = (
            total_comment_count if total_comment_count is not None else len(comments)
        )
        if is_history_complete is None:
            history_complete = not truncated_by_limit
        else:
            history_complete = is_history_complete and not truncated_by_limit

        # Track claims and PR references per author so one author's release
        # never affects another author's active claim.
        active_author_claims: dict[str, list[DetectedSignal]] = {}
        active_author_pr_refs: dict[str, list[DetectedSignal]] = {}
        anonymous_claims: list[DetectedSignal] = []
        anonymous_pr_refs: list[DetectedSignal] = []

        all_references: list[IssueReference] = []
        seen_ref_keys: set[tuple[str, str, int]] = set()

        parsed_target = _parse_repository_target(issue.repository)
        default_repo = (
            parsed_target.name_with_owner
            if parsed_target is not None
            else (issue.repository or "").strip()
        )

        for comment in recent_comments:
            comment_signals, released_claim, abandoned_pr = _analyze_comment_clauses(comment)
            author_key = comment.author.strip().lower()

            if released_claim and author_key:
                if author_key in active_author_claims:
                    active_author_claims[author_key] = [
                        sig
                        for sig in active_author_claims[author_key]
                        if (sig.kind == "pr_submitted" and not abandoned_pr)
                    ]
                if abandoned_pr and author_key in active_author_pr_refs:
                    active_author_pr_refs.pop(author_key, None)

            if comment_signals:
                if author_key:
                    active_author_claims.setdefault(author_key, []).extend(comment_signals)
                else:
                    anonymous_claims.extend(comment_signals)

            refs_with_status = _extract_references(
                comment.body,
                default_repo=default_repo,
                self_issue_number=issue.number,
            )
            for ref, is_inactive in refs_with_status:
                ref_key = (ref.kind, ref.repository, ref.number)
                if ref_key not in seen_ref_keys:
                    seen_ref_keys.add(ref_key)
                    all_references.append(ref)

                if ref.kind == "pr" and not is_inactive and not abandoned_pr:
                    pr_signal = DetectedSignal(
                        kind="pr_reference",
                        matched_text=ref.url or f"{ref.repository}#{ref.number}",
                        comment_author=comment.author,
                        comment_created_at=comment.created_at,
                        excerpt=_make_excerpt(comment.body),
                    )
                    if author_key:
                        active_author_pr_refs.setdefault(author_key, []).append(pr_signal)
                    else:
                        anonymous_pr_refs.append(pr_signal)

        raw_wip_signals: list[DetectedSignal] = list(anonymous_claims)
        for author_sigs in active_author_claims.values():
            raw_wip_signals.extend(author_sigs)

        pr_ref_signals: list[DetectedSignal] = list(anonymous_pr_refs)
        for author_prs in active_author_pr_refs.values():
            pr_ref_signals.extend(author_prs)

        # Apply stale-claim decay: old commitments become stale_commitment (POSSIBLE_CONFLICT),
        # never disappearing into a false NO_DETECTED_CONFLICT.
        wip_signals: list[DetectedSignal] = []
        stale_claim_found = False
        for sig in raw_wip_signals:
            created_dt = _parse_iso_timestamp(sig.comment_created_at)
            is_stale = (
                sig.kind in _CONFIRMED_SIGNAL_KINDS
                and created_dt is not None
                and (self.reference_time - created_dt).days >= self.stale_claim_days
            )
            if is_stale:
                stale_claim_found = True
                wip_signals.append(
                    DetectedSignal(
                        kind="stale_commitment",
                        matched_text=sig.matched_text,
                        comment_author=sig.comment_author,
                        comment_created_at=sig.comment_created_at,
                        excerpt=sig.excerpt,
                    )
                )
            else:
                wip_signals.append(sig)

        all_signals = wip_signals + pr_ref_signals
        all_signals.sort(
            key=lambda sig: (
                _parse_iso_timestamp(sig.comment_created_at) or datetime.min.replace(tzinfo=UTC)
            ),
            reverse=True,
        )
        all_signals.sort(key=lambda sig: _SIGNAL_PRIORITY.get(sig.kind, 99))

        has_confirmed_wip = any(sig.kind in _CONFIRMED_SIGNAL_KINDS for sig in wip_signals)
        has_tentative_wip = any(sig.kind == "tentative_wip" for sig in wip_signals)
        has_pr_refs = bool(pr_ref_signals)

        partial_note = (
            ""
            if history_complete
            else (
                f" Note: comment history is incomplete (inspected {len(recent_comments)} "
                f"of {effective_total} total comments)."
            )
        )

        if has_confirmed_wip:
            status = ConflictStatus.CONFIRMED_CONFLICT
            confidence = ConflictConfidence.HIGH
            explanation = (
                f"Detected explicit work-in-progress or PR submission claim(s) across "
                f"{len(recent_comments)} inspected comment(s).{partial_note}"
            )
        elif stale_claim_found or has_tentative_wip or has_pr_refs:
            status = ConflictStatus.POSSIBLE_CONFLICT
            confidence = ConflictConfidence.MEDIUM
            if stale_claim_found and not has_tentative_wip and not has_pr_refs:
                explanation = (
                    f"Detected stale work-in-progress commitment(s) older than "
                    f"{self.stale_claim_days} days across {len(recent_comments)} inspected "
                    f"comment(s); manual verification recommended.{partial_note}"
                )
            else:
                explanation = (
                    f"Detected tentative interest, stale commitment, or unverified PR "
                    f"reference(s) across {len(recent_comments)} inspected comment(s); "
                    f"human review recommended.{partial_note}"
                )
        elif not history_complete:
            status = ConflictStatus.UNABLE_TO_VERIFY
            confidence = ConflictConfidence.LOW
            explanation = (
                f"Inspected the {len(recent_comments)} most recent of {effective_total} "
                "comments with no active signals found, but earlier comments were not "
                "retrieved; cannot verify absence of older claims or PR references."
            )
        else:
            status = ConflictStatus.NO_DETECTED_CONFLICT
            confidence = ConflictConfidence.MEDIUM
            explanation = (
                f"No WIP claims or active PR references detected in {len(recent_comments)} "
                "inspected comment(s). Absence of detected comments does not guarantee "
                "no unlinked PR or external work exists."
            )

        return ConflictDetectionResult(
            issue=issue,
            status=status,
            confidence=confidence,
            detected_signals=all_signals,
            related_references=all_references,
            explanation=explanation,
            inspected_comment_count=len(recent_comments),
            total_comment_count=effective_total,
            is_history_complete=history_complete,
        )

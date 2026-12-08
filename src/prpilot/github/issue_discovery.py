"""GitHub issue discovery via the local GitHub CLI (`gh`)."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_LIMIT = 30
MIN_LIMIT = 1
MAX_LIMIT = 100
DEFAULT_TIMEOUT_SECONDS = 30

ISSUE_JSON_FIELDS: tuple[str, ...] = (
    "number",
    "title",
    "url",
    "repository",
    "state",
    "author",
    "labels",
    "assignees",
    "createdAt",
    "updatedAt",
    "body",
)

_TOKEN_PATTERN = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|Bearer\s+[A-Za-z0-9._-]+)"
)

_AUTH_ERROR_MARKERS = (
    "gh auth login",
    "not logged",
    "authentication",
    "authenticate",
    "bad credentials",
    "http 401",
    "401 unauthorized",
)


class IssueDiscoveryError(Exception):
    """Raised when discovering GitHub issues fails."""


@dataclass
class GitHubIssue:
    """Structured representation of a discovered GitHub issue."""

    number: int
    title: str
    url: str
    repository: str
    state: str
    author: str
    labels: list[str] = field(default_factory=list)
    assignees: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    body: str = ""


def _sanitize_error_text(text: str) -> str:
    """Redact any credential or token patterns from CLI output."""
    return _TOKEN_PATTERN.sub("[REDACTED]", text.strip())


def _is_auth_error(stderr: str) -> bool:
    """Return True if stderr indicates a GitHub CLI authentication problem."""
    lowered = stderr.lower()
    return any(marker in lowered for marker in _AUTH_ERROR_MARKERS)


def _require_int(payload: dict[str, Any], key: str) -> int:
    """Extract a required integer field (excluding booleans) from an issue payload."""
    if key not in payload:
        raise IssueDiscoveryError(f"Missing required field '{key}' in issue payload.")
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise IssueDiscoveryError(
            f"Expected integer for field '{key}' in issue payload, got {type(value).__name__}."
        )
    return value


def _require_str(payload: dict[str, Any], key: str) -> str:
    """Extract a required string field from an issue payload."""
    if key not in payload:
        raise IssueDiscoveryError(f"Missing required field '{key}' in issue payload.")
    value = payload[key]
    if not isinstance(value, str):
        raise IssueDiscoveryError(
            f"Expected string for field '{key}' in issue payload, got {type(value).__name__}."
        )
    return value


def _parse_repository(value: Any) -> str:
    """Extract repository nameWithOwner or name from a repository field."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for candidate_key in ("nameWithOwner", "full_name", "name"):
            candidate = value.get(candidate_key)
            if isinstance(candidate, str) and candidate:
                return candidate
        raise IssueDiscoveryError(
            "Unexpected repository object structure: missing 'nameWithOwner' or 'name'."
        )
    raise IssueDiscoveryError(
        f"Unexpected 'repository' field type: expected str or dict, got {type(value).__name__}."
    )


def _parse_author(value: Any) -> str:
    """Extract author login from an author field."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for candidate_key in ("login", "name"):
            candidate = value.get(candidate_key)
            if isinstance(candidate, str):
                return candidate
        if not value:
            return ""
        raise IssueDiscoveryError(
            "Unexpected author object structure: missing string 'login' or 'name'."
        )
    raise IssueDiscoveryError(
        f"Unexpected 'author' field type: expected str, dict, or null, got {type(value).__name__}."
    )


def _parse_labels(value: Any) -> list[str]:
    """Extract label names from a labels list."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise IssueDiscoveryError(
            f"Unexpected 'labels' field type: expected list, got {type(value).__name__}."
        )

    labels: list[str] = []
    for item in value:
        if isinstance(item, str):
            labels.append(item)
        elif isinstance(item, dict):
            name = item.get("name")
            if not isinstance(name, str):
                raise IssueDiscoveryError(
                    "Unexpected label object structure: missing string 'name'."
                )
            labels.append(name)
        else:
            raise IssueDiscoveryError(
                f"Unexpected label entry type: expected str or dict, got {type(item).__name__}."
            )
    return labels


def _parse_assignees(value: Any) -> list[str]:
    """Extract assignee logins from an assignees list."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise IssueDiscoveryError(
            f"Unexpected 'assignees' field type: expected list, got {type(value).__name__}."
        )

    assignees: list[str] = []
    for item in value:
        if isinstance(item, str):
            assignees.append(item)
        elif isinstance(item, dict):
            login = item.get("login")
            if isinstance(login, str):
                assignees.append(login)
            else:
                name = item.get("name")
                if isinstance(name, str):
                    assignees.append(name)
                else:
                    raise IssueDiscoveryError(
                        "Unexpected assignee object structure: missing string 'login' or 'name'."
                    )
        else:
            raise IssueDiscoveryError(
                f"Unexpected assignee entry type: expected str or dict, got {type(item).__name__}."
            )
    return assignees


def _parse_issue(raw_issue: Any) -> GitHubIssue:
    """Validate and convert a single JSON issue object into a GitHubIssue."""
    if not isinstance(raw_issue, dict):
        raise IssueDiscoveryError(
            f"Expected issue entry to be a JSON object, got {type(raw_issue).__name__}."
        )

    if "repository" not in raw_issue:
        raise IssueDiscoveryError("Missing required field 'repository' in issue payload.")

    body_value = raw_issue.get("body", "")
    if body_value is None:
        body = ""
    elif isinstance(body_value, str):
        body = body_value
    else:
        raise IssueDiscoveryError(
            f"Expected string or null for field 'body', got {type(body_value).__name__}."
        )

    return GitHubIssue(
        number=_require_int(raw_issue, "number"),
        title=_require_str(raw_issue, "title"),
        url=_require_str(raw_issue, "url"),
        repository=_parse_repository(raw_issue["repository"]),
        state=_require_str(raw_issue, "state"),
        author=_parse_author(raw_issue.get("author")),
        labels=_parse_labels(raw_issue.get("labels")),
        assignees=_parse_assignees(raw_issue.get("assignees")),
        created_at=_require_str(raw_issue, "createdAt"),
        updated_at=_require_str(raw_issue, "updatedAt"),
        body=body,
    )


class IssueDiscovery:
    """Discover open, unassigned GitHub issues using the local `gh` CLI."""

    def __init__(
        self,
        gh_executable: str = "gh",
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize the discovery client.

        Args:
            gh_executable: Name or path of the GitHub CLI binary.
            timeout_seconds: Maximum time to wait for a `gh` invocation.

        Raises:
            ValueError: If `timeout_seconds` is not positive.
        """
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive number.")
        self.gh_executable = gh_executable
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def validate_limit(limit: int) -> int:
        """Validate that the requested issue limit is within 1-100."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer between 1 and 100.")
        if limit < MIN_LIMIT or limit > MAX_LIMIT:
            raise ValueError(f"limit must be between {MIN_LIMIT} and {MAX_LIMIT}, got {limit}.")
        return limit

    def build_command(
        self,
        *,
        limit: int = DEFAULT_LIMIT,
        query: str | None = None,
        labels: Sequence[str] | None = None,
        language: str | None = None,
        repos: Sequence[str] | None = None,
    ) -> list[str]:
        """Build the `gh search issues` command arguments."""
        validated_limit = self.validate_limit(limit)

        command: list[str] = [self.gh_executable, "search", "issues"]
        if query:
            command.append(query)

        command.extend(
            [
                "--state=open",
                "--no-assignee",
                f"--limit={validated_limit}",
                f"--json={','.join(ISSUE_JSON_FIELDS)}",
            ]
        )

        if labels:
            for label in labels:
                if label:
                    command.append(f"--label={label}")

        if language:
            command.append(f"--language={language}")

        if repos:
            for repo in repos:
                if repo:
                    command.append(f"--repo={repo}")

        return command

    def discover(
        self,
        *,
        limit: int = DEFAULT_LIMIT,
        query: str | None = None,
        labels: Sequence[str] | None = None,
        language: str | None = None,
        repos: Sequence[str] | None = None,
    ) -> list[GitHubIssue]:
        """Search for open, unassigned GitHub issues via `gh search issues`.

        Args:
            limit: Maximum number of issues to return (1-100, default 30).
            query: Optional search query string passed to `gh search issues`.
            labels: Optional sequence of label filters (`--label=...`).
            language: Optional repository language filter (`--language=...`).
            repos: Optional sequence of `owner/repo` filters (`--repo=...`).

        Returns:
            A list of parsed `GitHubIssue` instances.

        Raises:
            TypeError: If `limit` is not an integer.
            ValueError: If `limit` is not between 1 and 100.
            IssueDiscoveryError: If `gh` is missing, unauthenticated, times out,
                exits with a non-zero status, or returns invalid/unexpected JSON.
        """
        command = self.build_command(
            limit=limit,
            query=query,
            labels=labels,
            language=language,
            repos=repos,
        )

        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise IssueDiscoveryError(
                f"GitHub CLI ('{self.gh_executable}') is not installed or not found in PATH."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise IssueDiscoveryError(
                f"GitHub CLI command timed out after {self.timeout_seconds} seconds."
            ) from exc
        except OSError as exc:
            raise IssueDiscoveryError(f"Failed to execute GitHub CLI: {exc}") from exc

        if completed.returncode != 0:
            raw_error = completed.stderr or completed.stdout or ""
            sanitized_error = _sanitize_error_text(raw_error)
            if _is_auth_error(raw_error):
                detail = f" Details: {sanitized_error}" if sanitized_error else ""
                raise IssueDiscoveryError(
                    f"GitHub CLI is not authenticated. Run 'gh auth login' to authenticate.{detail}"
                )
            detail = f": {sanitized_error}" if sanitized_error else ""
            raise IssueDiscoveryError(
                f"GitHub CLI command failed with exit code {completed.returncode}{detail}"
            )

        return self.parse_response(completed.stdout)

    @staticmethod
    def parse_response(raw_output: str) -> list[GitHubIssue]:
        """Parse raw JSON output from `gh search issues` into `GitHubIssue` objects."""
        try:
            payload = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            raise IssueDiscoveryError(
                f"Invalid JSON response from GitHub CLI: {exc.msg}"
            ) from exc

        if not isinstance(payload, list):
            raise IssueDiscoveryError(
                f"Unexpected JSON response structure: expected list, got {type(payload).__name__}."
            )

        return [_parse_issue(item) for item in payload]

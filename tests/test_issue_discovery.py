"""Unit tests for the GitHub issue discovery module."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import patch

import pytest

from prpilot.github.issue_discovery import (
    DEFAULT_LIMIT,
    DEFAULT_TIMEOUT_SECONDS,
    GitHubIssue,
    IssueDiscovery,
    IssueDiscoveryError,
)


def _sample_gh_payload() -> list[dict]:
    """Return a realistic `gh search issues --json` payload."""
    return [
        {
            "number": 42,
            "title": "Fix typo in README",
            "url": "https://github.com/octocat/hello-world/issues/42",
            "repository": {
                "name": "hello-world",
                "nameWithOwner": "octocat/hello-world",
            },
            "state": "open",
            "author": {"login": "alice", "name": "Alice"},
            "labels": [
                {"name": "good first issue", "color": "7057ff"},
                {"name": "documentation", "color": "0075ca"},
            ],
            "assignees": [],
            "createdAt": "2026-01-10T12:00:00Z",
            "updatedAt": "2026-01-11T15:30:00Z",
            "body": "There is a typo in the installation section.",
        },
        {
            "number": 108,
            "title": "Add unit tests for parser",
            "url": "https://github.com/example/parser/issues/108",
            "repository": {
                "name": "parser",
                "nameWithOwner": "example/parser",
            },
            "state": "open",
            "author": {"login": "bob"},
            "labels": [{"name": "help wanted"}],
            "assignees": [{"login": "charlie"}],
            "createdAt": "2026-02-01T08:00:00Z",
            "updatedAt": "2026-02-02T09:15:00Z",
            "body": None,
        },
    ]


def test_discover_success_and_command_flags() -> None:
    payload = _sample_gh_payload()
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout=json.dumps(payload),
        stderr="",
    )

    discovery = IssueDiscovery()
    with patch("subprocess.run", return_value=completed) as mock_run:
        issues = discovery.discover()

    mock_run.assert_called_once()
    cmd = mock_run.call_args.args[0]
    assert cmd[:3] == ["gh", "search", "issues"]
    assert "--state=open" in cmd
    assert "--no-assignee" in cmd
    assert f"--limit={DEFAULT_LIMIT}" in cmd
    assert any(arg.startswith("--json=") for arg in cmd)
    assert mock_run.call_args.kwargs["timeout"] == DEFAULT_TIMEOUT_SECONDS
    assert mock_run.call_args.kwargs["capture_output"] is True
    assert mock_run.call_args.kwargs["text"] is True

    assert len(issues) == 2
    assert issues[0] == GitHubIssue(
        number=42,
        title="Fix typo in README",
        url="https://github.com/octocat/hello-world/issues/42",
        repository="octocat/hello-world",
        state="open",
        author="alice",
        labels=["good first issue", "documentation"],
        assignees=[],
        created_at="2026-01-10T12:00:00Z",
        updated_at="2026-01-11T15:30:00Z",
        body="There is a typo in the installation section.",
    )
    assert issues[1].body == ""
    assert issues[1].assignees == ["charlie"]


@pytest.mark.parametrize("limit", [1, 15, 30, 100])
def test_discover_configurable_limit(limit: int) -> None:
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout="[]",
        stderr="",
    )

    discovery = IssueDiscovery()
    with patch("subprocess.run", return_value=completed) as mock_run:
        issues = discovery.discover(limit=limit)

    assert issues == []
    cmd = mock_run.call_args.args[0]
    assert f"--limit={limit}" in cmd


@pytest.mark.parametrize("invalid_limit", [0, -1, -100, 101, 500])
def test_discover_invalid_limit_range_raises_value_error(invalid_limit: int) -> None:
    discovery = IssueDiscovery()
    with patch("subprocess.run") as mock_run, pytest.raises(ValueError, match="limit"):
        discovery.discover(limit=invalid_limit)

    mock_run.assert_not_called()


@pytest.mark.parametrize("invalid_type_limit", [True, False, "10", 10.5, None])
def test_discover_invalid_limit_type_raises_type_error(invalid_type_limit: object) -> None:
    discovery = IssueDiscovery()
    with patch("subprocess.run") as mock_run, pytest.raises(TypeError, match="limit"):
        discovery.discover(limit=invalid_type_limit)  # type: ignore[arg-type]

    mock_run.assert_not_called()


def test_discover_gh_cli_missing() -> None:
    discovery = IssueDiscovery()
    with (
        patch("subprocess.run", side_effect=FileNotFoundError("No such file")),
        pytest.raises(IssueDiscoveryError, match="not installed"),
    ):
        discovery.discover()


def test_discover_command_timeout() -> None:
    discovery = IssueDiscovery()
    timeout_exc = subprocess.TimeoutExpired(cmd=["gh", "search", "issues"], timeout=30)
    with (
        patch("subprocess.run", side_effect=timeout_exc),
        pytest.raises(IssueDiscoveryError, match="timed out after 30 seconds"),
    ):
        discovery.discover()


def test_discover_nonzero_exit_status() -> None:
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=1,
        stdout="",
        stderr="GraphQL: API rate limit exceeded",
    )

    discovery = IssueDiscovery()
    with (
        patch("subprocess.run", return_value=completed),
        pytest.raises(IssueDiscoveryError, match="exit code 1"),
    ):
        discovery.discover()


def test_discover_not_authenticated_and_redacts_tokens() -> None:
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=4,
        stdout="",
        stderr="To get started with GitHub CLI, please run: gh auth login (token ghp_secret123456)",
    )

    discovery = IssueDiscovery()
    with (
        patch("subprocess.run", return_value=completed),
        pytest.raises(IssueDiscoveryError) as exc_info,
    ):
        discovery.discover()

    message = str(exc_info.value)
    assert "not authenticated" in message
    assert "ghp_secret123456" not in message
    assert "[REDACTED]" in message


def test_discover_invalid_json() -> None:
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout="{not valid json",
        stderr="",
    )

    discovery = IssueDiscovery()
    with (
        patch("subprocess.run", return_value=completed),
        pytest.raises(IssueDiscoveryError, match="Invalid JSON"),
    ):
        discovery.discover()


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"items": []},
        "unexpected string",
        [123],
        [{"title": "Missing number"}],
        [
            {
                "number": "42",
                "title": "Number is string",
                "url": "https://github.com/org/repo/issues/42",
                "repository": {"nameWithOwner": "org/repo"},
                "state": "open",
                "author": {"login": "alice"},
                "labels": [],
                "assignees": [],
                "createdAt": "2026-01-01T00:00:00Z",
                "updatedAt": "2026-01-01T00:00:00Z",
                "body": "",
            }
        ],
        [
            {
                "number": 42,
                "title": "Bad repository",
                "url": "https://github.com/org/repo/issues/42",
                "repository": {},
                "state": "open",
                "author": {"login": "alice"},
                "labels": [],
                "assignees": [],
                "createdAt": "2026-01-01T00:00:00Z",
                "updatedAt": "2026-01-01T00:00:00Z",
                "body": "",
            }
        ],
        [
            {
                "number": 42,
                "title": "Bad labels type",
                "url": "https://github.com/org/repo/issues/42",
                "repository": "org/repo",
                "state": "open",
                "author": "alice",
                "labels": "bug",
                "assignees": [],
                "createdAt": "2026-01-01T00:00:00Z",
                "updatedAt": "2026-01-01T00:00:00Z",
                "body": "",
            }
        ],
        [
            {
                "number": 42,
                "title": "Bad assignee object",
                "url": "https://github.com/org/repo/issues/42",
                "repository": "org/repo",
                "state": "open",
                "author": None,
                "labels": [],
                "assignees": [{"id": 1}],
                "createdAt": "2026-01-01T00:00:00Z",
                "updatedAt": "2026-01-01T00:00:00Z",
                "body": "",
            }
        ],
    ],
)
def test_discover_unexpected_json_structure(bad_payload: object) -> None:
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout=json.dumps(bad_payload),
        stderr="",
    )

    discovery = IssueDiscovery()
    with (
        patch("subprocess.run", return_value=completed),
        pytest.raises(IssueDiscoveryError),
    ):
        discovery.discover()


def test_parse_labels_and_assignees_variants() -> None:
    payload = [
        {
            "number": 7,
            "title": "Check label and assignee formats",
            "url": "https://github.com/org/repo/issues/7",
            "repository": {"nameWithOwner": "org/repo"},
            "state": "open",
            "author": None,
            "labels": [
                {"name": "bug"},
                {"name": "priority: high"},
                "string-label",
            ],
            "assignees": [
                {"login": "dev1"},
                {"name": "Developer Two"},
                "dev3",
            ],
            "createdAt": "2026-03-01T00:00:00Z",
            "updatedAt": "2026-03-02T00:00:00Z",
            "body": "Body text",
        }
    ]
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout=json.dumps(payload),
        stderr="",
    )

    discovery = IssueDiscovery()
    with patch("subprocess.run", return_value=completed):
        issues = discovery.discover()

    assert len(issues) == 1
    assert issues[0].author == ""
    assert issues[0].labels == ["bug", "priority: high", "string-label"]
    assert issues[0].assignees == ["dev1", "Developer Two", "dev3"]


def test_discover_with_optional_filters() -> None:
    completed = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout="[]",
        stderr="",
    )

    discovery = IssueDiscovery()
    with patch("subprocess.run", return_value=completed) as mock_run:
        discovery.discover(
            limit=10,
            query="memory leak",
            labels=["bug", "help wanted"],
            language="python",
            repos=["octocat/hello-world"],
        )

    cmd = mock_run.call_args.args[0]
    assert cmd == [
        "gh",
        "search",
        "issues",
        "memory leak",
        "--state=open",
        "--no-assignee",
        "--limit=10",
        "--json=number,title,url,repository,state,author,labels,assignees,createdAt,updatedAt,body",
        "--label=bug",
        "--label=help wanted",
        "--language=python",
        "--repo=octocat/hello-world",
    ]

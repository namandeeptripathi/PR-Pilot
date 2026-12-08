"""Unit tests for the deterministic GitHub issue evaluator, eligibility, and ranker."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from prpilot.github.issue_discovery import GitHubIssue
from prpilot.github.issue_evaluator import (
    EligibilityStatus,
    EvaluationWeights,
    IssueEvaluation,
    IssueEvaluator,
    Recommendation,
)

REFERENCE_TIME = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def _make_issue(**overrides: object) -> GitHubIssue:
    """Build a valid `GitHubIssue` with sensible defaults for tests."""
    defaults: dict[str, object] = {
        "number": 1,
        "title": "Fix crash when parsing empty YAML config",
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


def test_evaluate_strong_candidate() -> None:
    issue = _make_issue()
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert isinstance(result, IssueEvaluation)
    assert result.issue is issue
    assert result.eligibility == EligibilityStatus.ELIGIBLE
    assert result.rejection_reasons == []
    assert result.score == 100
    assert result.recommendation == Recommendation.STRONG_CANDIDATE
    assert result.recommendation == "strong_candidate"
    assert result.risk_flags == []
    assert "Clear, descriptive issue title" in result.positive_signals
    assert "Detailed issue description" in result.positive_signals
    assert "Helpful labels: bug, good first issue" in result.positive_signals
    assert "Clear, actionable problem statement" in result.positive_signals
    assert "Focused, bounded scope" in result.positive_signals
    assert "References code, files, or symbols" in result.positive_signals
    assert "Includes reproduction, error, or test context" in result.positive_signals
    assert "Scored 100/100 (strong_candidate)." in result.explanation


def test_evaluate_review_required_candidate() -> None:
    issue = _make_issue(
        number=2,
        title="Add support for JSON output format in report command",
        labels=["enhancement"],
        body=(
            "It would be useful to add a JSON output flag to the CLI report command "
            "so downstream scripts can parse results easily."
        ),
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.ELIGIBLE
    assert 40 <= result.score < 70
    assert result.recommendation == Recommendation.REVIEW_REQUIRED
    assert "Helpful labels: enhancement" in result.positive_signals
    assert "Clear, actionable problem statement" in result.positive_signals


def test_evaluate_reject_vague_empty_issue() -> None:
    issue = _make_issue(
        number=3,
        title="Help",
        labels=[],
        body="",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.ELIGIBLE
    assert result.score < 40
    assert result.recommendation == Recommendation.REJECT
    assert "Title is brief or vague" in result.risk_flags
    assert "Missing issue body" in result.risk_flags
    assert "Insufficient information to begin investigating" in result.risk_flags


def test_evaluate_broad_and_complex_issue_penalized() -> None:
    issue = _make_issue(
        number=4,
        title="Rewrite entire codebase architecture for multi-repo support",
        labels=["epic", "breaking-change"],
        body="We should redesign the entire architecture and overhaul all modules.",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.ELIGIBLE
    assert result.recommendation == Recommendation.REJECT
    assert result.score < 40
    assert "Appears overly broad or architecturally complex" in result.risk_flags
    assert any("Complexity or risk labels present" in flag for flag in result.risk_flags)


def test_evaluate_large_checklist_body_flagged() -> None:
    checklist = "\n".join(f"- [ ] Task item {idx}" for idx in range(12))
    issue = _make_issue(
        number=5,
        title="Track release preparation checklist",
        labels=["help wanted"],
        body=f"Checklist for `release.py`:\n{checklist}",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert "Large multi-part scope may require decomposition" in result.risk_flags
    assert result.eligibility == EligibilityStatus.INELIGIBLE
    assert result.recommendation == Recommendation.REJECT


def test_evaluate_support_question_flagged() -> None:
    issue = _make_issue(
        number=6,
        title="How do I configure proxy settings?",
        labels=[],
        body="I cannot figure out where to put my proxy URL.",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert "Reads like a support question rather than a code task" in result.risk_flags
    assert "Insufficient information to begin investigating" in result.risk_flags


def test_closed_issue_is_ineligible_and_rejected_with_separate_score() -> None:
    issue = _make_issue(number=7, state="closed")
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.INELIGIBLE
    assert result.recommendation == Recommendation.REJECT
    assert result.score == 100
    assert "Issue state is 'closed' rather than 'open'" in result.rejection_reasons
    assert "Issue state is 'closed' rather than 'open'" in result.risk_flags


def test_assigned_issue_is_ineligible_and_rejected_with_separate_score() -> None:
    issue = _make_issue(number=8, assignees=["bob"])
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.INELIGIBLE
    assert result.recommendation == Recommendation.REJECT
    assert result.score == 100
    assert "Issue already has assignees" in result.rejection_reasons
    assert "Issue already has assignees" in result.risk_flags


@pytest.mark.parametrize("label", ["duplicate", "invalid", "wontfix", "won't fix", "blocked"])
def test_disqualifying_labels_force_ineligible_and_reject(label: str) -> None:
    issue = _make_issue(number=9, labels=["bug", "good first issue", label])
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.INELIGIBLE
    assert result.recommendation == Recommendation.REJECT
    assert any("Disqualifying labels present" in reason for reason in result.rejection_reasons)


@pytest.mark.parametrize(
    ("title", "body", "labels"),
    [
        (
            "Prepare v2.4.0 release checklist",
            "Update version in `pyproject.toml`, update `CHANGELOG.md`, and run `pytest`.",
            [],
        ),
        (
            "Publish package to PyPI for v1.3.0",
            "Upload release artifacts using trusted publisher.",
            ["release"],
        ),
        (
            "Rotate production credentials and repository secrets",
            "Update GitHub Actions secrets and signing keys for deployment.",
            [],
        ),
        (
            "Update GitHub organization billing settings",
            "Configure enterprise billing plan and payment method.",
            [],
        ),
        (
            "Configure branch protection and repository settings",
            "Update admin permissions and manage collaborators.",
            [],
        ),
    ],
)
def test_maintainer_only_tasks_are_ineligible_and_rejected(
    title: str,
    body: str,
    labels: list[str],
) -> None:
    issue = _make_issue(number=10, title=title, body=body, labels=labels)
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.INELIGIBLE
    assert result.recommendation == Recommendation.REJECT
    assert any("maintainer-only" in reason for reason in result.rejection_reasons)


def test_maintainer_filter_does_not_reject_normal_docs_or_code_issues() -> None:
    doc_issue = _make_issue(
        number=11,
        title="Document release process in CONTRIBUTING.md",
        labels=["documentation"],
        body="Explain how maintainers prepare a release in `docs/contributing.md`.",
    )
    code_issue = _make_issue(
        number=12,
        title="Fix secret redaction when token appears in CLI error",
        labels=["bug"],
        body="Update `_sanitize_error_text()` in `src/cli.py` so bearer tokens are masked.",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    assert evaluator.evaluate(doc_issue).eligibility == EligibilityStatus.ELIGIBLE
    assert evaluator.evaluate(code_issue).eligibility == EligibilityStatus.ELIGIBLE


def test_urls_dates_and_slashes_do_not_match_technical_context() -> None:
    issue = _make_issue(
        number=13,
        title="Improve support for conversion and/or formatting",
        labels=[],
        body=(
            "Saw this on 2026/12/08 in CI/CD logs at https://example.com/org/repo/issues/1.\n"
            "Users cannot reproduce the problem consistently across input/output modes."
        ),
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert "References code, files, or symbols" not in result.positive_signals
    assert "Includes reproduction, error, or test context" not in result.positive_signals


def test_short_three_line_body_does_not_get_rich_clarity() -> None:
    issue = _make_issue(
        number=14,
        title="Fix button alignment on mobile view",
        labels=[],
        body="a\nb\nc",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert "Detailed issue description" not in result.positive_signals
    assert "Minimal issue description" in result.risk_flags
    assert "Insufficient information to begin investigating" in result.risk_flags


def test_missing_state_treated_as_unknown_and_not_eligible() -> None:
    issue = _make_issue(number=15, state="")
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.UNKNOWN
    assert result.recommendation == Recommendation.REJECT
    assert "Issue state is missing or unknown" in result.rejection_reasons
    assert "Issue state is missing or unknown" in result.risk_flags


def test_non_english_issue_titles_handled_safely() -> None:
    cjk_issue = _make_issue(
        number=16,
        title="設定ファイルが空の場合に発生するクラッシュを修正する",
        labels=["bug", "good first issue"],
        body=(
            "手順:\n"
            "`src/config.py` の `load_config()` に空の `config.yaml` を渡すと落ちます。\n"
            "Expected: デフォルト設定を返す。Actual: 例外が発生する。"
        ),
    )
    french_issue = _make_issue(
        number=17,
        title="Corriger l'erreur lors de l'analyse du fichier vide",
        labels=["bug"],
        body="Le parseur échoue sur un fichier vide dans `src/parser.py` avec `pytest`.",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    cjk_result = evaluator.evaluate(cjk_issue)
    french_result = evaluator.evaluate(french_issue)

    assert cjk_result.eligibility == EligibilityStatus.ELIGIBLE
    assert "Clear, descriptive issue title" in cjk_result.positive_signals
    assert cjk_result.recommendation == Recommendation.STRONG_CANDIDATE
    assert french_result.eligibility == EligibilityStatus.ELIGIBLE
    assert "Clear, descriptive issue title" in french_result.positive_signals


def test_harmless_docs_and_test_helper_changes_avoid_broad_scope_penalty() -> None:
    docs_issue = _make_issue(
        number=18,
        title="Fix typo in architecture docs",
        labels=["documentation"],
        body="Fix a spelling mistake in `docs/architecture.md` describing the data flow.",
    )
    test_issue = _make_issue(
        number=19,
        title="Migrate test helper to pathlib in test suite",
        labels=["tests"],
        body="Update `tests/helpers.py` to use `pathlib.Path` instead of `os.path`.",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    for issue in (docs_issue, test_issue):
        result = evaluator.evaluate(issue)
        assert "Appears overly broad or architecturally complex" not in result.risk_flags
        assert "Focused, bounded scope" in result.positive_signals


def test_stale_issue_penalized_conservatively_without_auto_reject() -> None:
    recent_issue = _make_issue(number=20, updated_at="2026-11-01T00:00:00Z")
    year_old_issue = _make_issue(number=21, updated_at="2025-10-01T00:00:00Z")
    two_year_old_issue = _make_issue(number=22, updated_at="2024-01-01T00:00:00Z")

    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    recent_eval = evaluator.evaluate(recent_issue)
    year_eval = evaluator.evaluate(year_old_issue)
    two_year_eval = evaluator.evaluate(two_year_old_issue)

    assert recent_eval.score == 100
    assert year_eval.score == 95
    assert two_year_eval.score == 90
    assert year_eval.recommendation == Recommendation.STRONG_CANDIDATE
    assert two_year_eval.recommendation == Recommendation.STRONG_CANDIDATE
    assert any("no recent updates" in flag for flag in year_eval.risk_flags)
    assert any("appears stale" in flag.lower() for flag in two_year_eval.risk_flags)


def test_helpful_docs_tests_typo_accessibility_and_ui_labels() -> None:
    issue = _make_issue(
        number=23,
        title="Improve keyboard navigation contrast on settings modal",
        labels=["documentation", "tests", "typo", "accessibility", "UI"],
        body="Update `src/ui/modal.tsx` and add unit tests in `tests/modal.test.ts`.",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    assert result.eligibility == EligibilityStatus.ELIGIBLE
    assert (
        "Helpful labels: documentation, tests, typo, accessibility, ui"
        in result.positive_signals
    )
    assert result.score >= 70
    assert result.recommendation == Recommendation.STRONG_CANDIDATE


def test_label_normalization_deduplication_and_cap() -> None:
    issue = _make_issue(
        labels=[
            "Good-First-Issue",
            "good_first_issue",
            "HELP WANTED",
            "bug",
            "enhancement",
        ],
        body="",
        title="Short",
    )
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    result = evaluator.evaluate(issue)

    # Label cap: 25, brief title: 3, non-question actionable fallback: 5
    assert result.score == 33
    assert (
        "Helpful labels: good first issue, help wanted, bug, enhancement"
        in result.positive_signals
    )


def test_missing_and_none_fields_handled_safely() -> None:
    issue = GitHubIssue(
        number=99,
        title="",
        url="https://github.com/octocat/example/issues/99",
        repository="octocat/example",
        state="",
        author="",
        labels=[],
        assignees=[],
        created_at="",
        updated_at="",
        body="",
    )
    issue.title = None  # type: ignore[assignment]
    issue.body = None  # type: ignore[assignment]
    issue.labels = None  # type: ignore[assignment]
    issue.assignees = None  # type: ignore[assignment]
    issue.state = None  # type: ignore[assignment]

    result = IssueEvaluator(reference_time=REFERENCE_TIME).evaluate(issue)

    assert result.eligibility == EligibilityStatus.UNKNOWN
    assert result.score == 0
    assert result.recommendation == Recommendation.REJECT
    assert "Missing issue title" in result.risk_flags
    assert "Missing issue body" in result.risk_flags
    assert "Issue state is missing or unknown" in result.rejection_reasons


def test_deterministic_scoring() -> None:
    issue = _make_issue(number=12)
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)

    first = evaluator.evaluate(issue)
    second = evaluator.evaluate(issue)

    assert first == second


def test_rank_issues_prioritizes_eligible_then_score_then_number() -> None:
    closed_high = _make_issue(number=1, state="closed")
    unknown_mid = _make_issue(number=2, state="")
    low_eligible = _make_issue(number=10, title="Help", body="", labels=[])
    mid_eligible = _make_issue(
        number=20,
        title="Add option to export metrics summary",
        labels=["enhancement"],
        body="Users need a summary export flag in `cli.py` for automation.",
    )
    high_eligible_b = _make_issue(number=30)
    high_eligible_a = _make_issue(number=5)

    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)
    ranked = evaluator.rank_issues(
        [closed_high, low_eligible, unknown_mid, mid_eligible, high_eligible_b, high_eligible_a]
    )

    assert [item.issue.number for item in ranked] == [5, 30, 20, 10, 2, 1]
    assert ranked[0].eligibility == EligibilityStatus.ELIGIBLE
    assert ranked[4].eligibility == EligibilityStatus.UNKNOWN
    assert ranked[5].eligibility == EligibilityStatus.INELIGIBLE


def test_evaluate_many_preserves_order_and_handles_empty() -> None:
    evaluator = IssueEvaluator(reference_time=REFERENCE_TIME)
    assert evaluator.evaluate_many([]) == []
    assert evaluator.rank_issues([]) == []

    first = _make_issue(number=1, title="Help", body="", labels=[])
    second = _make_issue(number=2)
    results = evaluator.evaluate_many([first, second])

    assert [item.issue.number for item in results] == [1, 2]
    assert results[0].score < results[1].score


def test_configurable_weights_and_clamping() -> None:
    issue = _make_issue()
    custom_weights = EvaluationWeights(
        title_clarity=40,
        body_clarity_rich=40,
        actionable_problem=40,
        strong_candidate_threshold=85,
        review_required_threshold=50,
    )
    evaluator = IssueEvaluator(
        weights=custom_weights,
        reference_time=REFERENCE_TIME,
        max_label_score=30,
    )

    result = evaluator.evaluate(issue)

    assert result.score == 100
    assert result.recommendation == Recommendation.STRONG_CANDIDATE


def test_invalid_weights_raise_errors() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        EvaluationWeights(title_clarity=-1)

    with pytest.raises(TypeError, match="integer"):
        EvaluationWeights(title_clarity=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="strong_candidate_threshold"):
        EvaluationWeights(strong_candidate_threshold=101)

    with pytest.raises(ValueError, match="review_required_threshold"):
        EvaluationWeights(strong_candidate_threshold=60, review_required_threshold=70)

    with pytest.raises(ValueError, match="very_stale_days_threshold"):
        EvaluationWeights(stale_days_threshold=400, very_stale_days_threshold=300)

    with pytest.raises(ValueError, match="Unknown weight parameter"):
        IssueEvaluator(nonexistent_weight=10)

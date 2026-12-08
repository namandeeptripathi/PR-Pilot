# PRPilot

PRPilot is a read-only, human-approved open-source contribution triage assistant. It discovers open, unassigned GitHub issues via the local GitHub CLI (`gh`), evaluates and ranks them deterministically, checks recent comments for active contributor conflicts, and presents candidates in an interactive terminal review session.

## Safety Guarantees

- Read-only GitHub inspection via the locally authenticated `gh` CLI (no paid APIs or LLMs).
- Never automatically claims or assigns issues.
- Never posts comments, creates branches, modifies repositories, commits, pushes, or opens pull requests.
- Human review decisions (`approve`, `reject`, `skip`) are held strictly in memory for the current session.

## Prerequisites

- Python `>= 3.11`
- Local GitHub CLI (`gh`) installed and authenticated (`gh auth login`)

## Installation

Install in editable mode from the project root:

```bash
pip install --no-build-isolation --no-deps -e .
```

## CLI Usage

Run an interactive review session using the `prpilot` command or module entry point:

```bash
prpilot review
# or
python -m prpilot review
```

### Filter & Review Options

- `--limit <1-100>`: Maximum number of issues to discover (default: `30`).
- `--query <text>`: GitHub issue search query string.
- `--language <lang>`: Repository programming language filter (e.g., `python`).
- `--repo <owner/repo>`: Filter to specific repository (repeatable).
- `--label <label>`: Filter by issue label (repeatable).
- `--max-conflict-checks <int>`: Maximum number of eligible issues to inspect for comment conflicts.
- `--include-rejected`: Include pipeline-rejected issues in the interactive review session.

### Examples

```bash
# Review up to 15 Python issues labeled "good first issue" or "bug"
prpilot review --limit 15 --language python --label "good first issue" --label bug

# Review issues in specific repositories while capping GraphQL conflict checks
prpilot review --repo octocat/hello-world --repo cli/cli --max-conflict-checks 10

# Search with a query and include pipeline-rejected candidates for inspection
prpilot review --query "crash empty config" --include-rejected
```

### Interactive Review Controls

During review, choose an action for each candidate:
- `a` / `approve`: Approve candidate in memory (with optional note).
- `r` / `reject`: Reject candidate in memory (with optional note).
- `s` / `skip`: Skip candidate for this session.
- `d` / `details` (or `i` / `inspect`): Show full issue body, signals, and references.
- `q` / `quit`: Exit early (remaining candidates are marked skipped).

## Development

```bash
pytest
ruff check .
```

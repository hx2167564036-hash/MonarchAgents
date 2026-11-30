# ResearchCrew v0.2 Release Polish Implementation Plan

> **For agentic workers:** Execute this plan with `superpowers:executing-plans`. Do not commit, push, open a PR, or publish without separate user authorization.

**Goal:** Make the public repository's release metadata, setup instructions, example claims, and CI match the completed v0.2 implementation.

**Architecture:** Keep runtime behavior unchanged. Add a small release-contract test for machine-readable version consistency, update human-facing documentation directly, and add one GitHub Actions workflow that runs the repository's existing verification commands on supported Python versions.

**Tech Stack:** Python 3.11+, pytest, Ruff, GitHub Actions.

## Scope

- Set both package version declarations to `0.2.0` and protect their consistency with a test.
- Replace the README clone placeholder with the canonical GitHub URL.
- Label the README console transcript as illustrative and link the checked-in real run.
- Add CI for Python 3.11 and 3.12 using `pip install -e ".[dev]"`, Ruff, and pytest.
- Update handoff notes only where the new local state makes existing statements stale.

## Non-goals

- No runtime, routing, retry, provider, dashboard, or API behavior changes.
- No live LLM run and no API spending.
- No commit, push, PR, release tag, or deployment.

## Approaches considered

1. **Narrow release polish (selected):** Correct metadata/docs and add conventional CI. Lowest risk and directly addresses public-repository credibility.
2. **Run a live eco job first:** Would produce real metrics, but spends API credit and mixes reliability validation into a metadata task.
3. **Start the v0.3 dashboard now:** Higher visible impact, but builds on a repository whose release signals are still inconsistent.

## Task 1: Version consistency

**Files:**
- Create: `tests/test_release_metadata.py`
- Modify: `pyproject.toml`
- Modify: `src/researchcrew/__init__.py`

1. Add a pytest test that reads `pyproject.toml`, imports `researchcrew`, and asserts both versions equal the hand-derived release value `0.2.0`.
2. Run only that test and verify it fails because both declarations are still `0.1.0`.
3. Change both declarations to `0.2.0`.
4. Run the focused test and verify it passes.

## Task 2: README truthfulness and canonical setup

**Files:**
- Modify: `README.md`
- Modify: `docs/handoff.md`

1. Replace `https://github.com/<your-account>/research-crew.git` with the canonical repository URL.
2. Mark the console transcript and token/time table as illustrative rather than measured.
3. Link `examples/real-run-2026-11-30-eco.md` as the checked-in real run, retaining its evidence limitations.
4. Remove the handoff item saying the README clone URL still needs replacement; keep the warning that illustrative figures are not real measurements.
5. Review the rendered Markdown structure by inspecting the changed sections and links.

Human prose is not covered by brittle source-text tests; verification is link/path existence plus diff review.

## Task 3: Continuous integration

**Files:**
- Create: `.github/workflows/ci.yml`
- Modify: `docs/handoff.md`

1. Add a `CI` workflow triggered on pushes and pull requests.
2. Use a Python 3.11/3.12 matrix, dependency caching, `pip install -e ".[dev]"`, `ruff check src tests`, and `pytest tests/ -q`.
3. Update handoff wording to distinguish "workflow now exists in this worktree" from "not yet pushed to GitHub".
4. Parse the workflow as YAML and inspect its job matrix and command steps.

## Task 4: Full verification and review

1. Run `pytest tests/ -q` under Python 3.11.
2. Run `ruff check src tests`.
3. Build wheel and sdist and inspect their versioned filenames.
4. Run `git diff --check` and review `git diff` for scope.
5. Request code review, address findings, and rerun all verification.

## Review Focus

- Package and import versions must not drift.
- README must not present illustrative metrics as measured facts.
- CI must test every supported Python minor listed by the project (3.11 and 3.12).
- CI must run the same Ruff and pytest commands documented for contributors.
- Handoff notes must not claim the workflow is already live on GitHub before a separately authorized push.

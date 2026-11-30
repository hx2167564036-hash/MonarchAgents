"""Tests for the shared graph state."""

from __future__ import annotations

import operator

from researchcrew.state import Finding, ResearchState, SubTask


def test_state_can_be_built() -> None:
    state: ResearchState = {
        "question": "What is retrieval-augmented generation?",
        "plan": [],
        "findings": [],
        "draft": "",
        "critique": "",
        "needs_revision": False,
        "revision_count": 0,
        "max_revisions": 2,
    }
    assert state["question"].startswith("What is")
    assert state["max_revisions"] == 2
    assert state["findings"] == []


def test_subtask_and_finding_shapes() -> None:
    subtask: SubTask = {
        "id": "T1",
        "title": "Definition",
        "query": "retrieval-augmented generation definition",
        "description": "Find a clear definition of RAG.",
    }
    finding: Finding = {
        "subtask_id": subtask["id"],
        "subtask_title": subtask["title"],
        "summary": "RAG grounds an LLM in retrieved documents.",
        "sources": ["https://example.com/rag"],
    }
    assert finding["subtask_id"] == "T1"
    assert finding["sources"][0].startswith("https://")


def test_findings_accumulate_with_add_reducer() -> None:
    """Parallel Researchers append; the reducer must not drop findings."""
    reducer = operator.add
    first: list[Finding] = [
        {
            "subtask_id": "T1",
            "subtask_title": "A",
            "summary": "first",
            "sources": [],
        }
    ]
    second: list[Finding] = [
        {
            "subtask_id": "T2",
            "subtask_title": "B",
            "summary": "second",
            "sources": [],
        }
    ]
    combined = reducer(first, second)
    assert [f["subtask_id"] for f in combined] == ["T1", "T2"]

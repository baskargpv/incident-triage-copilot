"""Phase 5 tests on 10 hand-written tickets, 2 of them out of scope."""

import json
from pathlib import Path

import pytest

from itc.triage import load_index, parse_actions

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests" / "triage_cases.json").read_text())


def run(index):
    return [(c["expected"], index.triage(c["short_description"], c["description"])) for c in CASES]


def test_parse_actions():
    assert parse_actions("Profile Reset (85%); VDI Restart (15%)") == {
        "Profile Reset": 0.85,
        "VDI Restart": 0.15,
    }


def test_tfidf_fallback():
    index = load_index(ROOT / "data" / "synthetic", backend="tfidf")
    results = run(index)
    assert sum(r.root_cause_id == e for e, r in results if e) >= 7
    # Known weakness: only one of the two out-of-scope tickets is caught by the fallback.
    assert sum(r.decision == "escalate" for e, r in results if e is None) >= 1
    with pytest.raises(ValueError):
        index.triage("  ")


def test_minilm_on_the_hand_written_tickets():
    try:
        index = load_index(ROOT / "data" / "synthetic", backend="minilm")
    except (ImportError, OSError):
        pytest.skip("MiniLM model not available")
    results = run(index)
    assert all(r.decision == "escalate" and r.kb_id is None for e, r in results if e is None)
    assert sum(r.root_cause_id == e for e, r in results if e) >= 7
    for _, r in results:
        assert len(r.similar) > 0


def test_title_blend_applies_to_title_only_tickets():
    index = load_index(ROOT / "data" / "synthetic", backend="tfidf")
    ticket = ("Outlook issues in the session", "")
    blended = index.triage(*ticket)
    detailed = index.triage(ticket[0], "Mail will not load.")
    index.blend_titles = False
    assert index.triage(*ticket).candidates != blended.candidates
    assert index.triage(ticket[0], "Mail will not load.").candidates == detailed.candidates


def test_evidence_is_found_when_the_title_picks_the_article():
    index = load_index(ROOT / "data" / "synthetic", backend="tfidf")
    for title in index.kb["kb_title"]:
        result = index.triage(title)
        if result.decision != "escalate":
            assert len(result.similar) > 0
            assert (result.similar["kb_id"] == result.kb_id).all()

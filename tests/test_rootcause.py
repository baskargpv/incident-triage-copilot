"""Phase 3 tests. No network: the Claude client is faked."""

from types import SimpleNamespace

import pandas as pd
import pytest

from itc.generate import generate
from itc.label import ClusterLabel, get_labels, label_with_claude
from itc.rootcause import (
    assign_clusters,
    join_clusters,
    monthly_trend,
    sample_tickets,
    summarise,
    top_fixes,
)


@pytest.fixture(scope="module")
def df():
    inc, _, _ = generate(seed=42)
    return join_clusters(inc, assign_clusters(inc, backend="tfidf"))


def test_summary_adds_up(df):
    summary = summarise(df)
    assert summary["tickets"].sum() == len(df)
    assert summary["resolution_hours"].is_monotonic_decreasing
    assert summary["resolution_hours"].sum() == pytest.approx(df["resolution_minutes"].sum() / 60)
    assert monthly_trend(df)["tickets"].sum() == len(df)


def test_top_fixes_skip_mixed_clusters():
    summary = pd.DataFrame(
        {"cluster": range(5), "tickets": [9, 8, 7, 6, 5], "mixed": [True, False, True, False, False]}
    )
    assert top_fixes(summary, "tickets")["cluster"].tolist() == [1, 3, 4]


def test_samples_are_distinct_evidence(df):
    samples = sample_tickets(df, 0)
    assert 1 <= len(samples) <= 8
    assert samples["short_description"].is_unique
    assert (samples["cluster"] == 0).all()


def test_labels_work_without_a_cache(df, tmp_path):
    labels = get_labels(df, tmp_path / "none.json")
    assert len(labels) == 15
    assert all(v["label"] and v["source"] == "offline" for v in labels.values())


def test_claude_labels_are_cached_and_reused(df, tmp_path):
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        label = ClusterLabel(
            label="L", root_cause_summary="S", suggested_fix="F", mixed=False, self_service=True
        )
        return SimpleNamespace(stop_reason="end_turn", parsed_output=label)

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=parse)))
    path = tmp_path / "labels.json"
    assert label_with_claude(df, client, path) == 15
    assert label_with_claude(df, client, path) == 0
    assert len(calls) == 15
    assert get_labels(df, path)[0]["label"] == "L"

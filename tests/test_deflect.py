"""Phase 4 tests."""

from pathlib import Path

import pandas as pd
import pytest

from itc.deflect import Assumptions, cluster_eligibility, estimate
from itc.rootcause import join_clusters

DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic"


@pytest.fixture(scope="module")
def df():
    return join_clusters(
        pd.read_csv(DATA / "incidents.csv"), pd.read_csv(DATA / "clusters.csv")
    )


def test_arithmetic():
    table = pd.DataFrame({"cluster": [0, 1], "tickets": [120, 80], "countable_tickets": [100, 80]})
    result = estimate(table, [0], Assumptions(resolution_rate=0.5, minutes_per_ticket=30))
    assert result["eligible"] == 100
    assert result["deflected"] == 50
    assert result["deflected_share"] == 0.25
    assert result["hours"] == 25
    assert result["cost"] == 25 * Assumptions.cost_per_hour


def test_mixed_and_claude_veto_block_eligibility(df):
    base = cluster_eligibility(df, {})
    assert base["eligible"].any()
    assert not (base["eligible"] & base["mixed"]).any()
    first = int(base.loc[base["eligible"], "cluster"].iloc[0])
    vetoed = cluster_eligibility(df, {first: {"self_service": False}})
    assert vetoed["eligible"].sum() == base["eligible"].sum() - 1


def test_critical_tickets_never_count(df):
    table = cluster_eligibility(df, {})
    critical = df["priority"].astype(str).str.startswith("1").sum()
    assert critical > 0
    assert table["countable_tickets"].sum() == len(df) - critical


def test_no_actions_means_nothing_deflected(df):
    table = cluster_eligibility(df, {}, actions=[])
    assert not table["eligible"].any()

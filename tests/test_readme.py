"""The README numbers must match what the code produces."""

import json
from pathlib import Path

import pandas as pd

from itc.deflect import Assumptions, cluster_eligibility, estimate
from itc.evaluate_triage import SPLIT_SEEDS, markdown_table, score_split
from itc.rootcause import join_clusters

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic"
README = (ROOT / "README.md").read_text()


def reports():
    return {
        b: json.loads((DATA / f"triage_metrics_{b}.json").read_text()) for b in ("minilm", "tfidf")
    }


def test_readme_triage_table_matches_saved_metrics():
    assert markdown_table(reports()) in README


def test_saved_tfidf_metrics_can_be_recomputed():
    inc, gt, kb = (
        pd.read_csv(DATA / f"{n}.csv") for n in ("incidents", "ground_truth", "causes")
    )
    run = score_split(inc, gt, kb, "tfidf", "short_only", SPLIT_SEEDS[0])
    saved = reports()["tfidf"]["short_only"]
    # one split must sit inside the saved range; small slack for library differences
    for key, value in run.items():
        if key != "test_rows":
            assert saved[key]["min"] - 0.03 <= value <= saved[key]["max"] + 0.03, key


def test_readme_deflection_numbers():
    df = join_clusters(pd.read_csv(DATA / "incidents.csv"), pd.read_csv(DATA / "clusters.csv"))
    table = cluster_eligibility(df, {})
    result = estimate(table, table.loc[table["eligible"], "cluster"], Assumptions())
    assert f"{result['eligible']:,} of {result['total']:,}" in README
    assert f"{result['deflected']:,.0f} ({result['deflected_share']:.1%} of all tickets)" in README
    assert f"USD {result['cost']:,.0f}" in README

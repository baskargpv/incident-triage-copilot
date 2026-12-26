"""Root-cause view: cluster the tickets once and summarise the clusters.

Run: python -m itc.rootcause  (writes clusters.csv, which the app reads)
Uses incidents.csv only, never ground truth.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .cluster import fit_kmeans, ticket_text
from .embed import BACKENDS, get_embedder

RECENT_DAYS = 90
# A cluster is "mixed" when its tickets were closed in too many different ways for one fix.
# The threshold was chosen on this synthetic data (see README).
MIXED_BELOW = 0.70


def assign_clusters(incidents: pd.DataFrame, backend: str = "auto") -> pd.DataFrame:
    """One row per ticket: its cluster and cosine similarity to the cluster centre."""
    embedder = get_embedder(backend)
    text = ticket_text(incidents)
    vectors = embedder.fit(text).transform(text)
    model = fit_kmeans(vectors)
    centres = model.cluster_centers_
    centres = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    return pd.DataFrame(
        {
            "incident_id": incidents["incident_id"],
            "cluster": model.labels_,
            "similarity": np.einsum("ij,ij->i", vectors, centres[model.labels_]).round(4),
            "backend": embedder.name,
        }
    )


def join_clusters(incidents: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    df = incidents.merge(clusters, on="incident_id", validate="one_to_one")
    if len(df) != len(incidents):
        raise ValueError("clusters.csv is out of date: run python -m itc.rootcause")
    df["opened_at"] = pd.to_datetime(df["opened_at"])
    df["resolution_minutes"] = (
        pd.to_datetime(df["resolved_at"]) - df["opened_at"]
    ).dt.total_seconds() / 60
    return df


def action_consistency(actions: pd.Series) -> float:
    """Share of tickets closed with one of the three most common resolution actions."""
    return float(actions.value_counts(normalize=True).head(3).sum())


def top_fixes(summary: pd.DataFrame, by: str, n: int = 3) -> pd.DataFrame:
    """The n biggest clusters that are consistent enough to have a single fix."""
    return summary[~summary["mixed"]].sort_values(by, ascending=False).head(n)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per cluster, ranked by "fix once" impact: tickets x average resolution time."""
    recent_from = df["opened_at"].max() - pd.Timedelta(days=RECENT_DAYS)
    out = df.assign(recent=df["opened_at"] > recent_from).groupby("cluster").agg(
        tickets=("incident_id", "size"),
        avg_minutes=("resolution_minutes", "mean"),
        recent_tickets=("recent", "sum"),
        consistency=("resolution_action", action_consistency),
    )
    out["mixed"] = out["consistency"] < MIXED_BELOW
    out["resolution_hours"] = out["tickets"] * out["avg_minutes"] / 60
    out["share"] = out["tickets"] / len(df)
    return out.sort_values("resolution_hours", ascending=False).reset_index()


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    month = df["opened_at"].dt.to_period("M").dt.to_timestamp().rename("month")
    table = df.groupby([month, "cluster"]).size().unstack(fill_value=0)
    return table.stack().rename("tickets").reset_index()


def sample_tickets(df: pd.DataFrame, cluster: int, n: int = 8) -> pd.DataFrame:
    """Evidence: half the most typical tickets, half spread across the cluster.

    Showing only the most typical ones would hide that a cluster is mixed.
    """
    rows = df[df["cluster"] == cluster].sort_values(
        ["similarity", "incident_id"], ascending=[False, True]
    )
    rows = rows.drop_duplicates("short_description")
    typical = rows.head(n // 2)
    rest = rows.iloc[len(typical) :]
    spread = rest.iloc[:: max(1, len(rest) // (n - len(typical)))].head(n - len(typical))
    return pd.concat([typical, spread])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--backend", choices=BACKENDS, default="auto")
    a = ap.parse_args()
    clusters = assign_clusters(pd.read_csv(a.data / "incidents.csv"), a.backend)
    clusters.to_csv(a.data / "clusters.csv", index=False)
    print(f"wrote {a.data / 'clusters.csv'} ({clusters['backend'].iloc[0]})")


if __name__ == "__main__":
    main()

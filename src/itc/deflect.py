"""Deflection estimate: how many tickets a self-service assistant might resolve.

Every number here is an assumption the user can change, applied to ticket counts.
Uses incident data and cluster labels only, never ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .rootcause import summarise

# Assumption: fixes a user could complete alone with a guided assistant. Left out on purpose:
# anything needing approval, admin rights, or risking user data (role assignment, profile reset).
SELF_SERVICE_ACTIONS = (
    "Guidance Provided",
    "Auto-resolved",
    "VDI Restart",
    "Workspace Settings Reset",
    "Outlook Repair",
)


@dataclass(frozen=True)
class Assumptions:
    """Illustrative defaults. None of them is measured."""

    min_self_service_share: float = 0.60
    resolution_rate: float = 0.30
    minutes_per_ticket: float = 20.0
    cost_per_hour: float = 30.0


def cluster_eligibility(
    df: pd.DataFrame,
    labels: dict[int, dict],
    actions=SELF_SERVICE_ACTIONS,
    min_share: float = Assumptions.min_self_service_share,
) -> pd.DataFrame:
    """One row per cluster with the rule, the optional Claude judgement and the verdict.

    A cluster is eligible if enough of its tickets were closed by a self-service action,
    it is not mixed, and Claude (when a cached label exists) did not say no.
    Critical tickets are never counted as deflectable.
    """
    critical = df["priority"].astype(str).str.startswith("1")
    share = df["resolution_action"].isin(actions).groupby(df["cluster"]).mean()
    countable = (~critical).groupby(df["cluster"]).sum()
    out = summarise(df)[["cluster", "tickets", "mixed"]].copy()
    out["self_service_share"] = out["cluster"].map(share)
    out["countable_tickets"] = out["cluster"].map(countable)
    out["claude"] = out["cluster"].map(lambda c: labels.get(c, {}).get("self_service"))
    out["mixed"] |= out["cluster"].map(lambda c: bool(labels.get(c, {}).get("mixed")))
    out["eligible"] = (
        (out["self_service_share"] >= min_share) & ~out["mixed"] & out["claude"].ne(False)
    )
    return out.sort_values("tickets", ascending=False, ignore_index=True)


def estimate(table: pd.DataFrame, eligible_clusters, assumptions: Assumptions) -> dict[str, float]:
    """Deflected = eligible non-critical tickets x resolution rate, then hours and cost."""
    eligible = table.loc[table["cluster"].isin(eligible_clusters), "countable_tickets"].sum()
    deflected = eligible * assumptions.resolution_rate
    hours = deflected * assumptions.minutes_per_ticket / 60
    total = table["tickets"].sum()
    return {
        "total": int(total),
        "eligible": int(eligible),
        "deflected": float(deflected),
        "deflected_share": float(deflected / total),
        "hours": float(hours),
        "cost": float(hours * assumptions.cost_per_hour),
    }

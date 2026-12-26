"""Synthetic ITSM incident generator.

Run:  python -m itc.generate --seed 42 --out data/synthetic

Design goals (see docs/schema.md):
* Hidden ground truth: every ticket has a root cause the model never sees.
* Many-to-many causes and resolution actions, so the action does not leak the cause.
* Realistic mess: typos, prefixes, vague tickets, thin closing notes.
* Built-in patterns to discover: an onboarding-wave spike, a patch regression
  that recurs after each patch night and is fixed mid-year, weekday seasonality.
* Fully deterministic for a given seed.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .causes import (
    ACTION_NOTES,
    CAUSES,
    GROUPS,
    PREFIXES,
    SERVICES,
    SEVERITY,
    SUFFIXES,
    VAGUE_SHORT,
    Cause,
)

START = date(2025, 12, 1)
END = date(2026, 11, 30)
TARGET_PER_MONTH = 600

WAVE = (date(2026, 3, 1), date(2026, 4, 15))  # onboarding wave
WAVE_MULT = {"RC08": 3.0, "RC01": 2.5, "RC03": 1.6, "RC13": 2.0, "RC12": 0.7}
PATCH_FIX = date(2026, 6, 15)  # regression fixed in the image from this date

VAGUE_RATE = 0.12
NOISE_RATE = 0.25  # prefix / suffix
TYPO_RATE = 0.20
THIN_NOTE_RATE = 0.15  # closing note without a root-cause finding
EMPTY_DESC_RATE = 0.10
WRONG_GROUP_RATE = 0.15

HOUR_W = np.array(
    [0.1, 0.1, 0.1, 0.1, 0.2, 0.5, 1.5, 4, 7, 8, 8, 7, 5, 7, 8, 7, 6, 4, 2, 1, 0.6, 0.4, 0.2, 0.1]
)
HOUR_W = HOUR_W / HOUR_W.sum()
PRIO_LABELS = ["1 - Critical", "2 - High", "3 - Medium", "4 - Low"]
PRIO_FACTOR = {"1 - Critical": 0.4, "2 - High": 0.7, "3 - Medium": 1.0, "4 - Low": 1.4}


def _intensity(cause: Cause, d: date) -> float:
    wd = d.weekday()
    f = 1.0 if wd < 5 else (0.15 if wd == 5 else 0.10)
    if WAVE[0] <= d <= WAVE[1]:
        f *= WAVE_MULT.get(cause.id, 1.0)
    if cause.id == "RC15":
        if d >= PATCH_FIX:
            f *= 0.03
        else:
            f *= 5.0 if 10 <= d.day <= 16 else 0.6
    return f


def _typo(text: str, rng: np.random.Generator) -> str:
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) > 5 and w.isalpha()]
    if not idx:
        return text
    i = int(rng.choice(idx))
    w = words[i]
    p = int(rng.integers(1, len(w) - 2))
    if rng.random() < 0.5:
        w = w[:p] + w[p + 1] + w[p] + w[p + 2:]  # swap adjacent letters
    else:
        w = w[:p] + w[p + 1:]  # drop a letter
    words[i] = w
    return " ".join(words)


def _pick(rng: np.random.Generator, items, p=None):
    return items[int(rng.choice(len(items), p=p))]


def _ids(rng: np.random.Generator) -> dict[str, str]:
    return {
        "vm": f"DSK-{int(rng.integers(1000, 99999)):05d}",
        "srv": f"HOST-{int(rng.integers(1, 60)):02d}",
    }


def _build_ticket(cause: Cause, day: date, rng: np.random.Generator) -> tuple[dict, dict]:
    ids = _ids(rng)
    hour = int(rng.choice(24, p=HOUR_W))
    opened = datetime(day.year, day.month, day.day, hour, int(rng.integers(0, 60)))

    # --- text visible at ticket time -------------------------------------------------
    vague = rng.random() < VAGUE_RATE
    if vague:
        k = int(rng.integers(0, len(VAGUE_SHORT)))
        short = VAGUE_SHORT[k]
        wording_id = f"VAGUE-{k}"
    else:
        k = int(rng.integers(0, len(cause.short)))
        short = cause.short[k].format(**ids)
        wording_id = f"{cause.id}-W{k}"

    if rng.random() < NOISE_RATE:
        if rng.random() < 0.5:
            short = _pick(rng, PREFIXES) + short
        else:
            short = short + _pick(rng, SUFFIXES)
    if rng.random() < TYPO_RATE:
        short = _typo(short, rng)

    if rng.random() < EMPTY_DESC_RATE:
        desc = ""
    else:
        n = int(rng.integers(1, 4))
        if vague and rng.random() < 0.5:
            n = 1  # vague tickets often carry little extra detail
        frags = list(rng.choice(cause.detail, size=min(n, len(cause.detail)), replace=False))
        desc = " ".join(frags)
        if rng.random() < TYPO_RATE:
            desc = _typo(desc, rng)

    # --- workflow fields -------------------------------------------------------------
    category = "Inquiry / Help" if rng.random() < cause.inquiry_prob else "Incident"
    priority = _pick(rng, PRIO_LABELS, p=SEVERITY[cause.severity])
    service = _pick(rng, SERVICES, p=np.array(cause.services) / sum(cause.services))
    reassign = int(min(5, rng.poisson(cause.reassign_mean) + (1 if vague else 0)))
    group = cause.group if rng.random() > WRONG_GROUP_RATE else _pick(rng, GROUPS)

    hours = rng.lognormal(
        mean=np.log(cause.median_hours * PRIO_FACTOR[priority] * (1 + 0.35 * reassign)),
        sigma=0.5,
    )
    hours = float(max(0.25, min(hours, 24 * 20)))
    resolved = opened + timedelta(hours=hours)

    # --- closing note ----------------------------------------------------------------
    actions = list(cause.actions)
    action = _pick(rng, actions, p=np.array(list(cause.actions.values())))
    note = _pick(rng, ACTION_NOTES[action]).format(**ids)
    if rng.random() > THIN_NOTE_RATE:
        note += " " + _pick(rng, cause.findings)

    ticket = {
        "opened_at": opened.strftime("%Y-%m-%d %H:%M"),
        "resolved_at": resolved.strftime("%Y-%m-%d %H:%M"),
        "service_offering": service,
        "category": category,
        "priority": priority,
        "reassignment_count": reassign,
        "assignment_group": group,
        "short_description": short,
        "description": desc,
        "resolution_notes": note,
        "resolution_action": action,
    }
    truth = {
        "root_cause_id": cause.id,
        "root_cause_name": cause.name,
        "wording_id": wording_id,
        "is_vague": vague,
        "selfservice_eligible": cause.selfservice,
    }
    return ticket, truth


def generate(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (incidents, ground_truth, causes_reference)."""
    rng = np.random.default_rng(seed)
    total_share = sum(c.share for c in CAUSES)
    weekday_lambda = TARGET_PER_MONTH / 30 / 0.75  # 0.75 = mean weekday factor

    tickets, truths = [], []
    day = START
    while day <= END:
        for cause in CAUSES:
            lam = weekday_lambda * cause.share / total_share * _intensity(cause, day)
            for _ in range(int(rng.poisson(lam))):
                t, g = _build_ticket(cause, day, rng)
                tickets.append(t)
                truths.append(g)
        day += timedelta(days=1)

    inc = pd.DataFrame(tickets)
    gt = pd.DataFrame(truths)
    order = inc.sort_values("opened_at", kind="stable").index
    inc = inc.loc[order].reset_index(drop=True)
    gt = gt.loc[order].reset_index(drop=True)
    inc.insert(0, "incident_id", [f"INC{2000001 + i}" for i in range(len(inc))])
    gt.insert(0, "incident_id", inc["incident_id"])

    ref = pd.DataFrame(
        [
            {
                "root_cause_id": c.id,
                "root_cause_name": c.name,
                "kb_id": c.kb_id,
                "kb_title": c.kb_title,
                "selfservice_eligible": c.selfservice,
                "typical_actions": "; ".join(f"{a} ({p:.0%})" for a, p in c.actions.items()),
                "primary_group": c.group,
            }
            for c in CAUSES
        ]
    )
    return inc, gt, ref


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    a = ap.parse_args()
    inc, gt, ref = generate(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    inc.to_csv(a.out / "incidents.csv", index=False)
    gt.to_csv(a.out / "ground_truth.csv", index=False)
    ref.to_csv(a.out / "causes.csv", index=False)
    print(f"{len(inc)} incidents, {gt['wording_id'].nunique()} wordings -> {a.out}")


if __name__ == "__main__":
    main()

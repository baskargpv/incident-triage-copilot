"""Triage accuracy on held-out wordings. Run through: python -m itc.evaluate

The index is built from training wordings only; thresholds are the ones the app uses.
Ground truth is read for scoring only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .splits import split_by_wording
from .triage import TriageIndex, words

# Splits not used while designing or tuning triage (those used seeds 0 to 4).
SPLIT_SEEDS = (100, 101, 102, 103, 104)
TEST_FRAC = 0.20
MODES = ("short_only", "short_and_description")


def keyword_baseline(texts: list[str], kb: pd.DataFrame) -> list[str | None]:
    """Pick the article whose title shares most words with the ticket; None if it shares none.

    The only rules are the knowledge-base titles, so no ticket wording is learned.
    """
    titles = [words(t) for t in kb["kb_title"]]
    out = []
    for text in texts:
        overlap = [len(words(text) & t) for t in titles]
        best = int(np.argmax(overlap))
        out.append(kb["root_cause_id"].iloc[best] if overlap[best] else None)
    return out


def score_split(inc, gt, kb, backend: str, mode: str, split_seed: int) -> dict:
    test = split_by_wording(gt, TEST_FRAC, seed=split_seed).to_numpy()
    if mode == "short_only":
        inc = inc.assign(description="")
    index = TriageIndex(inc[~test], kb, backend)
    tickets = inc[test]
    truth = gt[test]

    memo = {}  # tickets repeat a lot
    results = []
    for title, detail in zip(
        tickets["short_description"], tickets["description"].fillna(""), strict=True
    ):
        if (title, detail) not in memo:
            memo[title, detail] = index.triage(title, detail)
        results.append(memo[title, detail])

    cause = truth["root_cause_id"].to_numpy()
    index.blend_titles = False  # the earlier method, for comparison on the same tickets
    plain = {
        key: index.triage(*key).root_cause_id for key in memo
    }
    vote_only = np.array(
        [
            plain[key]
            for key in zip(
                tickets["short_description"], tickets["description"].fillna(""), strict=True
            )
        ],
        dtype=object,
    )
    eligible = truth["selfservice_eligible"].to_numpy().astype(bool)
    answered = np.array([r.decision != "escalate" for r in results])
    correct = np.array([r.root_cause_id == c for r, c in zip(results, cause, strict=True)])
    top3 = np.array([c in [x for x, _ in r.candidates] for r, c in zip(results, cause, strict=True)])
    deflect = np.array([r.decision == "deflect" for r in results])
    vague = truth["is_vague"].to_numpy().astype(bool)
    text = (tickets["short_description"] + " " + tickets["description"].fillna("")).tolist()
    baseline = np.array(keyword_baseline(text, kb), dtype=object)

    return {
        "test_rows": int(test.sum()),
        "accuracy": float(correct.mean()),
        "accuracy_when_answered": float(correct[answered].mean()),
        "top3_accuracy": float(top3.mean()),
        "abstention_rate": float(1 - answered.mean()),
        "vague_abstention_rate": float(1 - answered[vague].mean()),
        "deflection_precision": float(eligible[deflect].mean()),
        "deflection_recall": float(deflect[eligible].mean()),
        "vote_only_accuracy": float((vote_only == cause).mean()),
        "keyword_baseline_accuracy": float((baseline == cause).mean()),
        "largest_cause_share": float(pd.Series(cause).value_counts(normalize=True).max()),
    }


def evaluate_triage(inc, gt, kb, backend: str) -> dict:
    report = {"backend": backend, "split_seeds": list(SPLIT_SEEDS), "test_frac": TEST_FRAC}
    for mode in MODES:
        runs = [score_split(inc, gt, kb, backend, mode, s) for s in SPLIT_SEEDS]
        report[mode] = {
            key: {
                "mean": float(np.mean([r[key] for r in runs])),
                "min": float(min(r[key] for r in runs)),
                "max": float(max(r[key] for r in runs)),
            }
            for key in runs[0]
        }
    return report


ROWS = (
    ("Root cause correct (escalations count as wrong)", "accuracy"),
    ("Root cause correct when it answers", "accuracy_when_answered"),
    ("True cause in top 3", "top3_accuracy"),
    ("Escalated (abstained)", "abstention_rate"),
    ("Deflection precision", "deflection_precision"),
    ("Deflection recall", "deflection_recall"),
    ("Before the title match (similar-ticket vote only)", "vote_only_accuracy"),
    ("Baseline: keywords from article titles", "keyword_baseline_accuracy"),
)
COLUMNS = (
    ("MiniLM, short only", "minilm", "short_only"),
    ("MiniLM, short + description", "minilm", "short_and_description"),
    ("TF-IDF, short only", "tfidf", "short_only"),
    ("TF-IDF, short + description", "tfidf", "short_and_description"),
)


def results_table(reports: dict[str, dict]) -> pd.DataFrame:
    """Mean over the splits, with the lowest and highest split in brackets."""
    table = {}
    for header, backend, mode in COLUMNS:
        if backend not in reports:
            continue
        m = reports[backend][mode]
        table[header] = [
            f"{m[k]['mean']:.0%} ({m[k]['min'] * 100:.0f}-{m[k]['max'] * 100:.0f})"
            for _, k in ROWS
        ]
    return pd.DataFrame(table, index=pd.Index([label for label, _ in ROWS], name="Measure"))


def markdown_table(reports: dict[str, dict]) -> str:
    table = results_table(reports).reset_index()
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in table.astype(str).to_numpy()]
    return "\n".join(lines)

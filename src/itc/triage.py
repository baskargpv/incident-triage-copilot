"""Triage a new ticket from similar past incidents and the knowledge base.

Past tickets have no root-cause field. Each is matched to a knowledge-base article from
its closing note and resolution action; a new ticket then takes a similarity-weighted vote
of its nearest neighbours. Ground truth is never read.

Run: python -m itc.triage "title" "description"
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .cluster import ticket_text
from .deflect import SELF_SERVICE_ACTIONS, Assumptions
from .embed import get_embedder

K = 15
ACTION_WEIGHT = 0.5  # how much the KB article's listed actions count against note similarity

# (minimum similarity of the closest past ticket, minimum share of the vote) per backend.
# Set by hand, see README. Similarity scales differ between the two backends.
THRESHOLDS = {"minilm": (0.50, 0.50), "tfidf": (0.60, 0.50)}

# Title-only tickets carry little text, so the vote is blended with how well the title matches
# each article title. (signal, weight) per backend, picked on training wordings only. Tickets
# with a description are not blended: tuning on training wordings showed little or no gain.
TITLE_ONLY_BLEND = {"minilm": ("embedding", 0.8), "tfidf": ("both", 0.8)}
SOFTMAX_TEMPERATURE = 0.05


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower())) - ENGLISH_STOP_WORDS


def parse_actions(typical: str) -> dict[str, float]:
    """"Profile Reset (85%); VDI Restart (15%)" -> {"Profile Reset": 0.85, ...}"""
    return {
        name.strip(): int(pct) / 100
        for name, pct in re.findall(r"([^;()]+?)\s*\((\d+)%\)", typical)
    }


def match_articles(history: pd.DataFrame, kb: pd.DataFrame, embedder) -> np.ndarray:
    """Index of the KB article that best explains how each past ticket was closed."""
    notes = history["resolution_notes"].fillna("").tolist()
    titles = kb["kb_title"].tolist()
    # ids such as DSK-12345 say nothing about the cause
    notes = [re.sub(r"\b[A-Z]{2,4}-\d+\b", "desktop", n) for n in notes]
    embedder.fit(notes + titles)
    scores = embedder.transform(notes) @ embedder.transform(titles).T
    listed = [parse_actions(t) for t in kb["typical_actions"]]
    prior = np.array(
        [[actions.get(a, 0.0) for actions in listed] for a in history["resolution_action"]]
    )
    return (scores + ACTION_WEIGHT * prior).argmax(axis=1)


@dataclass
class Result:
    decision: str  # "deflect", "route" or "escalate"
    reason: str
    confidence: float
    similarity: float
    candidates: list[tuple[str, float]]  # (root_cause_id, vote share), best first
    root_cause_id: str | None
    root_cause: str | None
    category: str | None
    group: str | None
    cluster: int | None
    kb_id: str | None
    kb_snippet: str | None
    similar: pd.DataFrame


class TriageIndex:
    def __init__(
        self,
        history: pd.DataFrame,
        kb: pd.DataFrame,
        backend: str = "auto",
        blend_titles: bool = True,
    ):
        self.blend_titles = blend_titles
        self.history = history.reset_index(drop=True)
        self.kb = kb.reset_index(drop=True)
        self.article = match_articles(self.history, self.kb, get_embedder(backend))
        self.embedder = get_embedder(backend)
        text = ticket_text(self.history)
        self.vectors = self.embedder.fit(text).transform(text)
        self.title_vectors = self.embedder.transform(self.kb["kb_title"].tolist())
        self.title_words = [words(t) for t in self.kb["kb_title"]]

    def _title_match(self, text: str, vector: np.ndarray, signal: str) -> np.ndarray:
        """A score per article, summing to 1, from the ticket text and the article titles."""
        closeness = np.exp(self.title_vectors @ vector / SOFTMAX_TEMPERATURE)
        closeness = closeness / closeness.sum()
        if signal == "embedding":
            return closeness
        overlap = np.array([len(words(text) & t) for t in self.title_words], dtype=float)
        if not overlap.sum():
            return closeness
        return (overlap / overlap.sum() + closeness) / 2

    def triage(self, short_description: str, description: str = "") -> Result:
        text = f"{short_description} {description}".strip()
        if not text:
            raise ValueError("ticket text is empty")
        vector = self.embedder.transform([text])[0]
        similarity = self.vectors @ vector
        nearest = np.argsort(-similarity, kind="stable")[:K]
        weight = np.clip(similarity[nearest], 0, None)
        votes = np.bincount(self.article[nearest], weights=weight, minlength=len(self.kb))
        votes = votes / max(votes.sum(), 1e-9)
        if self.blend_titles and not str(description).strip():
            signal, title_weight = TITLE_ONLY_BLEND[self.embedder.name]
            match = self._title_match(text, vector, signal)
            votes = (1 - title_weight) * votes + title_weight * match
        order = np.argsort(-votes, kind="stable")
        best = int(order[0])
        closest, share = float(similarity[nearest[0]]), float(votes[best])

        neighbours = self.history.iloc[nearest].assign(
            similarity=similarity[nearest].round(3),
            kb_id=self.kb["kb_id"].to_numpy()[self.article[nearest]],
        )
        candidates = [
            (self.kb["root_cause_id"][i], float(votes[i])) for i in order[:3] if votes[i] > 0
        ]
        min_similarity, min_share = THRESHOLDS[self.embedder.name]
        evidence = np.flatnonzero(self.article == best)  # past tickets behind the chosen article
        if closest < min_similarity or share < min_share or not len(evidence):
            reason = (
                "Nothing in past incidents is close enough to this ticket."
                if closest < min_similarity
                else "Similar past incidents point to different causes."
            )
            return Result(
                "escalate", reason, share, closest, candidates,
                None, None, None, None, None, None, None, neighbours.head(5),
            )  # fmt: skip

        row = self.kb.iloc[best]
        same = neighbours[neighbours["kb_id"] == row["kb_id"]]
        if same.empty:  # the article title won, but none of the closest tickets used it
            top = evidence[np.argsort(-similarity[evidence], kind="stable")][:K]
            same = self.history.iloc[top].assign(
                similarity=similarity[top].round(3), kb_id=row["kb_id"]
            )
        self_service = same["resolution_action"].isin(SELF_SERVICE_ACTIONS).mean()
        deflect = self_service >= Assumptions.min_self_service_share
        return Result(
            decision="deflect" if deflect else "route",
            reason=f"{self_service:.0%} of the closest matching incidents were closed by a fix "
            "a user could do with an assistant.",
            confidence=share,
            similarity=closest,
            candidates=candidates,
            root_cause_id=row["root_cause_id"],
            root_cause=row["root_cause_name"],
            category=same["category"].mode().iloc[0],
            group=row["primary_group"],
            cluster=int(same["cluster"].mode().iloc[0]) if "cluster" in same else None,
            kb_id=row["kb_id"],
            kb_snippet=f"{row['kb_title']}. Closing note from {same['incident_id'].iloc[0]}: "
            f"{same['resolution_notes'].iloc[0]}",
            similar=same.head(5),
        )


def load_index(data_dir: Path, backend: str = "auto") -> TriageIndex:
    history = pd.read_csv(data_dir / "incidents.csv").merge(
        pd.read_csv(data_dir / "clusters.csv")[["incident_id", "cluster"]], on="incident_id"
    )
    return TriageIndex(history, pd.read_csv(data_dir / "causes.csv"), backend)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("short_description")
    ap.add_argument("description", nargs="?", default="")
    ap.add_argument("--data", type=Path, default=Path("data/synthetic"))
    a = ap.parse_args()
    result = load_index(a.data).triage(a.short_description, a.description)
    print(result.decision, "|", result.root_cause, "|", f"confidence {result.confidence:.2f}")
    print(result.reason)


if __name__ == "__main__":
    main()

"""Name each cluster once. Claude labels are cached on disk; without them, use an offline label.

Run: python -m itc.label          (offline, prints labels)
     python -m itc.label --llm    (calls the Claude API once per uncached cluster)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer

from .rootcause import join_clusters, sample_tickets

MODEL = "claude-opus-5-6"
CACHE = Path("data/cache/cluster_labels.json")
FIELDS = ["short_description", "description", "resolution_notes"]

SYSTEM = """You name clusters of IT support incidents for a root-cause review.
You get sample tickets from one cluster. Base every statement on those tickets only.
If the samples point to more than one problem, say so and set mixed to true.
Set self_service to true only if the user could fix most of these alone with a guided assistant,
without approval, admin rights or risk to their data."""


class ClusterLabel(BaseModel):
    label: str
    root_cause_summary: str
    suggested_fix: str
    mixed: bool
    self_service: bool


def build_prompt(samples: pd.DataFrame) -> str:
    tickets = samples[FIELDS].fillna("").to_dict(orient="records")
    return "Sample tickets (JSON):\n" + json.dumps(tickets, indent=1)


def cache_key(prompt: str) -> str:
    """Changes whenever the model, instructions or samples change, so stale labels drop out."""
    return hashlib.sha256(f"{MODEL}\n{SYSTEM}\n{prompt}".encode()).hexdigest()[:16]


def load_cache(path: Path = CACHE) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def offline_labels(df: pd.DataFrame, n_terms: int = 4) -> dict[int, dict]:
    """Most common ticket title, plus the words that set the cluster apart."""
    text = df["short_description"].fillna("") + " " + df["description"].fillna("").astype(str)
    docs = text.groupby(df["cluster"]).agg(" ".join)
    vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-z][a-z]+\b")
    weights = vec.fit_transform(docs)
    terms = vec.get_feature_names_out()
    out = {}
    for i, cluster in enumerate(docs.index):
        row = weights[i].toarray().ravel()
        top = [terms[j] for j in row.argsort()[::-1][:n_terms]]
        titles = df.loc[df["cluster"] == cluster, "short_description"]
        out[int(cluster)] = {
            "label": titles.value_counts().index[0],
            "keywords": ", ".join(top),
            "source": "offline",
        }
    return out


def get_labels(df: pd.DataFrame, cache_path: Path = CACHE) -> dict[int, dict]:
    """Offline labels, overridden by any cached Claude label. Never calls the network."""
    labels = offline_labels(df)
    cache = load_cache(cache_path)
    for cluster, label in labels.items():
        hit = cache.get(cache_key(build_prompt(sample_tickets(df, cluster))))
        if hit:
            label.update(hit, source=MODEL)
    return labels


def label_with_claude(df: pd.DataFrame, client, cache_path: Path = CACHE) -> int:
    """Fill the cache for clusters that have no label yet. Returns the number of API calls."""
    cache = load_cache(cache_path)
    calls = 0
    for cluster in sorted(df["cluster"].unique()):
        prompt = build_prompt(sample_tickets(df, cluster))
        key = cache_key(prompt)
        if key in cache:
            continue
        response = client.beta.messages.parse(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
            output_format=ClusterLabel,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        calls += 1
        if response.stop_reason != "end_turn":
            print(f"cluster {cluster}: no label ({response.stop_reason})")
            continue
        cache[key] = response.parsed_output.model_dump()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2) + "\n")
    return calls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--llm", action="store_true", help="call the Claude API (costs money)")
    a = ap.parse_args()
    df = join_clusters(
        pd.read_csv(a.data / "incidents.csv"), pd.read_csv(a.data / "clusters.csv")
    )
    if a.llm:
        import anthropic

        print(f"API calls made: {label_with_claude(df, anthropic.Anthropic())}")
    for cluster, label in sorted(get_labels(df).items()):
        print(cluster, label["source"], "|", label["label"], "|", label["keywords"])


if __name__ == "__main__":
    main()

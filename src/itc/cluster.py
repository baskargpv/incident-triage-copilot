"""KMeans clustering of incident text. Sees incident text only, never ground truth."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans

N_CLUSTERS = 15


def ticket_text(incidents: pd.DataFrame, use_description: bool = True) -> list[str]:
    text = incidents["short_description"].fillna("")
    if use_description:
        text = (text + " " + incidents["description"].astype(object).fillna("")).str.strip()
    return text.tolist()


def fit_kmeans(vectors, n_clusters: int = N_CLUSTERS, seed: int = 0) -> KMeans:
    return KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(vectors)

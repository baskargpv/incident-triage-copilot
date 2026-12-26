"""Phase 2 tests. They use TF-IDF so they run offline and without the model."""

import numpy as np
import pytest

from itc.cluster import N_CLUSTERS, fit_kmeans, ticket_text
from itc.embed import TfidfEmbedder, get_embedder
from itc.evaluate import evaluate_all_rows, evaluate_held_out, purity
from itc.generate import generate
from itc.splits import split_by_wording


@pytest.fixture(scope="module")
def data():
    inc, gt, _ = generate(seed=42)
    return inc, gt


@pytest.fixture(scope="module")
def full(data):
    return evaluate_all_rows(*data, TfidfEmbedder(), use_description=True)


def test_purity_on_a_known_case():
    assert purity(["a", "a", "b", "b"], [0, 0, 0, 1]) == 0.75


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        get_embedder("word2vec")


def test_ticket_text_handles_missing_description(data):
    inc = data[0].head(20).copy()
    inc["description"] = np.nan
    assert ticket_text(inc) == inc["short_description"].tolist()


def test_clustering_is_deterministic(data):
    text = ticket_text(data[0].head(800))
    runs = [fit_kmeans(TfidfEmbedder().fit(text).transform(text)).labels_ for _ in range(2)]
    assert (runs[0] == runs[1]).all()
    assert len(set(runs[0])) == N_CLUSTERS


# Floors sit below the measured seed-42 values in cluster_metrics_tfidf.json, so they
# catch breakage without depending on the exact library version.
def test_scores_with_description(full):
    result, _ = full
    assert result["ari"] > 0.70
    assert result["purity"] > 0.80


def test_held_out_scores_are_weak_but_above_chance(data):
    result = evaluate_held_out(*data, TfidfEmbedder(), split_seed=0)
    largest_cause = data[1]["root_cause_id"].value_counts(normalize=True).max()
    assert result["ari"] > 0.10
    assert result["mapped_accuracy"] > largest_cause


def test_held_out_fits_on_training_wordings_only(data):
    inc, gt = data

    class Spy(TfidfEmbedder):
        def fit(self, texts):
            self.seen = set(texts)
            return super().fit(texts)

    spy = Spy()
    evaluate_held_out(inc, gt, spy, split_seed=0)
    test = split_by_wording(gt, 0.25, seed=0)
    assert spy.seen == set(inc.loc[~test, "short_description"])

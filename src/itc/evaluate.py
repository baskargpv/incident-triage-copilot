"""Score clustering and triage against ground truth. Run: python -m itc.evaluate"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .cluster import N_CLUSTERS, fit_kmeans, ticket_text
from .embed import BACKENDS, get_embedder
from .evaluate_triage import evaluate_triage, results_table
from .splits import split_by_wording

SPLIT_SEEDS = (0, 1, 2, 3, 4)
TEST_FRAC = 0.25


def purity(truth, clusters) -> float:
    """Share of tickets that belong to the majority cause of their cluster."""
    table = pd.crosstab(np.asarray(clusters), np.asarray(truth))
    return float(table.max(axis=1).sum() / table.to_numpy().sum())


def score(truth, clusters) -> dict[str, float]:
    return {
        "ari": float(adjusted_rand_score(truth, clusters)),
        "purity": purity(truth, clusters),
    }


def evaluate_all_rows(inc, gt, embedder, use_description: bool) -> tuple[dict, np.ndarray]:
    """Cluster every ticket and score it, with and without vague tickets."""
    text = ticket_text(inc, use_description)
    clusters = fit_kmeans(embedder.fit(text).transform(text)).labels_
    truth = gt["root_cause_id"].to_numpy()
    clear = ~gt["is_vague"].to_numpy()
    result = score(truth, clusters)
    result["without_vague"] = score(truth[clear], clusters[clear])
    return result, clusters


def evaluate_held_out(inc, gt, embedder, split_seed: int) -> dict:
    """Fit on training wordings of short_description; score only unseen wordings.

    `mapped_accuracy` names each cluster after its majority cause among *training*
    tickets, then checks the held-out tickets against that name.
    """
    test = split_by_wording(gt, TEST_FRAC, seed=split_seed).to_numpy()
    text = np.asarray(ticket_text(inc, use_description=False))
    embedder.fit(text[~test].tolist())
    model = fit_kmeans(embedder.transform(text[~test].tolist()))
    predicted = model.predict(embedder.transform(text[test].tolist()))

    truth = gt["root_cause_id"].to_numpy()
    names = pd.crosstab(model.labels_, truth[~test]).idxmax(axis=1)
    correct = names.reindex(predicted).to_numpy() == truth[test]
    clear = ~gt["is_vague"].to_numpy()[test]

    result = score(truth[test], predicted)
    result["mapped_accuracy"] = float(correct.mean())
    result["without_vague"] = score(truth[test][clear], predicted[clear])
    result["without_vague"]["mapped_accuracy"] = float(correct[clear].mean())
    result["test_rows"] = int(test.sum())
    return result


def _average(runs: list[dict]) -> dict:
    out = {}
    for key, value in runs[0].items():
        values = [r[key] for r in runs]
        out[key] = _average(values) if isinstance(value, dict) else float(np.mean(values))
    return out


def cause_report(gt, clusters) -> list[dict]:
    """Where each root cause lands: its biggest cluster and what else is in it."""
    truth = gt["root_cause_id"].to_numpy()
    table = pd.crosstab(truth, clusters)
    owners = table.idxmax(axis=0)
    rows = []
    for cause, counts in table.iterrows():
        best = counts.idxmax()
        rows.append(
            {
                "cause": cause,
                "name": gt.loc[truth == cause, "root_cause_name"].iloc[0],
                "tickets": int(counts.sum()),
                "share_in_top_cluster": float(counts.max() / counts.sum()),
                "cluster_majority_cause": owners[best],
                "cluster_purity": float(table[best].max() / table[best].sum()),
            }
        )
    return rows


def evaluate(data_dir: Path, backend: str = "auto") -> dict:
    inc = pd.read_csv(data_dir / "incidents.csv")
    gt = pd.read_csv(data_dir / "ground_truth.csv")
    if not (inc["incident_id"] == gt["incident_id"]).all():
        raise ValueError("incidents.csv and ground_truth.csv are not aligned")
    embedder = get_embedder(backend)

    full, clusters = evaluate_all_rows(inc, gt, embedder, use_description=True)
    short, _ = evaluate_all_rows(inc, gt, embedder, use_description=False)
    runs = [evaluate_held_out(inc, gt, embedder, s) for s in SPLIT_SEEDS]
    return {
        "backend": embedder.name,
        "n_clusters": N_CLUSTERS,
        "n_tickets": len(inc),
        "all_rows_short_and_description": full,
        "all_rows_short_only": short,
        "held_out_wordings_short_only": {
            "split_seeds": list(SPLIT_SEEDS),
            "test_frac": TEST_FRAC,
            "mean": _average(runs),
            "runs": runs,
        },
        "causes_all_rows_short_and_description": cause_report(gt, clusters),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--backend", choices=BACKENDS, default="auto")
    ap.add_argument("--out", type=Path, help="default: <data>/cluster_metrics_<backend>.json")
    a = ap.parse_args()

    report = evaluate(a.data, a.backend)
    out = a.out or a.data / f"cluster_metrics_{report['backend']}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")

    held = report["held_out_wordings_short_only"]
    print(f"backend={report['backend']}  tickets={report['n_tickets']}  k={N_CLUSTERS}")
    for label, r in [
        ("all rows, short+description", report["all_rows_short_and_description"]),
        ("all rows, short only", report["all_rows_short_only"]),
        ("held-out wordings, short only", held["mean"]),
    ]:
        extra = f"  mapped_acc={r['mapped_accuracy']:.3f}" if "mapped_accuracy" in r else ""
        print(f"{label:32s} ARI={r['ari']:.3f}  purity={r['purity']:.3f}{extra}")
        v = r["without_vague"]
        extra = f"  mapped_acc={v['mapped_accuracy']:.3f}" if "mapped_accuracy" in v else ""
        print(f"{'  without vague tickets':32s} ARI={v['ari']:.3f}  purity={v['purity']:.3f}{extra}")
    for key in ("ari", "purity", "mapped_accuracy"):
        values = [r[key] for r in held["runs"]]
        print(f"held-out {key} range over {len(values)} splits: "
              f"{min(values):.3f} to {max(values):.3f}")
    print(pd.DataFrame(report["causes_all_rows_short_and_description"]).round(2).to_string())

    backend = report["backend"]
    inc, gt, kb = (
        pd.read_csv(a.data / f"{name}.csv") for name in ("incidents", "ground_truth", "causes")
    )
    triage = evaluate_triage(inc, gt, kb, backend)
    triage_out = out.with_name(f"triage_metrics_{backend}.json")
    triage_out.write_text(json.dumps(triage, indent=2) + "\n")
    print("\nTriage on held-out wordings, mean (min-max) over splits")
    print(results_table({backend: triage}).to_string())


if __name__ == "__main__":
    main()

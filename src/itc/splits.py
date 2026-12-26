"""Evaluation splits that do not leak ticket wordings.

A random row split lets the same ticket template land in train and test, which
inflates accuracy to ~100%. Always evaluate on held-out wordings.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def split_by_wording(truth: pd.DataFrame, test_frac: float = 0.25, seed: int = 0) -> pd.Series:
    """Return a boolean Series (True = test row) holding out whole wordings.

    For every root cause at least one wording is held out; vague wordings are
    held out at the same rate.
    """
    rng = np.random.default_rng(seed)
    test_wordings: set[str] = set()
    key = truth["root_cause_id"].where(~truth["is_vague"], "VAGUE")
    for _, grp in truth.groupby(key):
        ids = sorted(grp["wording_id"].unique())
        n_test = max(1, math.ceil(len(ids) * test_frac))
        test_wordings.update(rng.choice(ids, size=n_test, replace=False))
    return truth["wording_id"].isin(test_wordings)

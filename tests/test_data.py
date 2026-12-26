import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest
from scipy.stats import kruskal

from itc.causes import ACTION_NOTES, CAUSES
from itc.generate import PATCH_FIX, WAVE, generate
from itc.splits import split_by_wording

# Names that must never appear in the data or code. The list names real organisations and
# internal tools, so it lives in a gitignored file: one regular expression per line.
_LOCAL = Path(__file__).resolve().parents[1] / "data" / "local" / "banned_tokens.txt"
BANNED = re.compile(_LOCAL.read_text().strip().replace("\n", "|"), re.IGNORECASE) \
    if _LOCAL.exists() else None


@pytest.fixture(scope="module")
def data():
    return generate(seed=42)


def _digest(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def test_deterministic(data):
    inc2, gt2, _ = generate(seed=42)
    assert _digest(data[0]) == _digest(inc2)
    assert _digest(data[1]) == _digest(gt2)


def test_different_seed_differs(data):
    assert _digest(data[0]) != _digest(generate(seed=7)[0])


def test_schema_and_integrity(data):
    inc, gt, ref = data
    assert len(inc) == len(gt)
    assert inc["incident_id"].is_unique
    assert (inc["incident_id"] == gt["incident_id"]).all()
    required = [c for c in inc.columns if c != "description"]
    assert inc[required].notna().all().all()
    opened = pd.to_datetime(inc["opened_at"])
    resolved = pd.to_datetime(inc["resolved_at"])
    assert (resolved > opened).all()
    assert len(ref) == len(CAUSES) == 15


def test_volume_is_realistic(data):
    inc, _, _ = data
    monthly = pd.to_datetime(inc["opened_at"]).dt.to_period("M").value_counts()
    assert len(monthly) == 12
    assert monthly.between(450, 1000).all(), monthly.to_dict()


@pytest.mark.skipif(BANNED is None, reason="local banned-token list not present")
def test_no_employer_tokens(data):
    inc, gt, ref = data
    text = " ".join(" ".join(df.astype(str).to_numpy().ravel()) for df in (inc, gt, ref))
    assert not BANNED.search(text)

    root = Path(__file__).resolve().parents[1]
    files = [root / "README.md", *root.glob("docs/*.md")]
    for folder in ("src", "app", "tests"):
        files += root.glob(f"{folder}/**/*.py")
        files += root.glob(f"{folder}/**/*.json")
    hits = [f.name for f in files if BANNED.search(f.read_text())]
    assert not hits


def test_is_not_trivial_wordings_and_vague(data):
    _, gt, _ = data
    assert gt["wording_id"].nunique() >= 80
    assert 0.09 <= gt["is_vague"].mean() <= 0.15


def test_action_does_not_reveal_cause(data):
    inc, gt, _ = data
    ct = pd.crosstab(inc["resolution_action"], gt["root_cause_id"])
    assert (ct.gt(0).sum(axis=1) >= 1).all()
    assert (ct.gt(0).sum(axis=1) >= 2).sum() >= 5  # several actions span multiple causes
    for c in CAUSES:
        assert set(c.actions) <= set(ACTION_NOTES)
        assert abs(sum(c.actions.values()) - 1) < 1e-9


def test_resolution_time_depends_on_cause(data):
    inc, gt, _ = data
    hrs = (pd.to_datetime(inc["resolved_at"]) - pd.to_datetime(inc["opened_at"])).dt.total_seconds()
    groups = [hrs[gt["root_cause_id"] == c.id] for c in CAUSES]
    assert kruskal(*groups).pvalue < 1e-6


def test_onboarding_wave_visible(data):
    inc, gt, _ = data
    d = pd.to_datetime(inc["opened_at"]).dt.date
    rc = gt["root_cause_id"] == "RC08"
    in_wave = ((d >= WAVE[0]) & (d <= WAVE[1]) & rc).sum() / ((WAVE[1] - WAVE[0]).days + 1)
    outside = (((d < WAVE[0]) | (d > WAVE[1])) & rc).sum() / (365 - ((WAVE[1] - WAVE[0]).days + 1))
    assert in_wave > 2 * outside


def test_patch_regression_fixed(data):
    inc, gt, _ = data
    d = pd.to_datetime(inc["opened_at"]).dt.date
    rc = gt["root_cause_id"] == "RC15"
    before = (rc & (d < PATCH_FIX)).sum()
    after = (rc & (d >= PATCH_FIX)).sum()
    assert before > 50
    assert after < 0.1 * before


def test_split_by_wording_has_no_overlap(data):
    _, gt, _ = data
    mask = split_by_wording(gt, 0.25, seed=0)
    train_w = set(gt.loc[~mask, "wording_id"])
    test_w = set(gt.loc[mask, "wording_id"])
    assert train_w.isdisjoint(test_w)
    assert 0.15 < mask.mean() < 0.40
    # every root cause is present in both splits
    assert set(gt.loc[mask, "root_cause_id"]) == set(gt["root_cause_id"])
    assert set(gt.loc[~mask, "root_cause_id"]) == set(gt["root_cause_id"])

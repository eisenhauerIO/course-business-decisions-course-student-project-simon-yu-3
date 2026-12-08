"""Check observation-weighted pooling and origin-level sensitivity diagnostics."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from auxiliary.robustness import (
    COMPARISONS,
    SCHEDULED_MODEL,
    analyze_results,
    generate,
    pooled_rmsle,
)


@pytest.fixture
def source_dir(tmp_path):
    destination = tmp_path / "source"
    destination.mkdir()
    scores = []
    folds = []
    values = {
        SCHEDULED_MODEL: [0.3, 0.5, 0.6],
        COMPARISONS["promotion_schedule"]: [0.4, 0.6, 0.8],
        COMPARISONS["foundation_model"]: [0.2, 0.7, 0.9],
        COMPARISONS["seasonal_baseline"]: [0.8, 0.9, 1.0],
    }
    for index, count in enumerate([1, 3, 6]):
        start = pd.Timestamp("2020-01-01") + pd.Timedelta(days=30 * index)
        record = {
            "fold": f"evaluation_{index + 1}",
            "role": "evaluation",
            "train_end": (start - pd.Timedelta(days=1)).date().isoformat(),
            "forecast_start": start.date().isoformat(),
            "forecast_end": (start + pd.Timedelta(days=15)).date().isoformat(),
        }
        folds.append(record)
        scores.extend(
            {**record, "model": model, "n": count, "rmsle": rmsle[index]}
            for model, rmsle in values.items()
        )
    pd.DataFrame(scores).to_csv(destination / "scores.csv", index=False)
    manifest = {
        "folds": folds,
        "artifact_sha256": {
            "scores.csv": sha256((destination / "scores.csv").read_bytes()).hexdigest()
        },
    }
    (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return destination


def test_rmsle_pooling_weights_observations_before_the_square_root():
    result = pooled_rmsle([1, 3], [0.2, 0.6])
    assert result == pytest.approx(np.sqrt((0.2**2 + 3 * 0.6**2) / 4))
    assert result != pytest.approx(np.mean([0.2, 0.6]))


def test_omitting_one_origin_recomputes_the_remaining_paired_losses(
    source_dir, tmp_path
):
    tables = generate(source_dir, tmp_path / "output")
    summary = tables["summary"].set_index("comparison")
    schedule = summary.loc["promotion_schedule"]
    assert schedule["n"] == 10
    assert schedule["reference_rmsle"] == pytest.approx(np.sqrt(0.508))
    assert schedule["candidate_rmsle"] == pytest.approx(np.sqrt(0.3))
    assert schedule["wins"] == 3
    assert summary.loc["foundation_model", "wins"] == 2
    assert summary.loc["foundation_model", "losses"] == 1

    omitted = tables["leave_one_out"].query("comparison == 'promotion_schedule'")
    assert len(omitted) == 3
    for row in omitted.itertuples():
        remaining = tables["per_origin"].loc[
            tables["per_origin"]["comparison"].eq("promotion_schedule")
            & tables["per_origin"]["fold"].ne(row.omitted_fold)
        ]
        assert row.remaining_origins == 2 and row.n == remaining["n"].sum()
        expected = np.sqrt(
            np.average(remaining["candidate_rmsle"] ** 2, weights=remaining["n"])
        )
        assert row.candidate_rmsle == pytest.approx(expected)
    assert schedule["leave_one_out_gain_min_pct"] == omitted["relative_gain_pct"].min()
    assert schedule["leave_one_out_gain_max_pct"] == omitted["relative_gain_pct"].max()

    manifest = json.loads((tmp_path / "output/manifest.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        assert digest == sha256((tmp_path / "output" / name).read_bytes()).hexdigest()
    assert (
        manifest["source"]["scores_sha256"]
        == sha256((source_dir / "scores.csv").read_bytes()).hexdigest()
    )


def test_analysis_rejects_an_unverified_source_score_file(source_dir):
    with (source_dir / "scores.csv").open("a", encoding="utf-8") as output:
        output.write("\n")
    with pytest.raises(ValueError, match="SHA-256"):
        analyze_results(source_dir)


@pytest.mark.parametrize(
    "change",
    ["duplicate", "unequal_counts", "missing_model", "wrong_role", "wrong_dates"],
)
def test_analysis_rejects_ambiguous_or_unpaired_scores(source_dir, change):
    path = source_dir / "scores.csv"
    scores = pd.read_csv(path)
    if change == "duplicate":
        scores = pd.concat([scores, scores.iloc[:1]])
    elif change == "unequal_counts":
        scores.loc[0, "n"] = 2
    elif change == "missing_model":
        scores = scores.iloc[1:]
    elif change == "wrong_role":
        scores.loc[0, "role"] = "development"
    else:
        scores.loc[0, "forecast_start"] = "2020-01-02"
    scores.to_csv(path, index=False)
    manifest = json.loads((source_dir / "manifest.json").read_text())
    manifest["artifact_sha256"]["scores.csv"] = sha256(path.read_bytes()).hexdigest()
    (source_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        analyze_results(source_dir)

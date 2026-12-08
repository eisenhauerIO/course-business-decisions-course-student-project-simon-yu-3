"""Measure sensitivity of archived RMSLE comparisons to evaluation origins."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from auxiliary.final_experiment import _sha256

SCHEDULED_MODEL = "global_hgb_future_promotion"
COMPARISONS = {
    "promotion_schedule": "global_hgb_historical_promotion",
    "foundation_model": "t0_beta_promotion",
    "seasonal_baseline": "seasonal_naive",
}
DATE_COLUMNS = ("train_end", "forecast_start", "forecast_end")


def pooled_rmsle(row_counts, rmsle):
    """Pool squared log errors with one equal weight per scored observation."""
    row_counts = np.asarray(row_counts, dtype=float)
    rmsle = np.asarray(rmsle, dtype=float)
    if (
        row_counts.shape != rmsle.shape
        or row_counts.size == 0
        or not np.isfinite(row_counts).all()
        or not np.isfinite(rmsle).all()
        or (row_counts <= 0).any()
        or (rmsle < 0).any()
    ):
        raise ValueError(
            "Pooling requires positive row counts and finite nonnegative RMSLE."
        )
    return float(np.sqrt(np.average(rmsle**2, weights=row_counts)))


def _load_verified_results(results_dir):
    manifest_path = results_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scores_path = results_dir / "scores.csv"
    scores_digest = _sha256(scores_path)
    if manifest.get("artifact_sha256", {}).get("scores.csv") != scores_digest:
        raise ValueError("scores.csv does not match the source manifest SHA-256.")

    scores = pd.read_csv(scores_path, float_precision="round_trip")
    required = {"fold", "role", "model", "n", "rmsle", *DATE_COLUMNS}
    if (
        not required.issubset(scores.columns)
        or scores[list(required)].isna().any().any()
    ):
        raise ValueError(
            "Scores must contain complete fold, role, date, model, and metric fields."
        )
    if scores.duplicated(["fold", "model"]).any():
        raise ValueError("Each model must have exactly one score per forecast origin.")
    if not scores["role"].isin(["development", "evaluation"]).all():
        raise ValueError("Every score must have a development or evaluation role.")
    numeric = scores[["n", "rmsle"]].to_numpy(dtype=float)
    if (
        not np.isfinite(numeric).all()
        or (scores["n"] <= 0).any()
        or (scores["n"] % 1 != 0).any()
        or (scores["rmsle"] < 0).any()
    ):
        raise ValueError("Scores require positive integer row counts and valid RMSLE.")
    if scores.groupby("fold")["n"].nunique().ne(1).any():
        raise ValueError(
            "Models at each origin must be scored on the same number of rows."
        )

    folds = pd.DataFrame(manifest["folds"])
    if not {"fold", "role", *DATE_COLUMNS}.issubset(folds.columns):
        raise ValueError("The source manifest must declare forecast roles and dates.")
    if folds["fold"].duplicated().any():
        raise ValueError("Source manifest repeats a forecast origin.")
    joined = scores.merge(
        folds[["fold", "role", *DATE_COLUMNS]],
        on="fold",
        how="left",
        suffixes=("", "_manifest"),
        validate="many_to_one",
    )
    if any(
        not joined[column].equals(joined[f"{column}_manifest"])
        for column in ("role", *DATE_COLUMNS)
    ):
        raise ValueError("Score roles and dates must match their source manifest.")

    evaluation = scores.loc[scores["role"].eq("evaluation")].copy()
    evaluation_folds = folds.loc[folds["role"].eq("evaluation"), "fold"].tolist()
    models = {SCHEDULED_MODEL, *COMPARISONS.values()}
    expected = {(fold, model) for fold in evaluation_folds for model in models}
    observed = set(
        evaluation.loc[evaluation["model"].isin(models), ["fold", "model"]].itertuples(
            index=False, name=None
        )
    )
    if len(evaluation_folds) < 2 or observed != expected:
        raise ValueError(
            "Every evaluation origin must contain all four comparison models."
        )
    source = {
        "manifest_sha256": _sha256(manifest_path),
        "scores_sha256": scores_digest,
        "evaluation_folds": evaluation_folds,
    }
    return evaluation, source


def _pooled_comparison(rows):
    reference = pooled_rmsle(rows["n"], rows["reference_rmsle"])
    candidate = pooled_rmsle(rows["n"], rows["candidate_rmsle"])
    return {
        "n": int(rows["n"].sum()),
        "reference_rmsle": reference,
        "candidate_rmsle": candidate,
        "delta_rmsle": candidate - reference,
        "relative_gain_pct": (1 - candidate / reference) * 100 if reference else np.nan,
    }


def _analyze(results_dir):
    evaluation, source = _load_verified_results(Path(results_dir))
    per_origin, leave_one_out, summaries = [], [], []
    candidates = evaluation.loc[evaluation["model"].eq(SCHEDULED_MODEL)].set_index(
        "fold"
    )
    for comparison, reference_model in COMPARISONS.items():
        reference = evaluation.loc[evaluation["model"].eq(reference_model)].set_index(
            "fold"
        )
        paired = reference[[*DATE_COLUMNS, "n", "rmsle"]].rename(
            columns={"rmsle": "reference_rmsle"}
        )
        paired["candidate_rmsle"] = candidates["rmsle"]
        paired = paired.loc[source["evaluation_folds"]].reset_index()
        paired["delta_rmsle"] = paired["candidate_rmsle"] - paired["reference_rmsle"]
        paired["relative_gain_pct"] = (
            1 - paired["candidate_rmsle"] / paired["reference_rmsle"].replace(0, np.nan)
        ) * 100
        identification = {
            "comparison": comparison,
            "reference_model": reference_model,
            "candidate_model": SCHEDULED_MODEL,
        }
        per_origin.extend(
            {**identification, **row} for row in paired.to_dict("records")
        )
        omitted_rows = []
        for omitted in source["evaluation_folds"]:
            remaining = paired.loc[paired["fold"].ne(omitted)]
            row = {
                **identification,
                "omitted_fold": omitted,
                "remaining_origins": len(remaining),
                **_pooled_comparison(remaining),
            }
            omitted_rows.append(row)
        leave_one_out.extend(omitted_rows)
        omitted_gains = pd.Series([row["relative_gain_pct"] for row in omitted_rows])
        summaries.append(
            {
                **identification,
                "evaluation_origins": len(paired),
                **_pooled_comparison(paired),
                "wins": int(paired["delta_rmsle"].lt(0).sum()),
                "ties": int(paired["delta_rmsle"].eq(0).sum()),
                "losses": int(paired["delta_rmsle"].gt(0).sum()),
                "leave_one_out_gain_min_pct": omitted_gains.min(),
                "leave_one_out_gain_max_pct": omitted_gains.max(),
            }
        )
    return {
        "per_origin": pd.DataFrame(per_origin),
        "leave_one_out": pd.DataFrame(leave_one_out),
        "summary": pd.DataFrame(summaries),
    }, source


def analyze_results(results_dir):
    """Return per-origin, leave-one-origin-out, and pooled comparison tables."""
    tables, _ = _analyze(results_dir)
    return tables


def generate(results_dir, output_dir):
    tables, source = _analyze(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, table in tables.items():
        filename = name.replace("_", "-") + ".csv"
        destination = output_dir / filename
        table.to_csv(destination, index=False)
        artifacts[filename] = _sha256(destination)
    manifest = {
        "analysis": "Sensitivity of archived RMSLE comparisons to evaluation origins.",
        "source": source,
        "comparisons": COMPARISONS,
        "candidate_model": SCHEDULED_MODEL,
        "pooling": "Square root of row-count-weighted mean squared log error.",
        "interpretation": (
            "Each omitted-origin result recomputes the pooled comparison on the remaining "
            "origins. These descriptive results concern sensitivity across the observed "
            "windows and their forecast rows."
        ),
        "artifact_sha256": artifacts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("files/final-results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/robustness"))
    args = parser.parse_args()
    tables = generate(args.results, args.output_dir)
    print(tables["summary"].to_string(index=False))


if __name__ == "__main__":
    main()

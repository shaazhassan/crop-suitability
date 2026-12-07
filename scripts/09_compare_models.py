"""Compare modest regressors on expanding-year validation folds.

The final 2012-2014 temporal holdout is intentionally excluded from this script.
Each fold trains on strictly earlier years and scores the next year.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/crop_yield_model_dataset.csv"
REPORTS = ROOT / "reports"
CATEGORICAL = ["district", "season", "crop"]
TARGET = "yield_t_ha"
FORBIDDEN = {TARGET, "area_ha", "production_t", "year"}
VALIDATION_YEARS = [2008, 2009, 2010, 2011]


def pipeline(numeric: list[str], estimator) -> Pipeline:
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("features", prep), ("model", estimator)])


def group_top1(frame: pd.DataFrame, prediction: np.ndarray, medians: dict) -> tuple[float | None, int]:
    scored = frame[["district", "season", "crop", TARGET]].copy()
    scored["actual_relative"] = scored.apply(
        lambda r: r[TARGET] / medians[(r.season, r.crop)]
        if (r.season, r.crop) in medians and medians[(r.season, r.crop)] > 0 else np.nan, axis=1)
    scored["predicted_relative"] = prediction / scored.apply(
        lambda r: medians.get((r.season, r.crop), np.nan), axis=1).to_numpy()
    hits = []
    for _, group in scored.dropna(subset=["actual_relative", "predicted_relative"]).groupby(["district", "season"]):
        if len(group) > 1:
            hits.append(group.loc[group.predicted_relative.idxmax(), "crop"] ==
                        group.loc[group.actual_relative.idxmax(), "crop"])
    return (float(np.mean(hits)) if hits else None, len(hits))


def main() -> None:
    data = pd.read_csv(DATA)
    numeric = [c for c in data.columns if c not in FORBIDDEN and c not in CATEGORICAL]
    xcols = CATEGORICAL + numeric
    factories = {
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=250, min_samples_leaf=3,
            max_features=0.9, random_state=42, n_jobs=-1),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=250, min_samples_leaf=3,
            max_features=1.0, random_state=42, n_jobs=-1),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(max_iter=150,
            max_leaf_nodes=15, l2_regularization=1.0, random_state=42),
    }
    records = []
    for year in VALIDATION_YEARS:
        train = data[data.year < year]
        valid = data[data.year == year]
        if train.empty or valid.empty:
            continue
        medians = train.groupby(["season", "crop"])[TARGET].median().to_dict()
        for name, factory in factories.items():
            estimator = pipeline(numeric, factory())
            estimator.fit(train[xcols], train[TARGET])
            prediction = np.clip(estimator.predict(valid[xcols]), 0, None)
            top1, groups = group_top1(valid, prediction, medians)
            records.append({"model": name, "validation_year": year, "rows": len(valid),
                "yield_mae_t_ha": mean_absolute_error(valid[TARGET], prediction),
                "normalized_rank_top1": top1, "groups": groups})
        baseline = valid.dropna(subset=["history_yield_mean_3y"])
        baseline_prediction = baseline.history_yield_mean_3y.to_numpy()
        top1, groups = group_top1(baseline, baseline_prediction, medians)
        records.append({"model": "Previous-yield baseline", "validation_year": year,
            "rows": len(baseline), "yield_mae_t_ha": mean_absolute_error(baseline[TARGET], baseline_prediction),
            "normalized_rank_top1": top1, "groups": groups})

    REPORTS.mkdir(exist_ok=True)
    raw = pd.DataFrame(records)
    raw.to_csv(REPORTS / "rolling_model_comparison_by_year.csv", index=False)
    summary = (raw.groupby("model", as_index=False)
        .agg(folds=("validation_year", "nunique"), rows=("rows", "sum"),
             mean_yield_mae_t_ha=("yield_mae_t_ha", "mean"),
             sd_yield_mae_t_ha=("yield_mae_t_ha", "std"),
             mean_normalized_rank_top1=("normalized_rank_top1", "mean"),
             tested_groups=("groups", "sum"))
        .sort_values("mean_yield_mae_t_ha"))
    summary.to_csv(REPORTS / "rolling_model_comparison.csv", index=False)
    result = {
        "validation_years": VALIDATION_YEARS,
        "final_holdout_years_excluded": [2012, 2013, 2014],
        "method": "Expanding window: train on all earlier years; validate on the next year. Group top-1 compares only recorded crop outcomes within district-season groups.",
        "summary": summary.replace({np.nan: None}).to_dict("records"),
        "per_year": raw.replace({np.nan: None}).to_dict("records"),
        "interpretation": "These folds are small (three districts and nine district-season groups per validation year). They support comparison, not a robust claim of generalization.",
    }
    (REPORTS / "rolling_model_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Rolling-year model comparison", "", "The 2012–2014 final temporal holdout is excluded. Each fold trains on all available earlier years and validates on one later year.", "",
        "| Model | Folds | Rows | Mean yield MAE (t/ha) | Mean normalized top-1 | Groups |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in summary.to_dict("records"):
        lines.append(f"| {row['model']} | {row['folds']} | {row['rows']} | {row['mean_yield_mae_t_ha']:.3f} | {row['mean_normalized_rank_top1']:.1%} | {row['tested_groups']} |")
    lines += ["", "Top-1 is measured only among crops with observed target yields in a district-season validation group; this is not counterfactual suitability for unplanted crops.", "The folds contain few groups and do not demonstrate broad geographic transfer. Treat close scores as effectively inconclusive.", ""]
    (REPORTS / "rolling_model_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/crop_yield_model.joblib"
DATA = ROOT / "data/processed/crop_yield_model_dataset.csv"
METRICS = ROOT / "reports/evaluation_metrics.json"
META = ROOT / "models/model_metadata.json"

st.set_page_config(page_title="Karnataka Crop Suitability Pilot", page_icon="🌱", layout="wide")
st.title("Karnataka crop suitability pilot")
st.caption("Historical crop-yield decision support for Hassan, Mysore, and Tumkur")

missing = [p for p in (MODEL, DATA, METRICS, META) if not p.exists()]
if missing:
    st.error("Model files are missing. Rebuild the dataset and model using the steps in README.md.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL)


@st.cache_data
def load_data():
    return pd.read_csv(DATA)


@st.cache_data
def load_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


model = load_model()
df = load_data()
metrics = load_json(str(METRICS))
meta = load_json(str(META))
feature_columns = meta["feature_columns"]
heldout_years = metrics["split"]["test_years"]
training_max_year = metrics["split"]["training_years"][1]
median_lookup = {(x["season"], x["crop"]): x["median_yield_t_ha"]
                 for x in meta["crop_season_training_medians"]}


def build_candidates(district: str, season: str, feature_year: int, overrides: dict[str, float] | None = None,
                     historical_test: bool = False) -> pd.DataFrame:
    """Build candidate rows from inputs available before the prediction year.

    In test mode, candidate crops and crop-season medians are restricted to the
    model's training period. Outcomes in feature_year are never put in X.
    """
    before = df[df.year < feature_year]
    current = df[(df.district == district) & (df.season == season) & (df.year == feature_year)]
    context = current.iloc[0] if not current.empty else df[(df.district == district) & (df.season == season)].sort_values("year").iloc[-1]
    supported = before[before.season == season]
    crops = sorted(supported.crop.dropna().unique())
    candidates = []
    for crop in crops:
        crop_context = current[current.crop == crop]
        row = (crop_context.iloc[0] if not crop_context.empty else context).copy()
        history = before[(before.district == district) & (before.season == season) & (before.crop == crop)].sort_values("year")
        recent = history[history.year.between(feature_year - 3, feature_year - 1)]
        prior = history[history.year == feature_year - 1]
        row["crop"] = crop
        row["history_yield_mean_3y"] = float(recent.yield_t_ha.mean()) if len(recent) else np.nan
        row["history_yield_prev1"] = float(prior.yield_t_ha.iloc[-1]) if len(prior) else np.nan
        row["history_years_available"] = int(len(recent))
        # Medians always come from the original training years, including in
        # historical test mode; future target rows cannot affect normalization.
        row["crop_season_training_median_t_ha"] = median_lookup.get((season, crop), np.nan)
        for key, value in (overrides or {}).items():
            row[key] = value
        # Remove contemporaneous labels and administrative totals from the
        # scenario payload before prediction; actual test outcomes are joined
        # only in the UI after this function has completed.
        row = row.drop(labels=["year", "yield_t_ha", "area_ha", "production_t"], errors="ignore")
        candidates.append(row)
    result = pd.DataFrame(candidates)
    if result.empty:
        return result
    result = result.dropna(subset=["crop_season_training_median_t_ha"])
    result["predicted_yield_t_ha"] = np.clip(model.predict(result[feature_columns]), 0, None)
    result["relative_yield_index_pct"] = 100 * result.predicted_yield_t_ha / result.crop_season_training_median_t_ha
    result = result.sort_values("relative_yield_index_pct", ascending=False).reset_index(drop=True)
    return result


def training_range_notice(feature: str, value: float) -> str | None:
    vals = df.loc[df.year <= training_max_year, feature].dropna()
    if vals.empty:
        return None
    lo, hi = vals.quantile(.01), vals.quantile(.99)
    if value < lo or value > hi:
        return f"{feature}: {value:g} is outside the training 1st–99th percentile ({lo:.3g}–{hi:.3g}); the model is extrapolating."
    return None


districts = sorted(df.district.dropna().unique())
seasons = sorted(df.season.dropna().unique())
historical_tab, manual_tab, results_tab = st.tabs(["Historical test", "Manual what-if", "Model and data"])

with historical_tab:
    st.subheader("Test a held-out historical year")
    st.write("Choose a year the model did not train on. The model sees only earlier environmental and crop-history features. Actual yields are revealed below the prediction table for comparison.")
    c1, c2, c3 = st.columns(3)
    with c1:
        hist_district = st.selectbox("District", districts, key="hist_district")
    with c2:
        hist_season = st.selectbox("Season", seasons, key="hist_season")
    with c3:
        hist_year = st.selectbox("Held-out outcome year", list(range(heldout_years[0], heldout_years[1] + 1)), key="hist_year")
    ranked = build_candidates(hist_district, hist_season, hist_year, historical_test=True)
    actual = df[(df.district == hist_district) & (df.season == hist_season) & (df.year == hist_year)][["crop", "yield_t_ha"]]
    if ranked.empty:
        st.warning("No eligible crops were found for this selection.")
    else:
        scored = ranked.merge(actual, on="crop", how="left", validate="one_to_one")
        winner = ranked.iloc[0]
        st.success(f"Model's top candidate: **{winner.crop}** — {winner.relative_yield_index_pct:.0f}% of its training crop-season median; predicted yield {winner.predicted_yield_t_ha:.2f} t/ha.")
        st.caption(f"Prediction inputs are from before the {hist_year} outcome. The actual-yield column is attached only after model prediction and is used solely for this test comparison.")
        with st.expander("Why did it rank this crop here?"):
            st.write(f"The model estimates {winner.predicted_yield_t_ha:.2f} t/ha for {winner.crop}; dividing by its training median ({winner.crop_season_training_median_t_ha:.2f} t/ha) gives the displayed relative index. The candidate's available earlier yield history is {winner.history_yield_mean_3y:.2f} t/ha across up to three prior years and {winner.history_yield_prev1:.2f} t/ha in the prior year." if pd.notna(winner.history_yield_mean_3y) else "No prior local yield history was available for this candidate, so the estimate relies on its crop/season/district pattern and earlier climate/satellite inputs.")
            st.caption(f"Prior-season context: rainfall {winner.clim_prectotcorr_prev1:.2f} mm/day; mean temperature {winner.clim_t2m_prev1:.2f} °C; top-layer wetness {winner.clim_gwettop_prev1:.2f}; NDVI {winner.sat_ndvi_prev1:.2f}; NDMI {winner.sat_ndmi_prev1:.2f}. These are model inputs, not proof that any one factor caused the result.")
        view = scored[["crop", "relative_yield_index_pct", "predicted_yield_t_ha", "crop_season_training_median_t_ha", "yield_t_ha"]].copy()
        view.columns = ["Crop", "Relative index (%)", "Predicted yield (t/ha)", "Training median (t/ha)", "Observed yield in test year (t/ha)"]
        st.dataframe(view.round(2), hide_index=True, width="stretch")
        matched = scored.dropna(subset=["yield_t_ha"])
        if len(matched) >= 2:
            pred_winner = matched.loc[matched.relative_yield_index_pct.idxmax(), "crop"]
            actual_winner = matched.loc[matched.yield_t_ha.idxmax(), "crop"]
            mae = float(np.mean(np.abs(matched.predicted_yield_t_ha - matched.yield_t_ha)))
            a, b, c = st.columns(3)
            a.metric("Observed crops compared", len(matched))
            b.metric("Top-1 hit for this group", "Yes" if pred_winner == actual_winner else "No")
            c.metric("Yield MAE for this group", f"{mae:.2f} t/ha")
            st.caption(f"Highest recorded yield among crops actually observed: **{actual_winner}**. This test cannot reveal yields for crops that were not planted and recorded.")

with manual_tab:
    st.subheader("Enter a district context and try a what-if")
    st.write("The model has no field-soil test inputs. These fields replace selected previous-season climate and Landsat inputs; remaining features are prefilled from the latest available historical context.")
    m1, m2 = st.columns(2)
    with m1:
        manual_district = st.selectbox("District", districts, key="manual_district")
    with m2:
        manual_season = st.selectbox("Season to rank", seasons, key="manual_season")
    latest_feature_year = int(df.year.max())
    defaults = df[(df.district == manual_district) & (df.season == manual_season) & (df.year == latest_feature_year)]
    if defaults.empty:
        defaults = df[(df.district == manual_district) & (df.season == manual_season)].sort_values("year").tail(1)
    context = defaults.iloc[0]
    with st.form("manual_scenario"):
        st.markdown("**Previous-season inputs**")
        st.caption("Rainfall is NASA POWER seasonal mean precipitation in mm/day; wetness is a 0–1 estimate; indices are Landsat district summaries.")
        left, right = st.columns(2)
        with left:
            rain = st.number_input("Rainfall (mm/day)", min_value=0.0, max_value=100.0, value=float(context.clim_prectotcorr_prev1), step=0.1, format="%.3f")
            temp = st.number_input("Mean air temperature (°C)", min_value=-5.0, max_value=50.0, value=float(context.clim_t2m_prev1), step=0.1, format="%.3f")
            wet = st.number_input("Top-layer soil wetness (0–1)", min_value=0.0, max_value=1.0, value=float(context.clim_gwettop_prev1), step=0.01, format="%.3f")
        with right:
            ndvi = st.number_input("Landsat NDVI (-1 to 1)", min_value=-1.0, max_value=1.0, value=float(context.sat_ndvi_prev1), step=0.01, format="%.3f")
            ndmi = st.number_input("Landsat NDMI (-1 to 1)", min_value=-1.0, max_value=1.0, value=float(context.sat_ndmi_prev1), step=0.01, format="%.3f")
        submitted = st.form_submit_button("Run what-if ranking", type="primary")
    if submitted:
        overrides = {"clim_prectotcorr_prev1": rain, "clim_t2m_prev1": temp,
                     "clim_gwettop_prev1": wet, "sat_ndvi_prev1": ndvi, "sat_ndmi_prev1": ndmi}
        ranked_manual = build_candidates(manual_district, manual_season, latest_feature_year, overrides)
        notices = [n for key, val in overrides.items() if (n := training_range_notice(key, val))]
        for notice in notices:
            st.warning(notice)
        if not ranked_manual.empty:
            winner = ranked_manual.iloc[0]
            st.success(f"Top model candidate for this scenario: **{winner.crop}** — {winner.relative_yield_index_pct:.0f}% of its training crop-season median; predicted yield {winner.predicted_yield_t_ha:.2f} t/ha.")
            with st.expander("Why did it rank this crop here?"):
                st.write(f"The model estimates {winner.predicted_yield_t_ha:.2f} t/ha for {winner.crop}; divided by its crop-season training median ({winner.crop_season_training_median_t_ha:.2f} t/ha), that is {winner.relative_yield_index_pct:.0f}%. Its available prior-yield average is {winner.history_yield_mean_3y:.2f} t/ha across up to three years." if pd.notna(winner.history_yield_mean_3y) else "No earlier local yield history was available for this candidate.")
                st.caption(f"Your entered previous-season inputs: rainfall {rain:.2f} mm/day; mean temperature {temp:.2f} °C; top-layer wetness {wet:.2f}; NDVI {ndvi:.2f}; NDMI {ndmi:.2f}. Model feature importance is a dataset-wide association summary, not a causal explanation for this individual prediction.")
            display = ranked_manual[["crop", "relative_yield_index_pct", "predicted_yield_t_ha", "crop_season_training_median_t_ha"]].copy()
            display.columns = ["Crop", "Relative index (%)", "Predicted yield (t/ha)", "Training median (t/ha)"]
            st.dataframe(display.round(2), hide_index=True, width="stretch")
            st.caption("This is a what-if simulation from district-scale historical features, not a live satellite forecast or a validated farm recommendation. The training data end in 2014; scenario inputs do not make the model current.")

with results_tab:
    st.subheader("Evaluation and method")
    reg = metrics["regression_metrics"]
    rank_metrics = metrics["ranking_metrics"]
    relative = metrics["relative_suitability_metrics"]
    cv_path = ROOT / "reports/rolling_model_comparison.csv"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final test years", f"{heldout_years[0]}–{heldout_years[1]}")
    c2.metric("Yield MAE", f"{reg['raw_yield_model']['mae_t_ha']:.3f} t/ha")
    c3.metric("Normalized crop rank top-1", f"{relative['raw_yield_model_relative_top1']:.0%}")
    c4.metric("District-year-season groups", relative["groups"])
    st.markdown("**Final temporal holdout (2012–2014)**")
    st.write(f"Raw-yield ExtraTrees MAE: {reg['raw_yield_model']['mae_t_ha']:.3f} t/ha; previous-three-year baseline MAE: {reg['previous_3_year_crop_yield_baseline']['mae_t_ha']:.3f} t/ha. Raw-yield top-1: {rank_metrics['top1_match_to_best_observed_crop']:.0%}; previous-yield baseline top-1: {rank_metrics['previous_yield_top1_baseline']:.0%}.")
    st.write(f"Normalized suitability top-1: {relative['raw_yield_model_relative_top1']:.0%}; prior-history baseline: {relative['previous_yield_history_relative_top1']:.0%}. There are only {relative['groups']} held-out groups, so these ranking rates are coarse and can move substantially with one or two cases.")
    if cv_path.exists():
        st.markdown("**Rolling validation before the final holdout**")
        cv = pd.read_csv(cv_path)
        st.dataframe(cv.round(3), hide_index=True, width="stretch")
        st.caption("Four expanding-year folds (validation years 2008–2011); the final 2012–2014 holdout was not used for model comparison. The previous-yield baseline has similar yield error and stronger average top-1 ranking in these folds. The ExtraTrees model remains a useful ML comparator, but this evidence does not support claiming it is a reliably superior crop ranker.")
    with st.expander("Data sources and geospatial use"):
        st.write(f"{len(df):,} district × crop × season × year observations, {df.year.min()}–{df.year.max()}, {df.crop.nunique()} crops, and {df.district.nunique()} districts.")
        st.write("The model uses district coordinates, NASA POWER gridded weather/wetness at representative district points, and Landsat Collection 2 NDVI/EVI/NDMI summaries clipped to district boundaries. Input features for each target year are lagged; the outcome for that year is withheld until after prediction in the historical test tab.")
        st.dataframe(df.head(12), hide_index=True, width="stretch")
        importance_path = ROOT / "reports/model_feature_importance.csv"
        if importance_path.exists():
            st.markdown("**Top model features (global importance; association, not causation)**")
            st.dataframe(pd.read_csv(importance_path).head(12), hide_index=True, width="stretch")
    with st.expander("Study area map"):
        points = df[["district", "latitude", "longitude"]].drop_duplicates().rename(columns={"latitude": "lat", "longitude": "lon"})
        st.map(points[["lat", "lon"]], zoom=6)
        st.caption("Points show NASA POWER query locations. District polygons are saved in data/interim/study_area.geojson.")

st.divider()
st.caption("Interpretation: this pilot estimates district-level historical yields for crops with recorded outcomes. It is a research decision-support prototype, not a proven best-crop guarantee for every farm. Unplanted crop outcomes are unknown.")

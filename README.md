# Karnataka crop suitability MVP

A small, reproducible geospatial ML project for **Hassan, Mysore, and Tumkur districts**. It estimates historical crop yield (tonnes per hectare) from prior crop yields, prior-season Landsat vegetation/wetness indices, NASA POWER weather/soil-moisture summaries, crop identity, and district location. It ranks crops by predicted yield relative to each crop-season's own training median, and also shows raw tonnes/hectare estimates.

This is a district-level research demonstrator. It does not prove which crop will be best on a particular farm or prove the yield of crops that were not planted. See [the method and data notes](docs/METHOD_AND_DATA.md) before presenting the results.

## Run the demo

Open PowerShell in `C:\ML` and run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\dashboard.py
```

The browser dashboard has three views: a held-out historical test that compares predictions with actual recorded yields only after prediction; a manual what-if form for five model inputs; and model/data evidence with evaluation scores and source context. The what-if form keeps other features at their latest historical values, so it is a scenario tool rather than a live forecast.

## What the model learned

- **Target:** observed crop yield = reported production (tonnes) ÷ reported area (hectares).
- **Inputs:** crop, season, district, location, previous seasonal climate and NASA POWER soil-moisture values, previous-season Landsat NDVI/EVI/NDMI, and yield history from earlier years for the same crop/district/season.
- **Models:** 500-tree ExtraTrees regressors: one estimates raw yield, the other learns yield relative to each crop-season's median in the training years. The dashboard ranks raw yield estimates divided by each crop-season training median. The direct relative-index model is retained as an experiment because its holdout results are weaker.
- **Evaluation:** four expanding-year validation folds (2008–2011) compare ExtraTrees, RandomForest, HistGradientBoosting, and a previous-yield baseline. Final scores use a separate 2012–2014 temporal holdout. Regression scores are compared with the previous-three-year crop-yield baseline and a training-median baseline. Ranking checks compare only crops with observed yields in each group; they cannot measure an unobserved crop outcome.
- **Leakage control:** same-year yield, production, and area are never predictors. Environmental predictors use only earlier seasonal observations.

Current temporal holdout (2012–2014): raw-yield MAE is **0.253 t/ha** versus **0.266** for the previous-yield baseline, with R² **0.883**. Raw-yield top-3 contained the best recorded crop in **27/27** groups, but raw-yield top-1 was **63%** versus **78%** for the simple history baseline. Rolling validation also does not show a reliable ranking advantage for ExtraTrees. This is useful project evidence, but it does not establish a dependable best-crop recommendation; see the reports for scope and caveats.

## Project layout

| Path | Contents |
|---|---|
| `data/raw/` | Downloaded source crop table, district boundaries, NASA POWER weather/moisture, and Landsat scene summaries |
| `data/interim/` | Three selected district polygons |
| `data/processed/` | Joined model dataset and dataset manifest |
| `scripts/` | Source acquisition, geospatial extraction, feature preparation, training, and evaluation scripts |
| `models/` | Trained model and feature metadata |
| `reports/` | Data audits, source/access notes, holdout predictions, and evaluation metrics |
| `app/` | Streamlit demo |

## Rebuild the project data and model

The source downloads and Landsat feature extraction need an internet connection. From PowerShell in this folder:

```powershell
.\scripts\rebuild_project.ps1
```

The equivalent individual steps are:

```powershell
.\.venv\Scripts\python.exe scripts\download_public_sources.py
.\.venv\Scripts\python.exe scripts\03_prepare_study_area.py
.\.venv\Scripts\python.exe scripts\04_download_nasa_power.py
.\.venv\Scripts\python.exe scripts\05_extract_landsat_parallel.py
.\.venv\Scripts\python.exe scripts\07_build_model_dataset.py
.\.venv\Scripts\python.exe scripts\09_compare_models.py
.\.venv\Scripts\python.exe scripts\08_train_and_evaluate.py
```

`06_download_soilgrids.py` is an optional topsoil texture/chemistry lookup. The SoilGrids service timed out during the initial collection attempt, so its values are **not** assumed by the current model. NASA POWER's `GWETTOP` and `GWETROOT` soil-wetness estimates are included. The scripts retain source metadata and use public endpoints without EarthExplorer or Bhuvan credentials.

## Install in a fresh Python environment

Use Python 3.12, then:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then rebuild the dataset/model or run the included model using the instructions above. Raw and processed data are kept in this project folder so the source trail is visible.

## Useful files

- [Beginner run and presentation guide](docs/BEGINNER_GUIDE.md)
- [Method, dataset provenance, and limitations](docs/METHOD_AND_DATA.md)
- [Measured evaluation summary](reports/evaluation_summary.md)
- [Machine-readable evaluation metrics](reports/evaluation_metrics.json)
- [Prepared model dataset](data/processed/crop_yield_model_dataset.csv)
- [Raw dataset coverage audit](reports/crop_yield_data_profile.txt)
- [Candidate yield audit](reports/candidate_yield_audit.txt)

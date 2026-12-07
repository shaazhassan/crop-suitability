# Method, data provenance, and limitations

## Project question

For three neighboring Karnataka districts, rank commonly recorded crops by expected historical yield for each crop season. Yield is a measurable target in the available records. It is a useful MVP target for a crop-suitability ranking, but it is not a direct measurement of soil-specific suitability or a controlled trial of crops that farmers did not plant.

## Study area choice

The study area is **Hassan, Mysore, and Tumkur**. A coverage audit of the public crop-production table found around 800–900 crop/season/year records per district across 1997–2014 (18 years). The full national table includes later years, but these selected districts have no records after 2014 in this source copy. The districts have boundaries in the 2021 India ADM2 release. The boundary polygons are retained in `data/interim/study_area.geojson`; representative points and geodesic district areas are in `data/processed/district_locations.csv`.

## Source data

| Data | Source and fields used | How it enters the project |
|---|---|---|
| Crop outcome | [data.gov.in resource: district-wise, season-wise crop production from 1997](https://www.data.gov.in/resource/district-wise-season-wise-crop-production-statistics-1997), Ministry of Agriculture and Farmers Welfare / Directorate of Economics and Statistics. Downloaded from a [public GitHub mirror](https://github.com/madanreddy123/r-studio-research-thesis) because the official landing page did not provide a direct file endpoint to the script. Fields: district, year, season, crop, area, production. | Target = production tonnes ÷ area hectares. A local copy of the CSV and the exact download URL are in `data/raw/`. This mirror is not independently byte-compared with a direct official download. |
| District boundaries | [geoBoundaries India ADM2](https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/) (boundary metadata identifies a 2021 district release; source references LGDirectory). | Clip the study area, calculate representative points/area, and obtain zonal Landsat summaries. License metadata is saved beside the raw GeoJSON. |
| Weather and soil wetness | [NASA POWER monthly point API](https://power.larc.nasa.gov/docs/services/api/temporal/monthly/). Monthly T2M, max/min temperature, RH2M, PRECTOTCORR, GWETTOP, GWETROOT at the representative point of each district. | For each crop row, use matching-season values from the preceding one to three years. These are gridded/modelled estimates, not local station readings. |
| Satellite imagery | USGS Landsat Collection 2 Level-2 surface reflectance served from the public [Microsoft Planetary Computer STAC catalog](https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2). Public COG reads use temporary Planetary Computer SAS links. Scene IDs and dates are in `data/raw/landsat_district_season_indices.csv`. | The extraction prefers scenes whose footprint intersects most of the district, using whole-scene cloud as a tie-breaker. Per-pixel QA then masks fill, dilated cloud, cirrus, cloud, cloud shadow, and snow bits. Landsat SR bands are scaled with factor 0.0000275 and offset -0.2. NDVI, EVI, and NDMI medians are computed within district polygons using a 300 m sampling overview. Both geometric and clear-pixel district coverage percentages are retained; incomplete scenes are identified rather than presented as full coverage. The model uses only earlier seasons' index summaries and coverage values. |
| Soil texture/chemistry (optional) | [ISRIC SoilGrids v2 property query](https://rest.isric.org/soilgrids/v2.0/properties/query). | A lookup script is included, but the API timed out during the initial run. SoilGrids texture/chemistry was therefore not silently inserted. The MVP's available soil-moisture variables are the NASA POWER estimates above. |

`data/raw/source_manifest.json` records source file sizes and SHA-256 hashes for the crop table and boundary download. Provider metadata and request settings are saved in `data/raw/*metadata.json`.

The teacher's EarthExplorer and Bhuvan suggestions were useful alternatives. This MVP uses the same Landsat Collection 2 Level-2 archive through Planetary Computer's public STAC and temporary access links, so the data rebuild does not depend on a user account or a manual tile download. AWiFS/LISS-III were not needed for this focused pilot.

## Preparation steps

1. Trim source fields and keep Karnataka plus the three selected districts and Kharif/Rabi/Summer records. Remove invalid/zero area, invalid production, aggregate labels beginning with “Other,” and ratios outside 0.02–25 t/ha.
2. Sum area and production for duplicate district-year-season-crop keys; compute yield after aggregation.
3. Keep crop/season combinations represented in all three districts over at least 15 years, with at least 30 recorded rows. The specific retained combinations are listed in `data/processed/dataset_manifest.json`.
4. Create seasonal weather summaries: Kharif June–November, Rabi November of the preceding year through March, and Summer February–May. These month windows are an approximation of the official crop-year season labels.
5. Extract district-level Landsat vegetation/wetness summaries for each season. The public STAC catalog searches a bounding box for scene discovery; actual pixel summaries are clipped to the district polygon. The reduced sampling grid is used for district-scale summaries, not field-scale maps.
6. For crop-year *t*, join only previous-season climate/satellite observations and previous yields. Same-year production, area, and yield are excluded from model inputs.

The final row-level table is `data/processed/crop_yield_model_dataset.csv`. It is one observed district × year × season × crop outcome per row, not one pixel or farm plot per row.

## Model and evaluation

The MVP fits two 500-tree ExtraTrees regressors with one-hot encoded district, crop, and season categories. One predicts tonnes per hectare. The other is trained directly on the yield index (observed yield divided by that crop-season's median yield in the training years), but is retained only as an experiment because its holdout performance is weaker. The dashboard ranks raw-yield predictions divided by the crop-season median calculated from training years; 100% means the training historical median. This puts each crop on a relative scale while preserving the interpretable raw tonnes/hectare estimate. Feature importance for the deployed raw-yield model is saved to `reports/model_feature_importance.csv`.

Before the final holdout, `scripts/09_compare_models.py` compares ExtraTrees, RandomForest, HistGradientBoosting, and the previous-yield baseline on expanding validation folds (train through 2007, validate 2008; then extend training one year at a time through 2010 and validate 2011). The final three outcome years, 2012–2014, remain separate. The report includes MAE, RMSE, and R² against training-median and previous-three-year same-crop yield baselines, plus crop-normalized ranking checks among crops recorded in each held-out district/year/season group. The manual what-if form overrides five features in this fitted model: previous-season NASA POWER rainfall, mean temperature, top-layer wetness, and Landsat NDVI/NDMI. Other feature values stay prefilled from the latest available historical row.

See `reports/evaluation_summary.md` and `reports/evaluation_metrics.json` for the measured numbers produced by the current run. Do not quote any metric before checking those files.

## What the scores mean

- Yield error asks how close the model is to an observed crop-yield record in held-out years.
- The ranking score compares only the observed crops for a district, year, and season. It does not reveal what an unplanted crop would have yielded.
- In the current run, raw-yield MAE is 0.253 t/ha versus 0.266 for the previous-three-year baseline (R² 0.883). Raw-yield top-3 contained the best recorded crop in 27/27 groups, but raw top-1 was 63% versus 78% for the simple history baseline. For normalized relative ranking, raw model top-1 and the history baseline were both 37%; the direct relative-index model was 30%. On 2008–2011 rolling validation, ExtraTrees mean yield MAE was 0.198 t/ha and mean normalized top-1 was 44%, versus 0.198 t/ha and 53% for the history baseline. Thus this small study does not show a reliable ML ranking advantage; report that honestly.
- This is three-district historical validation, not an independent multi-state trial. One crop/year record aggregates a district and may hide differences in irrigation, seed, management, and soil within it.
- NASA POWER and the Landsat summaries represent district-level context, not the farmer's actual field. The model is useful to demonstrate an explainable geospatial-ML workflow, not for unaided planting decisions.
- The dashboard's reasons summarize which previous data and yield history the model used. Feature importance is global association in the fitted model, not a causal explanation that a specific rainfall or NDVI value caused a crop to be best.

For a presentation, say: “We predict district-level crop yields from historical yields and previous-season public satellite and climate features. Since yield mass scales differ by crop, we rank by each crop's predicted yield relative to its own historical crop-season median, while also showing tonnes per hectare. We tested on later years and report exact error and ranking metrics. This evaluates recorded yields and does not prove counterfactual best-crop suitability for every farm.”

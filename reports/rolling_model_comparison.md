# Rolling-year model comparison

The 2012–2014 final temporal holdout is excluded. Each fold trains on all available earlier years and validates on one later year.

| Model | Folds | Rows | Mean yield MAE (t/ha) | Mean normalized top-1 | Groups |
|---|---:|---:|---:|---:|---:|
| Previous-yield baseline | 4 | 313 | 0.198 | 52.8% | 36 |
| ExtraTrees | 4 | 315 | 0.198 | 44.4% | 36 |
| RandomForest | 4 | 315 | 0.207 | 47.2% | 36 |
| HistGradientBoosting | 4 | 315 | 0.223 | 52.8% | 36 |

Top-1 is measured only among crops with observed target yields in a district-season validation group; this is not counterfactual suitability for unplanted crops.
The folds contain few groups and do not demonstrate broad geographic transfer. Treat close scores as effectively inconclusive.

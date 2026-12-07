# Temporal holdout evaluation

Training years: 1998–2011; test years: 2012–2014.

## Yield regression (tonnes/hectare)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Raw-yield ExtraTrees | 0.253 | 0.377 | 0.883 |
| Prior 3-year crop yield | 0.266 | 0.395 | 0.872 |
| Training median | 0.860 | 1.218 | -0.221 |

## Suitability ranking check

Top-1 match: 63.0% across 27 district-year-season groups.
Top-3 contains the best recorded crop: 100.0%.
Prior-yield baseline top-1: 77.8%.

Relative top-1: direct index model 29.6%, raw-yield model 37.0%, prior-yield history 37.0%.
Relative top-3: direct index model 63.0%, raw-yield model 66.7%, prior-yield history 66.7%.
Direct relative-index model MAE: 0.291; constant 100% baseline MAE: 0.290.
Relative-yield ranking divides each crop’s predicted yield by the crop-season median in training data, so crops are compared with their own historic yield scale.

These rankings compare only crops that have an observed yield record in each test group. They do not prove performance for a crop that was not planted.

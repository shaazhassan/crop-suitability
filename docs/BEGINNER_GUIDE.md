# Beginner guide: running and presenting the project

## 1. What this project does

For a selected district and season, the program estimates crop yields and ranks crops by the predicted yield relative to each crop-season's own training median. It learns from crop yields reported in the past, while also looking at district location and environmental information from earlier seasons. The result is a **historical crop ranking for a district**. It is not a promise that the top crop is best for every field.

## 2. Open the project

1. Open File Explorer and go to `C:\ML`.
2. Click the address bar, type `powershell`, and press Enter. PowerShell opens in the project folder.
3. Start the demo by running:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app\dashboard.py
   ```

4. Streamlit prints a local webpage address. Open it if the browser does not open automatically.
5. Open **Historical test** to choose a held-out year (2012–2014), district, and season. The app predicts first, then shows actual yields for crops recorded in that group. Open **Manual what-if** to enter prior-season rainfall, temperature, wetness, NDVI, and NDMI; other inputs remain historical prefilled values. **Model and data** contains validation, sources, and limitations.
6. To stop the local webpage, return to PowerShell and press `Ctrl+C`.

## 3. Where the dataset is

The ready-to-use joined ML table is:

`C:\ML\data\processed\crop_yield_model_dataset.csv`

It is a CSV, so you can open it in Excel. Each row is one observed district, crop year, season, and crop. The main columns are:

- `district`, `year`, `season`, `crop`: which recorded crop outcome the row describes.
- `yield_t_ha`: the target the model learns, calculated as reported production divided by reported area.
- `clim_*`: previous-season temperature, humidity, rainfall, and NASA POWER surface/root-zone wetness.
- `sat_*`: previous-season Landsat NDVI, EVI, NDMI, and how much of the district the selected image covered.
- `history_*`: earlier yields for the same district, crop, and season.
- `latitude`, `longitude`, `district_area_km2`: spatial context from the selected district boundaries.

Raw input files stay in `C:\ML\data\raw`. The joined file and its record count/crop coverage are described in `data\processed\dataset_manifest.json`.

## 4. Where to see the performance

Open `C:\ML\reports\evaluation_summary.md`, `C:\ML\reports\rolling_model_comparison.md`, or the JSON/CSV reports beside them. Model comparison uses expanding-year folds from 2008 to 2011. The final model trains through 2011 and is evaluated on the separate 2012–2014 holdout. Explain these values as performance on later historical records from these three districts. The ranking score compares only crops with reported yields in that held-out group; it cannot tell us what an unplanted crop would have yielded. Current evidence does not show that ExtraTrees is a better crop ranker than the simple prior-yield baseline.

## 5. How to answer “Where did your dataset come from?”

You can say:

> “Crop production and area came from the Ministry of Agriculture and Farmers Welfare / Directorate of Economics and Statistics district-wise season-wise crop production resource on data.gov.in. We used a public mirror of its downloadable CSV and retained the URL, source note, and file hash. District boundaries came from geoBoundaries. We added monthly NASA POWER weather and soil-wetness estimates at district representative points, and Landsat Collection 2 Level-2 surface-reflectance summaries from the public Microsoft Planetary Computer catalog. Each data source and its role are documented in the project.”

If asked about limitations, add:

> “The yield records summarize districts, not individual farms. The climate values are gridded estimates, Landsat summaries can have incomplete clear coverage which we report, and our test checks later district records. We have not proven a counterfactual best crop for every farm.”

## 6. How the satellite measurements become features

The code finds a Landsat image for each district and season window, reads the red, blue, near-infrared, and short-wave-infrared reflectance plus the QA_PIXEL quality band, masks cloud/shadow/snow/fill pixels, and clips the result to a district boundary. It calculates:

- **NDVI:** `(NIR - Red) / (NIR + Red)` — a vegetation greenness indicator.
- **EVI:** a vegetation index that also uses blue reflectance to reduce some background/atmosphere effects.
- **NDMI:** `(NIR - SWIR) / (NIR + SWIR)` — a vegetation/land moisture-related indicator.

The extracted district values and scene ID/date are in `data\raw\landsat_district_season_indices.csv`. The ML table shifts these values back so a crop-year prediction only uses preceding seasons.

## 7. Recreate the data and model

From PowerShell in `C:\ML`, run:

```powershell
.\scripts\rebuild_project.ps1
```

This downloads the public inputs, prepares the three boundaries, downloads NASA POWER history, extracts Landsat indices, joins the model dataset, trains the model, and refreshes the evaluation report. It needs internet access. The SoilGrids topsoil lookup is optional and is not part of the default rebuild because that service timed out during the initial collection.

## 8. What to say about suitability

The model predicts yield for crop/district/season combinations and ranks each predicted yield relative to that crop-season's training median. A value above 100% means the estimate is above that crop's historical median. This is a **ranking signal** for suitability, not a guaranteed agronomic optimum. A next version should add field-level soil tests, irrigation, crop costs/prices, sowing dates, and multi-year plot observations.

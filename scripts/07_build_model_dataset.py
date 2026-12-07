"""Join crop outcomes with only pre-plant/lagged geospatial predictors."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
YIELD=ROOT/'data/raw/district_crop_production_1997.csv'
WEATHER=ROOT/'data/raw/nasa_power_monthly.csv'
SAT=ROOT/'data/raw/landsat_district_season_indices.csv'
SOIL=ROOT/'data/raw/soilgrids_topsoil_points.csv'
LOC=ROOT/'data/processed/district_locations.csv'
OUT=ROOT/'data/processed/crop_yield_model_dataset.csv'
META=ROOT/'data/processed/dataset_manifest.json'
DISTRICTS=['Hassan','Mysore','Tumkur']

def seasonal_climate(monthly: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    vars=['t2m','t2m_max','t2m_min','rh2m','prectotcorr','gwettop','gwetroot']
    for (district,year),g in monthly.groupby(['district','year']):
        for season,months in [('Kharif',[6,7,8,9,10,11]),('Rabi',[1,2,3]),('Summer',[2,3,4,5])]:
            if season=='Rabi':
                prev=monthly[(monthly.district==district)&(monthly.year==year-1)&monthly.month.isin([11,12])]
                take=pd.concat([prev,g[g.month.isin(months)]],ignore_index=True)
            else: take=g[g.month.isin(months)]
            if take.empty: continue
            row={'district':district,'year':int(year),'season':season}
            for v in vars: row[v]=pd.to_numeric(take[v],errors='coerce').mean()
            rows.append(row)
    return pd.DataFrame(rows)

def lagged_climate(clim: pd.DataFrame, district: str, year: int, season: str) -> dict:
    hist=clim[(clim.district==district)&(clim.season==season)&(clim.year.between(year-3,year-1))].sort_values('year')
    out={}
    for col in ['t2m','t2m_max','t2m_min','rh2m','prectotcorr','gwettop','gwetroot']:
        out[f'clim_{col}_past3_mean']=float(hist[col].mean()) if hist[col].notna().any() else np.nan
        prior=hist[hist.year==year-1][col]
        out[f'clim_{col}_prev1']=float(prior.iloc[0]) if len(prior) and pd.notna(prior.iloc[0]) else np.nan
    out['clim_years_available']=int(hist.year.nunique())
    return out

def lagged_satellite(sat: pd.DataFrame, district: str, year: int, season: str) -> dict:
    hist=sat[(sat.district==district)&(sat.season==season)&(sat.year.between(year-3,year-1))].sort_values('year')
    out={}
    for col in ['ndvi','evi','ndmi','scene_area_coverage_pct','clear_area_coverage_pct']:
        out[f'sat_{col}_past3_mean']=float(hist[col].mean()) if col in hist and len(hist) and hist[col].notna().any() else np.nan
        prior=hist[hist.year==year-1][col]
        out[f'sat_{col}_prev1']=float(prior.iloc[0]) if len(prior) and pd.notna(prior.iloc[0]) else np.nan
    out['sat_years_available']=int(hist.year.nunique())
    return out

def main():
    yields=pd.read_csv(YIELD,encoding='utf-8-sig')
    for c in ['State_Name','District_Name','Season','Crop']: yields[c]=yields[c].astype('string').str.strip()
    yields['District_Name']=yields.District_Name.str.title()
    yields['Area']=pd.to_numeric(yields.Area,errors='coerce')
    yields['Production']=pd.to_numeric(yields.Production,errors='coerce')
    yields=yields[(yields.State_Name=='Karnataka')&yields.District_Name.isin(DISTRICTS)&yields.Season.isin(['Kharif','Rabi','Summer'])].copy()
    yields=yields[~yields.Crop.str.casefold().str.startswith('other')]
    yields=yields[(yields.Area>0)&(yields.Production>=0)]
    yields['yield_t_ha']=yields.Production/yields.Area
    # Remove impossible outliers before the ratio enters the learning target.
    yields=yields[yields.yield_t_ha.between(0.02,25)]
    yields=yields.groupby(['District_Name','Crop_Year','Season','Crop'],as_index=False).agg(area_ha=('Area','sum'),production_t=('Production','sum'))
    yields['yield_t_ha']=yields.production_t/yields.area_ha
    # Retain crops with broad historical support, so ranked candidates are not single-year curiosities.
    support=yields.groupby(['Season','Crop']).agg(n=('yield_t_ha','size'),years=('Crop_Year','nunique'),districts=('District_Name','nunique'))
    eligible=support[(support.n>=30)&(support.years>=15)&(support.districts==3)].index
    yields=yields.set_index(['Season','Crop']).loc[lambda x:x.index.isin(eligible)].reset_index()
    monthly=pd.read_csv(WEATHER)
    clim=seasonal_climate(monthly)
    sat=pd.read_csv(SAT) if SAT.exists() else pd.DataFrame(columns=['district','year','season','ndvi','evi','ndmi'])
    loc=pd.read_csv(LOC)
    loc['district']=loc.district.str.title()
    out=[]
    for r in yields.itertuples(index=False):
        d=r.District_Name; y=int(r.Crop_Year); s=r.Season
        if y<1998: continue # no complete prior calendar-year predictor coverage
        record={'district':d,'year':y,'season':s,'crop':r.Crop,'yield_t_ha':r.yield_t_ha,
          'area_ha':r.area_ha,'production_t':r.production_t}
        lr=loc[loc.district==d].iloc[0]
        record.update({'latitude':lr.latitude,'longitude':lr.longitude,'district_area_km2':lr.area_km2})
        record.update(lagged_climate(clim,d,y,s))
        record.update(lagged_satellite(sat,d,y,s))
        prior=yields[(yields.District_Name==d)&(yields.Crop==r.Crop)&(yields.Season==s)&(yields.Crop_Year.between(y-3,y-1))].sort_values('Crop_Year')
        record['history_yield_mean_3y']=float(prior.yield_t_ha.mean()) if len(prior) else np.nan
        record['history_yield_prev1']=float(prior.loc[prior.Crop_Year==y-1,'yield_t_ha'].iloc[0]) if (prior.Crop_Year==y-1).any() else np.nan
        record['history_years_available']=len(prior)
        out.append(record)
    frame=pd.DataFrame(out)
    if SOIL.exists():
        soil=pd.read_csv(SOIL)
        soil['district']=soil.district.str.title()
        frame=frame.merge(soil.drop(columns=['longitude','latitude','depth'],errors='ignore'),on='district',how='left')
    frame=frame.sort_values(['year','season','district','crop']).reset_index(drop=True)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(OUT,index=False)
    summary={'rows':len(frame),'districts':sorted(frame.district.unique().tolist()),'years':[int(frame.year.min()),int(frame.year.max())],
      'seasons':sorted(frame.season.unique().tolist()),'crop_support':frame.groupby(['season','crop']).size().rename('rows').reset_index().to_dict('records'),
      'dataset_columns':list(frame.columns),
      'model_inputs':[c for c in frame.columns if c not in ['yield_t_ha','area_ha','production_t','year']],
      'dataset_file':str(OUT.relative_to(ROOT)),'dataset_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),
      'input_files':[str(YIELD.relative_to(ROOT)),str(WEATHER.relative_to(ROOT)),str(SAT.relative_to(ROOT)),str(LOC.relative_to(ROOT))],
      'weather_monthly_records':int(len(monthly)),
      'satellite_observations':int(len(sat)),'satellite_clear_coverage_pct_mean':float(sat.clear_area_coverage_pct.mean()) if 'clear_area_coverage_pct' in sat and len(sat) else None,
      'target':'production_t / area_ha (tonnes per hectare); crop yield is an observed historical outcome, not a proven counterfactual suitability label.',
      'leakage_controls':'Weather and Landsat features are trailing seasonal values from years t-1 through t-3. Crop yield history is computed only from records before year t. Same-year area, production, and yield are excluded from predictors.'}
    META.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(f'Wrote {len(frame)} rows, years {frame.year.min()}–{frame.year.max()}, {frame.crop.nunique()} crops to {OUT}')
    print(frame.groupby(['season','crop']).size().to_string())
if __name__=='__main__': main()

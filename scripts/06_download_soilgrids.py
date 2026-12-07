"""Fetch SoilGrids v2 topsoil point estimates for the district representative points."""
import csv,json,time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
locs=list(csv.DictReader((ROOT/'data/processed/district_locations.csv').open(encoding='utf-8')))
API='https://rest.isric.org/soilgrids/v2.0/properties/query'
props=['clay','sand','soc','phh2o','nitrogen']
rows=[]; meta=[]
for loc in locs:
 p={'lon':loc['longitude'],'lat':loc['latitude'],'property':props,'depth':'0-5cm','value':'mean'}
 r=requests.get(API,params=p,timeout=90); r.raise_for_status(); obj=r.json()
 rec={'district':loc['district'],'longitude':loc['longitude'],'latitude':loc['latitude'],'depth':'0-5cm'}
 for layer in obj['properties']['layers']:
  name=layer['name']; depth=layer['depths'][0]; raw=depth['values'].get('mean'); factor=layer['unit_measure'].get('d_factor') or 1
  rec[name+'_mean']=None if raw is None or raw<0 else raw/factor
  rec[name+'_target_unit']=layer['unit_measure'].get('target_units')
 rows.append(rec); meta.append({'district':loc['district'],'request_url':r.url,'response':obj})
 print(loc['district'],{k:v for k,v in rec.items() if k.endswith('_mean')})
 time.sleep(.5)
with (ROOT/'data/raw/soilgrids_topsoil_points.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(ROOT/'data/raw/soilgrids_source_metadata.json').write_text(json.dumps({'provider':'ISRIC SoilGrids v2.0','endpoint':API,'properties':props,'depth':'0-5cm','statistic':'mean','rows':meta,'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2),encoding='utf-8')
print('Wrote soilgrids_topsoil_points.csv')

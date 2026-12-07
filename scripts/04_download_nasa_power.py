"""Download public monthly NASA POWER climate and soil-moisture point data."""
from __future__ import annotations
import csv, json, time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
LOC=ROOT/'data/processed/district_locations.csv'
OUT=ROOT/'data/raw/nasa_power_monthly.csv'
META=ROOT/'data/raw/nasa_power_metadata.json'
PARAMS='T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,GWETTOP,GWETROOT'
API='https://power.larc.nasa.gov/api/temporal/monthly/point'
def main():
    locations=list(csv.DictReader(LOC.open(encoding='utf-8')))
    rows=[]
    for loc in locations:
        params={'parameters':PARAMS,'community':'AG','longitude':loc['longitude'],'latitude':loc['latitude'],'start':'1997','end':'2015','format':'JSON'}
        r=requests.get(API,params=params,timeout=120); r.raise_for_status(); obj=r.json()
        props=obj['properties']; param=props['parameter']
        keys=sorted(set.intersection(*(set(v) for v in param.values())))
        for ym in keys:
            month=int(ym[4:6])
            if month<1 or month>12: continue # discard POWER's annual aggregate key (month 13)
            rec={'district':loc['district'],'year':int(ym[:4]),'month':month}
            for p in PARAMS.split(','):
                value=param[p].get(ym)
                rec[p.lower()]=None if value is None or value < -900 else value
            rows.append(rec)
        monthly_count=sum(1 for k in keys if 1<=int(k[4:6])<=12)
        print(f"{loc['district']}: saved {monthly_count} actual month records (annual aggregate excluded)")
        time.sleep(.3)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    fields=['district','year','month']+[p.lower() for p in PARAMS.split(',')]
    with OUT.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    META.write_text(json.dumps({'provider':'NASA POWER','endpoint':API,'request_parameters':PARAMS,'community':'AG','period':'1997-2015','locations':locations,'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'notes':'Monthly point estimates at district representative points. POWER grid products are modeled/reanalysis-based and are not station measurements.'},indent=2),encoding='utf-8')
    print(f'Wrote {len(rows)} rows to {OUT}')
if __name__=='__main__': main()

"""Build district-season Landsat surface-reflectance indices from public COG scenes.

One scene with the broadest usable district footprint is selected per district/season/year,
using cloud cover as a tie-breaker. QA_PIXEL masks clouds,
cloud shadows, cirrus, snow and fill. Crop rows must use previous-year indices.
"""
from __future__ import annotations
import csv, json, time, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import requests
import rasterio
from affine import Affine
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import transform as window_transform
from rasterio.enums import Resampling
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping
from pyproj import Geod
ROOT=Path(__file__).resolve().parents[1]
STAC='https://planetarycomputer.microsoft.com/api/stac/v1/search'
TOKEN_API='https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2'
GEO=ROOT/'data/interim/study_area.geojson'
OUT=Path(os.environ.get('CROP_OUTPUT',str(ROOT/'data/raw/landsat_district_season_indices.csv')))
REPORT=Path(os.environ.get('CROP_REPORT',str(ROOT/'reports/landsat_extraction.log')))

# Public catalog items need a short-lived SAS query token for COG reads.
def get_items(session, geom, start, end):
    # Bounding-box search avoids sending complex ADM2 geometry to STAC; actual pixel
    # clipping below still uses the original district polygon.
    payload={'collections':['landsat-c2-l2'],'bbox':list(shape(geom).bounds),
      'datetime':f'{start}T00:00:00Z/{end}T23:59:59Z','limit':100,
      'query':{'eo:cloud_cover':{'lt':90}}}
    r=session.post(STAC,json=payload,timeout=90); r.raise_for_status()
    return r.json().get('features',[])

def season_dates(year, season):
    if season=='Kharif': return f'{year}-06-01',f'{year}-11-30'
    if season=='Rabi': return f'{year-1}-11-01',f'{year}-03-31'
    return f'{year}-02-01',f'{year}-05-31'

def signed(href, token):
    return href + ('&' if '?' in href else '?') + token

def pixel_stats(item, polygon, token):
    assets=item['assets']; props=item['properties']
    # Surface reflectance scaling in Landsat Collection 2 Level-2.
    bandkeys=['red','nir08','swir16','blue','qa_pixel']
    urls={k:signed(assets[k]['href'],token) for k in bandkeys if k in assets}
    if len(urls)!=len(bandkeys): raise RuntimeError('scene lacks required SR/QA bands')
    arrays=[]; masks=[]; transformed=None
    for key in bandkeys:
        with rasterio.open(urls[key]) as src:
            if transformed is None:
                transformed=transform_geom('EPSG:4326',src.crs,mapping(polygon),precision=6)
            win=geometry_window(src,[transformed])
            # 300 m zonal summaries are adequate for district-wide indicators and
            # use COG overviews instead of reading tens of millions of 30 m pixels.
            oh=max(1,round(win.height/10)); ow=max(1,round(win.width/10))
            resampling=Resampling.nearest if key=='qa_pixel' else Resampling.average
            arr=src.read(1,window=win,out_shape=(oh,ow),resampling=resampling,masked=True)
            arrays.append(np.ma.asarray(arr))
            scaled_transform=window_transform(win,src.transform)*Affine.scale(win.width/ow,win.height/oh)
            masks.append(geometry_mask([transformed],out_shape=(oh,ow),transform=scaled_transform,invert=True))
    red,nir,swir,blue,qa=arrays
    valid=masks[0] & masks[1] & masks[2] & masks[3]
    valid &= (~np.ma.getmaskarray(red)) & (~np.ma.getmaskarray(nir)) & (~np.ma.getmaskarray(swir)) & (~np.ma.getmaskarray(blue))
    qa=np.asarray(qa.filled(0),dtype=np.uint16)
    badbits=(1<<0)|(1<<1)|(1<<2)|(1<<3)|(1<<4)|(1<<5)
    valid &= (qa & badbits)==0
    # Ignore fill/invalid SR values before affine transformation.
    for a in (red,nir,swir,blue): valid &= (a.data>0)&(a.data<65535)
    count=int(valid.sum())
    inside=int(masks[0].sum())
    area_m2,_=Geod(ellps='WGS84').geometry_area_perimeter(polygon)
    expected=max(1,abs(area_m2)/(300*300))
    clear_pct=100*count/expected
    if count<20 or clear_pct<20: raise RuntimeError(f'only {count} clear pixels ({clear_pct:.1f}% estimated district coverage) after QA mask')
    def sr(a): return a.data.astype('float32')*0.0000275-0.2
    r,n,s,b=sr(red),sr(nir),sr(swir),sr(blue)
    ndvi=(n-r)/(n+r+1e-6)
    ndmi=(n-s)/(n+s+1e-6)
    evi=2.5*(n-r)/(n+6*r-7.5*b+1+1e-6)
    def med(x):
        z=x[valid & np.isfinite(x)]
        return float(np.median(z)) if z.size else None
    return {'ndvi':med(ndvi),'evi':med(evi),'ndmi':med(ndmi),'valid_pixels':count,
      'scene_area_coverage_pct':min(100,100*inside/expected),'clear_area_coverage_pct':min(100,clear_pct)}

def scene_coverage(item, polygon):
    footprint=shape(item['geometry'])
    intersection=polygon.intersection(footprint)
    if intersection.is_empty: return 0.0
    geod=Geod(ellps='WGS84')
    whole,_=geod.geometry_area_perimeter(polygon)
    covered,_=geod.geometry_area_perimeter(intersection)
    return min(1.0,abs(covered)/max(abs(whole),1))

def main():
    features=json.loads(GEO.read_text(encoding='utf-8'))['features']
    districts=[(f['properties']['district'],shape(f['geometry'])) for f in features]
    sess=requests.Session(); sess.headers.update({'User-Agent':'crop-suitability-mvp/1.0'})
    token_resp=sess.get(TOKEN_API,timeout=45); token_resp.raise_for_status()
    token=token_resp.json()['token']
    rows=[]; lines=[]
    # A short override is useful for resumable trials; the full range is 1996–2014.
    years=range(1997,2014)
    if os.environ.get('CROP_YEARS'):
        years=[int(y) for y in os.environ['CROP_YEARS'].split(',')]
    if os.environ.get('CROP_DISTRICTS'):
        wanted=set(os.environ['CROP_DISTRICTS'].split(','))
        districts=[x for x in districts if x[0] in wanted]
    # Crop labels in these three districts end in 2014. Earlier imagery supports
    # lagged features; target rows begin at 1998 in the model table.
    for district, poly in districts:
      geom=mapping(poly)
      for year in years:
       for season in ('Kharif','Rabi','Summer'):
        start,end=season_dates(year,season)
        try:
            items=get_items(sess,geom,start,end)
            if not items:
                lines.append(f'MISSING {district} {year} {season}: no catalog matches')
                print(f'Missing {district} {year} {season}'); continue
            # Prefer a footprint that covers most of the district. When full
            # coverage exists, prefer the clearest among those scenes.
            for it in items: it['_district_coverage']=scene_coverage(it,poly)
            full=[it for it in items if it['_district_coverage']>=0.8]
            pool=full if full else items
            pool.sort(key=lambda it:(-it['_district_coverage'],float(it.get('properties',{}).get('eo:cloud_cover') if it.get('properties',{}).get('eo:cloud_cover') is not None else 100)))
            success=False; errors=[]
            for item in pool[:10]:
                try:
                    stats=pixel_stats(item,poly,token)
                    rows.append({'district':district,'year':year,'season':season,
                      'scene_id':item['id'],'date':item['properties'].get('datetime','')[:10],
                      'cloud_cover_pct':item['properties'].get('eo:cloud_cover'),
                      'footprint_intersection_pct':round(100*item['_district_coverage'],2),**stats})
                    lines.append(f"OK {district} {year} {season} {item['id']} cloud={item['properties'].get('eo:cloud_cover')} footprint={item['_district_coverage']*100:.1f}% clear={stats['clear_area_coverage_pct']:.1f}%")
                    print(f"OK {district} {year} {season}: {item['id']} ({stats['clear_area_coverage_pct']:.1f}% clear district coverage)")
                    success=True; break
                except Exception as e: errors.append(f"{item['id']} {type(e).__name__}: {str(e)[:180]}")
            if not success:
                lines.append(f'FAILED {district} {year} {season}: ' + ' || '.join(errors))
                print(f'Failed {district} {year} {season}: {errors[:1]}')
        except Exception as e:
            lines.append(f'QUERY_FAILED {district} {year} {season}: {type(e).__name__}: {e}')
            print(f'Query failed {district} {year} {season}: {type(e).__name__}: {e}')
        # Persist progress so network interruptions never discard completed zonal work.
        if rows:
            with OUT.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['district','year','season','scene_id','date','cloud_cover_pct','footprint_intersection_pct','scene_area_coverage_pct','clear_area_coverage_pct','ndvi','evi','ndmi','valid_pixels']); w.writeheader(); w.writerows(rows)
        REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        time.sleep(.08)
    fields=['district','year','season','scene_id','date','cloud_cover_pct','footprint_intersection_pct','scene_area_coverage_pct','clear_area_coverage_pct','ndvi','evi','ndmi','valid_pixels']
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Wrote {len(rows)} district-season-year observations to {OUT}')
if __name__=='__main__': main()

"""Combine per-district Landsat extraction runs and summarize spatial coverage."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
FILES=[ROOT/f'data/raw/landsat_{d.lower()}.csv' for d in ['Hassan','Mysore','Tumkur']]
OUT=ROOT/'data/raw/landsat_district_season_indices.csv'
REPORT=ROOT/'reports/landsat_coverage_summary.md'
LOG=ROOT/'reports/landsat_extraction.log'
def main():
    existing=[p for p in FILES if p.exists()]
    if len(existing)!=3: raise FileNotFoundError(f'Missing district extraction files: {[str(p) for p in FILES if not p.exists()]}')
    frames=[]
    for p in existing:
      frame=pd.read_csv(p)
      for col in ['footprint_intersection_pct','scene_area_coverage_pct','clear_area_coverage_pct']:
        if col in frame: frame[col]=pd.to_numeric(frame[col],errors='coerce').clip(upper=100)
      frame.to_csv(p,index=False)
      frames.append(frame)
    data=pd.concat(frames,ignore_index=True).drop_duplicates(['district','year','season'],keep='last')
    data=data.sort_values(['district','year','season']).reset_index(drop=True)
    data.to_csv(OUT,index=False)
    expected=3*17*3
    actual=set(zip(data.district,data.year,data.season))
    missing=[]
    for d in ['Hassan','Mysore','Tumkur']:
      for y in range(1997,2014):
       for s in ['Kharif','Rabi','Summer']:
        if (d,y,s) not in actual: missing.append((d,y,s))
    lines=['# Landsat extraction coverage audit','',f'Observations saved: {len(data)} of {expected} expected district-season-years.',
      f'Missing observations: {len(missing)}.','',
      '## Clear district coverage','', '| District | Records | Mean clear coverage | Minimum |', '|---|---:|---:|---:|']
    for d,g in data.groupby('district'):
      lines.append(f"| {d} | {len(g)} | {g.clear_area_coverage_pct.mean():.1f}% | {g.clear_area_coverage_pct.min():.1f}% |")
    if missing:
      lines+=['','Missing keys:']+[f'- {d}, {y}, {s}' for d,y,s in missing]
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    log_parts=[]
    for d in ['hassan','mysore','tumkur']:
      p=ROOT/f'reports/landsat_{d}.log'
      if p.exists(): log_parts.append(p.read_text(encoding='utf-8'))
    LOG.write_text('\n'.join(log_parts),encoding='utf-8')
    print(f'Wrote {len(data)} observations to {OUT}; {len(missing)} expected keys missing.')
if __name__=='__main__': main()

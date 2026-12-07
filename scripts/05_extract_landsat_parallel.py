"""Run the same Landsat extractor for each district concurrently, then merge."""
from __future__ import annotations
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXTRACTOR=ROOT/'scripts/05_extract_landsat_indices.py'
MERGER=ROOT/'scripts/05_merge_landsat_districts.py'
DISTRICTS=['Hassan','Mysore','Tumkur']

def worker(district):
    env=os.environ.copy(); key=district.lower()
    env['CROP_DISTRICTS']=district
    env['CROP_OUTPUT']=str(ROOT/f'data/raw/landsat_{key}.csv')
    env['CROP_REPORT']=str(ROOT/f'reports/landsat_{key}.log')
    return subprocess.run([sys.executable,str(EXTRACTOR)],cwd=ROOT,env=env,capture_output=True,text=True)

def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
      futures={pool.submit(worker,d):d for d in DISTRICTS}
      printed={d:0 for d in DISTRICTS}
      while any(not f.done() for f in futures):
        for d in DISTRICTS:
          p=ROOT/f'reports/landsat_{d.lower()}.log'
          if not p.exists(): continue
          lines=p.read_text(encoding='utf-8').splitlines()
          for line in lines[printed[d]:]: print(f'[{d}] {line}',flush=True)
          printed[d]=len(lines)
        time.sleep(8)
      failures=[]
      for f in as_completed(futures):
        d=futures[f]; result=f.result()
        p=ROOT/f'reports/landsat_{d.lower()}.log'
        if p.exists():
          lines=p.read_text(encoding='utf-8').splitlines()
          for line in lines[printed[d]:]: print(f'[{d}] {line}',flush=True)
        if result.returncode:
          failures.append((d,result.returncode,result.stdout[-2000:],result.stderr[-2000:]))
        else: print(f'[{d}] completed',flush=True)
    if failures:
      raise RuntimeError(f'Landsat worker failure(s): {failures}')
    result=subprocess.run([sys.executable,str(MERGER)],cwd=ROOT,check=True)
    print('Parallel Landsat extraction and merge completed.')
if __name__=='__main__': main()

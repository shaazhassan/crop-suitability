"""Download the public crop-production table and India district boundaries."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw'; RAW.mkdir(parents=True,exist_ok=True)
SOURCES={
 'crop_production':{
  'url':'https://raw.githubusercontent.com/madanreddy123/r-studio-research-thesis/master/District-wise%2C%20season-wise%20crop%20production%20statistics%20from%201997.csv',
  'official_landing_page':'https://www.data.gov.in/resource/district-wise-season-wise-crop-production-statistics-1997',
  'file':RAW/'district_crop_production_1997.csv',
  'note':'Downloaded from a public GitHub mirror of the Ministry of Agriculture/DES data.gov.in resource. The mirror copy is not independently byte-compared with the official download.'},
 'district_boundaries':{
  'metadata_api':'https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/',
  'file':RAW/'india_admin2.geojson',
  'metadata_file':RAW/'india_admin2_source_metadata.json',
  'note':'geoBoundaries ADM2 open boundary release; boundary metadata and license are retained alongside the file.'}}

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--refresh',action='store_true',help='redownload the source files even if they already exist'); args=parser.parse_args()
 s=requests.Session(); s.headers['User-Agent']='crop-suitability-mvp/1.0'
 cr=SOURCES['crop_production']
 if args.refresh or not cr['file'].exists():
  r=s.get(cr['url'],timeout=180); r.raise_for_status(); cr['file'].write_bytes(r.content)
 b=SOURCES['district_boundaries']
 if args.refresh or not b['file'].exists() or not b['metadata_file'].exists():
  meta_url=b['metadata_api']; r=s.get(meta_url,timeout=60); r.raise_for_status(); metadata=r.json()
  geom=s.get(metadata['gjDownloadURL'],timeout=180); geom.raise_for_status()
  b['file'].write_bytes(geom.content); b['metadata_file'].write_text(json.dumps(metadata,indent=2),encoding='utf-8')
 manifest={'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sources':[]}
 for key,obj in SOURCES.items():
  item={'name':key,'download_url':obj.get('url',obj.get('metadata_api')),'file':str(obj['file'].relative_to(ROOT)),
   'bytes':obj['file'].stat().st_size,'sha256':digest(obj['file']),'note':obj['note']}
  if key=='district_boundaries': item['metadata_file']=str(obj['metadata_file'].relative_to(ROOT))
  else: item['official_landing_page']=obj['official_landing_page']
  manifest['sources'].append(item)
 (RAW/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps(manifest,indent=2))
if __name__=='__main__': main()

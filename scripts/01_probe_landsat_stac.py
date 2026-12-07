"""Check public Landsat scene coverage and remote COG reads for the pilot AOI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import transform
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
BOUNDARIES = ROOT / "data" / "raw" / "india_admin2.geojson"
OUTPUT = ROOT / "reports" / "landsat_access_probe.txt"
NAMES = {"Tumkur", "Hassan", "Mysore"}
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN_API = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"


def main() -> None:
    india = json.loads(BOUNDARIES.read_text(encoding="utf-8-sig"))
    found = [f for f in india["features"] if f["properties"].get("shapeName") in NAMES]
    if {f["properties"]["shapeName"] for f in found} != NAMES:
        raise RuntimeError("Could not find all selected districts in the boundary file")

    bounds = [shape(f["geometry"]).bounds for f in found]
    minx = min(b[0] for b in bounds)
    miny = min(b[1] for b in bounds)
    maxx = max(b[2] for b in bounds)
    maxy = max(b[3] for b in bounds)
    report = [f"AOI districts: {', '.join(sorted(NAMES))}", f"AOI bounds: {minx:.4f},{miny:.4f},{maxx:.4f},{maxy:.4f}"]

    token_response = requests.get(TOKEN_API, timeout=30)
    token_response.raise_for_status()
    sas_token = token_response.json()["token"]

    for year in (2000, 2008, 2014):
        payload = {
            "collections": ["landsat-c2-l2"],
            "bbox": [minx, miny, maxx, maxy],
            "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
            "limit": 100,
        }
        response = requests.post(STAC, json=payload, timeout=60)
        response.raise_for_status()
        features = response.json().get("features", [])
        report.append(f"\n{year}: {len(features)} scenes returned in first catalog page")
        if not features:
            continue
        item = features[0]
        report.append(f"sample={item['id']} date={item['properties'].get('datetime')}")
        report.append(f"asset keys={','.join(item['assets'].keys())}")
        if year != 2000:
            continue
        # Read only one pixel through the public COG URL to verify auth-free remote access.
        point = [sum((minx, maxx)) / 2, sum((miny, maxy)) / 2]
        opened = False
        for band in ("red", "nir08"):
            url = item["assets"][band]["href"] + "?" + sas_token
            try:
                with rasterio.open(url) as ds:
                    x, y = transform("EPSG:4326", ds.crs, [point[0]], [point[1]])
                    row, col = ds.index(x[0], y[0])
                    sample = ds.read(1, window=((row, row + 1), (col, col + 1)))
                    report.append(f"{band}: opened remotely, CRS={ds.crs}, sample={sample[0, 0]}")
                    opened = True
            except Exception as exc:  # record any access limitation for the report
                report.append(f"{band}: remote read failed: {type(exc).__name__}: {exc}")
        report.append(f"remote read check={'passed' if opened else 'failed'}")

    OUTPUT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()

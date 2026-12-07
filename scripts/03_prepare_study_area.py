"""Extract pilot district boundaries and stable location keys."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from pyproj import Geod
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "india_admin2.geojson"
OUT_GEOJSON = ROOT / "data" / "interim" / "study_area.geojson"
OUT_CSV = ROOT / "data" / "processed" / "district_locations.csv"
PILOT = {"Hassan", "Mysore", "Tumkur"}


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8-sig"))
    selected = [f for f in source["features"] if f["properties"].get("shapeName") in PILOT]
    names = {f["properties"]["shapeName"] for f in selected}
    if names != PILOT:
        raise ValueError(f"Boundary lookup mismatch: expected {PILOT}, found {names}")

    geod = Geod(ellps="WGS84")
    out_features = []
    csv_rows = []
    for feature in sorted(selected, key=lambda f: f["properties"]["shapeName"]):
        name = feature["properties"]["shapeName"]
        geom = shape(feature["geometry"])
        centroid = geom.representative_point()
        area_m2, _ = geod.geometry_area_perimeter(geom)
        area_km2 = abs(area_m2) / 1_000_000
        out_features.append({
            "type": "Feature",
            "properties": {"district": name, "state": "Karnataka", "source_id": feature["properties"].get("shapeID"), "area_km2": round(area_km2, 3)},
            "geometry": mapping(geom),
        })
        csv_rows.append({"district": name, "state": "Karnataka", "longitude": centroid.x, "latitude": centroid.y, "area_km2": round(area_km2, 3)})

    OUT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_GEOJSON.write_text(json.dumps({"type": "FeatureCollection", "name": "Karnataka pilot districts", "features": out_features}), encoding="utf-8")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {len(out_features)} district polygons to {OUT_GEOJSON.relative_to(ROOT)}")
    print(f"Wrote centroids and areas to {OUT_CSV.relative_to(ROOT)}")
    for row in csv_rows:
        print(f"{row['district']}: {row['area_km2']} km2; centroid ({row['latitude']:.4f}, {row['longitude']:.4f})")


if __name__ == "__main__":
    main()

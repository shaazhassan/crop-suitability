"""Profile the official-derivative India district crop production table.

This script only audits the raw file; it does not alter source records.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "district_crop_production_1997.csv"
OUT = ROOT / "reports" / "crop_yield_data_profile.txt"
TARGET_STATE = "Karnataka"
TARGET_DISTRICTS = {"TUMKUR", "HASSAN", "MYSORE"}


def main() -> None:
    records = []
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        for row in reader:
            if row["State_Name"].strip().casefold() != TARGET_STATE.casefold():
                continue
            district = row["District_Name"].strip().upper()
            if district not in TARGET_DISTRICTS:
                continue
            row["District_Name"] = district
            row["Season"] = row["Season"].strip()
            row["Crop"] = row["Crop"].strip()
            row["Crop_Year"] = row["Crop_Year"].strip()
            records.append(row)

    by_district: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records:
        by_district[row["District_Name"]].append(row)

    lines = [
        "India crop production data — initial coverage audit",
        f"Source file: {SOURCE.relative_to(ROOT)}",
        f"Columns: {', '.join(fields)}",
        f"Selected state: {TARGET_STATE}",
        f"Rows in selected districts: {len(records)}",
        "",
        "Districts:",
    ]
    all_years: set[int] = set()
    for district in sorted(TARGET_DISTRICTS):
        subset = by_district[district]
        years = sorted({int(x["Crop_Year"]) for x in subset})
        all_years.update(years)
        seasons = sorted({x["Season"] for x in subset})
        crops = Counter(x["Crop"] for x in subset)
        lines.append(
            f"- {district}: {len(subset)} rows; years {years[0]}–{years[-1]} "
            f"({len(years)} years); seasons={', '.join(seasons)}; "
            f"unique crop labels={len(crops)}"
        )
        lines.append("  Most recorded labels: " + ", ".join(f"{c} ({n})" for c, n in crops.most_common(15)))

    grouped = Counter((r["Crop"], r["Season"]) for r in records)
    lines += ["", "Crop-season labels with >= 20 records in the three districts:"]
    lines.extend(f"- {crop} / {season}: {n}" for (crop, season), n in sorted(grouped.items()) if n >= 20)
    lines += [
        "",
        f"Distinct year values across the selected districts: {len(all_years)}",
        "Note: these are area/production observations; yield must be derived as production / area after checking units and zero/missing values.",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

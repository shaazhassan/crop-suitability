"""Audit observed yield values and candidate crop support before model design."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "district_crop_production_1997.csv"
OUT = ROOT / "reports" / "candidate_yield_audit.txt"
DISTRICTS = {"TUMKUR", "HASSAN", "MYSORE"}


def percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    x = (len(values) - 1) * p
    lo = math.floor(x)
    hi = math.ceil(x)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def main() -> None:
    by: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
    total = 0
    invalid = 0
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["State_Name"].strip() != "Karnataka" or row["District_Name"].strip().upper() not in DISTRICTS:
                continue
            total += 1
            try:
                area = float(row["Area"])
                production = float(row["Production"])
                if not math.isfinite(area) or not math.isfinite(production) or area <= 0 or production < 0:
                    raise ValueError
                yield_t_ha = production / area
                if not math.isfinite(yield_t_ha):
                    raise ValueError
            except (ValueError, TypeError, ZeroDivisionError):
                invalid += 1
                continue
            crop = row["Crop"].strip()
            season = row["Season"].strip()
            by[(crop, season)].append((row["District_Name"].strip().upper(), yield_t_ha))

    lines = [
        "Yield target audit (Production / Area)",
        f"Rows in selected districts: {total}; invalid area/production rows: {invalid}",
        "Units are treated as tonnes/hectare as documented by the source; this must be verified per crop before final target selection.",
        "",
        "Crop / season | n | districts represented | median t/ha | p05 | p95 | max",
        "---|---:|---:|---:|---:|---:|---:",
    ]
    for (crop, season), pairs in sorted(by.items(), key=lambda x: (-len(x[1]), x[0])):
        ys = [y for _, y in pairs]
        districts = len({d for d, _ in pairs})
        if len(pairs) >= 12:
            lines.append(
                f"{crop} / {season} | {len(ys)} | {districts} | {percentile(ys,.5):.3f} | "
                f"{percentile(ys,.05):.3f} | {percentile(ys,.95):.3f} | {max(ys):.3f}"
            )
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

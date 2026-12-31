#!/usr/bin/env python
"""Build the national-capitals table (coords + external covariates) from the
authoritative World Bank country API: capital city, lon/lat, World Bank region,
and income group. Saved to data/capitals/capitals_meta.csv for reproducible,
offline reuse by the download and clustering scripts.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"


def main():
    data = json.load(urllib.request.urlopen(URL, timeout=60))
    rows = []
    for r in data[1]:
        if r["region"]["value"] == "Aggregates":
            continue
        cap, lon, lat = r.get("capitalCity"), r.get("longitude"), r.get("latitude")
        if not (cap and lon and lat):
            continue
        rows.append({
            "capital": cap, "country": r["name"], "iso3": r["id"],
            "lon": float(lon), "lat": float(lat),
            "wb_region": r["region"]["value"].strip(),
            "income_group": r["incomeLevel"]["value"],
        })
    df = pd.DataFrame(rows)
    df = df[df["income_group"] != "Not classified"].reset_index(drop=True)
    out = Path("data/capitals/capitals_meta.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[done] {len(df)} capitals -> {out}")
    print(df["income_group"].value_counts().to_string())
    print(df["wb_region"].value_counts().to_string())


if __name__ == "__main__":
    main()

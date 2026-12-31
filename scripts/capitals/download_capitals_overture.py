#!/usr/bin/env python
"""Download a representative building-footprint sample for national capitals.

Uses Overture Maps' global buildings layer (uniform global coverage, avoiding
OSM completeness heterogeneity) via DuckDB bbox queries. For each capital we take
a fixed-radius window around the city centre and reservoir-sample N buildings, so
every capital is described by a comparable representative sample without
downloading the full city. One DuckDB connection is reused across capitals.

Output: data/capitals/capitals_buildings.parquet (geometry WKB + capital/country),
plus per-capital parquet caches in data/capitals/raw/.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import pandas as pd

RELEASE = "2026-05-20.0"
SRC = f"s3://overturemaps-us-west-2/release/{RELEASE}/theme=buildings/type=building/*"

# capital -> (country, ISO3, lon, lat, region) ; ~45 capitals across continents/income
CAPITALS = {
    "London": ("United Kingdom", "GBR", -0.1276, 51.5074, "Europe"),
    "Paris": ("France", "FRA", 2.3522, 48.8566, "Europe"),
    "Berlin": ("Germany", "DEU", 13.4050, 52.5200, "Europe"),
    "Madrid": ("Spain", "ESP", -3.7038, 40.4168, "Europe"),
    "Rome": ("Italy", "ITA", 12.4964, 41.9028, "Europe"),
    "Amsterdam": ("Netherlands", "NLD", 4.9041, 52.3676, "Europe"),
    "Vienna": ("Austria", "AUT", 16.3738, 48.2082, "Europe"),
    "Warsaw": ("Poland", "POL", 21.0122, 52.2297, "Europe"),
    "Stockholm": ("Sweden", "SWE", 18.0686, 59.3293, "Europe"),
    "Lisbon": ("Portugal", "PRT", -9.1393, 38.7223, "Europe"),
    "Athens": ("Greece", "GRC", 23.7275, 37.9838, "Europe"),
    "Moscow": ("Russia", "RUS", 37.6173, 55.7558, "Europe"),
    "Beijing": ("China", "CHN", 116.4074, 39.9042, "Asia"),
    "Tokyo": ("Japan", "JPN", 139.6917, 35.6895, "Asia"),
    "Seoul": ("South Korea", "KOR", 126.9780, 37.5665, "Asia"),
    "New Delhi": ("India", "IND", 77.2090, 28.6139, "Asia"),
    "Bangkok": ("Thailand", "THA", 100.5018, 13.7563, "Asia"),
    "Jakarta": ("Indonesia", "IDN", 106.8456, -6.2088, "Asia"),
    "Singapore": ("Singapore", "SGP", 103.8198, 1.3521, "Asia"),
    "Kuala Lumpur": ("Malaysia", "MYS", 101.6869, 3.1390, "Asia"),
    "Hanoi": ("Vietnam", "VNM", 105.8342, 21.0278, "Asia"),
    "Manila": ("Philippines", "PHL", 120.9842, 14.5995, "Asia"),
    "Islamabad": ("Pakistan", "PAK", 73.0479, 33.6844, "Asia"),
    "Tehran": ("Iran", "IRN", 51.3890, 35.6892, "Asia"),
    "Riyadh": ("Saudi Arabia", "SAU", 46.6753, 24.7136, "Asia"),
    "Ankara": ("Turkey", "TUR", 32.8597, 39.9334, "Asia"),
    "Ulaanbaatar": ("Mongolia", "MNG", 106.9057, 47.8864, "Asia"),
    "Cairo": ("Egypt", "EGY", 31.2357, 30.0444, "Africa"),
    "Nairobi": ("Kenya", "KEN", 36.8219, -1.2921, "Africa"),
    "Abuja": ("Nigeria", "NGA", 7.4951, 9.0579, "Africa"),
    "Addis Ababa": ("Ethiopia", "ETH", 38.7469, 9.0300, "Africa"),
    "Accra": ("Ghana", "GHA", -0.1870, 5.6037, "Africa"),
    "Pretoria": ("South Africa", "ZAF", 28.1881, -25.7479, "Africa"),
    "Rabat": ("Morocco", "MAR", -6.8498, 34.0209, "Africa"),
    "Dakar": ("Senegal", "SEN", -17.4677, 14.7167, "Africa"),
    "Washington": ("United States", "USA", -77.0369, 38.9072, "Americas"),
    "Ottawa": ("Canada", "CAN", -75.6972, 45.4215, "Americas"),
    "Mexico City": ("Mexico", "MEX", -99.1332, 19.4326, "Americas"),
    "Brasilia": ("Brazil", "BRA", -47.8825, -15.7942, "Americas"),
    "Buenos Aires": ("Argentina", "ARG", -58.3816, -34.6037, "Americas"),
    "Lima": ("Peru", "PER", -77.0428, -12.0464, "Americas"),
    "Bogota": ("Colombia", "COL", -74.0721, 4.7110, "Americas"),
    "Santiago": ("Chile", "CHL", -70.6483, -33.4489, "Americas"),
    "Canberra": ("Australia", "AUS", 149.1300, -35.2809, "Oceania"),
    "Wellington": ("New Zealand", "NZL", 174.7762, -41.2865, "Oceania"),
}

# If the full World Bank capitals table exists, use it (overrides the 45-capital
# pilot set above). Format: name -> (country, iso3, lon, lat, region).
_META = Path("data/capitals/capitals_meta.csv")
if _META.exists():
    _df = pd.read_csv(_META)
    CAPITALS = {r.capital: (r.country, r.iso3, float(r.lon), float(r.lat), r.wb_region)
                for r in _df.itertuples()}


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


def bbox(lon, lat, radius_km):
    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * max(0.2, math.cos(math.radians(lat))))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data/capitals")
    ap.add_argument("--radius-km", type=float, default=6.0)
    ap.add_argument("--fetch-limit", type=int, default=15000,
                    help="rows pulled per capital (early-terminating LIMIT)")
    ap.add_argument("--sample", type=int, default=6000,
                    help="buildings kept per capital (random subsample of the fetch)")
    ap.add_argument("--only", nargs="*", default=None, help="subset of capital names")
    ap.add_argument("--worker", type=int, default=None, help="this worker index")
    ap.add_argument("--num-workers", type=int, default=None, help="total workers (round-robin split)")
    ap.add_argument("--skip-combine", action="store_true",
                    help="only populate per-capital caches (for parallel workers)")
    args = ap.parse_args()

    import duckdb
    out_dir = Path(args.out_dir); raw = out_dir / "raw"; raw.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET s3_region='us-west-2';")

    names = list(CAPITALS)
    if args.worker is not None and args.num_workers:
        names = names[args.worker::args.num_workers]
    elif args.only:
        names = args.only
    items = [(k, CAPITALS[k]) for k in names]
    frames = []
    for name, (country, iso3, lon, lat, region) in items:
        cache = raw / f"{safe_name(name)}.parquet"
        if cache.exists():
            df = pd.read_parquet(cache)
        else:
            xmin, ymin, xmax, ymax = bbox(lon, lat, args.radius_km)
            t = time.time()
            try:
                df = con.execute(f"""
                    SELECT ST_AsWKB(geometry) AS geometry FROM read_parquet('{SRC}', hive_partitioning=1)
                    WHERE bbox.xmin>={xmin} AND bbox.xmax<={xmax}
                      AND bbox.ymin>={ymin} AND bbox.ymax<={ymax}
                    LIMIT {args.fetch_limit}
                """).df()
            except Exception as e:
                print(f"[FAIL] {name}: {e}")
                continue
            if len(df) > args.sample:
                df = df.sample(args.sample, random_state=0).reset_index(drop=True)
            df["geometry"] = df["geometry"].apply(lambda b: bytes(b))
            df["capital"] = name; df["country"] = country
            df["iso3"] = iso3; df["region"] = region
            df.to_parquet(cache, index=False)
            print(f"[ok] {name:<14} {len(df):>5} buildings  {time.time()-t:5.1f}s")
        frames.append(df)

    if args.skip_combine:
        print(f"[worker done] {len(frames)} capitals cached")
        return
    allbf = pd.concat(frames, ignore_index=True)
    out = out_dir / "capitals_buildings.parquet"
    allbf.to_parquet(out, index=False)
    print(f"\n[done] {len(allbf)} buildings, {allbf['capital'].nunique()} capitals -> {out}")
    print(allbf.groupby("region")["capital"].nunique().to_string())


if __name__ == "__main__":
    main()

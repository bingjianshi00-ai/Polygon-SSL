#!/usr/bin/env python3
# =============================================================================
# scripts/data/03_download_china_overture.py
# 中国大陆 OSM 建筑覆盖稀疏,本脚本提供两个补充数据源(任选其一):
#   方案 A: Overture Maps buildings —— DuckDB 直接从 S3 按 bbox 抽取,无需下载全量
#   方案 B: Microsoft Global Building Footprints —— 按国家分块的 GeoJSONL
#
# 用法:
#   pip install duckdb pandas
#   python scripts/data/03_download_china_overture.py --source overture --city shanghai
#   python scripts/data/03_download_china_overture.py --source microsoft --max-files 20
#
# 注意: Overture 的 release 版本号会更新,运行报错时先执行 --list-releases
#       查看最新版本,再用 --release 指定。
# =============================================================================
import argparse
import pathlib
import sys

# 城市 bbox: (xmin, ymin, xmax, ymax),WGS84
CITY_BBOX = {
    "shanghai": (121.00, 30.90, 121.90, 31.50),
    "beijing": (116.10, 39.70, 116.70, 40.20),
    "shenzhen": (113.75, 22.45, 114.40, 22.85),
    "wuhan": (114.10, 30.40, 114.55, 30.75),
}

OVERTURE_S3 = "s3://overturemaps-us-west-2/release"


def list_releases():
    """列出 Overture S3 上可用的 release 版本。"""
    import duckdb
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2';")
    rows = con.execute(
        f"SELECT DISTINCT regexp_extract(file, 'release/([^/]+)/', 1) AS rel "
        f"FROM glob('{OVERTURE_S3}/*/theme=buildings/type=building/*') "
        f"ORDER BY rel DESC LIMIT 10"
    ).fetchall()
    print("可用 release(新到旧):")
    for (r,) in rows:
        print(" ", r)


def download_overture(city: str, release: str, out_dir: pathlib.Path):
    """方案 A: DuckDB 按 bbox 从 Overture S3 抽取建筑,输出 GeoParquet。"""
    import duckdb

    if city not in CITY_BBOX:
        sys.exit(f"未知城市 {city},可选: {list(CITY_BBOX)}")
    xmin, ymin, xmax, ymax = CITY_BBOX[city]
    out = out_dir / f"{city}_overture_buildings.parquet"
    if out.exists():
        print(f"[跳过] {out} 已存在")
        return

    print(f"[Overture] 抽取 {city} bbox={CITY_BBOX[city]} release={release}")
    con = duckdb.connect()
    con.execute(
        "INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; "
        "SET s3_region='us-west-2';"
    )
    src = f"{OVERTURE_S3}/{release}/theme=buildings/type=building/*"
    con.execute(
        f"""
        COPY (
            SELECT id, ST_AsWKB(geometry) AS geometry
            FROM read_parquet('{src}', filename=true, hive_partitioning=1)
            WHERE bbox.xmin >= {xmin} AND bbox.xmax <= {xmax}
              AND bbox.ymin >= {ymin} AND bbox.ymax <= {ymax}
        ) TO '{out}' (FORMAT PARQUET);
        """
    )
    n = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
    print(f"[完成] {n} 栋建筑 -> {out}")
    print("       读取: gpd.GeoDataFrame(df, geometry=gpd.GeoSeries.from_wkb(df.geometry), crs=4326)")


def download_microsoft(max_files: int, out_dir: pathlib.Path):
    """方案 B: Microsoft Global Building Footprints,按国家分块下载。"""
    import gzip
    import shutil
    import urllib.request

    import pandas as pd

    links_csv = (
        "https://minedbuildings.z5.web.core.windows.net/"
        "global-buildings/dataset-links.csv"
    )
    print("[Microsoft] 读取分块链接清单...")
    df = pd.read_csv(links_csv)
    cn = df[df["Location"] == "China"].reset_index(drop=True)
    print(f"  中国共 {len(cn)} 个分块(QuadKey),本次下载前 {max_files} 个")

    ms_dir = out_dir / "microsoft_china"
    ms_dir.mkdir(parents=True, exist_ok=True)
    for _, row in cn.head(max_files).iterrows():
        qk = row["QuadKey"]
        dest_gz = ms_dir / f"{qk}.geojsonl.gz"
        dest = ms_dir / f"{qk}.geojsonl"
        if dest.exists():
            print(f"  [跳过] {qk}")
            continue
        print(f"  [下载] QuadKey {qk}")
        urllib.request.urlretrieve(row["Url"], dest_gz)
        with gzip.open(dest_gz, "rb") as fin, open(dest, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        dest_gz.unlink()
    print(f"[完成] 输出目录: {ms_dir}")
    print("       读取: gpd.read_file(path, driver='GeoJSONSeq')")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["overture", "microsoft"], default="overture")
    ap.add_argument("--city", default="shanghai", help=f"可选: {list(CITY_BBOX)}")
    ap.add_argument("--release", default="2025-05-21.0",
                    help="Overture release 版本,报错时先 --list-releases 查最新")
    ap.add_argument("--max-files", type=int, default=20,
                    help="Microsoft 源最多下载的分块数")
    ap.add_argument("--list-releases", action="store_true")
    ap.add_argument("--out", default="data/processed/transfer_cn")
    args = ap.parse_args()

    if args.list_releases:
        list_releases()
        return

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "overture":
        download_overture(args.city, args.release, out_dir)
    else:
        download_microsoft(args.max_files, out_dir)


if __name__ == "__main__":
    main()

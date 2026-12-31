#!/usr/bin/env bash
# =============================================================================
# scripts/data/02_extract_buildings.sh
# 对 data/raw/osm/ 下的每个 .osm.pbf:
#   1) osmium tags-filter 只保留 building=* 要素(体积缩小约 80%)
#   2) ogr2ogr 转为 GeoParquet(GDAL < 3.5 不支持 Parquet 时自动回退 GeoPackage)
#
# 用法: bash scripts/data/02_extract_buildings.sh
# 依赖: conda install -c conda-forge osmium-tool gdal
# =============================================================================
set -euo pipefail

BASE_DIR="${BASE_DIR:-$(pwd)/data}"
RAW_DIR="$BASE_DIR/raw/osm"
OUT_DIR="$BASE_DIR/processed/buildings"
mkdir -p "$OUT_DIR"

for cmd in osmium ogr2ogr ogrinfo; do
  command -v "$cmd" >/dev/null 2>&1 || {
    echo "[错误] 缺少 $cmd: conda install -c conda-forge osmium-tool gdal"; exit 1; }
done

# 检测 GDAL 是否支持 Parquet 驱动
if [[ "${BUILDING_FORMAT:-auto}" != "GPKG" ]] && ogrinfo --formats 2>/dev/null | grep -i parquet >/dev/null; then
  FMT="Parquet"; EXT="parquet"
else
  FMT="GPKG"; EXT="gpkg"
  echo "使用 GeoPackage 输出。"
fi

shopt -s nullglob
PBF_FILES=("$RAW_DIR"/*.osm.pbf)
[ ${#PBF_FILES[@]} -eq 0 ] && { echo "[错误] $RAW_DIR 下没有 pbf 文件,先运行 scripts/data/01_download_data.sh"; exit 1; }

for pbf in "${PBF_FILES[@]}"; do
  [[ "$pbf" == *-buildings.osm.pbf ]] && continue
  name="$(basename "$pbf" .osm.pbf)"
  name="${name%-latest}"
  filtered="$RAW_DIR/${name}-buildings.osm.pbf"
  out="$OUT_DIR/${name}_buildings.$EXT"

  if [ -f "$out" ]; then
    echo "[跳过] $name 已抽取 -> $out"
    continue
  fi

  echo "===== 处理 $name ====="
  if [ ! -f "$filtered" ]; then
    echo "[1/2] osmium 过滤 building 要素..."
    osmium tags-filter "$pbf" a/building -o "$filtered" --overwrite
  fi

  echo "[2/2] 转换为 $FMT ..."
  # multipolygons 图层包含闭合 way 与 relation 构成的全部建筑面要素
  # -makevalid 修复自相交等无效几何; 只保留 building 与 osm_id 字段
  ogr2ogr -f "$FMT" "$out" "$filtered" multipolygons \
    -nln buildings -select osm_id,building -makevalid \
    --config OGR_INTERLEAVED_READING YES

  n=$(ogrinfo -ro -so "$out" 2>/dev/null | grep -i "Feature Count" | head -1 || true)
  echo "[完成] $name -> $out  ($n)"
  echo ""
done

echo "==============================================="
echo " 全部抽取完成,输出目录: $OUT_DIR"
echo " 下一步: python scripts/prepare_pretrain_data.py(清洗+分层采样)"
echo " 提示: 确认 parquet 无误后,可删除 $RAW_DIR 下的"
echo "       *-buildings.osm.pbf 中间文件释放磁盘。"
echo "==============================================="

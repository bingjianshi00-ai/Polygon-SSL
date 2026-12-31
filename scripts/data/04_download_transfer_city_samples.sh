#!/usr/bin/env bash
# =============================================================================
# scripts/data/04_download_transfer_city_samples.sh
# 跨区域迁移实验的城市级 OSM 样本准备脚本。
#
# 做什么:
#   1) 按 configs/transfer_cities.tsv 中的 source_rel_path 下载 Geofabrik PBF
#      已存在的 data/raw/osm/*.osm.pbf 会自动跳过。
#   2) 用 osmium extract 按城市 bbox 裁剪城市级 .osm.pbf。
#   3) 默认继续抽取 building=* 并转成 GeoPackage/Parquet，供后续采样和评估使用。
#
# 为什么不用整国直接作为样本:
#   美国、澳大利亚、巴西等国家面积大，整国 PBF 体积和处理时间都更高。
#   本脚本用“典型城市 bbox”作为跨区域迁移目标域，便于先跑通实验。
#
# 用法:
#   bash scripts/data/04_download_transfer_city_samples.sh
#   bash scripts/data/04_download_transfer_city_samples.sh --verify
#   bash scripts/data/04_download_transfer_city_samples.sh --city-pbf-only
#   bash scripts/data/04_download_transfer_city_samples.sh --only=japan_tokyo,china_shanghai,singapore
#
# 依赖:
#   conda activate osm
#   conda install -c conda-forge osmium-tool gdal wget
# =============================================================================
set -euo pipefail

BASE_DIR="${BASE_DIR:-$(pwd)/data}"
CONFIG="${CONFIG:-$(pwd)/configs/transfer_cities.tsv}"
RAW_DIR="$BASE_DIR/raw/osm"
CITY_DIR="$BASE_DIR/raw/transfer_cities"
OUT_DIR="$BASE_DIR/processed/transfer_buildings"
GEOFABRIK="${GEOFABRIK:-https://download.geofabrik.de}"
WGET_OPTS=(-c --tries=20 --timeout=300 --read-timeout=300 --waitretry=10 -nv)
DOWNLOAD_ROUNDS="${DOWNLOAD_ROUNDS:-100}"

VERIFY=0
CITY_PBF_ONLY=0
ONLY_KEYS=""

usage() {
  cat <<'EOF'
跨区域迁移实验的城市级 OSM 样本准备脚本。

用法:
  bash scripts/data/04_download_transfer_city_samples.sh
  bash scripts/data/04_download_transfer_city_samples.sh --verify
  bash scripts/data/04_download_transfer_city_samples.sh --city-pbf-only
  bash scripts/data/04_download_transfer_city_samples.sh --only=japan_tokyo,china_shanghai,singapore

输出:
  data/raw/osm/                         Geofabrik 源 PBF
  data/raw/transfer_cities/             城市 bbox 裁剪后的 PBF
  data/processed/transfer_buildings/    城市建筑面 GPKG/Parquet

依赖:
  conda activate osm
  conda install -c conda-forge osmium-tool gdal wget
EOF
}

for arg in "$@"; do
  case "$arg" in
    --verify) VERIFY=1 ;;
    --city-pbf-only) CITY_PBF_ONLY=1 ;;
    --only=*) ONLY_KEYS="${arg#--only=}" ;;
    --only) echo "[错误] --only 需要写成 --only=key1,key2"; exit 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[错误] 未知参数: $arg"; usage; exit 1 ;;
  esac
done

check_deps() {
  local missing=()
  for cmd in wget osmium; do
    command -v "$cmd" >/dev/null 2>&1 || missing+=("$cmd")
  done
  if [ "$CITY_PBF_ONLY" -eq 0 ]; then
    command -v ogr2ogr >/dev/null 2>&1 || missing+=("ogr2ogr")
  fi
  if [ ${#missing[@]} -gt 0 ]; then
    echo "[错误] 缺少依赖: ${missing[*]}"
    echo "       建议: conda install -c conda-forge osmium-tool gdal wget"
    exit 1
  fi
  [ -f "$CONFIG" ] || { echo "[错误] 找不到城市配置: $CONFIG"; exit 1; }
}

resolve_download_url() {
  local url="$1"
  local location
  location="$(
    { wget --max-redirect=0 -S --spider "$url" 2>&1 || true; } |
      awk 'tolower($1) == "location:" {print $2; exit}' |
      tr -d '\r'
  )"
  printf '%s\n' "${location:-$url}"
}

remote_content_length() {
  local url="$1"
  { wget --spider -S "$url" 2>&1 || true; } |
    awk 'tolower($1) == "content-length:" {size=$2} END {gsub("\r", "", size); print size}'
}

pbf_is_complete() {
  local path="$1"
  osmium fileinfo -e "$path" >/dev/null 2>&1
}

download_pbf() {
  local rel_path="$1"
  local fname out url download_url expected_md5 remote_size local_size
  fname="$(basename "$rel_path")"
  out="$RAW_DIR/$fname"
  url="$GEOFABRIK/$rel_path"
  download_url="$url"
  expected_md5=""

  if [ "$VERIFY" -eq 1 ]; then
    download_url="$(resolve_download_url "$url")"
    wget -q -O "$out.md5" "$download_url.md5"
    expected_md5="$(awk 'NF {print $1; exit}' "$out.md5")"
    [ -n "$expected_md5" ] || { echo "[错误] $fname md5 文件为空"; exit 1; }
  fi

  if [ -f "$out" ]; then
    remote_size="$(remote_content_length "$url")"
    local_size="$(stat -c '%s' "$out")"
    if [ -n "$remote_size" ] && [ "$local_size" -lt "$remote_size" ]; then
      echo "[续传] $fname 未下载完整 ($local_size/$remote_size bytes)"
    elif ! pbf_is_complete "$out"; then
      echo "[重下] $fname 大小已足够但完整扫描失败"
      rm -f "$out"
    elif [ "$VERIFY" -eq 0 ]; then
      echo "[跳过] $fname 已存在"
      return
    fi
  fi

  if [ -f "$out" ]; then
    if [ "$VERIFY" -eq 1 ]; then
      echo "[校验] $fname"
      if (cd "$RAW_DIR" && printf '%s  %s\n' "$expected_md5" "$fname" | md5sum -c -); then
        echo "[跳过] $fname 已存在且校验通过"
        return
      fi
      echo "[续传] $fname 已存在但校验未通过"
    fi
  else
    echo "[下载] $fname"
  fi

  for round in $(seq 1 "$DOWNLOAD_ROUNDS"); do
    if wget "${WGET_OPTS[@]}" -O "$out" "$download_url"; then
      :
    else
      echo "[警告] $fname 第 $round 次下载/续传中断，稍后继续"
    fi

    remote_size="$(remote_content_length "$url")"
    local_size="$(stat -c '%s' "$out" 2>/dev/null || echo 0)"
    if [ -n "$remote_size" ] && [ "$local_size" -lt "$remote_size" ]; then
      echo "[续传] $fname 当前大小 $local_size/$remote_size bytes"
      sleep 5
      continue
    fi

    if pbf_is_complete "$out"; then
      break
    fi

    echo "[警告] $fname 当前文件仍不是有效 OSM PBF，继续重试"
    sleep 5
  done

  remote_size="$(remote_content_length "$url")"
  local_size="$(stat -c '%s' "$out" 2>/dev/null || echo 0)"
  if { [ -n "$remote_size" ] && [ "$local_size" -lt "$remote_size" ]; } ||
     ! pbf_is_complete "$out"; then
    echo "[错误] $fname 未能下载为完整有效 OSM PBF: $out"
    echo "       local=${local_size:-unknown}, remote=${remote_size:-unknown}"
    exit 1
  fi

  if [ "$VERIFY" -eq 1 ]; then
    echo "[校验] $fname"
    (cd "$RAW_DIR" && printf '%s  %s\n' "$expected_md5" "$fname" | md5sum -c -) || {
      echo "[错误] $fname md5 校验失败"; exit 1; }
  fi
}

selected_key() {
  local key="$1"
  [ -z "$ONLY_KEYS" ] && return 0
  case ",$ONLY_KEYS," in
    *,"$key",*) return 0 ;;
    *) return 1 ;;
  esac
}

driver_format() {
  if [[ "${BUILDING_FORMAT:-auto}" != "GPKG" ]] && ogrinfo --formats 2>/dev/null | grep -i parquet >/dev/null; then
    printf 'Parquet\tparquet\n'
  else
    printf 'GPKG\tgpkg\n'
  fi
}

extract_city() {
  local key="$1" country="$2" city="$3" rel_path="$4" west="$5" south="$6" east="$7" north="$8"
  local source_pbf city_pbf bbox filtered fmt ext out layer_count
  source_pbf="$RAW_DIR/$(basename "$rel_path")"
  city_pbf="$CITY_DIR/${key}.osm.pbf"
  bbox="${west},${south},${east},${north}"

  echo ""
  echo "===== $key | $country / $city ====="
  echo "bbox: $bbox"

  if [ -f "$city_pbf" ] && ! pbf_is_complete "$city_pbf"; then
    echo "[重抽] 城市 PBF 不完整: $city_pbf"
    rm -f "$city_pbf"
  fi
  if [ ! -f "$city_pbf" ]; then
    echo "[裁剪] $city_pbf"
    osmium extract -b "$bbox" "$source_pbf" -o "$city_pbf" --overwrite
  else
    echo "[跳过] 城市 PBF 已存在: $city_pbf"
  fi

  if [ "$CITY_PBF_ONLY" -eq 1 ]; then
    return
  fi

  filtered="$CITY_DIR/${key}-buildings.osm.pbf"
  read -r fmt ext < <(driver_format)
  out="$OUT_DIR/${key}_buildings.$ext"

  if [ -f "$filtered" ] && ! pbf_is_complete "$filtered"; then
    echo "[重抽] building PBF 不完整: $filtered"
    rm -f "$filtered"
  fi
  if [ ! -f "$filtered" ]; then
    echo "[过滤] building=* -> $filtered"
    osmium tags-filter "$city_pbf" a/building -o "$filtered" --overwrite
  else
    echo "[跳过] building PBF 已存在: $filtered"
  fi

  if [ -f "$out" ] && ! ogrinfo -ro -so "$out" >/dev/null 2>&1; then
    echo "[重建] 建筑面文件不可读: $out"
    rm -f "$out"
  fi
  if [ -f "$out" ]; then
    echo "[跳过] 建筑面文件已存在: $out"
  else
    echo "[转换] $fmt -> $out"
    ogr2ogr -f "$fmt" "$out" "$filtered" multipolygons \
      -select osm_id,building -makevalid \
      --config OGR_INTERLEAVED_READING YES
  fi

  layer_count="$(ogrinfo -ro -so "$out" 2>/dev/null | grep -i 'Feature Count' | head -1 || true)"
  echo "[完成] $key -> $out ${layer_count:+($layer_count)}"
}

main() {
  check_deps
  mkdir -p "$RAW_DIR" "$CITY_DIR" "$OUT_DIR"

  echo "==============================================="
  echo " 跨区域迁移城市样本下载/裁剪"
  echo " config:        $CONFIG"
  echo " raw dir:       $RAW_DIR"
  echo " city pbf dir:  $CITY_DIR"
  echo " buildings dir: $OUT_DIR"
  echo " only:          ${ONLY_KEYS:-all}"
  echo " city only:     $CITY_PBF_ONLY"
  echo "==============================================="

  echo ""
  echo "===== [1/2] 下载所需 Geofabrik 源 PBF ====="
  declare -A seen_rel=()
  while IFS=$'\t' read -r key country city rel west south east north note; do
    [ "$key" = "key" ] && continue
    selected_key "$key" || continue
    if [ -z "${seen_rel[$rel]+x}" ]; then
      download_pbf "$rel"
      seen_rel[$rel]=1
    fi
  done < "$CONFIG"

  echo ""
  echo "===== [2/2] 城市 bbox 裁剪与建筑抽取 ====="
  while IFS=$'\t' read -r key country city rel west south east north note; do
    [ "$key" = "key" ] && continue
    selected_key "$key" || continue
    extract_city "$key" "$country" "$city" "$rel" "$west" "$south" "$east" "$north"
  done < "$CONFIG"

  echo ""
  echo "==============================================="
  echo " 完成。后续可以检查每个城市的建筑数量:"
  echo "   for f in $OUT_DIR/*_buildings.*; do ogrinfo -ro -so \"\$f\" | grep -E 'Layer name|Feature Count'; done"
  echo ""
  echo " 若中国 OSM 建筑过少,建议补跑:"
  echo "   python scripts/data/03_download_china_overture.py --source overture --city shanghai"
  echo "   python scripts/data/03_download_china_overture.py --source overture --city beijing"
  echo "   python scripts/data/03_download_china_overture.py --source overture --city shenzhen"
  echo "==============================================="
}

main

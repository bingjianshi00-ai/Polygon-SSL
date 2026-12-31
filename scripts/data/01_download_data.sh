#!/usr/bin/env bash
# =============================================================================
# scripts/data/01_download_data.sh
# 一键下载多边形自监督预训练项目的全部数据:
#   1) Geofabrik OSM .osm.pbf(预训练语料 + 跨区域迁移目标域)
#   2) 下游标注数据集(GitHub: gcnn 建筑群模式 / PolyGNN 基准)
#   3) figshare 建筑形状分类数据集(Yan et al., IJGIS 2021)
#
# 用法:
#   bash scripts/data/01_download_data.sh --yan-only  # 只下载 Yan 建筑形状数据压缩包
#   bash scripts/data/01_download_data.sh --minimal   # 下载荷兰 + 全部下游数据集
#   bash scripts/data/01_download_data.sh --full      # 下载五国预训练语料 + 迁移目标域 + 下游
#   bash scripts/data/01_download_data.sh --full --verify   # 额外做 md5 校验
#
# 特性:断点续传(wget -c)、失败重试、已存在文件自动跳过、依赖检查。
# =============================================================================
set -euo pipefail

# ----------------------------- 配置区 ----------------------------------------
BASE_DIR="${BASE_DIR:-$(pwd)/data}"
RAW_DIR="$BASE_DIR/raw/osm"
DOWNSTREAM_DIR="$BASE_DIR/downstream"

GEOFABRIK="https://download.geofabrik.de"

# 首周调试用:体积小、建筑覆盖率近 100%、质量全球最高
MINIMAL_PBF=(
  "europe/netherlands-latest.osm.pbf"
)

# 完整欧洲预训练语料(论文设定:仅用欧洲预训练)
EUROPE_PBF=(
  "europe/netherlands-latest.osm.pbf"
  "europe/germany-latest.osm.pbf"
  "europe/france-latest.osm.pbf"
  "europe/great-britain-latest.osm.pbf"
  "europe/italy-latest.osm.pbf"
)

# 跨区域迁移实验目标域(论文任务4:零样本/少样本跨洲迁移)
TRANSFER_PBF=(
  "north-america/us/california-latest.osm.pbf"
  "asia/japan-latest.osm.pbf"
  "asia/china-latest.osm.pbf"   # 注:中国OSM建筑稀疏,补充源见 scripts/data/03_download_china_overture.py
)

# figshare 文章 ID:Yan et al. IJGIS 2021 建筑形状数据集(10 类模板形状)
FIGSHARE_ARTICLE_ID=11742507

# GitHub 下游仓库
declare -A GIT_REPOS=(
  ["building_patterns"]="https://github.com/xiongfengyan/gcnn.git"
  ["polygnn_bench"]="https://github.com/dyu62/PolyGNN.git"
)

WGET_OPTS=(-c --tries=5 --timeout=60 -nv)

# ----------------------------- 参数解析 --------------------------------------
MODE="minimal"
VERIFY=0
for arg in "$@"; do
  case "$arg" in
    --yan-only) MODE="yan" ;;
    --minimal) MODE="minimal" ;;
    --full)    MODE="full" ;;
    --verify)  VERIFY=1 ;;
    -h|--help) head -16 "$0"; exit 0 ;;
    *) echo "未知参数: $arg (用 --yan-only、--minimal 或 --full)"; exit 1 ;;
  esac
done

# ----------------------------- 依赖检查 --------------------------------------
check_deps() {
  local missing=()
  for cmd in wget git python3; do
    command -v "$cmd" >/dev/null 2>&1 || missing+=("$cmd")
  done
  if [ ${#missing[@]} -gt 0 ]; then
    echo "[错误] 缺少依赖: ${missing[*]}"
    echo "  Ubuntu:  sudo apt install wget git python3"
    echo "  conda:   conda install -c conda-forge wget git"
    exit 1
  fi
  # osmium / gdal 在 02 脚本才用到,这里只提醒不阻塞
  command -v osmium >/dev/null 2>&1 || \
    echo "[提示] 未检测到 osmium,后续抽取步骤需要: conda install -c conda-forge osmium-tool gdal"
}

# ----------------------------- 下载函数 --------------------------------------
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

download_pbf() {
  local rel_path="$1"
  local fname; fname="$(basename "$rel_path")"
  local out="$RAW_DIR/$fname"
  local url="$GEOFABRIK/$rel_path"
  local download_url="$url"
  local expected_md5=""

  if [ "$VERIFY" -eq 1 ]; then
    download_url="$(resolve_download_url "$url")"
    wget -q -O "$out.md5" "$download_url.md5"
    # geofabrik 的 md5 文件有时写的是服务器端快照文件名,不一定等于 *-latest.osm.pbf。
    # latest.osm.pbf.md5 也可能被代理缓存为旧快照,所以优先使用重定向后的快照 md5。
    # 只取 hash 本身,明确校验当前下载到的本地文件名。
    expected_md5="$(awk 'NF {print $1; exit}' "$out.md5")"
    [ -n "$expected_md5" ] || { echo "[错误] $fname md5 文件为空或格式异常"; exit 1; }
  fi

  if [ -f "$out" ] && [ ! -f "$out.part" ]; then
    if [ "$VERIFY" -eq 1 ]; then
      echo "[校验] $fname"
      if (cd "$RAW_DIR" && printf '%s  %s\n' "$expected_md5" "$fname" | md5sum -c -); then
        echo "[跳过] $fname 已存在且校验通过"
        return
      fi
      echo "[续传] $fname 已存在但校验未通过,继续下载"
    else
      echo "[跳过] $fname 已存在"
      return
    fi
  else
    echo "[下载] $fname"
  fi

  wget "${WGET_OPTS[@]}" -O "$out" "$download_url"

  if [ "$VERIFY" -eq 1 ]; then
    echo "[校验] $fname"
    (cd "$RAW_DIR" && printf '%s  %s\n' "$expected_md5" "$fname" | md5sum -c -) || { echo "[错误] $fname md5 校验失败,删除后重新运行"; exit 1; }
  fi
}

download_figshare() {
  local out_dir="$DOWNSTREAM_DIR/shape_cls"
  mkdir -p "$out_dir"
  echo "[下载] figshare 文章 $FIGSHARE_ARTICLE_ID (Yan et al. IJGIS 2021 建筑形状数据集)"
  # figshare 公开 API:返回文件清单(含直链),逐个下载
  python3 - "$FIGSHARE_ARTICLE_ID" "$out_dir" <<'PYEOF'
import json, sys, urllib.request, pathlib

article_id, out_dir = sys.argv[1], pathlib.Path(sys.argv[2])
api = f"https://api.figshare.com/v2/articles/{article_id}"
with urllib.request.urlopen(api, timeout=60) as r:
    meta = json.load(r)

print(f"  文章标题: {meta.get('title', 'N/A')}")
for f in meta["files"]:
    dest = out_dir / pathlib.Path(f["name"]).name
    if dest.exists() and dest.stat().st_size == f["size"]:
        print(f"  [跳过] {f['name']}")
        continue
    print(f"  [下载] {f['name']}  ({f['size']/1e6:.1f} MB)")
    urllib.request.urlretrieve(f["download_url"], dest)
print("  figshare 下载完成")
PYEOF
}

download_git_repos() {
  for name in "${!GIT_REPOS[@]}"; do
    local dest="$DOWNSTREAM_DIR/$name"
    if [ -d "$dest/.git" ]; then
      echo "[跳过] $name 已克隆,执行 git pull 更新"
      git -C "$dest" pull --ff-only || echo "  [警告] $name 更新失败,继续使用本地版本"
    else
      echo "[克隆] ${GIT_REPOS[$name]} -> $dest"
      git clone --depth 1 "${GIT_REPOS[$name]}" "$dest"
    fi
  done
}

# ----------------------------- 主流程 ----------------------------------------
main() {
  if [[ "$MODE" == "yan" ]]; then
    download_figshare
    return
  fi
  check_deps
  mkdir -p "$RAW_DIR" "$DOWNSTREAM_DIR"

  echo "==============================================="
  echo " 模式: $MODE | 数据根目录: $BASE_DIR"
  echo "==============================================="

  echo ""
  echo "===== [1/3] 下游标注数据集 (GitHub) ====="
  download_git_repos

  echo ""
  echo "===== [2/3] 下游标注数据集 (figshare) ====="
  download_figshare

  echo ""
  echo "===== [3/3] OSM 预训练语料 (Geofabrik) ====="
  if [ "$MODE" = "minimal" ]; then
    for p in "${MINIMAL_PBF[@]}"; do download_pbf "$p"; done
    echo ""
    echo "[提示] minimal 模式仅下载荷兰。管线调通后运行 --full 补齐其余国家。"
  else
    for p in "${EUROPE_PBF[@]}";   do download_pbf "$p"; done
    for p in "${TRANSFER_PBF[@]}"; do download_pbf "$p"; done
  fi

  echo ""
  echo "==============================================="
  echo " 全部下载完成。目录结构:"
  echo "   $RAW_DIR            <- .osm.pbf 原始文件"
  echo "   $DOWNSTREAM_DIR/shape_cls          <- 形状分类 (figshare)"
  echo "   $DOWNSTREAM_DIR/building_patterns  <- 建筑群模式 (gcnn)"
  echo "   $DOWNSTREAM_DIR/polygnn_bench      <- PolygonGNN 基准"
  echo ""
  echo " 下一步: bash scripts/data/02_extract_buildings.sh"
  echo "==============================================="
}

main

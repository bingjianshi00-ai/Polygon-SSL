# 数据准备

以下命令在仓库根目录运行。原始数据、处理结果和训练产物保存在本机的 `data/` 与 `runs/`。请按各数据提供方的使用和署名要求使用数据。

## 建筑轮廓语料

已有本地 GeoPackage 时，可以从第 2 步开始。已有符合输入格式的 Parquet 语料时，可以直接[预训练](../README.md)。

### 1. 下载和提取 OSM 建筑

数据来自 [OpenStreetMap 贡献者](https://www.openstreetmap.org/copyright)，区域提取文件来自 [Geofabrik](https://download.geofabrik.de/)。Shell 流程需要 Bash、Git、wget、Python 3、osmium-tool 和带 OSM 驱动的 GDAL 命令行工具。

```bash
bash scripts/data/01_download_data.sh --minimal
BUILDING_FORMAT=GPKG bash scripts/data/02_extract_buildings.sh
```

`--minimal` 会下载荷兰 PBF、Yan 形状数据和两个下游示例仓库。只需要形状分类数据时请用下文的 `--yan-only`。也可以自行把 `*-latest.osm.pbf` 放在 `data/raw/osm/`，直接执行提取脚本。

`--full` 还包括其他欧洲国家和迁移区域，可能占用大量磁盘。提取脚本处理该目录中的所有原始 PBF。进行跨区域实验时，务必明确选择预训练地区，避免将迁移地区加入预训练集。

### 2. 构建预训练 Parquet

以荷兰为例，按指定图层分块读取，修复无效几何，保留最大多边形，将各建筑投影到局部 UTM 分区。默认保留面积至少 10 平方米、外环含 4 至 500 个顶点的对象，按顶点数和面积分层抽样。

```bash
python scripts/prepare_pretrain_data.py \
    --input data/processed/buildings/netherlands_buildings.gpkg \
    --layer buildings --target-n 100000 \
    --output data/pretrain/corpus.parquet
```

使用完整欧洲五国数据时，可在 Bash 中将 `--input` 的值替换为 `data/processed/buildings/{netherlands,germany,france,great_britain,italy}_buildings.gpkg` 并设置 `--target-n 2000000`。目标数为上限，实际保留量取决于清洗结果。已有文件的图层名可用 `ogrinfo -ro 文件名.gpkg` 查询。

[Python 提取脚本](../scripts/data/02_extract_buildings.py)使用可选的 pyrosm 和 Fiona。输入为 GeoParquet 或包含 WKB 的普通 Parquet 时，直接把文件传给 `--input`，省略 `--layer`。无坐标系的原始输入会按经纬度 EPSG:4326 解释。非分块路径需把输入读入内存。

预训练只读取二进制 `geometry` 列。生成的文件还保存 `utm_epsg`、`area`、`nverts`、`bucket` 及来源信息。不同 UTM 分区的坐标不能直接合并为一幅地图。需要地理叠加时请按每行的 `utm_epsg` 先进行坐标转换。

## Yan 建筑形状数据

[Figshare 数据记录 11742507](https://api.figshare.com/v2/articles/11742507) 同时包含数据和示例代码。下载脚本把压缩包放在 `shape_cls`，评测脚本读取 `building_shapes` 下的 Shapefile。已运行 `--minimal` 或 `--full` 时可以跳过下载命令。

```bash
bash scripts/data/01_download_data.sh --yan-only
unzip -n data/downstream/shape_cls/*.zip 'data/test_5010.*' \
    -d data/downstream/building_shapes
```

上述命令假设该目录中只有一个数据压缩包。请同时保留同名的 `.shp`、`.shx`、`.dbf` 等配套文件。分类加载器会根据 `valid` 与 `isT` 字段过滤无效对象和模板，再按 `name` 读取十类标签。更换数据或行顺序时请指定新的分类输出目录，避免复用旧划分。

## 跨城市迁移

[城市清单](../configs/transfer_cities.tsv)包含边界框和区域源文件。可以先在下载命令后加 `--only=japan_tokyo` 检查单城流程。完整对照使用全部城市。

```bash
BUILDING_FORMAT=GPKG bash scripts/data/04_download_transfer_city_samples.sh
python scripts/prepare_transfer_corpus.py \
    --input data/processed/transfer_buildings/*_buildings.gpkg \
    --per-city 50000 --output data/transfer/transfer_corpus_50k_city.parquet
python scripts/eval_transfer_invariance.py \
    --input data/transfer/transfer_corpus_50k_city.parquet \
    --ckpt runs/pretrain/last.ckpt --out runs/transfer_eval/metrics.csv
```

## 其他可选数据

- [SinoBF-1](https://zenodo.org/records/18844048) 的下载脚本需 aria2c。运行 `bash scripts/data/download_sinobf.sh --pinned` 使用清单中的版本。将需要的城市 Shapefile 和配套文件解压到 `data/downstream/sinobf_funccls/raw_cities/` 后运行 `python scripts/prepare_sinobf_funccls.py`。
- [字形生成](../scripts/prepare_glyph_dataset.py)从本机字体提取数字轮廓。字体集合会影响生成结果。
- [建筑群示例](https://github.com/xiongfengyan/gcnn)由下载脚本放在 `data/downstream/building_patterns/`。示例数据适合验证流程。
- [首都分析](../scripts/capitals/)使用世界银行的城市信息及 Overture 建筑数据。可选下载脚本中的 Overture 版本是历史参数，运行前请检查可用版本。

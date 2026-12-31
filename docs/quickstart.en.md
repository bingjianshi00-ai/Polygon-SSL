# Polygon-SSL · Self-supervised building footprint embeddings

[中文首页](../README.md) · [Data preparation](data.md) · [Experiments](experiments.md) · [Baseline sources](../baselines/README.md)

Polygon-SSL samples a polygon’s exterior ring, encodes normalized edge lengths, turning angles and radii, and applies a Transformer with cyclic relative position bias. The default encoder returns a 256-dimensional vector for each footprint. The training code supports masked reconstruction, contrastive learning and a joint objective.

## Try it on CPU

Run these commands from the repository root. The code has been tested on Linux with Python 3.10, PyTorch 2.10 and PyTorch Lightning 2.6.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/quickstart.py
python -m pytest tests/test_invariance.py -q
```

The [example](../examples/quickstart.py) generates 64 synthetic footprints, trains a smaller encoder for three steps, loads its checkpoint and checks two embeddings. Expect `Embeddings: (2, 256) | all finite`. The temporary files are removed on exit. These weights are only useful for testing the pipeline.

## Train and evaluate

Provide a Parquet file with one WKB polygon per row in a binary `geometry` column. Coordinates should use a metric projection. The default location is `data/pretrain/corpus.parquet`. The [single-device configuration](../configs/pretrain.yaml) assumes a batch of 1,024 and mixed bfloat16 precision. Adjust it to fit your dataset and hardware.

```bash
python scripts/pretrain.py --config configs/pretrain.yaml
bash scripts/data/01_download_data.sh --yan-only
unzip -n data/downstream/shape_cls/*.zip 'data/test_5010.*' \
    -d data/downstream/building_shapes
DATA=data/downstream/building_shapes/data/test_5010.shp
python scripts/eval_retrieval.py --ckpt runs/pretrain/last.ckpt --data "$DATA"
python scripts/linear_probe.py --ckpt runs/pretrain/last.ckpt --data "$DATA" --per-class 5
```

The default global descriptor includes log area. Set `data.tokenizer.global_mode` to `no_area` to zero that feature or `none` to zero all six global features before training. Evaluation reads tokenizer settings from the checkpoint.

The repository contains source code and configuration files. Datasets, pretrained weights and archived runs must be supplied separately. Only load checkpoints from trusted sources.

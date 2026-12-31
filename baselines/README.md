# 对照模型

基础训练、检索和分类无需下载其他模型。传统几何特征、傅里叶描述子、转角函数及两种监督基线的入口见[实验指南](../docs/experiments.md)。本目录提供额外模型的适配代码，第三方源码和权重需从原发布方取得。请遵守各项目的许可及引用要求。

## PolygonGNN

[评测脚本](../scripts/eval_polygongnn.py)从 `baselines/PolyGNN/` 导入 `model_new.py` 和 `util.py`。原实验的代码版本可用以下命令取得。

```bash
git clone https://github.com/dyu62/PolyGNN.git baselines/PolyGNN
git -C baselines/PolyGNN checkout --detach 47ed84985c5f94afb7b9f2f6a6b665438703d6d2
```

还需与当前 PyTorch 和 CUDA 构建匹配的 torchvision、torch-geometric、torch-scatter、torch-sparse。准备完成后执行 `python -m pytest -q -rs tests/test_glyph_and_cost.py`。若适配器测试被跳过，请检查上述代码和依赖是否到位。下载脚本放在 `data/downstream/polygnn_bench/` 的仓库用于基准数据，与这个导入路径用途不同。

## 外部预训练模型

[文件清单](weights/manifest.json)给出相对于 `baselines/weights/` 的路径、字节数和 SHA-256。只需按所用适配器准备文件。

| 实现 | 来源和本地输入 |
| --- | --- |
| [DI-SSL](di_ssl.py) | [Figshare](https://doi.org/10.6084/m9.figshare.32211402.v1) 的 seed 42 检查点。取 `state_dict` 中以 `backbone.1.` 开头的张量，去掉该前缀，保存为 `DI-SSL/seed42/backbone.pt`。 |
| [PolyMP-DSC](polymp_dsc.py) | [PolyMP](https://github.com/zexhuang/PolyMP/tree/1c8613a6c4e778c55a4f63f6dd6ceffca3b7e01d/save) 的字形监督权重，保存为 `PolyMP-DSC/glyph/frac0.8/epoch100.pt`。 |
| [PSRT](psrt.py) | [Shape model hub](https://github.com/ccgisbak/Shape_model_hub/tree/4b3f49906e4c8f429e013c76cece22eb921e6a08) 的 PSRT 权重、配置和词表分别放在 `PSRT/pytorch_model.bin`、`PSRT/config.json`、`PSRT/vocab.txt`。 |

DI-SSL 的骨干文件由原检查点转换得到，序列化版本和保存方式可能影响文件摘要。统一对照会严格校验清单，只接受匹配的文件。请只加载可信来源的模型。

[统一评测](../scripts/run_unified_shape.py)依赖纯边界消融生成的 Yan 评测计划、三个 `contrast_clean` 检查点和完整的 15 城抽样计划。城市计划包含 `runs/city_transfer_v1/plan/run.json` 和同目录的 `query_plan.csv`，由 `python scripts/eval_city_transfer.py --out runs/city_transfer_v1/plan` 在具备历史输入时生成。全部文件就绪后，用 `python scripts/run_unified_shape.py check --device cpu` 核验输入。

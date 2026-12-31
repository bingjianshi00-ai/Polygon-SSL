# 训练与评测指南

先完成[数据准备](data.md)。只想检查环境时，运行 `python examples/quickstart.py` 即可。所有命令均从仓库根目录执行。实验脚本以 Linux 为主，部分使用 Bash 和文件锁。

## 选择配置

| 配置 | 用途 | 默认输出 |
| --- | --- | --- |
| [pretrain_smoke.yaml](../configs/pretrain_smoke.yaml) | 单 GPU，3 步，检查真实数据与模型是否衔接 | `runs/pretrain_smoke/` |
| [pretrain.yaml](../configs/pretrain.yaml) | 单设备，掩码重建和对比学习，全局特征开启 | `runs/pretrain/` |
| [pretrain_4gpu.yaml](../configs/pretrain_4gpu.yaml) | 四卡分布式联合预训练，每卡 768 条 | `runs/pretrain_4gpu/` |
| [pretrain_con_4gpu.yaml](../configs/pretrain_con_4gpu.yaml) | 四卡纯对比学习，无掩码，全局特征置零 | `runs/pretrain_con_4gpu/` |
| [pretrain_4gpu_no_area.yaml](../configs/pretrain_4gpu_no_area.yaml) | 四卡训练，移除对数面积输入 | `runs/pretrain_4gpu_no_area/` |
| [pretrain_4gpu_global_none.yaml](../configs/pretrain_4gpu_global_none.yaml) | 四卡联合训练，全局特征全部置零 | `runs/pretrain_4gpu_global_none/` |

修改配置时保持 `data.tokenizer.n_points` 与 `model.n_points` 一致。关闭 `use_radius` 后，将 `model.d_in` 改为 3。CPU 试跑可设置 `accelerator: cpu`、`devices: 1`、`precision: 32-true` 和 `data.num_workers: 0`，并使用小批次。建议为每个新实验分配独立的 `run_dir`。

```bash
python scripts/pretrain.py --config configs/pretrain.yaml
# 训练中断后从已保存的检查点恢复
python scripts/pretrain.py --config configs/pretrain.yaml --resume runs/pretrain/last.ckpt
```

纯对比学习的独立配置沿用 `contrast_clean` 的模型与优化参数，使用普通训练入口划分数据。需要在多个方法间固定同一份训练样本和评测对象时，使用下方的消融流程。保留的 `pretrain_5gpu.yaml` 是旧实验文件名，实际设备数以 YAML 为准。

## 形状检索与分类

- [检索脚本](../scripts/eval_retrieval.py)默认抽取至多 2,000 个对象，对比旋转、缩放、沿边加点和移动起点前后的表征。R@1 和 R@5 衡量能否找回原对象，并列按期望命中率计。类别 mAP 在排序前排除自身。
- [分类脚本](../scripts/linear_probe.py)按类别划分约 60% 训练、20% 验证、20% 测试。省略 `--per-class` 使用全部训练标签，`--finetune` 解冻编码器，`--scratch` 从头训练且不传入 `--ckpt`。
- [传统描述子](../scripts/eval_classic_shape_baselines.py)和 [CNN、GCN](../scripts/eval_deep_baselines.py)可独立运行。外部模型见[对照模型说明](../baselines/README.md)。

```bash
DATA=data/downstream/building_shapes/data/test_5010.shp
python scripts/linear_probe.py --data "$DATA" --ckpt runs/pretrain/last.ckpt \
    --finetune --per-class 10 --run-dir runs/ft10
python scripts/linear_probe.py --data "$DATA" --scratch --per-class 10 --run-dir runs/scratch10
python scripts/eval_classic_shape_baselines.py --data "$DATA" --descriptors fourier
python scripts/eval_deep_baselines.py --data "$DATA" --device cpu --seeds 42
```

批量流程见 [scripts/suites/](../scripts/suites/)。可通过 `CKPT`、`DATA`、`OUT_DIR` 指定路径。部分脚本会重建结果 CSV，请为新实验选择空目录。推理时临时切换全局特征的实验与重新训练不同，前者需要显式传入 `--allow-tokenizer-override`。

## 敏感性分析和组件消融

准备好预训练语料、Yan 数据和迁移语料后，执行一次 `--prepare-data`，生成固定的划分、样本编号及文件校验信息。生成的文件放在本地 `configs/` 子目录和 `runs/` 下。数据或代码更改后请使用新的实验目录。

```bash
python scripts/prepare_sensitivity.py --prepare-data
python scripts/run_sensitivity.py --stage scan --config-ids n064_r40 --seeds 42

python scripts/prepare_ablation.py --fresh
python scripts/run_ablation.py --stage smoke --config-ids contrast_clean

python scripts/prepare_none_finetune_ablation.py
python scripts/run_none_finetune_ablation.py --stage train --config-ids contrast_clean --seeds 42
```

上述 `run_*` 命令只预览任务，添加 `--execute` 才会启动对应训练。固定协议使用四张 GPU，敏感性分析包含 13 组参数与 3 个预训练种子。组件消融比较联合损失、两种对比学习、仅重建、线性位置偏置与等弧长采样。带 `experiment` 字段的配置依赖已生成的协议文件。

## 扩展实验的输入限制

| 脚本 | 运行前需要准备的内容 |
| --- | --- |
| `eval_transfer_invariance.py` | 任意兼容的预训练检查点和带 `source_city` 的迁移语料，可直接用于新实验 |
| `eval_local_geometry.py`、`eval_occlusion.py`、`eval_figure2.py` | 纯边界消融的训练与冻结检索记录、对应的样本协议和权重 |
| `eval_city_transfer.py`、`eval_glyph_probes.py`、`eval_matched_cost.py` | 历史实验指定的输入与权重，脚本会核验文件摘要 |
| `run_unified_shape.py` | 完整的 Yan 划分、城市抽样计划、三个预训练种子及外部模型权重 |
| `scripts/capitals/eval_*.py` | 固定的首都样本、描述子与对照结果，清单见 [_capital_inputs.py](../scripts/capitals/_capital_inputs.py) |

这些历史输入未随代码发布。使用自有数据时，优先选择接受命令行路径的通用入口。字形和 SinoBF 的扩展脚本中也有历史权重路径，运行前请检查各自的 `MODELS` 设置。

[绘图脚本](../scripts/figures/)需要相应的语料或结果文件，部分依赖中文字体和可选包。研究区域图中的地理范围与样本数对应原始实验。更新地图时请同步调整图中常量。模型结构图可单独用 `python scripts/figures/plot_model_architecture.py` 生成到 `runs/figures/`。

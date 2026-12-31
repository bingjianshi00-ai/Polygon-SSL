# Polygon-SSL · 建筑轮廓的自监督表征学习

[English quickstart](docs/quickstart.en.md) · [数据准备](docs/data.md) · [实验指南](docs/experiments.md) · [对照模型](baselines/README.md)

Polygon-SSL 用多边形外环学习建筑形状表征。默认编码器沿边界采样 64 个点，将每个点的归一化边长、转角正弦与余弦、归一化半径送入带循环相对位置偏置的 Transformer，输出 **256 维向量**。这些向量可用于形状检索、少样本分类和跨城市比较。

## 在 CPU 上试跑

在仓库根目录执行以下命令。已验证的环境为 Linux、Python 3.10、PyTorch 2.10 和 PyTorch Lightning 2.6。使用 GPU 时，可先安装与硬件匹配的 PyTorch。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/quickstart.py
```

[示例](examples/quickstart.py)在临时目录创建 64 个合成 L 形轮廓，用两层编码器训练 3 步，再从检查点加载模型。成功时最后一行显示 `Embeddings: (2, 256) | all finite`。运行结束后自动清理临时数据和权重。这个示例用于验证流程，不能衡量检索质量。

## 使用自己的数据

预训练数据是一个 Parquet 文件，每行的 `geometry` 列存储一个以米为单位的 WKB 多边形。已有此格式的文件时，将它放到 `data/pretrain/corpus.parquet`。从 OSM 提取建筑或准备 Yan 形状数据的步骤见[数据准备](docs/data.md)。

```bash
# 用真实语料做单 GPU 短试跑
python scripts/pretrain.py --config configs/pretrain_smoke.yaml

# 使用默认配置训练，权重保存至 runs/pretrain/
python scripts/pretrain.py --config configs/pretrain.yaml
```

默认配置面向大规模语料，单批 1,024 条。使用较小数据集或显存有限时，请调小 `data.batch_size`，确保训练集至少能组成一个完整批次。

### 提取向量

下例使用自己训练的检查点。读取检查点时会反序列化训练状态，请只加载可信文件。

```python
from shapely.geometry import Polygon
from examples.quickstart import embed

building = Polygon([(0, 0), (12, 0), (12, 4), (5, 4), (5, 9), (0, 9)])
z = embed("runs/pretrain/last.ckpt", [building])
print(z.shape)  # torch.Size([1, 256])
```

### 评测

准备好 Yan 数据和预训练权重后，下面两条命令分别评估几何变换下的检索表现和每类 5 个训练标签的线性分类表现。分类时冻结编码器，添加 `--finetune` 即可联合微调。

```bash
DATA=data/downstream/building_shapes/data/test_5010.shp
CKPT=runs/pretrain/last.ckpt
python scripts/eval_retrieval.py --ckpt "$CKPT" --data "$DATA" \
    --metrics-csv runs/retrieval.csv
python scripts/linear_probe.py --ckpt "$CKPT" --data "$DATA" \
    --per-class 5 --results-csv runs/probe.csv
```

## 模型与尺度信息

![从外环采样、共享编码器联合预训练到下游表征提取的流程图](docs/assets/architecture.svg)

默认预训练结合掩码重建和对比学习。同一个轮廓的两个增强视图共享编码器，重建头只预测被掩码位置的边长和转角。下游任务取 `[CLS]` 位置的向量。[实验指南](docs/experiments.md)也提供纯对比学习配置。

边界特征经过归一化，但默认全局特征中包含对数面积。比较不同尺度的形状时，请根据研究问题选择 `data.tokenizer.global_mode`。

| 取值 | 编码器接收的全局信息 |
| --- | --- |
| `full` | 对数面积、紧凑度、矩形度、长宽比、凸度和顶点数的对数 |
| `no_area` | 对数面积置零，保留其余五项 |
| `none` | 六项全部置零，只从边界获取样本信息 |

## 代码和测试

| 目录 | 内容 |
| --- | --- |
| [polygon_ssl/](polygon_ssl/) | 分词、数据读取、循环 Transformer、预训练与分类模块 |
| [configs/](configs/) | 训练配置、迁移城市范围和可选数据源清单 |
| [scripts/](scripts/) | 训练、评测、数据处理、实验批处理及绘图脚本 |
| [baselines/](baselines/) | 第三方模型的适配代码与权重来源 |
| [tests/](tests/) | 几何性质、检查点、训练、评测与统计方法的测试 |

```bash
python -m pytest tests/test_invariance.py -q
python -m pytest tests -q -rs
```

完整测试含多进程 CPU 训练，需要本机进程间通信。PolygonGNN 测试依赖可选模块。仓库不含数据集、模型权重或历史实验归档。数据来源、第三方组件和需要额外输入的实验详见上述指南。

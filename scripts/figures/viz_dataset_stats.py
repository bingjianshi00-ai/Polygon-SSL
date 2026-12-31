#!/usr/bin/env python
"""Figure F2: dataset-statistics panel.

(a) pretraining sample count per European country;
(b) building footprint area (log10 m^2) distribution by country;
(c) raw vertex-count distribution of the pretraining corpus;
(d) transfer sample count per city, coloured by macro-region.

Uses only the `area`, `nverts`, `source_country`, `source_city` columns.
Writes runs/figures/dataset_stats.{png,pdf}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _pltcjk import setup_cjk
setup_cjk()

REGION_COLORS = {
    "australia": "#1f77b4", "brazil": "#2ca02c", "china": "#d62728",
    "egypt": "#9467bd", "japan": "#ff7f0e", "singapore": "#17becf", "usa": "#8c564b",
}
CN = {"france": "法国", "germany": "德国", "italy": "意大利",
      "great_britain": "英国", "netherlands": "荷兰"}


def main():
    sns.set_style("whitegrid")
    setup_cjk()  # re-apply: seaborn's set_style resets the font family
    pre = pd.read_parquet("data/pretrain/corpus.parquet",
                          columns=["area", "nverts", "source_country"])
    tr = pd.read_parquet("data/transfer/transfer_corpus_50k_city.parquet",
                         columns=["source_city", "source_region"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    order = ["france", "germany", "italy", "great_britain", "netherlands"]

    order = [key for key in order if key in set(pre["source_country"])]
    # (a) per-country counts
    cnt = pre["source_country"].value_counts().reindex(order)
    axes[0, 0].bar([CN[c] for c in order], cnt.values / 1e3,
                   color="#e8a33d", edgecolor="#7f5500")
    axes[0, 0].set_ylabel("建筑数 (千栋)")
    axes[0, 0].set_title(f"(a) 预训练语料的各国样本量（共 {len(pre):,} 栋）")
    for i, v in enumerate(cnt.values):
        axes[0, 0].text(i, v / 1e3 + 8, f"{v/1e3:.0f}k", ha="center", fontsize=8)

    # (b) area distribution by country (sample for speed)
    samp = (pre.groupby("source_country", group_keys=False)
              .sample(n=min(30000, int(pre["source_country"].value_counts().min())), random_state=0))
    samp["logA"] = np.log10(samp["area"].clip(lower=1))
    samp["国家"] = samp["source_country"].map(CN)
    sns.violinplot(data=samp, x="国家", y="logA", order=[CN[c] for c in order],
                   hue="国家", palette="YlOrBr", legend=False, cut=0,
                   inner="quartile", ax=axes[0, 1])
    axes[0, 1].set_ylabel("足迹面积 log10(m²)")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_title("(b) 建筑足迹面积分布（按国家）")

    # (c) vertex-count distribution
    nv = pre["nverts"].clip(upper=40)
    axes[1, 0].hist(nv, bins=np.arange(3, 42) - 0.5, color="#4c72b0", edgecolor="white")
    axes[1, 0].set_xlabel("原始外边界顶点数（截断于 40）")
    axes[1, 0].set_ylabel("建筑数")
    axes[1, 0].set_title(f"(c) 顶点数分布（中位数 {int(pre['nverts'].median())}）")

    # (d) transfer city counts
    tc = tr["source_city"].value_counts().sort_values(ascending=True)
    reg = tr.drop_duplicates("source_city").set_index("source_city")["source_region"]
    colors = [REGION_COLORS[reg[c]] for c in tc.index]
    labels = [c.split("_", 1)[-1].replace("_", " ").title() for c in tc.index]
    axes[1, 1].barh(labels, tc.values / 1e3, color=colors, edgecolor="black", linewidth=0.4)
    axes[1, 1].set_xlabel("建筑数 (千栋)")
    axes[1, 1].set_title(f"(d) 迁移评估集的各城市样本量（共 {len(tr):,} 栋，按大区着色）")
    axes[1, 1].tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    out = Path("runs/figures/dataset_stats.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()

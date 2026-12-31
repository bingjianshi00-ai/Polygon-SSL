#!/usr/bin/env python
"""Figure F3: building-footprint gallery.

A normalized grid of real footprints: three row-blocks -- European pretraining
countries, representative transfer cities, and SinoBF building types -- each
sampled and drawn after centroid-centering + extent-normalization, to show the
morphological diversity the encoder must handle across regions and tasks.

Writes runs/figures/footprint_gallery.{png,pdf}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _pltcjk import setup_cjk
setup_cjk()

NCOL = 8
SEED = 3

PRE_CN = {"france": "法国", "germany": "德国", "italy": "意大利",
          "great_britain": "英国", "netherlands": "荷兰"}
CITIES = {"japan_tokyo": "东京", "china_beijing": "北京", "brazil_sao_paulo": "圣保罗",
          "egypt_cairo": "开罗", "australia_sydney": "悉尼", "usa_los_angeles": "洛杉矶"}
SINO_CN = {"Residential": "居住", "Commercial": "商业", "Educational": "教育",
           "Sport and art": "文体", "Industrial": "工业"}


def largest(geom):
    g = shapely.from_wkb(geom) if isinstance(geom, (bytes, bytearray)) else geom
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda p: p.area)
    return g


def draw(ax, poly, color):
    pts = np.asarray(poly.exterior.coords)
    pts = pts - pts.mean(0)
    pts = pts / (2 * (np.abs(pts).max() + 1e-9))
    ax.fill(pts[:, 0], pts[:, 1], facecolor=color, edgecolor="black", linewidth=0.5)
    ax.set_xlim(-0.62, 0.62); ax.set_ylim(-0.62, 0.62)
    # square box + equal x/y data range => undistorted shapes that fill the cell,
    # without set_aspect('equal') (which fights the multi-row layout).
    ax.set_box_aspect(1)
    ax.axis("off")


def collect_rows():
    """Return ordered list of (row_label, block_label_or_None, [geoms], color)."""
    rng = np.random.default_rng(SEED)
    rows = []
    # block 1: pretraining countries
    pre = pd.read_parquet("data/pretrain/corpus.parquet", columns=["geometry", "source_country"])
    for i, (k, cn) in enumerate(PRE_CN.items()):
        sub = pre[pre.source_country == k].sample(NCOL, random_state=int(rng.integers(1 << 30)))
        rows.append((cn, "预训练国（欧洲 OSM）" if i == 0 else None,
                     [largest(g) for g in sub.geometry], "#e8a33d"))
    # block 2: transfer cities
    tr = pd.read_parquet("data/transfer/transfer_corpus_50k_city.parquet",
                         columns=["geometry", "source_city"])
    for i, (k, cn) in enumerate(CITIES.items()):
        sub = tr[tr.source_city == k].sample(NCOL, random_state=int(rng.integers(1 << 30)))
        rows.append((cn, "迁移城市（跨区域 OSM）" if i == 0 else None,
                     [largest(g) for g in sub.geometry], "#4c72b0"))
    # block 3: SinoBF types
    sb = pd.read_parquet("data/downstream/sinobf_funccls/sinobf_5cls_corpus.parquet",
                         columns=["geometry", "label"])
    sb["geometry"] = sb["geometry"].apply(lambda b: shapely.force_2d(shapely.from_wkb(b)))
    for i, (k, cn) in enumerate(SINO_CN.items()):
        sub = sb[sb.label == k].sample(NCOL, random_state=int(rng.integers(1 << 30)))
        rows.append((cn, "SinoBF 建筑类型（中国）" if i == 0 else None,
                     [largest(g) for g in sub.geometry], "#c44e52"))
    return rows


def main():
    rows = collect_rows()
    nrow = len(rows)
    fig, axes = plt.subplots(nrow, NCOL, figsize=(NCOL * 1.25, nrow * 1.25))
    for r, (label, block, geoms, color) in enumerate(rows):
        for c in range(NCOL):
            draw(axes[r, c], geoms[c], color)
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center",
                              fontsize=10, labelpad=12)
        axes[r, 0].axis("on")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        for sp in axes[r, 0].spines.values():
            sp.set_visible(False)
        if block:
            axes[r, 0].annotate(block, xy=(0, 1.18), xycoords="axes fraction",
                                fontsize=12, fontweight="bold", color=color)
    fig.suptitle("建筑足迹样本图廊（质心居中 + 范围归一化）", fontsize=14, y=0.995)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.975, bottom=0.008,
                        wspace=0.12, hspace=0.45)
    out = Path("runs/figures/footprint_gallery.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print("wrote", out, f"({nrow} rows x {NCOL} cols)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Figure F6: embedding shape atlas.

PCA-projects the frozen 256-d transfer-city embeddings to 2D and draws each
building's real footprint outline at its embedding position (grid-thinned so
thumbnails don't overlap), coloured by macro-region. This turns the abstract
embedding space into a literal "morphology map": nearby thumbnails are
morphologically similar regardless of city, visualizing the continuous shape
space the encoder learns.

Reuses runs/transfer_eval/transfer_embeddings_5k_city.npz (+ meta) and the
transfer corpus geometry. Writes runs/figures/shape_atlas.{png,pdf}.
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
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _pltcjk import setup_cjk
setup_cjk()

REGION_COLORS = {
    "australia": "#1f77b4", "brazil": "#2ca02c", "china": "#d62728",
    "egypt": "#9467bd", "japan": "#ff7f0e", "singapore": "#17becf", "usa": "#8c564b",
}
REGION_CN = {"australia": "澳大利亚", "brazil": "巴西", "china": "中国",
             "egypt": "埃及", "japan": "日本", "singapore": "新加坡", "usa": "美国"}
GX, GY = 26, 18  # thinning grid


def grid_thin(u):
    cell = np.floor(u * [GX, GY]).astype(int).clip(0, [GX - 1, GY - 1])
    center = (cell + 0.5) / [GX, GY]
    d = ((u - center) ** 2).sum(1)
    chosen = {}
    for i in range(len(u)):
        k = (int(cell[i, 0]), int(cell[i, 1]))
        if k not in chosen or d[i] < d[chosen[k]]:
            chosen[k] = i
    return list(chosen.values())


def main():
    z = np.load("runs/transfer_eval/transfer_embeddings_5k_city.npz")
    emb, ridx = z["embeddings"], z["row_index"]
    meta = pd.read_parquet("runs/transfer_eval/transfer_embeddings_5k_city_meta.parquet",
                           columns=["source_region"])
    region = meta["source_region"].to_numpy()

    pca = PCA(n_components=2, random_state=0).fit(emb)
    xy = pca.transform(emb)
    mins, maxs = xy.min(0), xy.max(0)
    u = (xy - mins) / (maxs - mins + 1e-9)
    idx = grid_thin(u)
    print(f"selected {len(idx)} thumbnails of {len(emb)}")

    geom_col = pd.read_parquet("data/transfer/transfer_corpus_50k_city.parquet",
                               columns=["geometry"])["geometry"]

    fig, ax = plt.subplots(figsize=(13, 9))
    # faint density backdrop
    for r, c in REGION_COLORS.items():
        m = region == r
        ax.scatter(xy[m, 0], xy[m, 1], s=3, c=c, alpha=0.06, linewidths=0, zorder=1)

    thumb = 0.032 * (maxs[0] - mins[0])
    for i in idx:
        g = shapely.from_wkb(geom_col.iloc[int(ridx[i])])
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda p: p.area)
        pts = np.asarray(g.exterior.coords)
        pts = pts - pts.mean(0)
        pts = pts / (2 * (np.abs(pts).max() + 1e-9)) * thumb
        pts = pts + xy[i]
        col = REGION_COLORS.get(region[i], "#888")
        ax.fill(pts[:, 0], pts[:, 1], facecolor=col, edgecolor="black",
                linewidth=0.4, alpha=0.92, zorder=3)

    ax.set_xlabel("PCA-1"); ax.set_ylabel("PCA-2")
    ax.set_aspect("equal")
    ax.set_title("Embedding 形状图谱：冻结编码器嵌入的 PCA 投影上绘制真实建筑轮廓（按大区着色）",
                 fontsize=12)
    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=c,
                      markeredgecolor="k", markersize=9, label=REGION_CN[r])
               for r, c in REGION_COLORS.items()]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=2, framealpha=0.92)
    fig.tight_layout()
    out = Path("runs/figures/shape_atlas.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()

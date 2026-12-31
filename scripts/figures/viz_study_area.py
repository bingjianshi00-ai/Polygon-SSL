#!/usr/bin/env python
"""Figure F1: study-area & data-coverage world map.

European pretraining countries are drawn as a choropleth (fill = building count);
the 15 transfer cities as circles (size = sample count, colour = macro-region);
the 8 SinoBF downstream cities as triangles. One map conveys the
Europe-train -> global-transfer -> China-downstream geographic setup.

Writes only to runs/figures/study_area.{png,pdf}.
"""

from __future__ import annotations

from pathlib import Path

import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _pltcjk import setup_cjk
setup_cjk()
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from shapely.geometry import Point

ROBIN = "ESRI:54030"
NE = "data/geo/ne_110m_admin_0_countries.geojson"

PRETRAIN = {  # NE NAME -> building count
    "France": 726611, "Germany": 588256, "Italy": 262762,
    "United Kingdom": 242190, "Netherlands": 180181,
}
# transfer city -> (lon, lat, count, region)
TRANSFER = {
    "Melbourne": (144.96, -37.81, 50000, "australia"),
    "Sydney": (151.21, -33.87, 50000, "australia"),
    "Brasilia": (-47.93, -15.78, 50000, "brazil"),
    "Rio": (-43.20, -22.91, 50000, "brazil"),
    "Sao Paulo": (-46.63, -23.55, 50000, "brazil"),
    "Beijing": (116.41, 39.90, 50000, "china"),
    "Shanghai": (121.47, 31.23, 50000, "china"),
    "Shenzhen": (114.06, 22.54, 50000, "china"),
    "Cairo": (31.24, 30.04, 50000, "egypt"),
    "Alexandria": (29.92, 31.20, 27090, "egypt"),
    "Osaka": (135.50, 34.69, 50000, "japan"),
    "Tokyo": (139.69, 35.69, 50000, "japan"),
    "Singapore": (103.82, 1.35, 50000, "singapore"),
    "Los Angeles": (-118.24, 34.05, 50000, "usa"),
    "San Francisco": (-122.42, 37.77, 50000, "usa"),
}
SINOBF = {  # downstream type-classification cities (China)
    "Nanjing": (118.80, 32.06), "Taiyuan": (112.55, 37.87),
    "Shenzhen ": (114.06, 22.54), "Urumqi": (87.62, 43.83),
    "Luoyang": (112.45, 34.62), "Guiyang": (106.63, 26.65),
    "Anshan": (122.99, 41.11), "Xiamen": (118.09, 24.48),
}
REGION_COLORS = {
    "australia": "#1f77b4", "brazil": "#2ca02c", "china": "#d62728",
    "egypt": "#9467bd", "japan": "#ff7f0e", "singapore": "#17becf", "usa": "#8c564b",
}


def to_robin(lon, lat):
    g = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(ROBIN)
    return g.x.iloc[0], g.y.iloc[0]


def main():
    world = gpd.read_file(NE).to_crs(ROBIN)
    world = world[world["NAME"] != "Antarctica"]
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_facecolor("#eef4f8")
    world.plot(ax=ax, color="#e8e8e8", edgecolor="white", linewidth=0.4, zorder=1)

    # pretrain choropleth
    pt = world[world["NAME"].isin(PRETRAIN)].copy()
    pt["count"] = pt["NAME"].map(PRETRAIN)
    norm = Normalize(vmin=150000, vmax=750000)
    pt.plot(ax=ax, column="count", cmap="YlOrBr", norm=norm,
            edgecolor="#7f5500", linewidth=0.6, zorder=3)

    # transfer cities (size = count, colour = region)
    for name, (lon, lat, cnt, reg) in TRANSFER.items():
        x, y = to_robin(lon, lat)
        ax.scatter(x, y, s=40 + cnt / 50000 * 150, c=REGION_COLORS[reg],
                   edgecolors="black", linewidths=0.6, alpha=0.9, zorder=5)
        ax.annotate(name, (x, y), xytext=(5, 4), textcoords="offset points",
                    fontsize=6.5, color="#222", zorder=6)
    # SinoBF cities (triangles)
    for name, (lon, lat) in SINOBF.items():
        x, y = to_robin(lon, lat)
        ax.scatter(x, y, s=85, marker="^", c="none", edgecolors="#b1003a",
                   linewidths=1.3, zorder=7)

    # legends
    sm = ScalarMappable(norm=norm, cmap="YlOrBr"); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.022, pad=0.01)
    cb.set_label("预训练建筑数 / 国", fontsize=9)
    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor="#e8a33d",
                      markeredgecolor="#7f5500", markersize=10, label="预训练国 (欧洲 5 国)")]
    handles += [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                       markeredgecolor="k", markersize=8, label=f"迁移城市: {r}")
                for r, c in REGION_COLORS.items()]
    handles += [Line2D([0], [0], marker="^", color="w", markerfacecolor="none",
                       markeredgecolor="#b1003a", markersize=10, label="SinoBF 下游城市 (8)")]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5, ncol=2,
              framealpha=0.92, borderpad=0.6)
    ax.set_axis_off()
    ax.set_title("研究区与数据覆盖：欧洲预训练 → 15 城跨区域迁移 → 中国 SinoBF 下游",
                 fontsize=12)
    fig.tight_layout()
    out = Path("runs/figures/study_area.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()

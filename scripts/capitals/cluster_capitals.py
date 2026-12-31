#!/usr/bin/env python
"""Global morphological typology of national capitals from building footprints.

Each capital's sampled Overture footprints are embedded with the frozen full
model; a shared shape-vocabulary (k-means prototypes) gives a "bag-of-shapes"
histogram, concatenated with log-area scale percentiles. City descriptors are
standardized and clustered (Ward). The morphological clusters are then validated
against external covariates from the World Bank (income group, region) via
ARI/NMI and a Spearman test of footprint scale vs. income.

Outputs runs/ijgis_next/capitals/ (clusters, validation) and
runs/figures/capitals_{map,dendrogram}.png.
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
import torch
import geopandas as gpd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.stats import spearmanr
from shapely.geometry import Point, Polygon
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from _pltcjk import setup_cjk
from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig

setup_cjk()
CKPT = "runs/pretrain_5gpu/step0078000-val1.9561.ckpt"
NE = "data/geo/ne_110m_admin_0_countries.geojson"
ROBIN = "ESRI:54030"
K = 64           # shape-vocabulary size
NCLUST = 7
N_PER = 3000     # buildings per capital used (subsample of the download)
SEED = 0
INCOME_ORD = {"Low income": 0, "Lower middle income": 1,
              "Upper middle income": 2, "High income": 3}


def largest(g):
    return max(g.geoms, key=lambda p: p.area) if g.geom_type == "MultiPolygon" else g


@torch.no_grad()
def embed(metric_polys, device, bs=4096):
    enc, hp = load_pretrained_encoder(CKPT); enc.eval().to(device)
    tok = PolygonTokenizer(TokenizerConfig(n_points=hp.get("n_points", 64),
                           use_radius=hp.get("d_in", 4) == 4, global_mode="full"))
    out = []
    for i in range(0, len(metric_polys), bs):
        feats = [tok(g) for g in metric_polys[i:i + bs]]
        tk = torch.from_numpy(np.stack([f[0] for f in feats])).to(device)
        gf = torch.from_numpy(np.stack([f[1] for f in feats])).to(device)
        out.append(enc.embed(tk, gf).cpu().numpy())
        if (i // bs) % 20 == 0:
            print(f"  embedded {i+len(feats)}/{len(metric_polys)}", flush=True)
    return np.concatenate(out)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = pd.read_csv("data/capitals/capitals_meta.csv")
    cov = meta.set_index("capital")[["country", "iso3", "lon", "lat", "wb_region", "income_group"]]

    cache = Path("runs/ijgis_next/capitals/emb_cache.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        emb, logarea, cap_arr = z["emb"], z["logarea"], z["cap"]
        print(f"loaded cached embeddings: {emb.shape}")
    else:
        df = pd.read_parquet("data/capitals/capitals_buildings.parquet")
        df = (df.groupby("capital", group_keys=False)
                .apply(lambda g: g.sample(min(N_PER, len(g)), random_state=SEED)))
        df = df.reset_index(drop=True)
        polys, logarea, caps_keep = [], [], []
        for b, cap in zip(df["geometry"].to_numpy(), df["capital"].to_numpy()):
            try:
                g = largest(shapely.force_2d(shapely.from_wkb(bytes(b))))
                if g.geom_type != "Polygon" or not g.is_valid or len(g.exterior.coords) < 4:
                    continue
                xy = np.asarray(g.exterior.coords).copy()
                lat0 = xy[:, 1].mean()
                xy[:, 0] *= 111320.0 * np.cos(np.radians(lat0)); xy[:, 1] *= 110540.0
                mp = Polygon(xy)
                if mp.area < 1:
                    continue
                polys.append(mp); logarea.append(np.log10(mp.area)); caps_keep.append(cap)
            except Exception:
                pass
        cap_arr = np.array(caps_keep)
        print(f"embedding {len(polys)} footprints across {len(set(caps_keep))} capitals ...", flush=True)
        emb = embed(polys, device)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        logarea = np.asarray(logarea)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=emb, logarea=logarea, cap=cap_arr)

    MIN_BLDG = 1500  # drop capitals with too few footprints for a reliable descriptor
    counts = pd.Series(cap_arr).value_counts()
    caps = sorted(c for c in pd.unique(cap_arr)
                  if c in cov.index and counts.get(c, 0) >= MIN_BLDG)
    dropped = [c for c in pd.unique(cap_arr) if c in cov.index and counts.get(c, 0) < MIN_BLDG]
    print(f"using {len(caps)} capitals (dropped {len(dropped)} with <{MIN_BLDG} footprints: {dropped})")
    rng = np.random.default_rng(SEED)
    idx_by_cap = {c: np.where(cap_arr == c)[0] for c in caps}

    # shape vocabulary + bag-of-shapes + scale percentiles
    pool = np.concatenate([emb[rng.choice(v, min(1500, len(v)), replace=False)] for v in idx_by_cap.values()])
    km = KMeans(n_clusters=K, random_state=SEED, n_init=6).fit(pool)
    H = np.zeros((len(caps), K)); scale = np.zeros((len(caps), 5)); med_area = np.zeros(len(caps))
    for i, c in enumerate(caps):
        a = km.predict(emb[idx_by_cap[c]])
        H[i] = np.bincount(a, minlength=K) / len(a)
        scale[i] = np.percentile(logarea[idx_by_cap[c]], [10, 30, 50, 70, 90])
        med_area[i] = float(np.median(10 ** logarea[idx_by_cap[c]]))

    def z(X):
        return (X - X.mean(0)) / (X.std(0) + 1e-9)
    feat = np.concatenate([z(H), 1.5 * z(scale)], axis=1)
    Z = linkage(feat, method="ward")
    clusters = fcluster(Z, t=NCLUST, criterion="maxclust")

    Path("runs/figures").mkdir(parents=True, exist_ok=True)
    out_dir = Path("runs/ijgis_next/capitals"); out_dir.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame({"capital": caps, "cluster": clusters, "median_area_m2": med_area.round(1)})
    res = res.join(cov, on="capital")
    res = res.sort_values(["cluster", "median_area_m2"])
    res.to_csv(out_dir / "capital_clusters.csv", index=False)

    # ---------------- external validation ----------------
    inc = res["income_group"].map(INCOME_ORD).to_numpy()
    reg = res["wb_region"].to_numpy()
    cl = res["cluster"].to_numpy()
    ari_inc = adjusted_rand_score(inc, cl); nmi_inc = normalized_mutual_info_score(inc, cl)
    ari_reg = adjusted_rand_score(reg, cl); nmi_reg = normalized_mutual_info_score(reg, cl)
    rho, pval = spearmanr(res["median_area_m2"], inc)
    val = pd.DataFrame([
        {"comparison": "clusters vs income group", "ARI": round(ari_inc, 3), "NMI": round(nmi_inc, 3)},
        {"comparison": "clusters vs WB region", "ARI": round(ari_reg, 3), "NMI": round(nmi_reg, 3)},
    ])
    val.to_csv(out_dir / "validation.csv", index=False)

    # per-cluster profile
    prof = (res.groupby("cluster")
              .agg(n=("capital", "size"), median_area=("median_area_m2", "median"),
                   top_income=("income_group", lambda s: s.mode().iat[0]),
                   top_region=("wb_region", lambda s: s.mode().iat[0]))
              .reset_index())
    prof.to_csv(out_dir / "cluster_profile.csv", index=False)

    print("\n=== external validation ===")
    print(val.to_string(index=False))
    print(f"Spearman(median footprint area, income rank) = {rho:.3f}  (p={pval:.2e})")
    print("\n=== cluster profile ===")
    print(prof.to_string(index=False))
    print("\n=== cluster x income cross-tab ===")
    print(pd.crosstab(res["cluster"], res["income_group"]).to_string())

    # ---------------- figures ----------------
    cmap = plt.get_cmap("tab10")
    # world map
    world = gpd.read_file(NE).to_crs(ROBIN); world = world[world.NAME != "Antarctica"]
    fig, ax = plt.subplots(figsize=(14, 7)); ax.set_facecolor("#eef4f8")
    world.plot(ax=ax, color="#ececec", edgecolor="white", linewidth=0.4)
    rmap = res.set_index("capital")
    for c in caps:
        p = gpd.GeoSeries([Point(cov.loc[c, "lon"], cov.loc[c, "lat"])], crs=4326).to_crs(ROBIN)
        ax.scatter(p.x.iloc[0], p.y.iloc[0], s=42, color=cmap((rmap.loc[c, "cluster"] - 1) % 10),
                   edgecolors="black", linewidths=0.4, zorder=4)
    ax.set_axis_off()
    ax.set_title(f"全球 {len(caps)} 国首都建筑形态聚类（颜色=形态簇；ARI vs 收入={ari_inc:.2f}）", fontsize=13)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap((k - 1) % 10),
                      markeredgecolor="k", markersize=9,
                      label=f"簇{k}: 中位{int(prof.loc[prof.cluster==k,'median_area'].iat[0])}m², {prof.loc[prof.cluster==k,'top_income'].iat[0]}")
               for k in sorted(res["cluster"].unique())]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5, framealpha=0.92)
    fig.tight_layout(); fig.savefig("runs/figures/capitals_map.png", dpi=200, bbox_inches="tight")

    # dendrogram (no leaf labels for ~200 leaves)
    fig2, ax2 = plt.subplots(figsize=(13, 4.5))
    dendrogram(Z, no_labels=True, ax=ax2, color_threshold=0.7 * Z[:, 2].max())
    ax2.set_ylabel("Ward 距离"); ax2.set_xlabel(f"{len(caps)} 个国家首都")
    ax2.set_title("国家首都建筑形态层次聚类（标准化 bag-of-shapes + 尺度特征）")
    fig2.tight_layout(); fig2.savefig("runs/figures/capitals_dendrogram.png", dpi=200, bbox_inches="tight")
    print("\nwrote runs/figures/capitals_{map,dendrogram}.png")


if __name__ == "__main__":
    main()

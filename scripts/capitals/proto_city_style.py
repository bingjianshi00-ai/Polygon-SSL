#!/usr/bin/env python
"""Feasibility prototype: city morphological typology from footprint embeddings.

Each city is described by a "bag-of-shapes": its building embeddings are assigned
to K shape-prototypes (k-means over a pooled sample), giving a normalized
prototype histogram. Cities are then clustered by Jensen-Shannon distance between
histograms (hierarchical, average linkage). Outputs a dendrogram + an MDS map of
cities, to eyeball whether an old-city <-> modern-city morphological axis emerges.

Cities: 15 transfer cities (precomputed full-model embeddings) + 8 SinoBF cities
(embedded here with the same full model). NOTE the SinoBF corpus is class-balanced
(not a representative sample of each city's true building mix) -- a caveat for this
quick prototype only.

Writes runs/ijgis_next/city_style/ and runs/figures/city_style_*.png (prototype).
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
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import jensenshannon, squareform
from sklearn.cluster import KMeans
from sklearn.manifold import MDS

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from _pltcjk import setup_cjk
from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig

setup_cjk()
CKPT = "runs/pretrain_5gpu/step0078000-val1.9561.ckpt"
K = 40
SEED = 0

# readable label + rough style guess (for eyeballing only, not used in clustering)
TRANSFER_LABEL = {
    "australia_melbourne": ("Melbourne", "海滨/现代"), "australia_sydney": ("Sydney", "海滨/现代"),
    "brazil_brasilia": ("Brasilia", "现代规划"), "brazil_rio": ("Rio", "海滨"),
    "brazil_sao_paulo": ("SaoPaulo", "现代"), "china_beijing": ("北京", "古都/现代"),
    "china_shanghai": ("上海", "现代"), "china_shenzhen": ("深圳·T", "现代"),
    "egypt_cairo": ("Cairo", "古城"), "egypt_alexandria": ("Alexandria", "海滨/古城"),
    "japan_osaka": ("Osaka", "现代"), "japan_tokyo": ("Tokyo", "现代"),
    "singapore": ("Singapore", "海滨/现代"), "usa_los_angeles": ("LA", "现代"),
    "usa_san_francisco": ("SF", "海滨/现代"),
}
SINO_LABEL = {
    "East_Jiangsu_Nanjing": ("南京", "古都"), "North_Shanxi_Taiyuan": ("太原", "工业/内陆"),
    "South_Guangdong_Shenzhen": ("深圳·S", "现代"), "Northwest_Xinjiang_Wulumuqi": ("乌鲁木齐", "边疆"),
    "Central_Henan_Luoyang": ("洛阳", "古城"), "Southwest_Guizhou_Guiyang": ("贵阳", "山地/内陆"),
    "Northeast_Liaoning_Anshan": ("鞍山", "工业"), "East_Fujian_Xiamen": ("厦门", "海滨"),
}


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


@torch.no_grad()
def embed_geoms(geoms, device, bs=2048):
    enc, hp = load_pretrained_encoder(CKPT)
    enc.eval().to(device)
    tok = PolygonTokenizer(TokenizerConfig(n_points=hp.get("n_points", 64),
                           use_radius=hp.get("d_in", 4) == 4, global_mode="full"))
    out = []
    for i in range(0, len(geoms), bs):
        feats = [tok(g) for g in geoms[i:i + bs]]
        tokens = torch.from_numpy(np.stack([f[0] for f in feats])).to(device)
        gfeat = torch.from_numpy(np.stack([f[1] for f in feats])).to(device)
        out.append(enc.embed(tokens, gfeat).cpu().numpy())
    return np.concatenate(out)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    city_emb = {}  # label -> (N,256)

    # transfer cities (precomputed)
    z = np.load("runs/transfer_eval/transfer_embeddings_5k_city.npz")
    meta = pd.read_parquet("runs/transfer_eval/transfer_embeddings_5k_city_meta.parquet",
                           columns=["source_city"])
    emb_all = l2(z["embeddings"].astype(np.float32))
    sc = meta["source_city"].to_numpy()
    for key, (lab, _) in TRANSFER_LABEL.items():
        city_emb[lab] = emb_all[sc == key]

    # SinoBF cities (embed now)
    sb = pd.read_parquet("data/downstream/sinobf_funccls/sinobf_funccls_corpus.parquet",
                         columns=["geometry", "city"])
    geoms = [shapely.force_2d(shapely.from_wkb(b)) for b in sb["geometry"]]
    sb_emb = l2(embed_geoms(geoms, device))
    cc = sb["city"].to_numpy()
    for key, (lab, _) in SINO_LABEL.items():
        city_emb[lab] = sb_emb[cc == key]

    labels = list(city_emb)
    print(f"{len(labels)} cities; building counts:",
          {k: len(v) for k, v in list(city_emb.items())[:3]}, "...")

    # shape vocabulary on a pooled subsample
    rng = np.random.default_rng(SEED)
    pool = np.concatenate([v[rng.choice(len(v), min(3000, len(v)), replace=False)]
                           for v in city_emb.values()])
    km = KMeans(n_clusters=K, random_state=SEED, n_init=10).fit(pool)

    # bag-of-shapes histogram per city
    H = np.zeros((len(labels), K))
    for i, lab in enumerate(labels):
        a = km.predict(city_emb[lab])
        H[i] = np.bincount(a, minlength=K) / len(a)

    # pairwise Jensen-Shannon distance
    D = np.zeros((len(labels), len(labels)))
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            D[i, j] = D[j, i] = jensenshannon(H[i], H[j])
    Z = linkage(squareform(D, checks=False), method="average")
    clusters = fcluster(Z, t=5, criterion="maxclust")

    Path("runs/figures").mkdir(parents=True, exist_ok=True)
    out_dir = Path("runs/ijgis_next/city_style"); out_dir.mkdir(parents=True, exist_ok=True)
    style = {**{l: s for l, s in TRANSFER_LABEL.values()}, **{l: s for l, s in SINO_LABEL.values()}}
    res = pd.DataFrame({"city": labels, "cluster": clusters,
                        "style_guess": [style[l] for l in labels]}).sort_values("cluster")
    res.to_csv(out_dir / "city_clusters.csv", index=False)
    print("\n=== city clusters (5) ===")
    print(res.to_string(index=False))

    # dendrogram
    fig, ax = plt.subplots(figsize=(12, 5))
    dlab = [f"{l} [{style[l]}]" for l in labels]
    dendrogram(Z, labels=dlab, ax=ax, leaf_rotation=90, color_threshold=0.7 * Z[:, 2].max())
    ax.set_ylabel("Jensen-Shannon 距离")
    ax.set_title("城市形态类型学（建筑足迹 bag-of-shapes 层次聚类，原型可行性）")
    fig.tight_layout()
    fig.savefig("runs/figures/city_style_dendrogram.png", dpi=200, bbox_inches="tight")

    # MDS map
    xy = MDS(n_components=2, dissimilarity="precomputed", random_state=SEED, normalized_stress="auto").fit_transform(D)
    fig2, ax2 = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("tab10")
    for i, lab in enumerate(labels):
        ax2.scatter(xy[i, 0], xy[i, 1], s=80, color=cmap((clusters[i] - 1) % 10), zorder=3)
        ax2.annotate(f"{lab}", (xy[i, 0], xy[i, 1]), xytext=(4, 3),
                     textcoords="offset points", fontsize=9)
    ax2.set_title("城市形态 MDS（JS 距离；颜色=层次聚类簇）")
    ax2.set_xlabel("MDS-1"); ax2.set_ylabel("MDS-2"); ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("runs/figures/city_style_mds.png", dpi=200, bbox_inches="tight")
    print("\nwrote dendrogram + MDS to runs/figures/city_style_*.png")


if __name__ == "__main__":
    main()

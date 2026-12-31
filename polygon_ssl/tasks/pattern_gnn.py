"""Task 3: building-group pattern classification with frozen shape embeddings.

Each building group is a graph: nodes = buildings (features = frozen encoder
embedding z, or handcrafted descriptors for the baseline), edges = Delaunay
triangulation of centroids, edge attribute = centroid distance normalized by
the group's median edge length. A light message-passing GNN (plain PyTorch, no
torch_geometric dependency) classifies the whole group.

Note: the public gcnn repo ships only a 20-group demo (test20r.shp) — enough
for a pipeline smoke test, not for reportable numbers.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import Delaunay
from torch.utils.data import Dataset

from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig


def delaunay_edges(points: np.ndarray) -> np.ndarray:
    """Undirected Delaunay edges as a (2, E) array with both directions."""
    n = len(points)
    if n < 3:
        pairs = {(i, j) for i in range(n) for j in range(n) if i != j}
    else:
        tri = Delaunay(points)
        pairs = set()
        for simplex in tri.simplices:
            for a in range(3):
                i, j = int(simplex[a]), int(simplex[(a + 1) % 3])
                pairs.add((i, j))
                pairs.add((j, i))
    if not pairs:
        pairs = {(0, 0)}
    return np.asarray(sorted(pairs), dtype=np.int64).T


class BuildingGroupDataset(Dataset):
    """Loader for gcnn-style shapefiles: `inFID` groups buildings, `type` labels groups."""

    def __init__(
        self,
        shp_path: str,
        tokenizer_config: TokenizerConfig | None = None,
        group_field: str = "inFID",
        label_field: str = "type",
    ):
        gdf = gpd.read_file(shp_path)
        tokenizer = PolygonTokenizer(tokenizer_config)
        label_values = sorted(gdf[label_field].unique().tolist())
        self.label_map = {v: i for i, v in enumerate(label_values)}

        self.groups: list[dict] = []
        for gid, sub in gdf.groupby(group_field):
            tokens, gfeats, centroids = [], [], []
            for geom in sub.geometry:
                if geom.geom_type == "MultiPolygon":
                    geom = max(geom.geoms, key=lambda g: g.area)
                try:
                    t, g = tokenizer(geom)
                except ValueError:
                    continue
                tokens.append(t)
                gfeats.append(g)
                centroids.append([geom.centroid.x, geom.centroid.y])
            if len(tokens) < 2:
                continue
            self.groups.append(
                {
                    "tokens": torch.from_numpy(np.stack(tokens)),
                    "global": torch.from_numpy(np.stack(gfeats)),
                    "centroids": np.asarray(centroids, dtype=np.float64),
                    "label": int(self.label_map[sub[label_field].iloc[0]]),
                    "group_id": gid,
                }
            )

    @property
    def n_classes(self) -> int:
        return len(self.label_map)

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> dict:
        return self.groups[idx]


def collate_groups(items: list[dict]) -> dict[str, torch.Tensor]:
    """Concatenate variable-size groups into one disjoint graph batch."""
    tokens = torch.cat([it["tokens"] for it in items])
    gfeats = torch.cat([it["global"] for it in items])
    labels = torch.tensor([it["label"] for it in items], dtype=torch.long)

    edge_src, edge_dst, edge_attr, batch_vec = [], [], [], []
    offset = 0
    for graph_id, it in enumerate(items):
        pts = it["centroids"]
        edges = delaunay_edges(pts)
        dist = np.linalg.norm(pts[edges[0]] - pts[edges[1]], axis=1)
        med = np.median(dist[dist > 0]) if (dist > 0).any() else 1.0
        edge_src.append(edges[0] + offset)
        edge_dst.append(edges[1] + offset)
        edge_attr.append(dist / max(med, 1e-9))
        batch_vec.extend([graph_id] * len(pts))
        offset += len(pts)

    return {
        "tokens": tokens,
        "global": gfeats,
        "edge_index": torch.from_numpy(np.concatenate([np.concatenate(edge_src)[None], np.concatenate(edge_dst)[None]])),
        "edge_attr": torch.from_numpy(np.concatenate(edge_attr)).float().unsqueeze(1),
        "batch": torch.tensor(batch_vec, dtype=torch.long),
        "label": labels,
    }


class _MessagePass(nn.Module):
    def __init__(self, dim: int, edge_dim: int):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * dim + edge_dim, dim), nn.GELU())
        self.upd = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=1))
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        deg = torch.zeros(h.shape[0], 1, device=h.device).index_add_(
            0, dst, torch.ones(len(dst), 1, device=h.device)
        )
        agg = agg / deg.clamp_min(1.0)
        return h + self.upd(torch.cat([h, agg], dim=1))


class GroupPatternGNN(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, n_layers: int = 3, edge_dim: int = 1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList(_MessagePass(hidden, edge_dim) for _ in range(n_layers))
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, n_classes)
        )

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        h = self.input_proj(node_feat)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        n_graphs = int(batch.max().item()) + 1
        mean = torch.zeros(n_graphs, h.shape[1], device=h.device).index_add_(0, batch, h)
        counts = torch.zeros(n_graphs, 1, device=h.device).index_add_(
            0, batch, torch.ones(h.shape[0], 1, device=h.device)
        )
        mean = mean / counts.clamp_min(1.0)
        amax = torch.full((n_graphs, h.shape[1]), float("-inf"), device=h.device)
        amax = amax.index_reduce_(0, batch, h, "amax", include_self=True)
        return self.classifier(torch.cat([mean, amax], dim=1))

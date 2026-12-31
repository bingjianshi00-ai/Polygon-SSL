"""Draw the Polygon-SSL paper architecture as editable vector artwork.

Run from any directory with a Python environment containing matplotlib/numpy:
    python scripts/figures/plot_model_architecture.py

The structure follows the current PolygonEncoder and PolygonPretrainModule.
Feature grids and footprint examples are schematic, not experimental results.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/polygon_ssl_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INK = "#26333D"
MUTED = "#53616B"
OUTLINE = "#7E8790"
BLUE = "#84A8D5"
BLUE_DARK = "#3979AD"
GREEN = "#E5EFD8"
GREEN_DARK = "#73964B"
GOLD = "#FFF1C2"
GOLD_DARK = "#BD901A"
RED = "#AC302D"
MASK = "#8D98A6"
PALE_BLUE = "#E4EFF8"
PALE_ORANGE = "#FBE9DD"
PALE_GREEN = "#EDF3E9"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 14,
    "mathtext.fontset": "stix",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


class Diagram:
    def __init__(self):
        self.fig = plt.figure(figsize=(18, 11.7), facecolor="white")
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, 180), ylim=(117, 0), aspect="equal")
        self.ax.axis("off")

    def text(self, x, y, text, size=14, color=INK, weight="normal", ha="center", **kwargs):
        return self.ax.text(x, y, text, fontsize=size, color=color, fontweight=weight,
                            ha=ha, va="center", linespacing=1.2, zorder=8, **kwargs)

    def box(self, x, y, w, h, fill="none", edge=OUTLINE, dashed=False, rounded=False, lw=1.1):
        style = (0, (3.4, 2.5)) if dashed else "solid"
        if rounded:
            p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                              facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=style)
        else:
            p = Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                          linewidth=lw, linestyle=style)
        p.set_zorder(2)
        self.ax.add_patch(p)
        return p

    def arrow(self, points, color=BLUE, lw=2.2, dashed=False, head=12, both=False):
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        arrow = FancyArrowPatch(path=path, arrowstyle="<->" if both else "-|>",
                                mutation_scale=head, linewidth=lw, color=color,
                                linestyle=(0, (4, 3)) if dashed else "solid",
                                joinstyle="round", capstyle="round", zorder=4)
        self.ax.add_patch(arrow)

    def line(self, points, color=OUTLINE, lw=1, dashed=False):
        p = np.asarray(points)
        self.ax.plot(p[:, 0], p[:, 1], color=color, linewidth=lw,
                     linestyle=(0, (4, 3)) if dashed else "solid", zorder=3)

    def grid(self, x, y, w, h, rows=6, cols=4, palette="blue", masked=(), seed=3, diagonal=False):
        rng = np.random.default_rng(seed)
        palettes = {
            "blue": ["#EFF6FC", "#D9E9F6", "#B7D3EC", "#86B1D7", "#4A86B7"],
            "gold": ["#FFFDF3", "#FFF0B8", "#F6D979", "#E3B83A", "#C59B18"],
            "green": ["#F4F8EC", "#DBE9C7", "#BCD594", "#95BA67", "#779C48"],
        }
        shades = palettes[palette]
        for r in range(rows):
            for c in range(cols):
                color = MASK if r in masked else shades[int(rng.integers(len(shades)))]
                if diagonal:
                    color = shades[-1] if r == c else shades[(r + 2 * c) % 2]
                self.box(x + c * w / cols, y + r * h / rows, w / cols, h / rows,
                         fill=color, edge="#78828B", lw=.45)
        self.box(x, y, w, h, edge="#65727D", lw=.8)

    def stack(self, x, y, w, h, palette="gold", rows=6, cols=5):
        for k in (2, 1):
            self.box(x - k * .65, y - k * .65, w, h,
                     fill="#FFF8DA" if palette == "gold" else "#E0EAF5", edge=OUTLINE, lw=.8)
        self.grid(x, y, w, h, rows, cols, palette)

    def encoder(self, x, y, w, h, label=r"Encoder $f_\theta$"):
        self.ax.add_patch(Polygon([(x, y), (x + w, y + 1.4), (x + w, y + h - 1.4),
                                   (x, y + h)], closed=True, facecolor=GREEN,
                                  edgecolor=GREEN_DARK, linewidth=1.3, zorder=5))
        self.text(x + w / 2, y + h / 2, label, size=15)

    def head(self, x, y, w, h, label, size=13):
        self.ax.add_patch(Polygon([(x, y + 1), (x + w, y), (x + w, y + h),
                                   (x, y + h - 1)], closed=True, facecolor=GOLD,
                                  edgecolor=GOLD_DARK, linewidth=1.2, zorder=5))
        self.text(x + w / 2, y + h / 2, label, size=size)

    def footprint(self, x, y, w, h, kind="L", samples=False, variant=0, fill="#D6E3ED"):
        shapes = {
            "L": [(0, 0), (1, 0), (1, .38), (.43, .38), (.43, 1), (0, 1)],
            "U": [(0, 0), (.30, 0), (.30, .65), (.70, .65), (.70, 0), (1, 0), (1, 1), (0, 1)],
            "T": [(0, 0), (1, 0), (1, .32), (.65, .32), (.65, 1), (.35, 1), (.35, .32), (0, .32)],
            "step": [(0, .22), (.35, .22), (.35, 0), (1, 0), (1, .64), (.72, .64), (.72, 1), (0, 1)],
        }
        p = np.array(shapes[kind], dtype=float)
        if variant:
            p += np.random.default_rng(variant).normal(0, .014, p.shape)
        p = p * (w, h) + (x, y)
        self.ax.add_patch(Polygon(p, closed=True, facecolor=fill, edgecolor=BLUE_DARK,
                                  linewidth=1.35, zorder=4))
        if samples:
            # The visual uses the repository's actual corner-preserving sampler.
            import sys
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from polygon_ssl.tokenizer.resample import corner_preserving_resample
            q = corner_preserving_resample(p, n_points=64, corner_deg=30)
            self.ax.scatter(q[:, 0], q[:, 1], s=8, c=BLUE_DARK, zorder=6)
            self.ax.scatter(p[:, 0], p[:, 1], s=24, c=RED, edgecolor="white", linewidth=.4, zorder=7)
        return p

    def panel(self, y, h, color, label):
        self.box(.7, y, 178.6, h, fill=color, edge=OUTLINE, dashed=True, lw=1.2)
        self.text(90, y + 3.3, label, size=19, color=RED, weight="bold")


def draw():
    d = Diagram()

    # (a) The complete encoder, shown without masking for readability.
    d.panel(.7, 40, PALE_BLUE, "(a) Intrinsic Boundary Representation and Cyclic Transformer Encoder")
    for x, w in [(3, 19), (27, 23), (55, 30), (90, 25), (120, 31), (156, 21)]:
        d.box(x, 9, w, 25.7, dashed=True)
    for x1, x2 in [(22.5, 26.5), (50.5, 54.5), (85.5, 89.5), (115.5, 119.5), (151.5, 155.5)]:
        d.arrow([(x1, 21), (x2, 21)], lw=3, head=17)

    d.text(12.5, 11.9, "Unlabeled buildings", size=14.5)
    d.footprint(5.2, 15.3, 6.1, 5.2, "L")
    d.footprint(14, 15.3, 5.7, 5.2, "U")
    d.footprint(5.2, 23, 6.1, 4.8, "T")
    d.footprint(14, 23, 5.7, 4.8, "step")
    d.text(12.5, 30.4, "OSM exterior rings", size=13)
    d.text(12.5, 33, "2 million polygons", size=12.5, color=MUTED)

    d.text(38.5, 12.5, "Corner-preserving\nresampling", size=14.5)
    d.footprint(32, 17.2, 13, 10.1, samples=True, fill="#F7FBFF")
    d.text(38.5, 30.1, r"$N=64,\quad |\theta|\geq 30^\circ$", size=14)
    d.text(38.5, 33, "Retain sharp corners", size=12.5, color=MUTED)

    d.text(70, 11.9, "Intrinsic boundary tokens", size=14.5)
    d.grid(57, 15.5, 7.5, 9.2, rows=8, cols=4)
    d.text(74.9, 17.4, r"$\bar\ell_i,\;\sin\theta_i,$", size=16)
    d.text(74.9, 21.9, r"$\cos\theta_i,\;r_i/\sqrt{A}$", size=16)
    d.text(70, 26.8, r"$X\in\mathbb{R}^{64\times4}$", size=15)
    d.line([(56.5, 28.4), (83.5, 28.4)], lw=.7)
    d.text(70, 30.2, "Global descriptor  " + r"$g(P)\in\mathbb{R}^6$", size=13)
    d.text(70, 32.9, r"$[\log A,\ C,\ R,\ E,\ H,\ \log M]$", size=13)

    d.text(102.5, 11.9, "Token embedding", size=15)
    d.text(102.5, 15.3, "Linear + global MLP", size=13, color=MUTED)
    token_x = [92, 95.8, 99.6, 103.4, 107.2]
    for i, x in enumerate(token_x):
        color = "#D8C9EA" if i == 0 else GOLD if i == 1 else "#B9D7ED"
        d.box(x, 18.4, 3.1, 7.5, color, edge=OUTLINE, lw=.8)
        d.text(x + 1.55, 22.15, ["CLS", "G", r"$x_1$", r"$\cdots$", r"$x_N$"][i],
               size=11.4, rotation=90 if i < 2 else 0)
    d.text(102.5, 29.1, r"$[\mathrm{CLS},\ G,\ x_1,\ldots,x_N]$", size=13.5)
    d.text(102.5, 32.5, r"$66\times256$", size=15)

    d.text(135.5, 11.9, "Cyclic Transformer", size=15)
    d.box(124, 14.8, 25, 10, fill="#CADDB7", edge=GREEN_DARK, lw=.8)
    d.box(122.8, 15.9, 25, 10, fill=GREEN, edge=GREEN_DARK, lw=1.1)
    d.text(135.3, 18.8, "Cyclic self-attention", size=13.5)
    d.line([(124.5, 21), (146, 21)], color=GREEN_DARK, lw=.6)
    d.text(135.3, 23.2, "Feed-forward network", size=13)
    # A ring makes the wrap-around distance visible, even without the formula.
    ring = np.c_[np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)]
    ring = ring * 2 + (125.3, 30.1)
    d.line(np.vstack([ring, ring[0]]), color=BLUE_DARK)
    d.ax.scatter(ring[:, 0], ring[:, 1], c=BLUE_DARK, s=13, zorder=6)
    d.line([ring[0], ring[-1]], color=RED, lw=2.4)
    d.text(139.4, 28.7, "Cyclic relative bias", size=12.8)
    d.text(139.4, 31.8, r"$b[\min(|i-j|,N-|i-j|)]$", size=11.8)
    d.text(135.5, 37.5, r"6 layers  ·  8 heads  ·  $d=256$", size=14)

    d.text(166.5, 11.9, "Encoder outputs", size=15)
    d.stack(162, 16, 9, 8, "gold")
    d.text(166.5, 26.7, r"$H\in\mathbb{R}^{64\times256}$", size=14.5)
    d.grid(160.8, 29, 11.4, 2.1, rows=1, cols=8, palette="green")
    d.text(166.5, 33.2, r"$z=h_{\mathrm{CLS}}\in\mathbb{R}^{256}$", size=14)
    d.text(72.5, 37.5, r"Full configuration: the global token includes $\log A$ (absolute scale).",
           size=12.2, color=MUTED)

    # (b) Exactly two encoder forwards: masked A and unmasked B.
    d.panel(41.6, 54.9, PALE_ORANGE, "(b) Joint Self-Supervised Pretraining with Shared Encoder Weights")
    d.arrow([(12.5, 34.9), (12.5, 51.3)], color=MUTED, lw=1.3, head=11)
    d.text(18.8, 45.2, r"$P$", size=16)
    d.box(3, 51.6, 20, 36, dashed=True)
    d.text(13, 54, "Augmented views", size=14)
    d.footprint(9, 56.6, 8, 7, variant=2, fill="#F7FCFE")
    d.text(13, 66, r"View A: $P^a$", size=13.5)
    d.line([(4.5, 69.6), (21.5, 69.6)], lw=.6)
    d.footprint(9, 74, 8, 7, variant=4, fill="#F7FCFE")
    d.text(13, 84, r"View B: $P^b$", size=13.5)

    for y in (52.9, 73):
        d.box(28, y, 20, 14.6, dashed=True)
    d.text(38, 55.5, "Random masking", size=14)
    d.grid(30.5, 58.2, 15, 5.4, rows=2, cols=10)
    for c in (1, 3, 6, 8):
        d.box(30.5 + c * 1.5, 58.2, 1.5, 5.4, fill=MASK, edge="#677481", lw=.5)
    d.text(38, 65.7, r"$r=0.40$  ·  [MASK]", size=13)
    d.text(38, 75.5, "Unmasked tokens", size=14)
    d.grid(30.5, 78.2, 15, 5.4, rows=2, cols=10, seed=8)
    d.text(38, 85.7, "Same tokenizer as (a)", size=12)
    for y in (60.1, 80.2):
        d.arrow([(23.5, y), (27.6, y)], lw=2.5, head=14)
        d.arrow([(48.5, y), (52.6, y)], lw=2.5, head=14)

    for y in (53, 73.1):
        d.box(53, y, 24, 14.5, dashed=True)
        d.encoder(55, y + 2.5, 20, 9.5)
    d.line([(65, 67.6), (65, 73)], color=GREEN_DARK, lw=1.4, dashed=True)
    d.text(68, 70.2, r"Shared $\theta$", size=12.5, color=GREEN_DARK, ha="left")

    # Target bypass: clean token features before learned mask replacement.
    d.ax.add_patch(Circle((25.5, 60.1), .32, color=MUTED, zorder=7))
    d.arrow([(25.5, 60.1), (25.5, 49.6), (145.8, 49.6), (145.8, 54.3)],
            color=MUTED, lw=1.1, dashed=True, head=10)
    d.text(84, 48.2, "Reconstruction targets from unmasked view A tokens", size=12.5, color=MUTED)

    d.arrow([(77.5, 59.1), (83.2, 59.1)], lw=2.5, head=14)
    d.stack(85, 55.5, 9, 7.2)
    d.text(89.5, 65.7, r"Masked states $H^a_{\mathcal{M}}$", size=13)
    d.box(100, 52.1, 77, 16.9, dashed=True)
    d.head(102, 55.1, 18, 9.1, "Reconstruction\nMLP", size=13.3)
    d.arrow([(94.6, 59.1), (101.6, 59.1)], color=MUTED, lw=1.35)
    d.arrow([(120.4, 59.1), (124.6, 59.1)], color=MUTED, lw=1.35)
    d.grid(125, 54.6, 7, 8.3, rows=7, cols=3, palette="gold")
    d.text(128.5, 65.7, r"$\hat t_i$", size=16)
    d.grid(142.3, 54.6, 7, 8.3, rows=7, cols=3, palette="blue")
    d.text(145.8, 65.7, r"$t_i^a$", size=16)
    d.box(158.3, 55.2, 16, 8.9, fill="#FFF8F2", edge="#B28164", rounded=True)
    d.text(166.3, 57.6, "Masked MSE", size=13)
    d.text(166.3, 61.3, r"$\mathcal{L}_{\mathrm{rec}}$", size=18, color=RED)
    d.arrow([(132.3, 60.3), (136.8, 60.3), (136.8, 66.9), (166.3, 66.9), (166.3, 64.5)],
            color=MUTED, lw=1.05, head=9)
    d.arrow([(149.7, 59.3), (157.9, 59.3)], color=MUTED, lw=1.05, head=10)

    # CLS readout of masked A goes to the same contrastive head as clean B.
    d.arrow([(77.5, 63.8), (80.2, 63.8), (80.2, 77.2), (83.5, 77.2)],
            color=MUTED, lw=1.25, head=10)
    d.text(89.1, 73.9, r"$z^a=h^a_{\mathrm{CLS}}$", size=14)
    d.grid(84, 76.1, 10, 2.2, rows=1, cols=8, palette="green")
    d.arrow([(77.5, 80.3), (81.8, 80.3), (81.8, 84), (83.5, 84)],
            color=MUTED, lw=1.25, head=10)
    d.grid(84, 82.9, 10, 2.2, rows=1, cols=8, palette="green", seed=6)
    d.text(89.1, 88.1, r"$z^b=h^b_{\mathrm{CLS}}$", size=14)

    d.box(100, 72.8, 77, 15.9, dashed=True)
    d.text(111.2, 71.3, "Shared projection head", size=12.5)
    for y in (74.5, 81.3):
        d.head(102, y, 18, 5.2, r"MLP $g_\phi$", size=13.5)
    for y in (77.2, 84):
        d.arrow([(94.5, y), (101.5, y)], color=MUTED, lw=1.2, head=10)
        d.arrow([(120.4, y), (124, y)], color=MUTED, lw=1.2, head=10)
    d.grid(124.5, 76.1, 8, 2.2, rows=1, cols=6, palette="gold", seed=3)
    d.grid(124.5, 82.9, 8, 2.2, rows=1, cols=6, palette="gold", seed=6)
    d.text(128.5, 74.4, r"$u^a$", size=14)
    d.text(128.5, 87, r"$u^b\in\mathbb{R}^{128}$", size=12.5)
    d.grid(140, 76.4, 8, 8, rows=6, cols=6, palette="green", diagonal=True)
    d.arrow([(133, 77.2), (139.5, 77.2)], color=MUTED, lw=1.1, head=10)
    d.arrow([(133, 84), (139.5, 84)], color=MUTED, lw=1.1, head=10)
    d.text(144, 86.9, "Cosine similarity", size=11.5)
    d.box(158.3, 75.6, 16, 9.5, fill="#FFF8F2", edge="#B28164", rounded=True)
    d.text(166.3, 77.6, "Sym. InfoNCE", size=12.5)
    d.text(166.3, 80.7, r"$\mathcal{L}_{\mathrm{con}}$", size=18, color=RED)
    d.text(166.3, 83.5, r"$\tau=0.2$", size=12)
    d.arrow([(148.5, 80.4), (157.9, 80.4)], color=MUTED, lw=1.2, head=11)

    # Joint objective, with both loss inputs connected.
    d.box(134.2, 90.9, 40, 4.2, fill="#FFF8EF", edge="#B28164", rounded=True)
    d.text(154.2, 93, r"$\mathcal{L}=\mathcal{L}_{\mathrm{rec}}+\lambda\mathcal{L}_{\mathrm{con}}$", size=18, color=RED)
    d.arrow([(174.6, 59.7), (178.2, 59.7), (178.2, 93), (174.6, 93)], color=RED, lw=1.1, head=10)
    d.arrow([(166.3, 85.5), (166.3, 90.5)], color=RED, lw=1.1, head=10)
    d.text(124.9, 93, r"$\lambda=1$", size=14, color=RED)
    d.text(3.4, 91.4, "Views: cyclic shift · boundary simplification · vertex jitter", size=13, ha="left", color=MUTED)
    d.box(3.5, 93.6, 1.5, 1.5, fill=MASK, edge=OUTLINE, lw=.5)
    d.text(6.1, 94.4, "Masked boundary token", size=11.5, ha="left", color=MUTED)
    d.text(55, 94.4, r"Reconstruct $t_i=(\bar\ell_i,\sin\theta_i,\cos\theta_i)$ only at masked positions.",
           size=11.5, ha="left", color=MUTED)

    # (c) Encoder reuse; neither pretraining head is used for shape embeddings.
    d.panel(97.4, 18.8, PALE_GREEN, "(c) Transferable Polygon Embeddings for Downstream Tasks")
    d.footprint(4, 105.2, 6.2, 6.2, "L", fill="#F7FBF4")
    d.text(17.5, 108.3, "New\npolygon", size=14)
    d.box(28, 104.5, 23, 8.8, fill="#F8FAF5", edge=OUTLINE, rounded=True)
    d.text(39.5, 108.9, "Intrinsic boundary\ntokenizer", size=14)
    d.encoder(58, 104.5, 27, 8.8, "Pretrained encoder")
    d.text(71.5, 114.6, "Frozen / fine-tuned", size=12, color=MUTED)
    d.box(92, 104.5, 24, 8.8, fill="#F8FAF5", edge=OUTLINE, dashed=True)
    d.grid(98, 106.1, 12, 2.1, rows=1, cols=8, palette="green")
    d.text(104, 111, r"$z\in\mathbb{R}^{256}$", size=16)
    for x1, x2 in [(23.2, 27.5), (51.5, 57.5), (85.5, 91.5)]:
        d.arrow([(x1, 108.9), (x2, 108.9)], lw=2.3, head=13)
    d.line([(120.5, 105.7), (120.5, 113.3)], color=MUTED, lw=1.15)
    d.line([(116.5, 108.9), (120.5, 108.9)], color=MUTED, lw=1.15)
    for y, label in [(105.7, "Low-label shape / building-type classification"),
                     (109.5, "Shape retrieval and cross-region transfer"),
                     (113.3, "Clustering and urban morphology analysis")]:
        d.box(125.5, y - 1.6, 51, 3.2, fill="#FBFDF8", edge="#8DA17D", rounded=True, lw=.8)
        d.text(151, y, label, size=12.5)
        d.arrow([(120.5, y), (125.1, y)], color=MUTED, lw=1.1, head=10)
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "figures")
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    diagram = draw()
    target = args.out_dir / "polygon_ssl_architecture"
    for extension in ("svg", "pdf", "png"):
        path = target.with_suffix("." + extension)
        diagram.fig.savefig(path, dpi=args.dpi, facecolor="white", pad_inches=0)
        print(path)
    preview = args.out_dir / "polygon_ssl_architecture_preview.png"
    diagram.fig.savefig(preview, dpi=140, facecolor="white", pad_inches=0)
    print(preview)
    plt.close(diagram.fig)


if __name__ == "__main__":
    main()

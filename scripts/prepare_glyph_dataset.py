#!/usr/bin/env python
"""Build an out-of-domain polygon-shape benchmark from font glyphs.

Motivation: the encoder is pretrained only on OSM *building* footprints. A
strong test of representation generality is whether the frozen encoder also
discriminates polygons from an entirely different domain it never saw. Font
glyphs are the canonical such domain (cf. the MNIST-glyph polygon benchmark of
Mai et al. 2023, GeoInformatica 27(2):289-340): each character is a closed
polygonal contour, the class is its identity, and intra-class variation comes
from typeface design rather than geometric augmentation.

We render digits 0-9 with every usable system/bundled TrueType/OpenType font
(matplotlib's TextPath gives exact glyph contours), take the largest exterior
ring, and keep glyphs that are non-degenerate. Output is a parquet of WKB
polygons + integer labels, in the same on-disk format as the other downstream
corpora, so the existing tokenizer/eval code consumes it unchanged.

This script writes only to data/downstream/glyph_shapes/ and touches no
existing experiment artifact.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.textpath import TextPath
from shapely.geometry import Polygon

CHARS = list("0123456789")


def glyph_polygon(char: str, font_file: str, min_vertices: int) -> Polygon | None:
    """Largest exterior contour of `char` in `font_file`, or None if degenerate.

    A missing-glyph box (.notdef) or a symbol font yields a near-rectangular
    contour with very few vertices; the vertex-count floor filters those out so
    only real letterforms remain.
    """
    try:
        tp = TextPath((0, 0), char, size=1.0, prop=FontProperties(fname=font_file))
        contours = tp.to_polygons()
    except Exception:
        return None
    contours = [np.asarray(c, dtype=np.float64) for c in contours if len(c) >= 4]
    if not contours:
        return None
    best, best_area = None, 0.0
    for c in contours:
        if np.linalg.norm(c[0] - c[-1]) < 1e-9:
            c = c[:-1]
        if len(c) < min_vertices:
            continue
        poly = Polygon(c)
        if not poly.is_valid:
            poly = poly.buffer(0)
            if poly.geom_type == "MultiPolygon":
                poly = max(poly.geoms, key=lambda g: g.area)
            if poly.geom_type != "Polygon":
                continue
        if poly.area > best_area:
            best, best_area = poly, poly.area
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/downstream/glyph_shapes/glyph_corpus.parquet")
    ap.add_argument("--min-vertices", type=int, default=12,
                    help="floor on contour vertices to drop .notdef boxes / symbol fonts")
    ap.add_argument("--max-per-class", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    fonts = sorted({f.fname for f in fontManager.ttflist
                    if f.fname.lower().endswith((".ttf", ".otf"))})
    print(f"scanning {len(fonts)} fonts x {len(CHARS)} digits ...")

    records = []
    for label, char in enumerate(CHARS):
        for font_file in fonts:
            poly = glyph_polygon(char, font_file, args.min_vertices)
            if poly is None:
                continue
            records.append({
                "geometry": shapely.to_wkb(poly),
                "label": label,
                "char": char,
                "font": Path(font_file).stem,
                "n_vertices": len(poly.exterior.coords) - 1,
            })
    df = pd.DataFrame(records)
    print("raw glyphs per class:\n", df["char"].value_counts().sort_index().to_string())

    # Balance: floor every class to the rarest, sampling deterministically.
    cap = min(args.max_per_class, int(df["label"].value_counts().min()))
    balanced = (df.groupby("label", group_keys=False)
                  .sample(n=cap, random_state=args.seed)
                  .reset_index(drop=True))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    balanced.to_parquet(out, index=False)
    print(f"\n[done] {len(balanced)} glyphs ({cap}/class x {len(CHARS)} classes) -> {out}")
    print("median vertices:", int(balanced["n_vertices"].median()))


if __name__ == "__main__":
    main()

"""Shared matplotlib setup: enable CJK glyphs (Noto Sans CJK) for figure text."""

from __future__ import annotations

import matplotlib
from matplotlib import font_manager as fm

_CJK_CANDIDATES = ["Noto Sans CJK JP", "Noto Sans CJK SC", "Droid Sans Fallback",
                   "WenQuanYi Zen Hei", "AR PL UMing CN"]


def setup_cjk() -> str:
    names = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in _CJK_CANDIDATES if c in names), None)
    if chosen:
        matplotlib.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
        matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["axes.unicode_minus"] = False
    return chosen or "DejaVu Sans"

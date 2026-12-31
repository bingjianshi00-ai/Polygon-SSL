"""Polygon-SSL: self-supervised pretraining of a universal polygon encoder on OSM buildings.

Pipeline: polygon -> intrinsic (l, theta) token sequence -> cyclic Transformer
encoder -> 256-d shape embedding z, pretrained with masked reconstruction +
contrastive learning. Downstream tasks consume the frozen embedding.
"""

__version__ = "0.1.0"

from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig

__all__ = ["PolygonTokenizer", "TokenizerConfig", "__version__"]

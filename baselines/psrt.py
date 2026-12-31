"""Frozen PSRT inference for building exteriors using the released BERT weights.

Source reference: ccgisbak/Shape_model_hub at 4b3f49906e4c8f429e013c76cece22eb921e6a08.
Use the PSRT vocabulary and the masked mean from PSRT_Model.encode. No other
models or legacy bert4torch installation are needed at inference time.
"""
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


DEFAULT = Path(__file__).resolve().parent / "weights" / "PSRT"


class PSRTEncoder(nn.Module):
    def __init__(self, folder=DEFAULT):
        super().__init__()
        folder = Path(folder)
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
        vocab = (folder / "vocab.txt").read_text(encoding="utf-8-sig").splitlines()
        if len(vocab) != cfg["vocab_size"] or len(set(vocab)) != len(vocab):
            raise ValueError("PSRT vocabulary size or uniqueness mismatch")
        index = {s: i for i, s in enumerate(vocab)}
        self.pad, self.start, self.end = (index[t] for t in ("[PAD]", "[CLS]", "[SEP]"))
        self.grid = np.array([index[str(i)] for i in range(96**2)], dtype=np.int64)
        if self.pad != cfg["pad_token_id"] or cfg["position_embedding_type"] != "absolute":
            raise ValueError("Unexpected PSRT position or padding configuration")
        h, eps = cfg["hidden_size"], cfg["layer_norm_eps"]
        self.limit = cfg["max_position_embeddings"]
        self.words = nn.Embedding(len(vocab), h, padding_idx=self.pad)
        self.positions = nn.Embedding(self.limit, h)
        self.segments = nn.Embedding(cfg["type_vocab_size"], h)
        self.norm = nn.LayerNorm(h, eps=eps)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(h, cfg["num_attention_heads"], cfg["intermediate_size"],
                                       dropout=0., activation=cfg["hidden_act"],
                                       layer_norm_eps=eps, batch_first=True)
            for _ in range(cfg["num_hidden_layers"])
        )
        weights = torch.load(folder / "pytorch_model.bin", weights_only=True, map_location="cpu")
        self._load_bert(weights)
        self.requires_grad_(False).eval()

    def _load_bert(self, state):
        # Load the entire encoder. The vocabulary prediction head is only used in pretraining.
        raw = {k[5:]: v for k, v in state.items() if k.startswith("bert.")}
        pos = raw.pop("embeddings.position_ids")
        if not torch.equal(pos, torch.arange(self.limit)[None, :]):
            raise ValueError("Unexpected BERT position IDs")
        mapped = {}
        for dst, src in (("words", "word_embeddings"), ("positions", "position_embeddings"),
                         ("segments", "token_type_embeddings"), ("norm", "LayerNorm")):
            for key in ("weight", "bias") if dst == "norm" else ("weight",):
                mapped[f"{dst}.{key}"] = raw.pop(f"embeddings.{src}.{key}")
        for i in range(len(self.layers)):
            src, dst = f"encoder.layer.{i}.", f"layers.{i}."
            for key in ("weight", "bias"):
                qkv = [raw.pop(src + f"attention.self.{v}.{key}") for v in ("query", "key", "value")]
                mapped[dst + "self_attn.in_proj_" + key] = torch.cat(qkv)
                for local, origin in (("self_attn.out_proj", "attention.output.dense"),
                                      ("norm1", "attention.output.LayerNorm"),
                                      ("linear1", "intermediate.dense"), ("linear2", "output.dense"),
                                      ("norm2", "output.LayerNorm")):
                    mapped[dst + local + "." + key] = raw.pop(src + origin + "." + key)
        if raw:
            raise ValueError(f"Unused BERT tensors: {list(raw)}")
        self.load_state_dict(mapped, strict=True)

    def tokenize(self, ring):
        xy = np.asarray(ring, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all() or len(xy) < 3:
            raise ValueError("Expected finite XY vertices of a polygon exterior")
        if np.array_equal(xy[0], xy[-1]):
            xy = xy[:-1]
        if not 3 <= len(xy) <= self.limit - 2:
            raise ValueError(f"PSRT requires 3 to {self.limit-2} vertices excluding closure")
        span = np.ptp(xy, axis=0)
        if np.any(span == 0):
            raise ValueError("PSRT requires nonzero extent on both axes")
        x, y = ((xy - xy.min(0)) * 95 / span).astype(np.int64).T
        return torch.from_numpy(np.r_[self.start, self.grid[x + 96*y], self.end])

    def forward(self, ids, pooling="mean"):
        """Mean matches PSRT_Model.encode. 'cls' selects the paper's first control point."""
        mask = ids.eq(self.pad)
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.norm(self.words(ids) + self.segments.weight[0] + self.positions(pos))
        for block in self.layers:
            x = block(x, src_key_padding_mask=mask)
        if pooling == "cls":
            return x[:, 0]
        if pooling != "mean":
            raise ValueError("pooling must be 'mean' or 'cls'")
        return x.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(1, keepdim=True)

    @torch.inference_mode()
    def encode(self, rings, batch_size=64, pooling="mean"):
        """Return unnormalized float32 vectors on CPU in the original order."""
        seqs = [self.tokenize(r) for r in rings]
        if not seqs or batch_size < 1:
            raise ValueError("Expected at least one ring and a positive batch size")
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out = torch.empty(len(seqs), self.words.embedding_dim)
        for start in range(0, len(order), batch_size):
            ix = order[start:start+batch_size]
            ids = pad_sequence([seqs[i] for i in ix], batch_first=True, padding_value=self.pad)
            out[ix] = self(ids.to(self.words.weight.device), pooling=pooling).cpu()
        return out

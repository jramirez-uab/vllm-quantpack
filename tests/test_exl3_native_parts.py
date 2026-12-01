"""exllamav3 >= 1.6.8 packs: trellis embedding rows and EXL3 tensors decoded to dense weights match the original BF16.

Needs a GPU, exllamav3 and two local checkpoints (skipped otherwise):
  QP_TEST_EXL3_PACK  an exllamav3 1.6.8 pack with an EXL3 embedding (e.g. turboderp's Inkling-2-Mini-exl3, 3.10 bpw)
  QP_TEST_BF16_REF   the original model holding the same tensors in BF16 (thinkingmachines/Inkling-2-Mini)
"""
import json
import os
from types import SimpleNamespace

import pytest
import torch

PACK = os.environ.get("QP_TEST_EXL3_PACK", "")
REF = os.environ.get("QP_TEST_BF16_REF", "")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not (PACK and os.path.isdir(PACK)) or not (REF and os.path.isdir(REF)),
    reason="needs CUDA and the local EXL3 pack + BF16 reference")


def _tensor(model_dir, name, rows=None):
    from safetensors import safe_open
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    shard = json.load(open(idx))["weight_map"][name] if os.path.exists(idx) else "model.safetensors"
    with safe_open(os.path.join(model_dir, shard), "pt") as f:
        s = f.get_slice(name)
        return s[rows[0]:rows[1]] if rows else s[:]


def _cos_rows(a, b):
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


def test_trellis_embedding_rows_match_bf16_table():
    from vllm_quantpack.exl3.embedding import _trellis_rows
    lo, hi = 1000, 1256
    t = _tensor(PACK, "model.llm.embed.trellis", (lo, hi)).cuda()
    sg = _tensor(PACK, "model.llm.embed.signs").cuda().half()
    ref = _tensor(REF, "model.llm.embed.weight", (lo, hi)).cuda()
    groups, words = sg.shape[0], t.shape[1]
    layer = SimpleNamespace(exl3_embed_t=t, exl3_embed_sg=sg, exl3_embed_k=(words // groups - 1) // 16,
                            embedding_dim=ref.shape[1])
    ids = torch.tensor([[0, 5, 255], [7, 7, 100]], device="cuda")
    out = _trellis_rows(layer, ids, torch.bfloat16)
    assert out.shape == (2, 3, ref.shape[1]) and out.dtype == torch.bfloat16
    assert torch.equal(out[1, 0], out[1, 1])                  # same id, same row
    assert _cos_rows(out.reshape(-1, ref.shape[1]), ref[ids.reshape(-1)]).min() > 0.99


def test_dense_dequantize_matches_bf16_weight():
    from vllm_quantpack.exl3.dense import dequantize, split_exl3_name
    from safetensors import safe_open
    name = "model.llm.unembed"
    idx = json.load(open(os.path.join(PACK, "model.safetensors.index.json")))["weight_map"]
    parts = {}
    for k, shard in idx.items():
        sp = split_exl3_name(k)
        if sp and sp[0] == name:
            with safe_open(os.path.join(PACK, shard), "pt") as f:
                parts[sp[1]] = f.get_tensor(k)
    w = dequantize(parts)
    ref = _tensor(REF, name + ".weight").cuda()
    # exllamav3 pads the vocabulary of the head to a multiple of 128 output rows
    assert w.shape[1] == ref.shape[1] and 0 <= w.shape[0] - ref.shape[0] < 128 and w.dtype == torch.bfloat16
    assert _cos_rows(w[:4096], ref[:4096]).mean() > 0.99
    assert split_exl3_name("a.b.weight") is None and split_exl3_name("a.b.suh") == ("a.b", "suh")

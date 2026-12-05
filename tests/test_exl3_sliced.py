"""Sliced EXL3 GEMM for fused projections (GPU).

Set VLLM_QUANTPACK_TEST_MOE to an EXL3 checkpoint with fused q/k/v or gate/up groups. One sliced exl3_mgemm launch
over the shards is compared with one quantpack::exl3_gemm per shard.
"""
import json
import os

import pytest

torch = pytest.importorskip("torch")
CKPTS = [p for p in os.environ.get("VLLM_QUANTPACK_TEST_MOE", "").split(",") if p]
GROUPS = (("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
          ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"),
          ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"))


def _shard(ckpt, wmap, name, dev):
    from safetensors import safe_open
    d = {}
    for s in ("trellis", "suh", "svh", "mcg", "mul1"):
        if f"{name}.{s}" in wmap:
            with safe_open(os.path.join(ckpt, wmap[f"{name}.{s}"]), "pt") as f:
                d[s] = f.get_tensor(f"{name}.{s}")
    t = d["trellis"].to(dev).contiguous()
    return dict(trellis=t, suh=d["suh"].to(dev, torch.half).contiguous(), svh=d["svh"].to(dev, torch.half).contiguous(),
                mcg="mcg" in d, mul1="mul1" in d, K=t.shape[-1] // 16, ic=d["suh"].numel(), oc=d["svh"].numel())


def _groups(ckpt, dev):
    wmap = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    out = []
    for parts in GROUPS:
        for layer in range(8):
            names = [n for n in wmap if n.endswith(f".layers.{layer}.{parts[0]}.trellis")]
            if names:
                base = names[0][: -len(f"{parts[0]}.trellis")]
                if all(f"{base}{p}.trellis" in wmap for p in parts):
                    out.append([_shard(ckpt, wmap, base + p, dev) for p in parts])
                break
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("ckpt", CKPTS or [None], ids=lambda p: os.path.basename(p) if p else "none")
def test_sliced_matches_per_shard_gemm(ckpt):
    if not ckpt:
        pytest.skip("set VLLM_QUANTPACK_TEST_MOE to an EXL3 checkpoint")
    pytest.importorskip("exllamav3")
    from vllm_quantpack.exl3 import ops
    dev = torch.device("cuda", torch.cuda.current_device())
    groups = _groups(ckpt, dev)
    if not groups:
        pytest.skip("no fused groups in the checkpoint")
    tested = 0
    for sh in groups:
        sl = ops.Sliced.build(sh, dev)
        if sl is None:
            continue
        tested += 1
        for m in (1, 2, 3, 8, 32):
            x = torch.randn(m, sh[0]["ic"], device=dev, dtype=torch.half)
            ref = torch.cat([torch.ops.quantpack.exl3_gemm(x, s["trellis"], s["suh"], s["svh"], s["oc"], float(s["K"]),
                                                           s["mcg"], s["mul1"]) for s in sh], -1)
            got = sl.run(x)
            assert got.shape == ref.shape
            err = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
            assert err < 1e-2, (m, [s["oc"] for s in sh], err)
    assert tested, "no group could use the sliced path"

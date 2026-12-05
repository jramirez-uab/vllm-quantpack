"""quantpack::exl3_gemm_shards (GPU): the shards of a fused layer writing their columns of one output must match the
per-shard quantpack::exl3_gemm outputs joined with torch.cat, on every dispatch path.

Set VLLM_QUANTPACK_TEST_MOE to an EXL3 checkpoint.
"""
import os

import pytest

torch = pytest.importorskip("torch")
from test_exl3_sliced import CKPTS, _groups  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("ckpt", CKPTS or [None], ids=lambda p: os.path.basename(p) if p else "none")
@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("rows", [40, 300])
def test_shards_in_place_match_cat(ckpt, int8, rows, monkeypatch):
    if not ckpt:
        pytest.skip("set VLLM_QUANTPACK_TEST_MOE to an EXL3 checkpoint")
    pytest.importorskip("exllamav3")
    from vllm_quantpack.exl3 import ops
    monkeypatch.setattr(ops, "INT8_PREFILL", int8)
    dev = torch.device("cuda", torch.cuda.current_device())
    groups = _groups(ckpt, dev)
    if not groups:
        pytest.skip("no fused groups in the checkpoint")
    g = torch.Generator(device=dev).manual_seed(rows)
    for shards in groups:
        x = (torch.randn((rows, shards[0]["ic"]), generator=g, device=dev) * 0.5).half()
        ref = torch.cat([torch.ops.quantpack.exl3_gemm(x, s["trellis"], s["suh"], s["svh"], s["oc"], float(s["K"]),
                                                       s["mcg"], s["mul1"]) for s in shards], dim=-1)
        idx = len(ops.SHARDS)
        ops.SHARDS.append(shards)
        try:
            out = torch.ops.quantpack.exl3_gemm_shards(x, idx, ref.shape[1])
        finally:
            ops.SHARDS.pop()
        # same kernels on the same inputs: only the output addresses differ, so the result must be bitwise equal
        assert torch.equal(out, ref), f"max abs diff {(out.float() - ref.float()).abs().max().item():.3e}"

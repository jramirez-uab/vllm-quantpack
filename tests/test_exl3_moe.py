"""EXL3 MoE prefill path on real expert weights (GPU).

Set VLLM_QUANTPACK_TEST_MOE to one or more EXL3 MoE checkpoints (comma separated). One layer of experts is loaded
from each and the virtual-expert path (one fused launch per row tier, no CPU sync) is compared with the per-expert
path it replaces.
"""
import json
import os
import re

import pytest

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
CKPTS = [p for p in os.environ.get("VLLM_QUANTPACK_TEST_MOE", "").split(",") if p]
_NAME = re.compile(r"^(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mcg|mul1)$")


def _load_layer(ckpt, host=frozenset()):
    """_Experts of the first MoE layer of an EXL3 checkpoint (`host`: experts whose trellis lives in host RAM)."""
    from safetensors import safe_open
    from vllm_quantpack.exl3 import moe, ops  # noqa: F401  (ops registers quantpack::exl3_gemm)
    wmap = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    names = [n for n in wmap if _NAME.match(n)]
    prefix = min({_NAME.match(n).group(1) for n in names}, key=lambda p: int(re.search(r"layers\.(\d+)", p).group(1)))
    store = {}
    for n in names:
        m = _NAME.match(n)
        if m.group(1) != prefix:
            continue
        with safe_open(os.path.join(ckpt, wmap[n]), "pt") as f:
            store[(int(m.group(2)), m.group(3), m.group(4))] = f.get_tensor(n)
    E = 1 + max(e for e, _, _ in store)
    gateless = (0, "gate_proj", "trellis") not in store
    projs = {}
    for proj in ("up_proj", "down_proj") if gateless else ("gate_proj", "up_proj", "down_proj"):
        per = [{s: store[(e, proj, s)] for s in ("trellis", "suh", "svh", "mcg", "mul1") if (e, proj, s) in store}
               for e in range(E)]
        projs[proj] = moe._Proj(proj, per, torch.device("cuda", torch.cuda.current_device()), host)
    if gateless:
        projs["gate_proj"] = projs["up_proj"]
    return moe._Experts(prefix, projs["gate_proj"], projs["up_proj"], projs["down_proj"], torch.device("cuda", torch.cuda.current_device()),
                        gateless=gateless)


def _routing(ex, T, k, seed):
    """Skewed top-k routing (a few hot experts, as in real prefills) with distinct experts per token."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn((T, ex.E), generator=g, device="cuda") + torch.linspace(3, 0, ex.E, device="cuda")
    w, ids = logits.softmax(-1).topk(k, -1)
    return ids.to(torch.int32), (w / w.sum(-1, keepdim=True)).to(torch.float32)


@pytest.fixture(scope="module", params=CKPTS or [None], ids=lambda p: os.path.basename(p) if p else "none")
def experts(request):
    if not request.param or not torch.cuda.is_available():
        pytest.skip("set VLLM_QUANTPACK_TEST_MOE to EXL3 MoE checkpoints")
    pytest.importorskip("exllamav3")
    return _load_layer(request.param)


@gpu
@pytest.mark.parametrize("T", [300, 2048, 8192])
def test_virtual_experts_match_per_expert_path(experts, T, monkeypatch):
    ex = experts
    x = torch.randn((T, ex.H), device="cuda", dtype=torch.bfloat16) * 0.5
    ids, w = _routing(ex, T, 8, T)
    ids[0, -1] = -1                                       # an EP padding slot goes to the sentinel bucket
    # The per-expert path sends hot experts (> GEMM_MAX_ROWS rows) through quantpack::exl3_gemm, whose default is now
    # the INT8 prefill (1-1.5e-2 from the fp16 path on Qwen4 3.00); pin it to fp16 so only the virtual tiers differ.
    from vllm_quantpack.exl3 import ops
    monkeypatch.setattr(ops, "INT8_PREFILL", False)
    # T >= VLLM_QUANTPACK_MOE_RECON (4096) would take the batched reconstruct tier, which syncs with the host by design
    monkeypatch.setattr(type(ex), "RECON", 0)
    monkeypatch.setenv("VLLM_QUANTPACK_MOE_VIRTUAL", "0")
    ref = ex._sum(x, ids, w)
    monkeypatch.setenv("VLLM_QUANTPACK_MOE_VIRTUAL", "1")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = ex._sum(x, ids, w)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    err = ((out - ref).norm() / ref.norm()).item()
    # Both paths are deterministic (repeat runs differ by ~1e-8). The virtual path runs 16/32/64-row tiles and the old
    # one a single 16-row launch (different summation order: ~8e-4 measured), and hot experts went through a different
    # kernel in the old path (1.1-1.7e-3 on both checkpoints), so 5e-3.
    tol = 5e-3
    assert err < tol, f"relative error {err:.2e}"


@gpu
@pytest.mark.parametrize("T", [2048, 8192])
def test_batched_reconstruct_matches_virtual_path(experts, T, monkeypatch):
    """VLLM_QUANTPACK_MOE_RECON=1: experts above fused_rows go through exllamav3's batched reconstruct tier."""
    ex = experts
    if ex.gateless:
        pytest.skip("gateless layers keep the virtual path")
    x = torch.randn((T, ex.H), device="cuda", dtype=torch.bfloat16) * 0.5
    ids, w = _routing(ex, T, 8, T + 1)
    monkeypatch.setattr(type(ex), "RECON", 0)
    ref = ex._sum(x, ids, w)
    monkeypatch.setattr(type(ex), "RECON", 1)
    if not ex._recon_layer():
        pytest.skip("exllamav3 without moe_batch_recon")
    out = ex._sum(x, ids, w)
    err = ((out - ref).norm() / ref.norm()).item()
    # the tier folds the Hadamards into fp16 weights: ~2-3e-3 measured (RTX 3090, 2048-8192 rows)
    assert err < 1e-2, f"relative error {err:.2e}"


@gpu
def test_reconstruct_threshold_keeps_small_chunks_on_virtual_path(experts, monkeypatch):
    """The default VLLM_QUANTPACK_MOE_RECON=4096 is a minimum chunk size: smaller prefill chunks keep the virtual path."""
    ex = experts
    T = 2048
    x = torch.randn((T, ex.H), device="cuda", dtype=torch.bfloat16) * 0.5
    ids, w = _routing(ex, T, 8, 7)

    def no_recon(*a, **k):
        raise AssertionError("a chunk below the threshold went through the reconstruct tier")

    monkeypatch.setattr(ex, "fused_recon", no_recon)
    monkeypatch.setattr(type(ex), "RECON", 4096)
    ex._sum(x, ids, w)


@gpu
@pytest.mark.parametrize("T", [1, 2, 3, 8, 9, 16])
def test_coop_decode_matches_generic_kernel(experts, T):
    """Decode steps (T <= COOP_TOKENS) use exllamav3's fused exl3_moe_coop; it must match exl3_moe without CPU sync."""
    ex = experts
    if not ex.coop:
        pytest.skip("exl3_moe_coop not available for this layer")
    x = torch.randn((T, ex.H), device="cuda", dtype=torch.bfloat16) * 0.5
    ids, w = _routing(ex, T, 8, 100 + T)
    if T >= 3:
        ids[1, -1] = -1                                   # padding slot contributes nothing
    ex.coop = False
    try:
        ref = ex._sum(x, ids, w)
    finally:
        ex.coop = True
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = ex._sum(x, ids, w)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    err = ((out - ref).norm() / ref.norm()).item()
    # Different kernels, both fp16 with fp32 sums: 1.5-1.9e-3 measured on Qwen4-35B-A3B EXL3 3.00
    assert err < 5e-3, f"relative error {err:.2e}"


@gpu
@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("strided", [False, True])
def test_coop_prep_matches_torch_conversions(experts, T, strided, monkeypatch):
    """The fused input conversion (one Triton launch) feeds exl3_moe_coop the same fp16/int64/fp16 tensors as
    x.half() / ids.long() / w.half(), so the result must be bitwise equal; also with a row-strided x (a slice of a
    wider activation) and a padding slot."""
    ex = experts
    if not ex.coop:
        pytest.skip("exl3_moe_coop not available for this layer")
    base = torch.randn((T, ex.H * (2 if strided else 1)), device="cuda", dtype=torch.bfloat16) * 0.5
    x = base[:, :ex.H]
    ids, w = _routing(ex, T, 8, 200 + T)
    if T >= 3:
        ids[1, -1] = -1
    monkeypatch.setattr(ex, "COOP_PREP", False)
    ref = ex._sum(x, ids, w).clone()
    monkeypatch.setattr(ex, "COOP_PREP", True)
    out = ex._sum(x, ids, w)
    assert out.data_ptr() == ex.c_out.data_ptr(), "fast path not taken"
    assert torch.equal(out, ref), f"max abs diff {(out - ref).abs().max().item():.3e}"


@gpu
@pytest.mark.parametrize("T", [1, 3, 300, 2048])
def test_host_experts_match_vram_experts_bit_for_bit(experts, T, request):
    """moe_host.py: half the experts' trellis in pinned host RAM (UVA). The kernels read the same bytes through the
    pointer tables. Decode (coop) gives the same bits as the all-VRAM layer; the prefill tiers add expert outputs with
    atomics, so their summation order (and the last bits) changes from run to run even with every expert in VRAM."""
    ex = experts
    half = frozenset(range(0, ex.E, 2))
    hx = _load_layer(request.node.callspec.params["experts"], host=half)
    assert hx.gate.trellis is None and hx.gate.host_bytes > 0
    x = torch.randn((T, ex.H), device="cuda", dtype=torch.bfloat16) * 0.5
    ids, w = _routing(ex, T, 8, 11 + T)
    ref = ex.forward(x, ids, w)
    out = hx.forward(x, ids, w)
    torch.cuda.synchronize()
    diff = (out.float() - ref.float()).abs().max().item()
    if T <= 16 and ex.coop:
        assert torch.equal(out, ref), f"max abs diff {diff:.3e}"
    else:
        # atomic-add ordering noise (prefill tiers, and decode when the layer has no coop kernel, e.g. mcg packs):
        # 1.2e-7 measured (Qwen4 2.4 bpw, RTX 5060 Ti, 300 and 2048 rows), 6e-8 (Ornith/Nemotron mcg packs, 3090)
        assert diff < 1e-6, f"max abs diff {diff:.3e}"

"""The EXL3 shard GEMM, wrapped as a PyTorch custom op.

Origin: OrcaSAQ2 ops.py (Apache-2.0). vLLM compiles the model with torch.compile and Dynamo cannot trace a raw pybind11
function (it has no source file to inline), so the engine died at startup with "Attempted to call function marked as
skipped ... exllamav3_ext". A custom op tells Dynamo "this is opaque, here is the shape it returns": it stays one node in
the graph and everything around it still compiles, CUDA graphs included.

The whole shard is one op rather than one op per extension call, so the row-count dispatch below stays ordinary eager
Python at runtime instead of becoming a graph-level branch.
"""
import os

import torch
from torch import Tensor

# exllamav3's own dispatch point (exl3.py: AUTO_RECONSTRUCT_THRESHOLD). At or below it the fused kernel reads the packed
# trellis directly; above it, rebuilding the weight once and handing it to cuBLAS is cheaper than one fused GEMM per row.
GEMM_MAX_ROWS = int(os.environ.get("QUANTPACK_EXL3_GEMM_MAX_ROWS", os.environ.get("ORCA_EXL3_GEMM_MAX_ROWS", "144")))
# INT8 prefill above GEMM_MAX_ROWS for mul1 tensors up to INT8_PREFILL_MAX_K bits; off (=0), the fp16 reconstruct +
# hgemm path below is used. On by default with max K 6 (exllamav3's own default is 5). Qwen4-35B-A3B 3.00 bpw on a
# 3090: prefill +14 % (71k tokens: 3928 -> 4447 tok/s), vision encoder (K6) -13 % time on 8 images, +220 MiB free VRAM,
# KLD 0.0187 -> 0.0202; vision battery 71/75 vs 74/75 for fp16, OCR answers unchanged.
INT8_PREFILL = os.environ.get("VLLM_QUANTPACK_EXL3_INT8_PREFILL", "1") != "0"
INT8_PREFILL_MAX_K = float(os.environ.get("EXL3_INT8_PREFILL_MAX_K", "6"))
INT8_SLICE_N = int(os.environ.get("EXL3_INT8_SLICE_N", "32768"))


@torch.library.custom_op("quantpack::exl3_gemm", mutates_args=())
def exl3_gemm(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
              oc: int, k: float, mcg: bool, mul1: bool) -> Tensor:
    # k is declared float because the mul1 half rates are 1.5/2.5/3.5; the extension takes either, but a custom-op schema
    # has to pick one type, so narrow it back here.
    y = torch.empty((x.shape[0], oc), dtype=torch.half, device=x.device)
    _gemm_into(x, trellis, suh, svh, k, mcg, mul1, y)
    return y


def _int8_ok(ext, x, k, mcg, mul1, ic, oc) -> bool:
    return INT8_PREFILL and mul1 and not mcg and k <= INT8_PREFILL_MAX_K and ic % 128 == 0 and oc % 128 == 0 \
        and getattr(ext, "HAS_INT8_PREFILL", False) and x.dtype == torch.half


def _gemm_into(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor, k: float, mcg: bool, mul1: bool, y: Tensor) -> None:
    """One EXL3 shard: y (rows, oc) = x @ W. y may be a column slice of a wider output (row stride > oc): the INT8 path
    writes it in place, the other paths go through a contiguous scratch when it is."""
    from exllamav3.ext import exllamav3_ext as ext
    if float(k).is_integer():
        k = int(k)
    rows, ic = x.shape
    oc = y.shape[1]
    if not (rows > GEMM_MAX_ROWS and _int8_ok(ext, x, k, mcg, mul1, ic, oc)) and not y.is_contiguous():
        t = torch.empty((rows, oc), dtype=torch.half, device=x.device)
        _gemm_into(x, trellis, suh, svh, k, mcg, mul1, t)
        y.copy_(t)
        return
    if rows <= GEMM_MAX_ROWS:
        # (A, trellis, C, suh, A_had_scratch, svh, kernel, mcg, mul1, acc_mode); kernel -1 lets the extension choose.
        ext.exl3_gemm(x, trellis, y, suh, torch.empty_like(x), svh, -1, mcg, mul1, 0)
    elif _int8_ok(ext, x, k, mcg, mul1, ic, oc):
        # exllamav3 >= 1.7.0 INT8 prefill (LinearEXL3.reconstruct_hgemm): the input is Hadamard-rotated and quantized
        # per row to int8, the weight slice is reconstructed straight to int8 (fixed mul1 codebook scale), and the
        # GEMM runs on the int8 tensor cores with the output Hadamard and dequant fused in its epilogue. On GeForce
        # Ampere the fp16 MMA with fp32 accumulation runs at half rate and the int8 one does not.
        xc = x if x.is_contiguous() else x.contiguous()
        xq = torch.empty((rows, ic), dtype=torch.int8, device=x.device)
        row_scales = torch.empty((rows,), dtype=torch.float32, device=x.device)
        ext.had_r_128_quant_int8(xc, xq, row_scales, suh, 1.0)
        slice_n = oc
        if oc > INT8_SLICE_N:
            n_slices = (oc + INT8_SLICE_N - 1) // INT8_SLICE_N
            slice_n = ((oc + n_slices - 1) // n_slices + 127) // 128 * 128
        wq_ = torch.empty((min(oc, slice_n) * ic,), dtype=torch.int8, device=x.device)
        for n0 in range(0, oc, slice_n):
            n1 = min(n0 + slice_n, oc)
            wq = wq_[:(n1 - n0) * ic].view(n1 - n0, ic)
            w_scale = ext.reconstruct_int8_slice(wq, trellis, k, False, True, n0)
            whole = n0 == 0 and n1 == oc
            ext.igemm_had_dequant(xq, wq, y if whole else y[:, n0:n1], row_scales, svh if whole else svh[n0:n1], w_scale)
        del wq_, xq
    else:
        # Reconstruct into a SCRATCH buffer, freed on exit: keeping it resident would undo the compression.
        xh = torch.empty_like(x)
        ext.had_r_128(x, xh, suh, None, 1.0)
        w = torch.empty((ic, oc), dtype=torch.half, device=x.device)
        ext.reconstruct(w, trellis, k, mcg, mul1)
        ext.hgemm_recon(xh, w, y)
        del w, xh
        ext.had_r_128(y, y, None, svh, 1.0)


# --- Fused projections above SLICED_MAX_ROWS: every shard writes its own columns of one output ------------------------
# (no per-shard outputs joined by torch.cat afterwards: 1.3 % of a 71k-token Qwen4 prefill on a 3090 went to that copy)
SHARDS: list = []         # index -> list of shard dicts (the custom op only receives the index)


@torch.library.custom_op("quantpack::exl3_gemm_shards", mutates_args=())
def exl3_gemm_shards(x: Tensor, idx: int, oc: int) -> Tensor:
    y = torch.empty((x.shape[0], oc), dtype=torch.half, device=x.device)
    c0 = 0
    for s in SHARDS[idx]:
        _gemm_into(x, s["trellis"], s["suh"], s["svh"], float(s["K"]), s["mcg"], s["mul1"], y[:, c0:c0 + s["oc"]])
        c0 += s["oc"]
    return y


@exl3_gemm_shards.register_fake
def _exl3_gemm_shards_fake(x: Tensor, idx: int, oc: int) -> Tensor:
    return x.new_empty((x.shape[0], oc), dtype=torch.half)


@exl3_gemm.register_fake
def _exl3_gemm_fake(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
                    oc: int, k: float, mcg: bool, mul1: bool) -> Tensor:
    return x.new_empty((x.shape[0], oc), dtype=torch.half)


# --- Fused projections: one sliced exl3_mgemm for the shards of a fused layer (q/k/v, gate/up, GDN qkv/z) -------------
# The shards share the input and are cut into equal-width column slices that run as one launch (exllamav3's
# SlicedMultiLinear scheme, exllamav3 >= 1.7.0): the Hadamard transform of x runs once per shard and the slices fill the
# GPU together. Used for few rows (decode, MTP verification); above SLICED_MAX_ROWS the per-shard path is kept.
SLICED_MAX_ROWS = int(os.environ.get("VLLM_QUANTPACK_EXL3_SLICED_ROWS", "32"))
SLICED: list = []        # index -> Sliced (the custom op only receives the index)
_SLICED_BUFS: dict = {}   # ((widths, ic, device), rows) -> (outputs, output pointer table, Hadamard scratch)


class Sliced:
    """Pointer tables of a fused layer's shards, plus per-row-count output buffers and output pointer tables (built
    on first use, outside graph capture: vLLM runs every capture size eagerly first)."""

    def __init__(self, shards: list[dict], device):
        import math
        self.shards = shards
        self.ic = shards[0]["ic"]
        self.K = shards[0]["K"]
        self.mcg, self.mul1 = shards[0]["mcg"], shards[0]["mul1"]
        widths = [s["oc"] for s in shards]
        self.width = math.gcd(*widths)
        tp, sp, self.offs, sw, strd, srcs = [], [], [], [], [], []
        for i, s in enumerate(shards):
            t = s["trellis"]
            for n0 in range(0, s["oc"], self.width):
                tp.append(t.data_ptr() + (n0 // 16) * t.shape[-1] * t.element_size())
                sp.append(s["svh"].data_ptr() + n0 * s["svh"].element_size())
                self.offs.append((i, n0 * 2))          # fp16 outputs
                sw.append(min(self.width, s["oc"] - n0))
                strd.append(s["oc"])                   # row stride of the shard's trellis and output
                srcs.append(i)
        L = lambda v, dt=torch.long: torch.tensor(v, dtype=dt, device=device)
        self.p_tr, self.p_svh = L(tp), L(sp)
        self.p_suh = L([s["suh"].data_ptr() for s in shards])
        self.size_n, self.stride, self.src = L(sw, torch.int32), L(strd, torch.int32), L(srcs, torch.int32)
        self.n = len(sw)
        self.carrier = torch.empty((1, 1, self.width), dtype=torch.half, device=device)
        self.key = (tuple(widths), self.ic, str(device))

    @staticmethod
    def build(shards: list[dict], device):
        """A Sliced for these shards, or None when they cannot share one launch."""
        from exllamav3.ext import exllamav3_ext as ext
        import math
        if len(shards) < 2 or not hasattr(ext, "exl3_mgemm"):
            return None
        s0 = shards[0]
        if any(s["K"] != s0["K"] or s["mcg"] != s0["mcg"] or s["mul1"] != s0["mul1"] or s["ic"] != s0["ic"]
               for s in shards) or not float(s0["K"]).is_integer():
            return None
        widths = [s["oc"] for s in shards]
        w = math.gcd(*widths)
        if w % 128 or w < 256 or any(x % 128 for x in widths):
            return None
        if any(not s["trellis"].is_contiguous() or not s["svh"].is_contiguous() for s in shards):
            return None
        return Sliced(shards, device)

    def run(self, x: Tensor) -> Tensor:
        from exllamav3.ext import exllamav3_ext as ext
        m = x.shape[0]
        # Output buffers and pointer tables are shared by every layer with the same shard widths: the layers run one
        # after another and the outputs are copied out (torch.cat) right away, so one set per (widths, rows) is enough
        key = (self.key, m)
        c = _SLICED_BUFS.get(key)
        if c is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("vllm-quantpack: sliced EXL3 GEMM met a new row count during graph capture")
            outs = [torch.empty((m, s["oc"]), dtype=torch.half, device=x.device) for s in self.shards]
            cp = torch.tensor([outs[i].data_ptr() + o for i, o in self.offs], dtype=torch.long, device=x.device)
            xh = torch.empty((len(self.shards), m, self.ic), dtype=torch.half, device=x.device)
            c = _SLICED_BUFS[key] = (outs, cp, xh)
        outs, cp, xh = c
        ext.exl3_mgemm(x.view(1, m, self.ic), self.p_tr, self.carrier.expand(self.n, m, self.width), self.p_suh, xh,
                       self.p_svh, None, None, int(self.K), -1, self.mcg, self.mul1, -1, -1, 0, 1,
                       self.size_n, cp, self.stride, self.src, len(self.shards))
        return torch.cat(outs, dim=-1)


@torch.library.custom_op("quantpack::exl3_sliced", mutates_args=())
def exl3_sliced(x: Tensor, idx: int, oc: int) -> Tensor:
    return SLICED[idx].run(x)


@exl3_sliced.register_fake
def _exl3_sliced_fake(x: Tensor, idx: int, oc: int) -> Tensor:
    return x.new_empty((x.shape[0], oc), dtype=torch.half)

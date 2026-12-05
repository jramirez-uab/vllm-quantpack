"""One launch that prepares the inputs of exllamav3's fused decode MoE (ext.exl3_moe_coop).

The kernel takes fp16 activations, int64 expert ids and fp16 routing weights, while vLLM hands bf16 activations,
int32 ids and fp32 weights. Done with torch, that is three small kernels per MoE layer (x.half(), ids.long(),
w.half()); at decode they cost about as much as the expert GEMVs of a whole layer, so they are fused here.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _coop_prep_kernel(x_ptr, sx, ids_ptr, sid, w_ptr, sw, xh_ptr, sel_ptr, rw_ptr, H, K,
                      BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr):
    r = tl.program_id(0)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        m = offs < H
        v = tl.load(x_ptr + r * sx + offs, mask=m)
        tl.store(xh_ptr + r * H + offs, v.to(tl.float16), mask=m)
    ko = tl.arange(0, BLOCK_K)
    km = ko < K
    tl.store(sel_ptr + r * K + ko, tl.load(ids_ptr + r * sid + ko, mask=km).to(tl.int64), mask=km)
    tl.store(rw_ptr + r * K + ko, tl.load(w_ptr + r * sw + ko, mask=km).to(tl.float16), mask=km)


def coop_prep(x, topk_ids, topk_weights, xh_buf, sel_buf, rw_buf):
    """Write x (T, H) as fp16, topk_ids (T, k) as int64 and topk_weights (T, k) as fp16 into the flat scratch
    buffers and return contiguous (T, H), (T, k), (T, k) views of them. The last dimension of every input must
    have unit stride."""
    T, H = x.shape
    K = topk_ids.shape[1]
    xh = xh_buf[:T * H].view(T, H)
    sel = sel_buf[:T * K].view(T, K)
    rw = rw_buf[:T * K].view(T, K)
    _coop_prep_kernel[(T,)](x, x.stride(0), topk_ids, topk_ids.stride(0), topk_weights, topk_weights.stride(0),
                            xh, sel, rw, H, K, BLOCK_H=1024, BLOCK_K=triton.next_power_of_2(K), num_warps=4)
    return xh, sel, rw


def can_prep(x, topk_ids, topk_weights) -> bool:
    return (x.dim() == 2 and topk_ids.dim() == 2 and topk_weights.dim() == 2
            and x.stride(-1) == 1 and topk_ids.stride(-1) == 1 and topk_weights.stride(-1) == 1
            and topk_weights.shape == topk_ids.shape and x.shape[0] == topk_ids.shape[0])

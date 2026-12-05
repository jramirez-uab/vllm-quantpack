"""Triton split-K kernel of Qwen4Exp QSA sparse attention over packed per-token-head KV caches (see qsa_kv.py).

Same selection, paging and online softmax as vLLM's `_qsa_sparse_paged_gqa_splitk_kernel`; only the K/V loads differ:
- K_BITS 8 (k8v4_per_token_head): int8 key with an fp32 scale per (token, KV head), applied to the scores;
- K_BITS 4 (int4_per_token_head): key nibbles with the zero point in the scale's low mantissa bits; the query is split
  into its even and odd dimensions so the packed bytes need no interleave, and the zero point is a score correction.
- the value is int4 in both formats and is dequantized to fp16 for the PV dot, again as even / odd halves.
The cache lives in the randomized-Hadamard domain. The kernel rotates the query with the ±1 matrix `rot` (D·H) and the
output back with `irot` (H·D, then 1/hs) as tensor-core dots, so no host pass is left: with one split it writes the gated
output, otherwise rotated-back fp32 partials for the stock merge, which gates. Imported on first use: needs Triton.
"""
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_selected_tokens, qsa_selection_count
from vllm.triton_utils import tl, triton


@triton.jit
def _scale_and_zero(raw):
    """(scale, zero point) of an fp32 scale whose low 4 mantissa bits hold the 4-bit zero point."""
    bits = raw.to(tl.int32, bitcast=True)
    return (bits & -16).to(tl.float32, bitcast=True), (bits & 0xF).to(tl.float32)


@triton.jit(do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"])
def _qsa_packed_splitk_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, k_scale_ptr, v_scale_ptr, rot_ptr, irot_ptr, gate_ptr,
    indices_ptr, positions_ptr, block_table_ptr, token_to_req_ptr,
    partial_output_ptr, partial_lse_ptr, output_ptr,
    softmax_scale,
    stride_q_row, stride_q_head,
    stride_k_block: tl.int64, stride_k_token: tl.int64, stride_k_head: tl.int64,
    stride_v_block: tl.int64, stride_v_token: tl.int64, stride_v_head: tl.int64,
    stride_ks_block: tl.int64, stride_ks_token: tl.int64, stride_ks_head: tl.int64,
    stride_vs_block: tl.int64, stride_vs_token: tl.int64, stride_vs_head: tl.int64,
    stride_indices_row, stride_table_req, stride_output_row, stride_output_head, stride_gate_row, stride_gate_head,
    num_rows, num_cache_blocks, num_requests,
    TOPK: tl.constexpr, BLOCK_TOPK: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr, NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    K_BITS: tl.constexpr, FUSED_ROT: tl.constexpr, Q_INT8: tl.constexpr = False, K_ROWMAJOR: tl.constexpr = False,
) -> None:
    HALF: tl.constexpr = HEAD_DIM // 2
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    position = tl.load(positions_ptr + row)
    valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    half_offsets = tl.arange(0, HALF)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE
    q_base = q_ptr + row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head
    CHUNK: tl.constexpr = 64
    chunk_offsets = tl.arange(0, CHUNK)
    dim_offsets = tl.arange(0, HEAD_DIM)
    if not FUSED_ROT:
        # the host already rotated the query (one GEMM over all the rows)
        if K_BITS == 8:
            query = tl.load(q_base + dim_offsets[None, :], mask=head_mask, other=0.0)
        else:
            q_even = tl.load(q_base + 2 * half_offsets[None, :], mask=head_mask, other=0.0)
            q_odd = tl.load(q_base + 2 * half_offsets[None, :] + 1, mask=head_mask, other=0.0)
            q_sum = tl.sum(q_even.to(tl.float32) + q_odd.to(tl.float32), axis=1)
    elif K_BITS == 8:
        # query · rot: ±1 entries, so bf16 inputs with fp32 accumulation give the host rotation's values
        q_acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        for c in tl.static_range(0, HEAD_DIM, CHUNK):
            q_chunk = tl.load(q_base + c + chunk_offsets[None, :], mask=head_mask, other=0.0)
            rot = tl.load(rot_ptr + (c + chunk_offsets[:, None]) * HEAD_DIM + dim_offsets[None, :])
            q_acc = tl.dot(q_chunk, rot, acc=q_acc)
        query = q_acc.to(tl.bfloat16)
    else:
        q_even_acc = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
        q_odd_acc = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
        for c in tl.static_range(0, HEAD_DIM, CHUNK):
            q_chunk = tl.load(q_base + c + chunk_offsets[None, :], mask=head_mask, other=0.0)
            rot_rows = rot_ptr + (c + chunk_offsets[:, None]) * HEAD_DIM + 2 * half_offsets[None, :]
            q_even_acc = tl.dot(q_chunk, tl.load(rot_rows), acc=q_even_acc)
            q_odd_acc = tl.dot(q_chunk, tl.load(rot_rows + 1), acc=q_odd_acc)
        q_even = q_even_acc.to(tl.bfloat16)
        q_odd = q_odd_acc.to(tl.bfloat16)
        q_sum = tl.sum(q_even.to(tl.float32) + q_odd.to(tl.float32), axis=1)

    if K_BITS == 8 and Q_INT8:
        # SageAttention-style: the query quantized to int8 per (row, head), so QK^T runs on the int8 tensor cores
        # straight from the int8 keys (no key conversion, 2x the bf16 MMA rate); the query scale joins the key scale
        q_f = query.to(tl.float32)
        q_scale = tl.maximum(tl.max(tl.abs(q_f), axis=1), 1.0e-20) / 127.0
        q_div = q_f / q_scale[:, None]
        query_i8 = tl.where(q_div >= 0, q_div + 0.5, q_div - 0.5).to(tl.int8)
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    zero_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = qsa_selected_tokens(indices_ptr + row * stride_indices_row, position, columns,
                                             BLOCK_TOPK, COMPRESS_RATIO)
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid &= selected_page < PAGE_TABLE_WIDTH
        physical_page = tl.load(block_table_ptr + safe_request * stride_table_req
                                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1), mask=valid, other=-1)
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)

        k_scale_raw = tl.load(k_scale_ptr + safe_page * stride_ks_block + page_offset * stride_ks_token
                              + kv_head * stride_ks_head, mask=valid, other=0.0)
        k_rows = k_cache_ptr + safe_page[None, :] * stride_k_block + page_offset[None, :] * stride_k_token \
            + kv_head * stride_k_head
        if K_BITS == 8:
            if K_ROWMAJOR:
                # token-major tile (each token's 256 key bytes contiguous), transposed in registers for the dot
                k_tok = k_cache_ptr + safe_page[:, None] * stride_k_block + page_offset[:, None] * stride_k_token \
                    + kv_head * stride_k_head
                keys = tl.trans(tl.load(k_tok + dim_offsets[None, :], mask=valid[:, None], other=0))
            else:
                keys = tl.load(k_rows + dim_offsets[:, None], mask=valid[None, :], other=0)
            if Q_INT8:
                scores = tl.dot(query_i8, keys, out_dtype=tl.int32).to(tl.float32) * (q_scale[:, None] * k_scale_raw[None, :])
            else:
                # int8 is exact in bf16 (8-bit significand), so the dot stays on the bf16 tensor cores
                scores = tl.dot(query, keys.to(tl.bfloat16)) * k_scale_raw[None, :]
        else:
            if K_ROWMAJOR:
                k_tok = k_cache_ptr + safe_page[:, None] * stride_k_block + page_offset[:, None] * stride_k_token \
                    + kv_head * stride_k_head
                packed = tl.trans(tl.load(k_tok + half_offsets[None, :], mask=valid[:, None], other=0))
            else:
                packed = tl.load(k_rows + half_offsets[:, None], mask=valid[None, :], other=0)
            k_scale, k_zero = _scale_and_zero(k_scale_raw)
            raw = tl.dot(q_even, (packed & 0xF).to(tl.bfloat16))
            raw = tl.dot(q_odd, ((packed >> 4) & 0xF).to(tl.bfloat16), acc=raw)
            scores = (raw - q_sum[:, None] * k_zero[None, :]) * k_scale[None, :]

        v_scale_raw = tl.load(v_scale_ptr + safe_page * stride_vs_block + page_offset * stride_vs_token
                              + kv_head * stride_vs_head, mask=valid, other=0.0)
        v_scale, v_zero = _scale_and_zero(v_scale_raw)
        v_packed = tl.load(v_cache_ptr + safe_page[:, None] * stride_v_block + page_offset[:, None] * stride_v_token
                           + kv_head * stride_v_head + half_offsets[None, :], mask=valid[:, None], other=0)
        # nibbles are exact in fp16; the value scale goes on the probabilities and the zero point is a row correction
        v_even = (v_packed & 0xF).to(tl.float16)
        v_odd = ((v_packed >> 4) & 0xF).to(tl.float16)

        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        p_scaled = (probabilities * v_scale[None, :]).to(tl.float16)
        acc_even = tl.dot(p_scaled, v_even, acc=acc_even * alpha[:, None])
        acc_odd = tl.dot(p_scaled, v_odd, acc=acc_odd * alpha[:, None])
        zero_acc = zero_acc * alpha + tl.sum(p_scaled.to(tl.float32) * v_zero[None, :], axis=1)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = 1.0 / tl.maximum(normalizer, 1.0e-20)
    out_even = tl.where(has_values[:, None], (acc_even - zero_acc[:, None]) * inv_normalizer[:, None], 0.0)
    out_odd = tl.where(has_values[:, None], (acc_odd - zero_acc[:, None]) * inv_normalizer[:, None], 0.0)
    partial_row = (split_id * num_rows + row).to(tl.int64)
    if not FUSED_ROT:
        # one split only: the rotated output, rotated back and gated by the host
        o_base = output_ptr + row * stride_output_row + (first_head + head_offsets[:, None]) * stride_output_head
        tl.store(o_base + 2 * half_offsets[None, :], out_even.to(output_ptr.dtype.element_ty), mask=head_mask)
        tl.store(o_base + 2 * half_offsets[None, :] + 1, out_odd.to(output_ptr.dtype.element_ty), mask=head_mask)
    else:
        # rotate back: o = attn · irot / hs, the rotated output split in bf16 high and low parts (about 16-bit exact)
        even_hi = out_even.to(tl.bfloat16)
        even_lo = (out_even - even_hi.to(tl.float32)).to(tl.bfloat16)
        odd_hi = out_odd.to(tl.bfloat16)
        odd_lo = (out_odd - odd_hi.to(tl.float32)).to(tl.bfloat16)
        for c in tl.static_range(0, HEAD_DIM, CHUNK):
            irot_rows = irot_ptr + (2 * half_offsets[:, None]) * HEAD_DIM + c + chunk_offsets[None, :]
            irot_even = tl.load(irot_rows)
            irot_odd = tl.load(irot_rows + HEAD_DIM)
            o = tl.dot(even_hi, irot_even)
            o = tl.dot(even_lo, irot_even, acc=o)
            o = tl.dot(odd_hi, irot_odd, acc=o)
            o = tl.dot(odd_lo, irot_odd, acc=o)
            o = o * (1.0 / HEAD_DIM)
            if NUM_SPLITS == 1:
                # the stock order: bf16 attention output, then the fp32 sigmoid gate
                gate = tl.load(gate_ptr + row * stride_gate_row + (first_head + head_offsets[:, None]) * stride_gate_head
                               + c + chunk_offsets[None, :], mask=head_mask, other=0.0).to(tl.float32)
                gated = o.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(gate)
                tl.store(output_ptr + row * stride_output_row + (first_head + head_offsets[:, None]) * stride_output_head
                         + c + chunk_offsets[None, :], gated.to(output_ptr.dtype.element_ty), mask=head_mask)
            else:
                tl.store(partial_output_ptr + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM
                         + c + chunk_offsets[None, :], o, mask=head_mask)
    if NUM_SPLITS > 1:
        partial_lse = tl.where(has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        tl.store(partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets, partial_lse,
                 mask=head_offsets < GROUP_SIZE)

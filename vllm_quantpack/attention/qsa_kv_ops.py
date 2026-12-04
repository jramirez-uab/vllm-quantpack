"""Triton split-K kernel of Qwen4Exp QSA sparse attention over packed per-token-head KV caches (see qsa_kv.py).

Same selection, paging and online softmax as vLLM's `_qsa_sparse_paged_gqa_splitk_kernel`; only the K/V loads differ:
- K_BITS 8 (k8v4_per_token_head): int8 key with an fp32 scale per (token, KV head), applied to the scores;
- K_BITS 4 (int4_per_token_head): key nibbles with the zero point in the scale's low mantissa bits; the query is split
  into its even and odd dimensions so the packed bytes need no interleave, and the zero point is a score correction.
- the value is int4 in both formats and is dequantized to fp16 for the PV dot, again as even / odd halves.
The kernel writes the attention output before the output gate: the cache lives in the randomized-Hadamard domain, so
the host rotates the output back before gating it. Imported on first use: needs Triton.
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
    q_ptr, k_cache_ptr, v_cache_ptr, k_scale_ptr, v_scale_ptr,
    indices_ptr, positions_ptr, block_table_ptr, token_to_req_ptr,
    partial_output_ptr, partial_lse_ptr, output_ptr,
    softmax_scale,
    stride_q_row, stride_q_head,
    stride_k_block: tl.int64, stride_k_token: tl.int64, stride_k_head: tl.int64,
    stride_v_block: tl.int64, stride_v_token: tl.int64, stride_v_head: tl.int64,
    stride_ks_block: tl.int64, stride_ks_token: tl.int64, stride_ks_head: tl.int64,
    stride_vs_block: tl.int64, stride_vs_token: tl.int64, stride_vs_head: tl.int64,
    stride_indices_row, stride_table_req, stride_output_row, stride_output_head,
    num_rows, num_cache_blocks, num_requests,
    TOPK: tl.constexpr, BLOCK_TOPK: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr, NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    K_BITS: tl.constexpr,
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
    if K_BITS == 8:
        dim_offsets = tl.arange(0, HEAD_DIM)
        query = tl.load(q_base + dim_offsets[None, :], mask=head_mask, other=0.0)
    else:
        q_even = tl.load(q_base + 2 * half_offsets[None, :], mask=head_mask, other=0.0)
        q_odd = tl.load(q_base + 2 * half_offsets[None, :] + 1, mask=head_mask, other=0.0)
        q_sum = tl.sum(q_even.to(tl.float32) + q_odd.to(tl.float32), axis=1)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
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
            keys = tl.load(k_rows + dim_offsets[:, None], mask=valid[None, :], other=0)
            # int8 is exact in bf16 (8-bit significand), so the dot stays on the bf16 tensor cores
            scores = tl.dot(query, keys.to(tl.bfloat16)) * k_scale_raw[None, :]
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
        v_even = (((v_packed & 0xF).to(tl.float32) - v_zero[:, None]) * v_scale[:, None]).to(tl.float16)
        v_odd = ((((v_packed >> 4) & 0xF).to(tl.float32) - v_zero[:, None]) * v_scale[:, None]).to(tl.float16)

        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        p16 = probabilities.to(tl.float16)
        acc_even = tl.dot(p16, v_even, acc=acc_even * alpha[:, None])
        acc_odd = tl.dot(p16, v_odd, acc=acc_odd * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = 1.0 / tl.maximum(normalizer, 1.0e-20)
    out_even = tl.where(has_values[:, None], acc_even * inv_normalizer[:, None], 0.0)
    out_odd = tl.where(has_values[:, None], acc_odd * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        o_base = output_ptr + row * stride_output_row + (first_head + head_offsets[:, None]) * stride_output_head
        tl.store(o_base + 2 * half_offsets[None, :], out_even.to(output_ptr.dtype.element_ty), mask=head_mask)
        tl.store(o_base + 2 * half_offsets[None, :] + 1, out_odd.to(output_ptr.dtype.element_ty), mask=head_mask)
    else:
        partial_lse = tl.where(has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        partial_row = (split_id * num_rows + row).to(tl.int64)
        p_base = partial_output_ptr + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM
        tl.store(p_base + 2 * half_offsets[None, :], out_even, mask=head_mask)
        tl.store(p_base + 2 * half_offsets[None, :] + 1, out_odd, mask=head_mask)
        tl.store(partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets, partial_lse,
                 mask=head_offsets < GROUP_SIZE)

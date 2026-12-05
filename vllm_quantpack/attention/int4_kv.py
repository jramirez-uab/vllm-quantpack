"""int4_per_token_head KV cache: exact and faster attention on vLLM's Triton backend.

vLLM 0.31's packed INT4 read kernel (`_attn_packed` in v1/attention/ops/int4_per_token_head.py) has three problems,
measured on an A40 and an RTX PRO 6000 Blackwell with Qwen3.8-27B shapes (24 query / 4 KV heads, head 256) against
an fp64 reference computed from the same cache (python -m vllm_quantpack.tools.int4_kv_bench):

1. Wrong output at long context. Its dots run on fp32 operands, which Triton rounds to TF32, but the value
   zero-point correction `sum(P * v_scale * v_zp)` uses the unrounded P. The rounding error times the zero point
   (~8) does not cancel: relative error 11 % at 32k and 28 % at 229k.
2. Slow prefill. fp32 operands keep the tensor cores below bf16 rate and double the shared memory per tile, so it
   runs with BLOCK_M 16: 2 query tokens per program, every program re-reads and unpacks the whole cache.
3. Slow decode with speculative decoding. The split-KV (3D) path is used only when every request has one query
   token; MTP verification has 2, so decode falls back to one program per KV head scanning the whole context.
4. Slow long-context decode. The split-KV path reads 16 tokens per tile in 16 segments: 4 KV heads x 16 segments
   leave most SMs idle and every program unpacks the cache in small steps.
5. Decode with more than 2 query tokens reads the cache several times. BLOCK_M is 16 query rows, so with 6 query
   heads per KV head a program holds 2 query tokens: an MTP 3 step (4 tokens) launches 2 programs per KV head and
   segment, each scanning and unpacking the same keys and values.

The patch generates a copy of the kernel and its launcher with: tensor-core operands in the query dtype (the nibbles
0..15 are exact in bf16) and the zero-point sum taken on the same rounded P, fp32 accumulators unchanged; prefill
tiles BLOCK_M 64 / TILE 64 / 8 warps / 2 stages; the split-KV path for up to MAX_Q_SPLIT_KV query tokens per request,
with 64-token tiles, a query block wide enough for every query token of the step (so the cache is read once) and a
segment count that follows the GPU's SM count (the Triton metadata builder of an int4
cache allocates its segment buffers for that count: +38 MiB at 64 segments and 24 query heads). Result: relative error 0.4 %, prefill attention 1.9x faster,
MTP decode attention 36x faster at 259k (RTX PRO 6000 Blackwell: 436 -> 12 ms per step over 16 layers).

The copy is produced by exact text edits of the installed vLLM source. If any anchor is missing (another vLLM
version) nothing is patched and the stock kernel stays. VLLM_QUANTPACK_INT4_KV=0 disables the patch.
"""
import hashlib
import importlib.util
import inspect
import itertools
import os
import tempfile
import textwrap

MODULE = "vllm.v1.attention.ops.int4_per_token_head"
PACKED_DTYPES = ("int4_per_token_head", "k8v4_per_token_head")   # caches served by the packed kernel
MAX_Q_SPLIT_KV = 4               # MTP / EAGLE verification with up to 3 draft tokens
# Triton prefill tiles (BLOCK_M, TILE_SIZE, num_warps, num_stages) by compute-capability major, from
# int4_kv_bench. Ampere/Ada (8.x): A40. Consumer Blackwell (12.x): RTX PRO 6000 Server, to be confirmed on an
# RTX 5060 Ti (36 SMs instead of 188). VLLM_QUANTPACK_INT4_TILES="64,64,8,2" overrides.
PREFILL_TILES_BY_MAJOR = {8: (64, 64, 8, 2), 12: (64, 64, 8, 2)}
PREFILL_TILES_DEFAULT = (64, 64, 8, 2)
# Split-KV decode (TILE_SIZE, num_warps), the same on both GPUs measured. MTP step over 16 layers at 259k:
#   RTX PRO 6000 (188 SMs): stock (16, 4) x 16 segments 44 ms; (64, 4) x 16 25 ms, x 32 18 ms, x 64 12 ms, x 128 11.5 ms
#   A40 (84 SMs):           stock 60 ms; (64, 4) x 16 42 ms, x 32 24 ms, x 64 24 ms, x 128 22 ms
# The gain stops once the grid (2 query blocks x 4 KV heads x segments) covers about two waves of SMs, so the segment
# count follows the SM count: next power of two of SMs / 4, between 16 (vLLM's value) and 128.
# VLLM_QUANTPACK_INT4_DECODE="64,4,auto" overrides (tile, warps, segments or auto); an optional fourth value caps the
# query rows per split-KV program (DECODE_MAX_M; 16 is vLLM's fixed BLOCK_M).
DECODE_TILES_DEFAULT = (64, 4, "auto")
DECODE_MAX_M = 64
MIN_SEGMENTS, MAX_SEGMENTS = 16, 128


def prefill_tiles(major):
    env = os.environ.get("VLLM_QUANTPACK_INT4_TILES")
    if env:
        return tuple(int(x) for x in env.split(","))
    return PREFILL_TILES_BY_MAJOR.get(major, PREFILL_TILES_DEFAULT)


def segments_for(sms):
    """Split-KV segments per sequence for a GPU with `sms` multiprocessors."""
    n = 1 << max(0, -(-sms // 4) - 1).bit_length()
    return min(MAX_SEGMENTS, max(MIN_SEGMENTS, n))


def decode_tiles(sms):
    """(tile, warps, segments) for the split-KV decode on a GPU with `sms` multiprocessors."""
    env = os.environ.get("VLLM_QUANTPACK_INT4_DECODE")
    tile, warps, segments, *max_m = env.split(",") if env else DECODE_TILES_DEFAULT
    segments = segments_for(sms) if str(segments).strip() == "auto" else int(segments)
    return (int(tile), int(warps), segments) + tuple(int(m) for m in max_m[:1])

# (old, new): each `old` must occur exactly once in the stock kernel source.
KERNEL_EDITS = (
    ("def _attn_packed(", "def _attn_packed_qp("),
    ("Q_sum = tl.sum(Q_s0, axis=1) + tl.sum(Q_s1, axis=1)",
     "Q_sum = tl.sum(Q_s0, axis=1) + tl.sum(Q_s1, axis=1)\n"
     "    Q_s0 = Q_s0.to(query_ptr.dtype.element_ty)\n"
     "    Q_s1 = Q_s1.to(query_ptr.dtype.element_ty)"),
    ("K_s0 = K_s0_u.to(tl.float32)", "K_s0 = K_s0_u.to(query_ptr.dtype.element_ty)"),
    ("K_s1 = K_s1_u.to(tl.float32)", "K_s1 = K_s1_u.to(query_ptr.dtype.element_ty)"),
    ("V_s0 = V_s0_u.to(tl.float32)", "V_s0 = V_s0_u.to(query_ptr.dtype.element_ty)"),
    ("V_s1 = V_s1_u.to(tl.float32)", "V_s1 = V_s1_u.to(query_ptr.dtype.element_ty)"),
    ("Pv_zp_sum = tl.sum(P_v * v_zp[None, :], axis=1)",
     "P_v16 = P_v.to(query_ptr.dtype.element_ty)\n"
     "        Pv_zp_sum = tl.sum(P_v16.to(tl.float32) * v_zp[None, :], axis=1)"),
    ("acc_s0 += tl.dot(P_v, V_s0)", "acc_s0 += tl.dot(P_v16, V_s0)"),
    ("acc_s1 += tl.dot(P_v, V_s1)", "acc_s1 += tl.dot(P_v16, V_s1)"),
)

# (old, new): each `old` must occur exactly once in the stock launcher source.
LAUNCH_EDITS = (
    ("def _launch_packed_attn(", "def _launch_packed_attn_qp("),
    # The segment buffers have one row per query token (seq_threshold_3D rows): split-KV only when they fit.
    ("    use_3d = not (\n",
     "    TILE_SIZE_DECODE = max(TILE_SIZE_DECODE, _QP_DECODE_TILES[0])\n    use_3d = not (\n"),
    ("or max_seqlen_q > 1\n",
     "or max_seqlen_q > _QP_MAX_Q_SPLIT_KV\n        or q.shape[0] > softmax_segm_output.shape[0]\n"),
    ("    grid: tuple[Any, ...]\n",
     "    launch_kw = {'num_warps': _QP_DECODE_TILES[1]} if use_3d else {}\n"
     # One split-KV program per KV head and segment holds every query token of the step: the cache is read once.
     "    if use_3d and max_seqlen_q * num_queries_per_kv > BLOCK_M:\n"
     "        BLOCK_M = min(max(BLOCK_M, _QP_DECODE_TILES[3]),\n"
     "                      triton.next_power_of_2(max_seqlen_q * num_queries_per_kv))\n"
     "        BLOCK_Q = BLOCK_M // num_queries_per_kv\n"
     "        total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs\n"
     "    if not use_3d and max_seqlen_q > 1:\n"
     "        BLOCK_M = max(BLOCK_M, _QP_PREFILL_TILES[0])\n"
     "        BLOCK_Q = BLOCK_M // num_queries_per_kv\n"
     "        total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs\n"
     "        TILE_SIZE_PREFILL = _QP_PREFILL_TILES[1]\n"
     # Head 512 (Gemma 4 global layers): two stages overflow the 100 KB of shared memory of sm_86 with vLLM's aligned
     # K/V loads (after 0.34); one stage fits.
     "        launch_kw = {'num_warps': _QP_PREFILL_TILES[2],\n"
     "                     'num_stages': 1 if q.shape[-1] > 256 else _QP_PREFILL_TILES[3]}\n"
     "    grid: tuple[Any, ...]\n"),
    ("_attn_packed[grid](", "_attn_packed_qp[grid]("),
    # Not anchored on the closing parenthesis: newer vLLM passes more arguments after PACKING_FACTOR (K/V alignment).
    ("PACKING_FACTOR=packing_factor,\n", "PACKING_FACTOR=packing_factor,\n        **launch_kw,\n"),
)


# k8v4_per_token_head (k8v4_kv.py): the same kernel with int8 keys, one byte per channel and no zero point. Applied
# on top of KERNEL_EDITS / LAUNCH_EDITS; the value half and everything else stay as in the int4 kernel.
K8V4_KERNEL_EDITS = (
    ("def _attn_packed_qp(", "def _attn_k8v4_qp("),
    ("    block_table_offset = seq_idx * block_table_stride\n",
     "    offs_d = tl.arange(0, HEAD_SIZE_PADDED)\n"
     "    dim_mask = offs_d < HEAD_SIZE\n"
     "    Q = tl.load(query_ptr + q_base + offs_d[None, :], mask=dim_mask[None, :] & q_mask, other=0.0)\n"
     "    block_table_offset = seq_idx * block_table_stride\n"),
    ("+ packed_offs[:, None] * stride_k_cache_3", "+ offs_d[:, None] * stride_k_cache_3"),
    ("mask=packed_dim_mask[:, None] & tile_mask[None, :],", "mask=dim_mask[:, None] & tile_mask[None, :],"),
    ("K_s0_u, K_s1_u = unpack_int4_nibbles(K_packed)", "K = K_packed.to(query_ptr.dtype.element_ty)"),
    ("        K_s0 = K_s0_u.to(query_ptr.dtype.element_ty)\n", ""),
    ("        K_s1 = K_s1_u.to(query_ptr.dtype.element_ty)\n", ""),
    ("k_token_head_scales = (ks_bits & -16).to(tl.float32, bitcast=True)", "k_token_head_scales = ks_raw"),
    ("raw_dot = tl.dot(Q_s0, K_s0) + tl.dot(Q_s1, K_s1)", "raw_dot = tl.dot(Q, K)"),
    ("S += (raw_dot - Q_sum[:, None] * k_zp[None, :]) * (", "S += raw_dot * ("),
)
K8V4_LAUNCH_EDITS = (
    ("def _launch_packed_attn_qp(", "def _launch_k8v4_qp("),
    ("_attn_packed_qp[grid](", "_attn_k8v4_qp[grid]("),
)


def _edit(src, edits, what):
    for old, new in edits:
        n = src.count(old)
        if n != 1:
            raise LookupError(f"{what}: anchor found {n} times: {old.splitlines()[0]!r}")
        src = src.replace(old, new)
    return src


def build_source(stock, tiles, decode=(64, 4, 16)):
    """Source of the replacement module for the stock module object `stock`."""
    kernel = _edit(textwrap.dedent(inspect.getsource(stock._attn_packed.fn)), KERNEL_EDITS, "int4 kernel")
    launch = _edit(textwrap.dedent(inspect.getsource(stock._launch_packed_attn)), LAUNCH_EDITS, "int4 launcher")
    decode = (tuple(decode) + (DECODE_MAX_M,))[:4]
    return ("# Generated by vllm_quantpack.attention.int4_kv from the installed vLLM source: do not edit.\n"
            f"import {MODULE} as _stock\n"
            "globals().update({k: v for k, v in vars(_stock).items() if not k.startswith('__')})\n"
            f"_QP_PREFILL_TILES = {tuple(tiles)!r}\n"
            f"_QP_DECODE_TILES = {tuple(decode)!r}\n"
            f"_QP_MAX_Q_SPLIT_KV = {MAX_Q_SPLIT_KV}\n\n\n"
            + kernel + "\n\n" + launch + "\n\n"   # the kernel source keeps its @triton.jit decorator
            + _edit(kernel, K8V4_KERNEL_EDITS, "k8v4 kernel") + "\n\n"
            + _edit(launch, K8V4_LAUNCH_EDITS, "k8v4 launcher"))


def _load(src, name="int4_kv"):
    # Triton reads kernel source from the defining file, so the module must live on disk.
    base = os.environ.get("VLLM_QUANTPACK_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "vllm-quantpack")
    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, f"{name}_{hashlib.sha256(src.encode()).hexdigest()[:16]}.py")
    if not os.path.exists(path):
        fd, tmp = tempfile.mkstemp(dir=base, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:   # vLLM kernel source carries non-ASCII comments
            fh.write(src)
        os.replace(tmp, path)   # atomic: tensor-parallel workers may write the same file at once
    spec = importlib.util.spec_from_file_location(f"vllm_quantpack_{name}_generated", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def patch_int4_kv(logger):
    if os.environ.get("VLLM_QUANTPACK_INT4_KV", "1") == "0":
        return False
    try:
        stock = importlib.import_module(MODULE)
    except Exception as e:      # vLLM without the int4 KV mode
        logger.debug("vllm-quantpack: int4 KV attention not patched (%s)", e)
        return False
    if getattr(stock._launch_packed_attn, "_quantpack", False):
        return True
    try:
        import torch
        cuda = torch.cuda.is_available()
        major = torch.cuda.get_device_capability()[0] if cuda else 0
        sms = torch.cuda.get_device_properties(0).multi_processor_count if cuda else 0
        tiles, decode = prefill_tiles(major), decode_tiles(sms)
        gen = _load(build_source(stock, tiles, decode))
    except Exception as e:
        logger.warning("vllm-quantpack: int4_per_token_head fast kernel not loaded, attention left stock: int4 decode will run about 3x slower (%s)", e)
        return False
    from . import k8v4_kv

    def launch(**kw):
        return (gen._launch_k8v4_qp if k8v4_kv.is_k8v4(kw["k_cache"]) else gen._launch_packed_attn_qp)(**kw)

    launch._quantpack = True
    stock._launch_packed_attn = launch   # unified_attention_int4 looks it up in the module globals at call time
    segments = _patch_decode_segments(decode[2], logger)
    fa_prefill = _patch_long_prefill(stock, logger)
    k8v4 = k8v4_kv.patch_backend(stock, logger) and k8v4_kv.register_dtype(logger)
    logger.info("vllm-quantpack: int4_per_token_head KV attention fixed (exact zero point, prefill tiles %s, split-KV "
                "decode with MTP, tile %d x %s segments, up to %d query rows%s)", tiles, decode[0], segments or "stock",
                (tuple(decode) + (DECODE_MAX_M,))[3],
                ", FlashAttention for long prefills" if fa_prefill else "")
    if k8v4:
        logger.info("vllm-quantpack: KV cache dtype %s available (int8 keys, int4 values)", k8v4_kv.NAME)
    return True


def _patch_decode_segments(segments, logger):
    """Allocate the split-KV segment buffers of int4 and k8v4 caches for `segments` segments instead of vLLM's 16."""
    try:
        from vllm.v1.attention.backends import triton_attn
        builder = triton_attn.TritonAttentionMetadataBuilder
        stock_init = builder.__init__
        triton_attn.NUM_PAR_SOFTMAX_SEGMENTS   # the anchor this relies on
    except Exception as e:
        logger.info("vllm-quantpack: int4 split-KV segments left stock (%s)", e)
        return 0
    if getattr(stock_init, "_quantpack", False):
        return segments
    if segments < 1 or segments & (segments - 1):
        logger.warning("vllm-quantpack: int4 split-KV segments must be a power of two, got %d: left stock", segments)
        return 0

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        if vllm_config.cache_config.cache_dtype not in PACKED_DTYPES:
            return stock_init(self, kv_cache_spec, layer_names, vllm_config, device)
        saved = triton_attn.NUM_PAR_SOFTMAX_SEGMENTS
        triton_attn.NUM_PAR_SOFTMAX_SEGMENTS = segments   # read once, in __init__, to size the buffers
        try:
            stock_init(self, kv_cache_spec, layer_names, vllm_config, device)
        finally:
            triton_attn.NUM_PAR_SOFTMAX_SEGMENTS = saved

    __init__._quantpack = True
    builder.__init__ = __init__
    return segments


def _step_lengths(cu_seqlens_q, seqused_k):
    """cu_seqlens_q and seqused_k as host lists, copied once per forward step (prefill steps run outside CUDA graphs).
    Every attention layer of a step gets the same tensors and each copy makes the CPU wait for the GPU, so the lists
    are kept on the step's forward context, keyed by the tensors themselves (other KV-cache groups get other ones)."""
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
        step = get_forward_context() if is_forward_context_available() else None
    except Exception:
        step = None
    hit = getattr(step, "_quantpack_int4_lengths", None)
    if hit is not None and hit[0] is cu_seqlens_q and hit[1] is seqused_k:
        return hit[2], hit[3]
    cu, used = cu_seqlens_q.tolist(), seqused_k.tolist()
    if step is not None:
        try:
            step._quantpack_int4_lengths = (cu_seqlens_q, seqused_k, cu, used)
        except Exception:
            pass
    return cu, used


def _patch_long_prefill(stock, logger):
    """Route long-context prefill chunks to int4_prefill (FlashAttention over unpacked segments)."""
    if os.environ.get("VLLM_QUANTPACK_INT4_FA_PREFILL", "1") == "0":
        return False
    try:
        import torch
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        from . import int4_prefill
    except Exception as e:      # no FlashAttention build for this GPU / vLLM
        logger.info("vllm-quantpack: long int4 prefills stay on Triton (%s)", e)
        return False
    triton_path = stock.unified_attention_int4

    def unified_attention_int4(q, k_cache, v_cache, out, *, cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k,
                               softmax_scale, window_size, block_table, softcap, sinks, alibi_slopes, use_alibi_sqrt,
                               qq_bias, output_scale, mm_prefix_range, k_scale_cache, v_scale_cache, **kw):
        args = dict(cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q, seqused_k=seqused_k,
                    max_seqlen_k=max_seqlen_k, softmax_scale=softmax_scale, window_size=window_size,
                    block_table=block_table, softcap=softcap, sinks=sinks, alibi_slopes=alibi_slopes,
                    use_alibi_sqrt=use_alibi_sqrt, qq_bias=qq_bias, output_scale=output_scale,
                    mm_prefix_range=mm_prefix_range, k_scale_cache=k_scale_cache, v_scale_cache=v_scale_cache, **kw)
        # FlashAttention takes head sizes up to 256: Gemma 4 global layers (512) stay on Triton, which on an RTX 3090
        # is 2.7x faster than FlashInfer's single prefill at head 512 (121 vs 322 ms per 4096-token chunk at 16k)
        plain = (window_size[0] < 0 and not softcap and sinks is None and alibi_slopes is None and qq_bias is None
                 and output_scale is None and mm_prefix_range is None and q.shape[2] <= int4_prefill.MAX_HEAD)
        if not plain or max_seqlen_q < int4_prefill.MIN_QUERY or max_seqlen_k < int4_prefill.MIN_CONTEXT:
            return triton_path(q, k_cache, v_cache, out, **args)
        cu, used = _step_lengths(cu_seqlens_q, seqused_k)
        long = [i for i in range(len(used)) if cu[i + 1] - cu[i] >= int4_prefill.MIN_QUERY
                and used[i] >= int4_prefill.MIN_CONTEXT]
        if not long:
            return triton_path(q, k_cache, v_cache, out, **args)
        rest = [i for i in range(len(used)) if i not in long and cu[i + 1] > cu[i]]
        if rest:                       # decode tokens and short prefills of the same step: Triton on a sub-batch
            rows = torch.cat([torch.arange(cu[i], cu[i + 1], device=q.device) for i in rest])
            lens = [cu[i + 1] - cu[i] for i in rest]
            sub_cu = torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int32, device=q.device)
            sel = torch.tensor(rest, device=q.device)
            sub_out = torch.empty((len(rows),) + tuple(out.shape[1:]), dtype=out.dtype, device=out.device)
            triton_path(q[rows], k_cache, v_cache, sub_out, **{**args, "cu_seqlens_q": sub_cu,
                        "max_seqlen_q": max(lens), "seqused_k": seqused_k[sel], "block_table": block_table[sel],
                        "max_seqlen_k": max(used[i] for i in rest)})
            out[rows] = sub_out
        head = q.shape[2]
        for i in long:
            q_rot = stock.single_rht(q[cu[i]:cu[i + 1]].float()).to(q.dtype)
            o = int4_prefill.prefill_sequence(q_rot, k_cache, v_cache, k_scale_cache, v_scale_cache, block_table[i],
                                              used[i], softmax_scale / head, flash_attn_varlen_func)
            out[cu[i]:cu[i + 1]] = (stock.single_rht(o.float(), inverse=True) / head).to(out.dtype)

    unified_attention_int4._quantpack = True
    stock.unified_attention_int4 = unified_attention_int4
    return True

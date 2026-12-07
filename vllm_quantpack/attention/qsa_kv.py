"""k8v4_per_token_head and int4_per_token_head main KV caches for Qwen4Exp QSA (sparse) attention.

vLLM's QSA backend takes a bf16, fp8-e4m3 or nvfp4 main cache. This adds the two per-token-head packed formats, cell
for cell the ones of the Triton backend (k8v4_kv, vLLM's int4_per_token_head), so the same writers fill them:

    k8v4: [K hs int8 | K scale f32 | V hs/2 nibbles | V scale f32]  = 1.5 hs + 8 bytes (392 at hs 256; bf16 1024)
    int4: [K hs/2    | K scale f32 | V hs/2 nibbles | V scale f32]  = hs + 8 bytes     (264 at hs 256)

Keys and values are stored in the randomized-Hadamard (RHT) domain. The scores are rotation invariant once the query is
rotated too (H is unnormalized: H Hᵀ = hs I, hence the 1/hs on the scale); the kernel rotates the query and the output
itself (±1 matrices, see rotation_matrices) and applies QSA's output gate, as the stock kernel does. The indexer cache is
untouched (bf16).

Not covered (refused at start): HiSparse, and the fused prepare/write launch (it writes fp8/bf16 rows; QSA falls back to
the separate writer, as below sm_89 with an fp8 cache). Prefill and decode both take this split-K kernel.
"""
import os
import torch

NAMES = {"k8v4_per_token_head": 8, "int4_per_token_head": 4}
SCALE_BYTES = 4
_ROTATIONS = {}
# (block_n, num_warps, num_stages) of the one-split prefill launch, and from how many rows the rotations run as host
# GEMMs instead of in the kernel. None = the tuned value for the device below, else the stock table / fused rotations;
# a value set here overrides the table (the sweep in tests/gpu_qsa_kv.py does).
PREFILL_CONFIG = None
HOST_ROTATION_MIN_ROWS = None
# register cap (ptx .maxnreg) of the one-split prefill launch; None = compiler choice. Set by sweeps.
PREFILL_MAXNREG = None
# int8 query for the k8v4 QK^T (SageAttention-style) in the prefill / decode launch; None = per-device default below
Q_INT8_PREFILL = os.environ.get("VLLM_QUANTPACK_QSA_Q8", "0") != "0"
Q_INT8_DECODE = os.environ.get("VLLM_QUANTPACK_QSA_Q8", "0") != "0"
# token-major int8 key tiles (each token's key bytes contiguous, transposed in registers): bit-exact, faster loads.
# Only for 8-bit keys: on the packed int4 keys it measured slower (A40, 4050 rows: 9.5 -> 10.8 ms)
K_ROWMAJOR = os.environ.get("VLLM_QUANTPACK_QSA_ROWMAJOR", "1") != "0"
# (block_n, num_warps, num_splits, num_stages) of the split decode / verify launch (use_prefill_config False). None = the
# tuned value for the device and row count (TUNED_DECODE), else the stock table; set here, it overrides the table (sweeps).
DECODE_CONFIG = None
# per compute capability: ((max rows, config), ...), first match wins; rows above the last entry keep the stock table
# measured on sm_86 (A40, k8v4 row-major keys, deep rows; stock bf16 QSA in brackets): 2 rows 40.4 us (34.2),
# 4: 56.7 (55.6), 8: 87.5 (83.8), 16: 139.2 (83.5); the stock k8v4 table gave 71.7 / 124.7 / 223.2 / 518.5
TUNED_DECODE = {(8, 6): ((2, (64, 8, 16, 1)), (4, (64, 8, 8, 1)), (8, (64, 8, 4, 1)), (16, (64, 2, 4, 2)))}
# measured per compute capability and K bits (4050 prefill rows): sm_86 k8v4 41.9 -> 18.1 ms (RTX 3090), 15.0 ms
# with row-major keys (A40, stock bf16 QSA 14.7 ms); int4 21.1 -> 9.7 ms. Other devices keep the stock launch until measured.
TUNED_PREFILL = {(8, 6): {8: (16, 2, 1), 4: (64, 2, 2)}, (8, 9): {8: (64, 2, 2), 4: (64, 2, 2)}}
TUNED_HOST_ROTATION_MIN_ROWS = {(8, 6): 1024, (8, 9): 1024}
_CAPABILITY = {}


def _capability(device):
    key = str(device)
    if key not in _CAPABILITY:
        _CAPABILITY[key] = torch.cuda.get_device_capability(device)
    return _CAPABILITY[key]


def prefill_tuning(bits, device):
    """(prefill launch config or None, host rotation minimum rows) for this device."""
    cap = _capability(device)
    cfg = PREFILL_CONFIG if PREFILL_CONFIG is not None else TUNED_PREFILL.get(cap, {}).get(bits)
    rows = HOST_ROTATION_MIN_ROWS
    if rows is None:
        rows = TUNED_HOST_ROTATION_MIN_ROWS.get(cap, 1 << 30)
    return cfg, rows


def decode_tuning(num_rows, device):
    """(block_n, num_warps, num_splits, num_stages) of the decode launch for this device and row count, or None."""
    if DECODE_CONFIG is not None:
        return DECODE_CONFIG
    for max_rows, cfg in TUNED_DECODE.get(_capability(device), ()):
        if num_rows <= max_rows:
            return cfg
    return None


def key_bytes(bits, head_size):
    return head_size if bits == 8 else head_size // 2


def cell_bytes(bits, head_size):
    return key_bytes(bits, head_size) + head_size // 2 + 2 * SCALE_BYTES


def rotation_matrices(head_size, device):
    """(rot, irot) bf16 with x·rot = single_rht(x) and y·irot = single_rht(y, inverse=True); exact (±1)."""
    key = (head_size, str(device))
    if key not in _ROTATIONS:
        stock = _int4_ops()
        if stock.largest_power_of_2_divisor(head_size) != head_size:
            raise ValueError(f"QSA packed KV: head size {head_size} is not a power of two")
        eye = torch.eye(head_size, device=device)
        rot = stock.single_rht(eye)                      # row i = rht(e_i)
        irot = stock.single_rht(eye, inverse=True)            # H·D: the 1/hs is applied in the kernel
        _ROTATIONS[key] = (rot.to(torch.bfloat16).contiguous(), irot.to(torch.bfloat16).contiguous())
    return _ROTATIONS[key]


def views(kv_cache, bits, head_size):
    """(key, value, key scale, value scale) views of the logical (blocks, KV heads, block size, cell) cache.

    key (blocks, block size, KV heads, kb) int8 or uint8; value (..., hs / 2) uint8; scales (blocks, block size, KV
    heads) fp32 over the same storage. The cache may be physically NHD: only its strides are used."""
    nblocks, nkv, block_size, cell = kv_cache.shape
    kb, vb = key_bytes(bits, head_size), head_size // 2
    if kv_cache.element_size() != 1 or cell != cell_bytes(bits, head_size):
        raise ValueError(f"QSA packed KV: cell of {cell} x {kv_cache.element_size()} bytes, expected "
                         f"{cell_bytes(bits, head_size)} for head size {head_size}")
    st = kv_cache.stride()
    if any(s % 4 for s in st[:3]) or kv_cache.storage_offset() % 4 or kb % 4 or vb % 4:
        raise ValueError(f"QSA packed KV: fp32 scales are not 4-byte aligned (strides {tuple(st)})")
    t = kv_cache.transpose(1, 2)
    key = t[..., :kb]
    key = key.view(torch.int8) if bits == 8 else key.view(torch.uint8)
    v_at = kb + SCALE_BYTES
    value = t[..., v_at:v_at + vb].view(torch.uint8)
    base = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(kv_cache.untyped_storage())
    off = kv_cache.storage_offset() // 4

    def scales(byte_at):
        return torch.as_strided(base, (nblocks, block_size, nkv), (st[0] // 4, st[2] // 4, st[1] // 4),
                                off + byte_at // 4)

    return key, value, scales(kb), scales(v_at + vb)


def _int4_ops():
    from vllm.v1.attention.ops import int4_per_token_head
    return int4_per_token_head


def store(bits, key, value, kv_cache, slot_mapping, head_size):
    """Rotate, quantize and write K/V with the Triton backend's own writers (k8v4_kv / vLLM int4)."""
    stock = _int4_ops()
    key_cache, value_cache, ks, vs = views(kv_cache, bits, head_size)
    if bits == 8:
        from . import k8v4_kv
        k8v4_kv.store(stock, key, value, key_cache, value_cache, slot_mapping, k_scale_cache=ks, v_scale_cache=vs)
    else:
        # the module attribute: quantpack's int4_kv may have replaced it with its fixed writer
        stock.reshape_and_cache_int4(key, value, key_cache, value_cache, slot_mapping, k_scale_cache=ks,
                                     v_scale_cache=vs)


def attention(bits, query, kv_cache, indices, block_table, token_to_req, use_prefill_config, output, output_gate,
              positions, compress_ratio, scale):
    """Sparse attention of `query` over the selected rows of a packed cache, gated into `output`."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa as stock_qsa
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_selection_width

    from vllm.triton_utils import triton

    from .qsa_kv_ops import _qsa_packed_splitk_kernel
    if query.stride(-1) != 1:
        query = query.contiguous()
    num_rows, num_heads, head_size = query.shape
    key_cache, value_cache, ks, vs = views(kv_cache, bits, head_size)
    nkv = key_cache.shape[2]
    if num_heads % nkv or positions is None or compress_ratio <= 0:
        raise ValueError("QSA packed KV: invalid heads, positions or compress ratio")
    group_size = num_heads // nkv
    block_topk = indices.shape[1]
    width = qsa_selection_width(block_topk, compress_ratio)
    block_n, warps, num_tiles, num_splits = stock_qsa._select_config(num_rows, nkv, use_prefill_config, width, False)
    rot, irot = rotation_matrices(head_size, query.device)
    out = output.view(num_rows, num_heads, head_size)
    gate = output_gate.reshape(num_rows, num_heads, head_size)
    stages = 2
    prefill_cfg, host_rows = prefill_tuning(bits, query.device)
    if use_prefill_config and num_splits == 1 and prefill_cfg is not None:
        block_n, warps, stages = prefill_cfg
        num_tiles = triton.cdiv(width, block_n)
    elif not use_prefill_config:
        dec = decode_tuning(num_rows, query.device)
        if dec is not None:
            block_n, warps, num_splits, stages = dec
            num_tiles = triton.cdiv(width, block_n)
            num_splits = max(1, min(num_splits, num_tiles))
    fused = not (num_splits == 1 and num_rows >= host_rows)
    extra = {"maxnreg": PREFILL_MAXNREG} if use_prefill_config and num_splits == 1 and PREFILL_MAXNREG else {}
    if fused:
        q_in, attn = query, out
    else:
        q_in = (query.reshape(-1, head_size) @ rot).view_as(query)
        attn = torch.empty_like(q_in)
    if num_splits == 1:
        partial_output = partial_lse = attn
    else:
        partial_output = torch.empty((num_splits, num_rows, num_heads, head_size), dtype=torch.float32,
                                     device=query.device)
        partial_lse = torch.empty((num_splits, num_rows, num_heads), dtype=torch.float32, device=query.device)
    _qsa_packed_splitk_kernel[(num_rows, nkv, num_splits)](
        q_in, key_cache, value_cache, ks, vs, rot, irot, gate, indices, positions, block_table, token_to_req,
        partial_output, partial_lse, attn, scale / head_size,
        q_in.stride(0), q_in.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2), vs.stride(0), vs.stride(1), vs.stride(2),
        indices.stride(0), block_table.stride(0), attn.stride(0), attn.stride(1), gate.stride(0), gate.stride(1),
        num_rows, key_cache.shape[0], block_table.shape[0],
        TOPK=width, BLOCK_TOPK=block_topk, COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=key_cache.shape[1], PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size, HEAD_DIM=head_size, NUM_QUERY_HEADS=num_heads,
        NUM_SPLITS=num_splits, NUM_TILES=num_tiles, BLOCK_M=triton_next_pow2(group_size), BLOCK_N=block_n,
        K_BITS=bits, FUSED_ROT=fused, Q_INT8=bool(Q_INT8_PREFILL if use_prefill_config else Q_INT8_DECODE), K_ROWMAJOR=bool(K_ROWMAJOR and bits == 8),
        num_warps=warps, num_stages=stages, **extra)
    if not fused:
        o = (attn.reshape(-1, head_size) @ irot).float() * (1.0 / head_size)
        out.copy_((o.to(torch.bfloat16).float() * torch.sigmoid(gate.reshape(o.shape).float())).view_as(out))
        return
    if num_splits > 1:
        stock_qsa._qsa_merge_splitk_kernel[(num_rows, num_heads)](
            partial_output, partial_lse, out, gate, out.stride(0), out.stride(1), gate.stride(0), gate.stride(1),
            num_rows, HEAD_DIM=head_size, NUM_QUERY_HEADS=num_heads, NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton_next_pow2(num_splits), num_warps=2, num_stages=1)


def triton_next_pow2(n):
    return 1 << (int(n) - 1).bit_length()


def patch_qsa(logger):
    """Accept --kv-cache-dtype k8v4_per_token_head / int4_per_token_head on Qwen4Exp QSA layers."""
    from . import k8v4_kv
    k8v4_kv.register_dtype(logger)   # int4_kv registers it only when its Triton kernel patch applies
    try:
        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401  (qsa.py imports back into it: load it first)
        from vllm.models.qwen4_exp.common import qsa_indexer as common_indexer
        from vllm.models.qwen4_exp.nvidia import qsa as qm
    except Exception as e:
        logger.info("vllm-quantpack: Qwen4Exp QSA packed KV not available (%s)", e)
        return False
    impl_cls, attn_cls = qm.Qwen4ExpQSAImpl, qm.Qwen4ExpQSAAttention
    if getattr(impl_cls, "_quantpack_packed_kv", False):
        return True
    # The packed main cache needs the sparse-cache layer config API (vLLM main / the QSA PRs); a release without it
    # (vLLM 0.34.0 has only get_kv_cache_spec) keeps the stock QSA caches instead of failing the plugin load.
    missing = [n for n, ok in (("Qwen4ExpQSAAttention.get_kv_cache_config", hasattr(attn_cls, "get_kv_cache_config")),
                               ("SparseCacheRole", hasattr(qm, "SparseCacheRole")),
                               ("FullAttentionManager", hasattr(qm, "FullAttentionManager")),
                               ("AttentionSpec", hasattr(qm, "AttentionSpec"))) if not ok]
    if missing:
        logger.info("vllm-quantpack: Qwen4Exp QSA packed KV not available on this vLLM (missing %s)",
                    ", ".join(missing))
        return False
    for lst in (qm.Qwen4ExpQSABackend.supported_kv_cache_dtypes,
                getattr(getattr(common_indexer, "QSAIndexerBackend", None), "supported_kv_cache_dtypes", None)):
        if isinstance(lst, list):
            lst.extend(n for n in NAMES if n not in lst)
    for cls in vars(common_indexer).values():
        lst = getattr(cls, "supported_kv_cache_dtypes", None) if isinstance(cls, type) else None
        if isinstance(lst, list) and "fp8" in lst:
            lst.extend(n for n in NAMES if n not in lst)

    impl_init, impl_update, impl_forward = impl_cls.__init__, impl_cls.do_kv_cache_update, impl_cls.forward
    attn_init, attn_spec = attn_cls.__init__, attn_cls.get_kv_cache_config

    def __init__(self, num_heads, head_size, scale, num_kv_heads, kv_cache_dtype, index_group=None):
        bits = NAMES.get(kv_cache_dtype)
        if bits is None:
            return impl_init(self, num_heads, head_size, scale, num_kv_heads, kv_cache_dtype, index_group=index_group)
        if index_group is not None:
            raise NotImplementedError(f"Qwen4Exp QSA with {kv_cache_dtype} does not support HiSparse")
        if head_size % 8 or head_size & (head_size - 1):
            raise NotImplementedError(f"Qwen4Exp QSA with {kv_cache_dtype} needs a power-of-two head size")
        impl_init(self, num_heads, head_size, scale, num_kv_heads, "bfloat16", index_group=None)
        self.kv_cache_dtype = kv_cache_dtype
        self._qp_bits = bits
        device = torch.device("cuda", torch.cuda.current_device())
        _int4_ops().init_rht_signs(head_size, device)
        rotation_matrices(head_size, device)     # built before any CUDA-graph capture

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        bits = getattr(self, "_qp_bits", None)
        if bits is None:
            return impl_update(self, layer, key, value, kv_cache, slot_mapping)
        store(bits, key, value, kv_cache, slot_mapping, self.head_size)

    def forward(self, layer, query, kv_cache, attn_metadata, output, *, token_to_req, use_prefill_config,
                output_gate, block_indices, positions):
        bits = getattr(self, "_qp_bits", None)
        if bits is None:
            return impl_forward(self, layer, query, kv_cache, attn_metadata, output, token_to_req=token_to_req,
                                use_prefill_config=use_prefill_config, output_gate=output_gate,
                                block_indices=block_indices, positions=positions)
        n = attn_metadata.num_actual_tokens
        if n == 0:
            return output
        nd = min(attn_metadata.num_decode_tokens, n)
        for rows, prefill in ((slice(0, nd), False), (slice(nd, n), True)):
            if rows.stop > rows.start:
                attention(bits, query[rows], kv_cache, block_indices[rows], attn_metadata.block_table,
                          token_to_req[rows], prefill, output[rows], output_gate[rows], positions[rows],
                          layer.indexer.compress_ratio, self.scale)
        return output

    def attn__init__(self, *args, vllm_config, prefix="", **kw):
        cc = vllm_config.cache_config
        name = cc.cache_dtype
        if name not in NAMES:
            return attn_init(self, *args, vllm_config=vllm_config, prefix=prefix, **kw)
        # the stock gates take bf16 for the build (the indexer cache stays bf16 either way), then the layer switches
        cc.cache_dtype = "bfloat16"
        try:
            attn_init(self, *args, vllm_config=vllm_config, prefix=prefix, **kw)
        finally:
            cc.cache_dtype = name
        if self.kv_cache_dtype != "bfloat16":      # a --kv-cache-dtype-skip-layers layer ("auto"): stays bf16
            return
        if self.index_group is not None:
            raise NotImplementedError(f"Qwen4Exp QSA with {name} does not support HiSparse")
        self.kv_cache_dtype = name
        self.kv_cache_torch_dtype = torch.int8 if NAMES[name] == 8 else torch.uint8   # the dtypes the Triton backend uses
        self.impl = impl_cls(self.num_heads, self.head_dim, self.scaling, self.num_kv_heads, name, index_group=None)
        self.q_dtype = torch.bfloat16
        self.flashinfer_qsa_supported = False
        self.use_fused_qsa_prepare = False

    def get_kv_cache_config(self, vllm_config):
        bits = NAMES.get(self.kv_cache_dtype)
        if bits is None:
            return attn_spec(self, vllm_config)
        spec = qm.AttentionSpec(
            block_size=vllm_config.cache_config.block_size, num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim, head_size_v=self.head_dim, dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=qm.get_kv_quant_mode(self.kv_cache_dtype), cache_role=qm.SparseCacheRole.SPARSE,
            topk_buffer_width=self.indexer.output_width, is_index_group_leader=True,
            state_content_bytes=cell_bytes(bits, self.head_dim))
        return qm.FullAttentionManager.layer_config(spec)

    from vllm.models.qwen4_exp.nvidia.ops import qsa as stock_ops
    stock_warmup = stock_ops.warmup_qsa_sparse_paged_attention

    def warmup_qsa_sparse_paged_attention(kv_cache, *args, **kw):
        row = kv_cache.shape[-1]
        if kv_cache.element_size() == 1 and row & (row - 1):   # packed cell (1.5 hs + 8 or hs + 8): not the stock kernel
            return []
        return stock_warmup(kv_cache, *args, **kw)

    stock_ops.warmup_qsa_sparse_paged_attention = warmup_qsa_sparse_paged_attention   # imported at call time
    impl_cls.__init__ = __init__
    impl_cls.do_kv_cache_update = do_kv_cache_update
    impl_cls.forward = forward
    impl_cls._quantpack_packed_kv = True
    attn_cls.__init__ = attn__init__
    attn_cls.get_kv_cache_config = get_kv_cache_config
    logger.info("vllm-quantpack: Qwen4Exp QSA accepts %s main KV caches", " / ".join(NAMES))
    return True

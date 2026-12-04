"""QSA packed KV (k8v4 / int4) vs the stock bf16 QSA kernel on the same K/V and selection."""
import torch
from vllm.models.qwen4_exp.nvidia.ops import qsa as stock
from vllm_quantpack.attention import qsa_kv

torch.manual_seed(0)
dev = "cuda"
hs, nkv, nh, bs, cr, block_topk = 256, 2, 16, 64, 4, 512
nreq, ctx = 3, 9000
blocks_per_req = (ctx + bs - 1) // bs
nblocks = nreq * blocks_per_req + 5
block_table = torch.randperm(nblocks - 5, device=dev)[:nreq * blocks_per_req].int().view(nreq, blocks_per_req).contiguous()

K = torch.randn(nreq, ctx, nkv, hs, device=dev) * 2
V = torch.randn(nreq, ctx, nkv, hs, device=dev)
K[..., 7] += 8.0      # an outlier channel, as real keys have
ar = torch.arange(ctx, device=dev)
slots = torch.cat([block_table[r, ar // bs].long() * bs + ar % bs for r in range(nreq)])
keys = K.reshape(-1, nkv, hs).bfloat16()
vals = V.reshape(-1, nkv, hs).bfloat16()

ref_cache = torch.zeros(nblocks, bs, nkv, 2 * hs, device=dev, dtype=torch.bfloat16).transpose(1, 2)
kc, vc = ref_cache.transpose(1, 2).split(hs, dim=-1)
kc_flat = ref_cache.transpose(1, 2).reshape(nblocks * bs, nkv, 2 * hs)
kc_flat[slots, :, :hs] = keys
kc_flat[slots, :, hs:] = vals
ref_cache = kc_flat.view(nblocks, bs, nkv, 2 * hs).transpose(1, 2)
kc, vc = ref_cache.transpose(1, 2).split(hs, dim=-1)

rows_per_req = 5
positions = torch.tensor([p for _ in range(nreq) for p in (100, 2047, 4000, 8191, ctx - 1)], device=dev,
                         dtype=torch.int64)
token_to_req = torch.arange(nreq, device=dev, dtype=torch.int32).repeat_interleave(rows_per_req)
nrows = positions.numel()
indices = torch.full((nrows, block_topk), -1, device=dev, dtype=torch.int32)
for i, p in enumerate(positions.tolist()):
    closed = (p + 1) // cr
    sel = torch.randperm(max(closed, 1), device=dev)[:min(block_topk, closed)].sort().values.int()
    indices[i, :sel.numel()] = sel
q = torch.randn(nrows, nh, hs, device=dev).bfloat16()
gate = torch.randn(nrows, nh, hs, device=dev).bfloat16().contiguous()


def run_ref(prefill):
    out = torch.empty_like(q)
    stock.qsa_sparse_paged_attention(q, kc, vc, indices, block_table, token_to_req, prefill, out,
                                     output_gate=gate, positions=positions, compress_ratio=cr)
    return out.float()


def packed(bits):
    dt = torch.int8 if bits == 8 else torch.uint8
    cache = torch.zeros(nblocks, bs, nkv, qsa_kv.cell_bytes(bits, hs), device=dev, dtype=dt).transpose(1, 2)
    qsa_kv.store(bits, keys, vals, cache, slots, hs)
    return cache


qsa_kv._int4_ops().init_rht_signs(hs, torch.device(dev))
def dequant(bits, cache):
    """bf16 reference cache holding exactly what the packed cache stores, rotated back."""
    st = qsa_kv._int4_ops()
    k, v, ks, vs = qsa_kv.views(cache, bits, hs)
    k, v = k.reshape(-1, nkv, k.shape[-1])[slots], v.reshape(-1, nkv, v.shape[-1])[slots]
    ks, vs = ks.reshape(-1, nkv)[slots], vs.reshape(-1, nkv)[slots]
    def sz(raw):
        b = raw.contiguous().view(torch.int32)
        return (b & -16).view(torch.float32), (b & 15).float()
    def nib(p):
        return torch.stack(((p & 15).float(), ((p >> 4) & 15).float()), -1).flatten(-2)
    if bits == 8:
        kf = k.float() * ks[..., None]
    else:
        s_, z = sz(ks); kf = (nib(k) - z[..., None]) * s_[..., None]
    s_, z = sz(vs); vf = (nib(v) - z[..., None]) * s_[..., None]
    kf = st.single_rht(kf, inverse=True) / hs
    vf = st.single_rht(vf, inverse=True) / hs
    flat = torch.zeros(nblocks * bs, nkv, 2 * hs, device=dev, dtype=torch.bfloat16)
    flat[slots, :, :hs] = kf.bfloat16(); flat[slots, :, hs:] = vf.bfloat16()
    c = flat.view(nblocks, bs, nkv, 2 * hs).transpose(1, 2)
    return c.transpose(1, 2).split(hs, dim=-1)


res = {}
for name, bits in qsa_kv.NAMES.items():
    cache = packed(bits)
    dk, dv = dequant(bits, cache)
    for prefill in (False, True):
        ref = run_ref(prefill)
        dq = torch.empty_like(q)
        stock.qsa_sparse_paged_attention(q, dk, dv, indices, block_table, token_to_req, prefill, dq,
                                         output_gate=gate, positions=positions, compress_ratio=cr)
        dq = dq.float()
        print(f"{name:22s} quantization error alone: rel_err={((dq - ref).norm() / ref.norm()).item():.4f}")
        out = torch.empty_like(q)
        qsa_kv.attention(bits, q, cache, indices, block_table, token_to_req, prefill, out, gate, positions, cr,
                         hs ** -0.5)
        err = ((out.float() - ref).norm() / ref.norm()).item()
        kerr = ((out.float() - dq).norm() / dq.norm()).item()
        print(f"{name:22s} prefill={prefill!s:5s} kernel vs dequantized reference: rel_err={kerr:.4f}")
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
        print(f"{name:22s} prefill={prefill!s:5s} rel_err={err:.4f} cos={cos:.5f} nan={out.isnan().any().item()}")
        res[(bits, prefill)] = kerr

cache = packed(8)
out = torch.empty_like(q)
qsa_kv.attention(8, q, cache, indices, block_table, token_to_req, False, out, gate, positions, cr, hs ** -0.5)
out2 = torch.empty_like(q)
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    qsa_kv.attention(8, q, cache, indices, block_table, token_to_req, False, out2, gate, positions, cr, hs ** -0.5)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    qsa_kv.attention(8, q, cache, indices, block_table, token_to_req, False, out2, gate, positions, cr, hs ** -0.5)
out2.zero_()
g.replay()
torch.cuda.synchronize()
same = torch.equal(out, out2)
print("graph equal:", same)
ok = same and max(res.values()) < 0.02
print("QSA-KV-TEST", "OK" if ok else "FALLO")

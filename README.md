# vllm-quantpack

**Experimental, early stage.** A vLLM general plugin that serves EXL3 (exllamav3 trellis) checkpoints, and the
model-family fixes they need, in stock vLLM: no patch to vLLM, no per-model plugin.

## Qwen4

Qwen4 is served by vLLM main with PR [#71659](https://github.com/vllm-project/vllm/pull/71659); the plugin adds:

- **EXL3 packs** (exllamav3 1.7.0+): linear layers, routed experts and MTP head as in any EXL3 pack. exllamav3 stores
  the hashed n-gram (PLE) table in its own quantized format, which vLLM's Qwen4 model refuses. `tools/exl3_ngram_bf16.py
  SOURCE_DIR EXL3_DIR OUT_DIR` builds a directory that vLLM loads: the EXL3 weights plus the source BF16 n-gram tensors
  (linked, not copied, when they sit in files of their own) and a matching index. The table (~41 GB in BF16) can then
  be served from outside the GPU by [service-ple](https://github.com/jramirez-uab/service-ple), so only the rows each
  token needs are read.
- **Packed QSA KV cache**: `--kv-cache-dtype k8v4_per_token_head` or `int4_per_token_head` as the main KV cache of its
  QSA sparse attention, 392 and 264 bytes per token and KV head at head size 256 against 1024 in bf16. A split-K
  Triton kernel reads the packed cache directly (the Hadamard rotation and the gate run inside it; int8 keys are
  loaded token-major and transposed in registers). Prefill launch settings are tuned for sm_86 and sm_89; other GPUs
  keep vLLM's. Options in [Qwen4 QSA KV cache](#qwen4-qsa-kv-cache).
- **Speed**: the fused decode MoE, prefill tiers and INT8 prefill of [EXL3 speed](#exl3-speed) were measured on it.
- **Small GPUs**: experts can go to host RAM ([MoE experts in host RAM](#moe-experts-in-host-ram)), placed by how often
  they are routed.

Measured with Qwen4-35B-A3B:

| Setup | Context | Prefill, tokens/s | Decode, tokens/s | Needle |
|---|---|---|---|---|
| EXL3 3.0 bpw, RTX 3090 24 GB | 71k prompt | ~4,750 | ~140 | |
| EXL3 2.4 bpw, RTX 5060 Ti 16 GB, `int4_per_token_head`, MTP 1, every expert in VRAM | 262,144 | 2,300-2,400 | 90-118 | |
| same, 2 sessions sharing one 262,144-token pool, every expert in VRAM | 262,144 shared | 2,300-2,400 | 113 (90 + 90 with two) | 259k found; 2 at 128k at once |
| same, 2 full sessions of 262,144 with 2.05 GiB of experts in RAM | 2 x 262,144 | 900-1,350 each with two at once | ~60 (39 + 39 with two) | 2 of 2 at 259k at once |
| GPTQ, L40S 48 GB, `k8v4_per_token_head`, MTP 1 | 524,288 | 6,774 / 6,413 / 5,976 at 16k / 128k / 491k | 102 / 98 / 97 | 8 of 8 |

A 16 GB setup, 2 sessions sharing one 262,144-token pool (vision off; with vision and 1 session, move ~0.6 GiB of experts to RAM):

```
VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 vllm serve QWEN4_EXL3_DIR --served-model-name qwen4 \
  --max-model-len 262144 --max-num-seqs 2 --kv-cache-memory=2120000000 --max-num-batched-tokens 1024 \
  --kv-cache-dtype int4_per_token_head --compilation-config '{"max_cudagraph_capture_size":4}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' --limit-mm-per-prompt '{"image":0,"video":0}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --additional-config '{"service_ple":"unix:/run/service-ple/agente.sock"}'
```

`QWEN4_EXL3_DIR` is the output of `tools/exl3_ngram_bf16.py`. The last line hands the n-gram table to a local
service-ple agent; without it the BF16 table has to fit in VRAM, which a 16 GB GPU cannot do. Keep `max_cudagraph_capture_size` at least
sessions x (1 + MTP tokens).

## What it does

- Registers `quant_method: "exl3"`, so `vllm serve <repo>` loads EXL3 packs with no extra flag:
  - linear layers at any per-tensor bitrate, including fused layers whose shards have different bitrates;
  - `lm_head` as an EXL3 tensor (`head_bits`) or dense;
  - `embed_tokens` as int8 rows with a per-row scale, or int4 with a scale per group of 128 columns, dequantized on the gathered rows
    (convert a pack's bf16 table with `python -m vllm_quantpack.tools.embed_quant SRC DST --bits {4,8}`);
  - routed MoE experts on exllamav3's fused kernels, capturable in CUDA graphs and with no host sync per layer:
    the fused decode MoE (`exl3_moe_coop`, integer and half-integer bitrates) for decode and MTP steps, and
    "virtual experts" in 16/32/64-row tiers for prefill;
  - INT8 prefill for large chunks and one sliced launch for the shards of fused projections (q/k/v, gate/up) at
    decode sizes: see [EXL3 speed](#exl3-speed);
  - tensor parallelism for dense layers (`-tp N`) and expert parallelism for MoE (`-tp N --enable-expert-parallel`).
- Model-family fixes:
  - **Qwen 3.5 / 3.6 / 3.8**: the vision tower's duplicated attention tensors;
  - **Qwen3.8-Flash-Next**: the FP8 PLE lookup on GPUs below sm_89;
  - **SenseNova Loop** (`SenseNovaLoopForConditionalGeneration`, e.g. SenseNova-Loop-9B): the model from vLLM PR
    [#64832](https://github.com/vllm-project/vllm/pull/64832), which stock vLLM 0.34 does not ship, plus what an EXL3
    pack needs: the looped layers sharing one set of EXL3 tensors, the vision tower and the model's own MTP head.
    Registered only when vLLM lacks it; `VLLM_QUANTPACK_SENSENOVA=force` uses this one over a vLLM that has its own;
  - **Inkling 2** (`Inkling2LoopForConditionalGeneration`, e.g. Inkling-2-Mini, vLLM nightly): EXL3 packs, including
    the routed experts with the model's softcapped SwiGLU on a fused decode kernel, DSpark MTP with an EXL3 main model,
    and `int4_per_token_head` / `k8v4_per_token_head` KV caches in its attention. On GPUs below sm_90 it also loads
    Ampere versions of the nightly's Inkling 2 CUDA modules, only when vLLM is the exact nightly they were written
    against (`0.34.0rc1.dev1136+gcb19fedd8`, checked by SHA-256 of each file); any other vLLM build is left alone.
    Packs made by exllamav3 1.6.8 itself (e.g. turboderp's Inkling-2-Mini EXL3) also load: their EXL3 embedding table
    stays quantized (only the looked-up rows are decoded), and their EXL3 vision tower and DSpark draft, stored in the
    main shards, are decoded to BF16 at load time.
- vLLM's int4 KV cache (`--kv-cache-dtype int4_per_token_head`, TRITON_ATTN backend), made exact and fast enough to
  serve 262k-token sessions: see [int4 KV cache](#int4-kv-cache).
- vLLM's TurboQuant KV cache (`--kv-cache-dtype turboquant_k8v4` and the other presets), made correct with
  speculative decoding and on GPUs below sm_89: see [TurboQuant KV cache](#turboquant-kv-cache).
- A KV cache with int8 keys and int4 values (`--kv-cache-dtype k8v4_per_token_head`): closer to fp8 in quality than
  int4, 1.3 times the tokens of fp8 in the same memory, at int4 speed: see [k8v4 KV cache](#k8v4-kv-cache).
- **Qwen4** (`Qwen4MoeForConditionalGeneration`, e.g. Qwen4-35B-A3B): EXL3 packs from exllamav3 1.7, packed int8/int4
  KV caches for its QSA sparse attention, MTP, and 262,144-token sessions on a 16 GB GPU: see [Qwen4](#qwen4).
- Routed EXL3 experts in host RAM, read in place by the GPU kernels, to fit a MoE pack on a smaller GPU: see
  [MoE experts in host RAM](#moe-experts-in-host-ram).

## MoE experts in host RAM

The fused MoE kernels reach every expert through a table of pointers, so the trellis of some experts can live in
pinned host memory instead of VRAM: their pointers are UVA views of that memory and the GPU reads those weights over
PCIe each time the expert is routed. The kernels, CUDA graphs and prefill paths are the same, and so are the results:
in decode a layer with half its experts in host RAM gives the same bits as the all-VRAM layer, and in prefill it
stays within the run-to-run noise of the atomic expert sum (1.2e-7 measured). Served greedy (Qwen4 2.4 bpw, 1.4 GiB
of experts in RAM) the completions and the logprobs of prompt and completion match the all-VRAM run. Only the trellis moves (the
bulk of an expert's bytes); `suh`/`svh` stay in VRAM.

| variable | meaning |
|---|---|
| `VLLM_QUANTPACK_MOE_HOST_GB` | GiB of expert trellis to keep in host RAM (default 0, off) |
| `VLLM_QUANTPACK_MOE_HOST_POLICY` | `layers`: whole layers from the first (what `--cpu-offload-gb` does); `freq`: the least-routed experts of the whole model (default when a frequency file is given) |
| `VLLM_QUANTPACK_MOE_HOST_FREQ` | routing counts per layer, written by `VLLM_QUANTPACK_MOE_STATS` |
| `VLLM_QUANTPACK_MOE_STATS` | write those counts to this JSON file (run with `--enforce-eager`) |
| `VLLM_QUANTPACK_MOE_STATS_EVERY` | write the file every N calls of the first MoE layer (default 1) |

The PCIe traffic per token is the routed share of the host experts, so the policy decides what a given amount of
freed VRAM costs: on Qwen4-35B-A3B, 1.5 GiB placed by `freq` carries 2.6% of the routing, against 16% with `layers`.
Each layer logs how many of its experts went to host RAM and their size. The budget is counted in experts of the first
planned layer, which is exact for packs whose experts share one bitrate.

Decode reads the host experts over PCIe at every token they are routed to, so it slows down with the routed share:
Qwen4-35B-A3B 2.4 bpw on an RTX 5060 Ti decodes ~60 tokens/s with 2.05 GiB in RAM (`freq`), against
90-118 with every expert in VRAM.

## EXL3 speed

What the plugin adds on top of exllamav3's kernels, measured on Qwen4-35B-A3B EXL3 on an RTX 3090:

- **Fused decode MoE.** Steps of up to 16 tokens (decode, MTP verification) run the routed experts in exllamav3's
  `exl3_moe_coop`, two launches per layer, also for half-integer bitrates (1.5/2.5/3.5 bpw with the mul1 codebook,
  exllamav3 1.6.8+). The input conversions (bf16/int32/fp32 to fp16/int64/fp16) are one Triton launch, bitwise equal to
  the torch path. Decode 98 -> 124 tokens/s at 3.0 bpw; 113 -> 137 at 2.5 bpw experts; +2 % from the one-launch inputs.
- **Prefill MoE without host syncs.** Every expert is cut on the GPU into virtual experts of 16, 32 or 64 rows that
  point to the same weights, and the fused kernel runs once per tier. Chunks of 4096+ rows send the heavily loaded
  experts through exllamav3's batched reconstruct tier (one host sync per layer, +3 % prefill at 8192-row chunks).
  The tiers add their outputs atomically, so the last bits of a prefill change from run to run.
- **INT8 prefill.** Above 144 rows, mul1 tensors up to 6 bits run as INT8 GEMMs instead of rebuilding fp16 weights:
  prefill +14 % at 71k tokens, 220 MiB more free VRAM, KLD 0.0187 -> 0.0202 (3.0 bpw).
- **Fused projections.** The shards of a fused layer (q/k/v, gate/up, GDN qkv/z) run as one sliced `exl3_mgemm` launch
  at up to 32 rows (exllamav3 1.7.0+; +4.6 % per decode step), and above that write their columns of one output in place
  instead of a `torch.cat` (+1 % prefill, 40 MiB more free VRAM).

| Variable | Default | Effect |
|---|---|---|
| `VLLM_QUANTPACK_MOE_COOP_TOKENS` | `16` | steps of up to this many tokens use the fused decode MoE; `0` off |
| `VLLM_QUANTPACK_MOE_COOP_PREP` | `1` | `0` goes back to the torch input conversions |
| `VLLM_QUANTPACK_MOE_VIRTUAL` | `1` | `0` runs prefill experts one by one (host sync per layer) |
| `VLLM_QUANTPACK_MOE_RECON` | `4096` | minimum chunk rows for the batched reconstruct tier; `1` every chunk, `0` off |
| `VLLM_QUANTPACK_EXL3_INT8_PREFILL` | `1` | `0` uses the fp16 reconstruct + GEMM path above 144 rows |
| `VLLM_QUANTPACK_EXL3_SLICED` | `1` | `0` runs the shards of fused projections one by one |
| `VLLM_QUANTPACK_EXL3_SLICED_ROWS` | `32` | maximum rows for the sliced launch |

## Qwen4 QSA KV cache

`--kv-cache-dtype k8v4_per_token_head` or `int4_per_token_head` on Qwen4 (vLLM main with PR #71659) packs the main
KV cache of its QSA sparse attention and reads it in a split-K Triton kernel. Checked against a dequantized reference
(relative error 0.0074 for both formats).

| Variable | Default | Effect |
|---|---|---|
| `VLLM_QUANTPACK_QSA_ROWMAJOR` | `1` | token-major int8 key tiles (exact; -16 % prefill and -15-20 % decode time on an A40) |
| `VLLM_QUANTPACK_QSA_Q8` | `0` | `1` quantizes the query to int8 for QK^T on int8 tensor cores (-4-7 % time, KLD +5 %) |

## Inkling 2 options

| Variable | Default | Effect |
|---|---|---|
| `VLLM_QUANTPACK_INKLING2_COOP` | `1` | `0` turns off the fused decode kernel for the softcapped experts |
| `VLLM_QUANTPACK_INKLING2_COOP_NATIVE` | `1` | use exllamav3's native softcapped `exl3_moe_coop` (1.6.8+); `0` builds the plugin's own |
| `VLLM_QUANTPACK_INKLING2_COOP_TOKENS` | `64` | steps of up to this many tokens use the fused decode kernel |
| `VLLM_QUANTPACK_INKLING2_GRAPH_TOKENS` | `256` | steps of up to this many tokens use the CUDA-graph capturable expert path (keep `max_cudagraph_capture_size` at or below it) |
| `VLLM_QUANTPACK_INKLING2_KVQ` | `1` | `0` disables the `int4_per_token_head` / `k8v4_per_token_head` caches in its attention |
| `VLLM_QUANTPACK_INKLING2_KV_BLOCK` | `1024` | tokens per block of the packed caches |
| `VLLM_QUANTPACK_INKLING2_KV_HADAMARD` | `1` | `0` stores int4 keys without the randomized Hadamard rotation |

## int4 KV cache

`int4_per_token_head` halves the KV cache of fp8 (a 27B model fits 262,144 tokens in 16 GB), but in vLLM 0.31 its
attention is inaccurate at long context and slow. The plugin replaces it when the int4 mode is present:

- **Exact read kernel.** Stock tensor-core dots round to TF32 while the value zero-point correction uses the unrounded
  probabilities: 11 % relative error at 32k context, 28 % at 229k. The plugin uses bf16 operands (the nibbles are
  exact) and the same rounded values in the correction: 0.4 %.
- **Long prefills on FlashAttention.** For a chunk of 64+ queries over 8k+ cached tokens, the cache is unpacked to bf16
  in segments of 16k tokens (~124 MiB of scratch, reused by every layer) and attended with FlashAttention 2, merging
  the segments by log-sum-exp. Shorter chunks run on the Triton kernel with larger tiles.
- **Split-KV decode with speculative decoding.** Stock vLLM uses the split-KV path only for one query token per
  request; MTP verification has two, so decode scanned the whole context in 4 programs. The plugin uses it for up to 4
  query tokens, with 64-token tiles and a segment count sized to the GPU (next power of two of SMs / 4, from 16 to
  128; each extra 16 segments cost ~12.6 MiB at 24 query heads, head 256).
  Each program holds every query token of the step (up to 64 query rows; vLLM's block is 16 rows = 2 tokens at 6
  query heads per KV head), so a step with 3 draft tokens reads the cache once instead of twice.

Measured with Swift-1.5 27B (EXL3 2.25 bpw), MTP 1, chunked prefill 1024, one request, tokens per second:

| RTX PRO 6000 Server, context | prefill: exact kernel only / plugin / fp8 KV | decode: exact kernel only / plugin / fp8 KV |
|---|---|---|
| 128k | 1431 / 2220 / 1887 | 48.6 / 95 / 99 |
| 259k | 901 / 1737 / 1397 | 30.2 / 75 / 82 |

Stock vLLM int4 for comparison: 651 prefill and 3.8 decode at 201k on the same GPU; 216 and 3.2 at 261k on an A40.

Options (environment variables of the vLLM process):

| Variable | Default | Effect |
|---|---|---|
| `VLLM_QUANTPACK_INT4_KV` | `1` | `0` leaves vLLM's int4 attention untouched |
| `VLLM_QUANTPACK_INT4_FA_PREFILL` | `1` | `0` keeps long prefills on the Triton kernel (no FlashAttention, no scratch) |
| `VLLM_QUANTPACK_INT4_DECODE` | `64,4,auto` | split-KV decode `tile,warps,segments[,rows]`; `segments` is a power of two or `auto` (from the SM count); `rows` caps the query rows per program (default 64; 16 is vLLM's block and reads the cache once per 2 query tokens) |
| `VLLM_QUANTPACK_INT4_TILES` | `64,64,8,2` | Triton prefill `BLOCK_M,TILE,warps,stages` (short chunks, or with FlashAttention prefill off) |
| `VLLM_QUANTPACK_CACHE` | `~/.cache/vllm-quantpack` | where the generated kernel module is written (Triton needs it on disk) |

The defaults come from an A40 (84 SMs) and an RTX PRO 6000 (188 SMs). On another GPU, time the options on it:

```
python -m vllm_quantpack.tools.int4_kv_bench --contexts 32768,131072,262144
```

It fills a random int4 cache and prints, per attention layer, vLLM's stock decode and each split-KV decode config
(`--decode 64,4,16:64,4,32:...`), and a prefill chunk on Triton and on FlashAttention, each with its relative error
against an fp64 reference. The model shape defaults to Qwen3.8-27B (`--q-heads`, `--kv-heads`, `--head-size`,
`--block-size`, `--mtp` change it). Then set `VLLM_QUANTPACK_INT4_DECODE` to the fastest config.

On Blackwell (RTX 50xx, RTX PRO 6000), vLLM 0.31's FlashAttention 2 build carries sm_80 code only, so the driver
compiles it for the GPU on its first use: the first long prefill takes ~30 s more. The driver keeps the result in
`~/.nv/ComputeCache`; a service without `HOME` (a systemd unit, for example) loses it and pays it at every start, so
give it `HOME` or `CUDA_CACHE_PATH`. Ampere and Ada run the sm_80 code directly.


## k8v4 KV cache

`--kv-cache-dtype k8v4_per_token_head` is a cache format the plugin adds to vLLM 0.33 (it needs vLLM's KV cache
dtype registry; on a vLLM without it the option does not exist). Per token and KV head it stores the key as int8 with one fp32 scale and the value as
`int4_per_token_head` does, both in the randomized-Hadamard domain: 1.5 bytes per element pair instead of 1 (int4)
or 2 (fp8). The attention scores are where the int4 cache loses quality, so the keys get the 8 bits.

It reuses the int4 attention of this plugin (same prefill and split-KV decode, with the key half read as int8), so
it needs the int4 patch: with `VLLM_QUANTPACK_INT4_KV=0` the dtype is not registered and vLLM rejects the option.
The `VLLM_QUANTPACK_INT4_*` variables apply to it as well.

KL divergence of the next-token distribution against a bf16 cache (Swift-1.5 27B BF16, last 2,048 positions of a
250k-token context; lower is better): int8 0.0011, fp8 0.0023, **k8v4_per_token_head 0.0032**, vLLM's
`turboquant_k8v4` 0.0065, int4 0.0093.

Served with Swift-1.5 27B (EXL3 3.85 bpw), 262,144-token sessions, MTP 3, one request, vLLM 0.33, 20 GB of KV cache:

| | RTX PRO 6000 | A40 |
|---|---|---|
| KV cache capacity, tokens (fp8 517k, int4 912k) | 650,777 | 663,726 |
| Prefill, tokens/s at 30k / 128k / 260k | 2843 / 2363 / 1845 | 1314 / 965 / 787 |
| Decode, tokens/s at 30k / 128k / 260k | 97 / 86 / 73 | 62 / 57 / 37 |
| 8-fact needle at 62k, 123k, 236k | 8 of 8 each | 8 of 8 each |
| Tool calls (real agent request) | 15 of 15 | 15 of 15 |

Speeds are those of the int4 cache on the same setup (260k: 1895 / 74 and 824 / 39); fp8 gives 1727 / 88 and
724 / 42. Decode figures with MTP move by some 20 % between runs with the acceptance rate. The first request after a
start compiles the kernels (about a minute on a cold Triton cache).

## TurboQuant KV cache

vLLM 0.33's TurboQuant backend (`turboquant_k8v4`: FP8 keys, 4-bit values) has two defects that the plugin fixes when
the backend is present:

- **Speculative decoding under CUDA graphs.** A verification step carries 1 + MTP query tokens per request, so vLLM
  sends it down the prefill path, which reads request lengths as Python numbers; a CUDA graph freezes the lengths
  seen at capture and every later step attends to the wrong context (Swift-1.5 27B, MTP 3, 62k-token prompt: 0 of 8
  needles, repeated syllables; 8 of 8 without MTP or with `--enforce-eager`). The plugin gives each query token of
  such a step its own decode row, computed with tensors only, and sizes the graph batch and the workspace for it.
- **Keys on GPUs below sm_89** (Ampere: A40, RTX 30xx). There the stock kernels store keys as fp8e4b15, which
  saturates far below the keys' range (relative error 0.93 on Qwen3.8-27B keys; 0 of 8 needles on an A40 even
  without MTP). The plugin encodes and decodes E4M3 with integer operations in the same kernels: relative error 0.125
  and the same cache bytes as on newer GPUs.

Measured with Swift-1.5 27B (EXL3 3.85 bpw), MTP 3, one request, vLLM 0.33: needles 8 of 8 at 62k, 123k and 236k
tokens and tool calls 15 of 15 on both an RTX PRO 6000 and an A40.

Decode stays slow at long context, because the stock decode kernel scans the cache once per query head and per query
token (tokens per second at 30k / 128k / 260k: 69 / 30 / 18 on the RTX PRO 6000, 32 / 12 / 6.5 on the A40; fp8 KV
gives 88 at 260k on the RTX PRO 6000). Prefill is at fp8 speed. For long sessions prefer the
[int4 KV cache](#int4-kv-cache), which holds more tokens and decodes four times faster.

| Variable | Default | Effect |
|---|---|---|
| `VLLM_QUANTPACK_TURBOQUANT` | `1` | `0` leaves vLLM's TurboQuant attention untouched |

## Requirements

- vLLM 0.34 (0.31 and 0.33 also work; `k8v4_per_token_head` needs 0.33 or newer). vLLM 0.34 moved the Qwen 3.5 / 3.6
  model to a new module: use 0.1.6 or newer of this plugin there, or the vision tower fails to load with
  `There is no module or parameter named 'blocks.0.attn.k_proj' in Qwen3_VisionTransformer`.
- For Qwen4: vLLM main with PR [#71659](https://github.com/vllm-project/vllm/pull/71659).
- exllamav3 1.6.5 or newer (1.6.8 for packs made by exllamav3 1.6.8, for its native Inkling 2 fused MoE kernel and for
  the fused decode MoE of half-integer bitrates; 1.7.0 for Qwen4 packs and the sliced launch of fused projections),
  as the prebuilt wheel that matches your torch and CUDA. The prebuilt wheels are on the
  [exllamav3 releases](https://github.com/turboderp-org/exllamav3/releases) page; PyPI only has a generic wheel that
  compiles the CUDA kernels on first use (it needs a CUDA toolkit and takes a while). For vLLM 0.31 (torch 2.13.0, CUDA 13):
  ```
  W=exllamav3-1.6.5+cu132.torch2.13.0-cp312-cp312-linux_x86_64.whl
  curl -L -o /tmp/$W "https://github.com/turboderp-org/exllamav3/releases/download/v1.6.5/${W/+/%2B}"
  pip install /tmp/$W
  ```
  For other versions: `python -c "import torch; print(torch.__version__, torch.version.cuda)"` and pick the matching asset.
  vLLM 0.34 uses torch 2.14, which has no prebuilt exllamav3 wheel yet: install it from PyPI
  (`pip install exllamav3`, the kernels compile on first use) or build it from source.
- An NVIDIA GPU of compute capability 8.0 or newer (Ampere, Ada, Hopper, Blackwell).
- FlashInfer's prebuilt kernels in the same environment, unless you have a CUDA toolkit: without them vLLM looks for
  `nvcc` at start and fails with `Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist`. For vLLM 0.31:
  ```
  pip install flashinfer-cubin==0.7.0.post1 flashinfer-jit-cache==0.7.0.post1+cu130 \
    --extra-index-url https://flashinfer.ai/whl/ --extra-index-url https://flashinfer.ai/whl/cu130/
  ```
- The Python headers and a C compiler (`sudo apt-get install python3.12-dev build-essential` on Debian/Ubuntu). Triton
  compiles a small C helper every time vLLM starts; with a system Python and no headers it stops with
  `fatal error: Python.h: No such file or directory`.

Each model card on Hugging Face has the full install block that was tested for that checkpoint.

## Install

```
pip install vllm-quantpack
```

It replaces OrcaSAQ2, `qwen38_exl3_vision`, `flint_vllm` and `spark_vllm`. If any of them is installed in the same
environment, uninstall it, or load only this plugin with `VLLM_PLUGINS=quantpack`.

## Status

| Part | State |
|---|---|
| EXL3 linear, int8 embedding, lm_head | validated: same scores as the previous stack (dense Qwen 27B) |
| EXL3 int4 embedding | validated (dense Qwen 27B): KLD +0.16 % vs bf16 table, tool calls and agent tasks unchanged |
| int4 KV cache attention (`int4_per_token_head`) | validated (Swift-1.5 27B 2.25 bpw on an A40 limited to 16 GB, 262,144 tokens, MTP 1): tool calls 30/30, agent tasks 10/10, 9/10, 10/10; speed above, A40 and RTX PRO 6000 |
| int8-key / int4-value KV cache (`k8v4_per_token_head`) | measured on Swift-1.5 27B (numbers above), Nemotron 3.5 Lightning and Qwen3-4B-Instruct-2507 (vLLM 0.34): KLD vs a bf16 cache below fp8's at 32k, 128k and 250k on all three; Gemma 4 26B-A4B (head 512) served on an A40, where vLLM's Triton backend has no fp8 cache |
| Gemma 4 EXL3 (padded dense MLP) | served (turboderp 4.10 bpw, A40, vLLM 0.34); long int4/k8v4 prefills with head 512 run on Triton (FlashAttention stops at 256; FlashInfer measured 2.7-2.9x slower) |
| EXL3 MoE | validated on one GPU (Groot 19B-A3B): same as the previous stack within run-to-run noise |
| Tensor / expert parallelism | validated with MoE TP2 + EP (Groot 19B-A3B); Flash-Next TP not tested yet |
| Qwen vision, Flash-Next PLE | validated (Kestrel, Groot, Flash-Next 2.25) |
| Flint architecture | validated (Flint 3.88): same as flint_vllm within run-to-run noise |
| GPTQ with int4/int8 embeddings (Qwen3.5 family, vLLM <= 0.31) | validated: loads on unpatched vLLM 0.31, bit-identical to the patched vLLM in eager mode |
| Spark architecture | served (Spark-X2.5 4B) |
| Nemotron-3.5-Super-VL (gateless ReLU² MoE, MTP, vision) | served (2.25 bpw, one 96 GB GPU) |
| SenseNova Loop (EXL3, vision, MTP) | served on stock vLLM 0.34.0: 262,144 tokens, 2 sessions in 24 GB with `k8v4_per_token_head`; logits identical to the patched PR build (same top-1 agreement and mean \|dlogprob\| on the reference prompt) |
| Inkling 2 (EXL3, vision, DSpark MTP) | served on the vLLM nightly above (A40 and RTX 3090): 262,144 tokens with `k8v4_per_token_head` and MTP 7; logits match the patched nightly build (top-1 2870/2873, mean \|dlogprob\| 0.006) |
| Qwen4 QSA with `k8v4_per_token_head` / `int4_per_token_head` | kernel checked against a dequantized reference (relative error 0.0074, both formats) on an RTX 3090 and an L40S; Qwen4-35B-A3B GPTQ served on an L40S with k8v4, MTP 1 and 524,288 tokens: 8-fact needle 8 of 8, prefill 6774 / 6413 / 5976 tokens/s and decode 102 / 98 / 97 tokens/s at 16k / 128k / 491k (sm_89 tuning came after this run) |
| Qwen4 EXL3 (exllamav3 1.7) | a small test Qwen4 in EXL3 3.0 loads with `tools/exl3_ngram_bf16.py`, also with MTP 1, `k8v4_per_token_head` and the table through service-ple: prompt logprobs match the BF16 model (KL 0.0003). Qwen4-35B-A3B served: 3.0 bpw on an RTX 3090 (decode ~140 tokens/s, prefill ~4.7k tokens/s at 71k); 2.4 bpw on a 16 GB RTX 5060 Ti with 262,144 tokens, MTP 1 and `int4_per_token_head` (decode 90-118, prefill 2.3-2.4k tokens/s, every expert in VRAM) |
| EXL3 MoE experts in host RAM | decode bitwise equal to the all-VRAM layer, prefill within the atomic-sum noise (RTX 5060 Ti); served greedy with 1.4 GiB in RAM, completions and logprobs identical to all-VRAM; 2 sessions of 262,144 tokens with 2.05 GiB in RAM: 2 needles at 259k found at once |
| Every published JRamirez-UAB checkpoint | each served with its card's Quick start command on a clean vLLM 0.31 + exllamav3 1.5.1 install: text, image and tool call answered |

## Credits

Includes code from [OrcaSAQ2](https://github.com/Continuum-AI-Corp/OrcaSAQ2-kernel) (Apache-2.0). The EXL3 format and
kernels are [exllamav3](https://github.com/turboderp-org/exllamav3) by turboderp (MIT), a streamlined variant of
[QTIP](https://github.com/Cornell-RelaxML/qtip). The SenseNova Loop model is adapted from vLLM PR
[#64832](https://github.com/vllm-project/vllm/pull/64832), and the Inkling 2 Ampere modules from the vLLM nightly's
`vllm/models/inkling2` (vLLM, Apache-2.0). See NOTICE.

## License

Apache-2.0.

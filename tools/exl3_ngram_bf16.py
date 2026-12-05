#!/usr/bin/env python3
"""Make an exllamav3 Qwen4 checkpoint loadable by vLLM: swap exllamav3's quantized n-gram table for the source BF16 one.

exllamav3 (1.7+) quantizes the hashed n-gram (PLE) table of Qwen4 into `ngram_embedding.safetensors` (trellis rows,
`head_bias`, `head_offsets`, ...). vLLM's Qwen4 model reads the source layout (`ngram_embedding.shard_N.weight`, BF16,
plus the `ngram_heads_offsets` / `ngram_heads_vocab_sizes` buffers) and refuses the quantized one. With service-ple
the table is served remotely anyway, so the EXL3 file is not needed by vLLM.

usage: python3 exl3_ngram_bf16.py SOURCE_DIR EXL3_DIR OUT_DIR

SOURCE_DIR is any checkpoint of the same model holding the source n-gram tensors (the BF16 original, or a GPTQ package
with `model-ple-*` files). OUT_DIR gets:
  - a symlink to every EXL3 file except ngram_embedding.safetensors (and the index, rewritten);
  - a symlink to each source file that holds n-gram tensors only (no copy of the 41 GB table);
  - ngram-bf16.safetensors with the n-gram tensors of source files that also hold other weights (byte copy, no torch);
  - model.safetensors.index.json mapping every tensor to its file (vLLM loads only the files of the index).
"""
import glob
import json
import os
import struct
import sys

KEY = ".ple_embedding.ngram"


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.realpath(src), dst)


def main(src, exl3, out):
    real = {os.path.realpath(d) for d in (src, exl3)}
    if os.path.realpath(out) in real:
        sys.exit("OUT_DIR must differ from SOURCE_DIR and EXL3_DIR (the files there would be replaced by links)")
    exl3_names = set(os.listdir(exl3))
    for path in glob.glob(os.path.join(src, "*.safetensors")):
        h = header(path)[0]
        keys = [k for k in h if k != "__metadata__"]
        if keys and all(KEY in k for k in keys) and os.path.basename(path) in exl3_names:
            sys.exit(f"{os.path.basename(path)} exists in both checkpoints")
    os.makedirs(out, exist_ok=True)
    weight_map = {}
    for f in sorted(os.listdir(exl3)):
        if f in ("ngram_embedding.safetensors", "model.safetensors.index.json"):
            continue
        link(os.path.join(exl3, f), os.path.join(out, f))
        if f.endswith(".safetensors"):
            weight_map.update({k: f for k in header(os.path.join(exl3, f))[0] if k != "__metadata__"})
    stale = [k for k in weight_map if KEY in k]
    if stale:
        sys.exit(f"EXL3 weights already hold n-gram tensors outside ngram_embedding.safetensors: {stale[:3]}")

    copy, meta, offset, linked = [], {}, 0, 0
    for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        h, base = header(path)
        keys = [k for k in h if k != "__metadata__"]
        ngram = [k for k in keys if KEY in k]
        if not ngram:
            continue
        name = os.path.basename(path)
        if len(ngram) == len(keys):  # the file holds n-gram tensors only: link it (name clashes refused above)
            link(path, os.path.join(out, name))
            weight_map.update({k: name for k in ngram})
            linked += 1
            continue
        for k in ngram:
            t = h[k]
            start, end = t["data_offsets"]
            meta[k] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [offset, offset + end - start]}
            copy.append((path, base + start, end - start))
            offset += end - start
            weight_map[k] = "ngram-bf16.safetensors"
    if not linked and not meta:
        sys.exit(f"no `{KEY}*` tensors in {src}")
    if meta:
        blob = json.dumps(meta, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 8)
        dst = os.path.join(out, "ngram-bf16.safetensors")
        with open(dst + ".partial", "wb") as w:
            w.write(struct.pack("<Q", len(blob)))
            w.write(blob)
            for path, pos, size in copy:
                with open(path, "rb") as r:
                    r.seek(pos)
                    while size:
                        chunk = r.read(min(size, 64 << 20))
                        if not chunk:
                            sys.exit(f"{path}: file shorter than its header says")
                        w.write(chunk)
                        size -= len(chunk)
        os.replace(dst + ".partial", dst)
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": dict(sorted(weight_map.items()))}, f, indent=1)
    n = sum(1 for k in weight_map if KEY in k)
    print(f"{out}: {n} n-gram tensors ({linked} source files linked, {len(meta)} tensors copied, {offset / 1e6:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

"""EXL3 tensors rebuilt as dense weights, for modules that vLLM builds as plain layers (no quant config reaches them).

exllamav3 >= 1.6.8 packs quantize parts that our own packs keep in BF16 (Inkling2: the vision tower and the DSpark draft).
Until those modules run EXL3 GEMMs themselves, their tensors are decoded once at load time: the forward pass is unchanged,
the cost is the BF16 footprint of those modules.
"""
import torch

from . import ops  # noqa: F401  (registers torch.ops.quantpack.exl3_gemm)

EXL3_SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1")


def split_exl3_name(name: str):
    """(module, suffix) when `name` is one of an EXL3 tensor's parts, else None."""
    mod, _, suf = name.rpartition(".")
    return (mod, suf) if suf in EXL3_SUFFIXES else None


@torch.no_grad()
def dequantize(parts: dict, dtype=torch.bfloat16, device=None) -> torch.Tensor:
    """The (out, in) weight of one EXL3 tensor given its parts (trellis, suh, svh and the mcg/mul1 codebook marker)."""
    for k in ("trellis", "suh", "svh"):
        if k not in parts:
            raise ValueError(f"EXL3 tensor without {k} (parts: {sorted(parts)})")
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    trellis = parts["trellis"].to(dev).contiguous()
    suh = parts["suh"].to(dev, torch.half).contiguous()
    svh = parts["svh"].to(dev, torch.half).contiguous()
    k = trellis.shape[-1] / 16
    ic, oc = suh.numel(), svh.numel()
    eye = torch.eye(ic, dtype=torch.half, device=dev)
    y = torch.ops.quantpack.exl3_gemm(eye, trellis, suh, svh, oc, float(k), "mcg" in parts, "mul1" in parts)
    return y.t().to(dtype).contiguous()          # x @ W^T with x = I gives W^T

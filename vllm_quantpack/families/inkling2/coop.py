"""Fused EXL3 decode MoE for Inkling2: exllamav3's exl3_moe_coop with Inkling's softcapped SwiGLU.

exllamav3's fused decode kernel (``ext.exl3_moe_coop``, up to 8 tokens, two launches per layer) is about twice as
fast as running the gate/up/down projections through ``exl3_mgemm``. Inkling's experts use
``softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap)``, which exllamav3 >= 1.6.8 ships as the activation
``MOE_COOP_ACT_SOFTCAP`` (gate cap in ``act_limit``, up cap in ``act_limit2``). On an older exllamav3, or if the
check fails, ``load()`` returns None and the caller keeps the exl3_mgemm path.
"""
from __future__ import annotations

import logging
import os
import re
import threading

import torch

log = logging.getLogger(__name__)

MAX_ROWS = 8                       # MAX_BSZN of the kernel (rows per launch)

_lock = threading.Lock()
_mod = None
_checked = False


class _Native:
    """exllamav3's exl3_moe_coop called with the native softcap activation."""
    def __init__(self, ext, act: int):
        self.ext, self.act = ext, act

    def inkling_moe_coop(self, x, sel, rw, min_expert, max_expert, hi, g_t, g_suh, g_svh, u_t, u_suh, u_svh,
                         d_t, d_suh, d_svh, kg, ku, kd, mcg, mul1, gate_cap, up_cap,
                         had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out):
        try:
            self.ext.exl3_moe_coop(x, sel, rw, min_expert, max_expert, hi, g_t, g_suh, g_svh, u_t, u_suh, u_svh,
                                   d_t, d_suh, d_svh, None, None, None, kg, ku, kd, mcg, mul1,
                                   self.act, gate_cap, up_cap, True,
                                   had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out, None, None)
        except RuntimeError as e:
            raise RuntimeError(f"{e} (x {tuple(x.shape)} sel {tuple(sel.shape)} {sel.dtype} "
                               f"rw {tuple(rw.shape)} {rw.dtype})") from None


def _native(quant_dir: str):
    """The native softcap activation id of the installed exllamav3, or None (older than 1.6.8)."""
    try:
        h = open(os.path.join(quant_dir, "exl3_moe_coop.cuh")).read()
    except OSError:
        return None
    m = re.search(r"#define MOE_COOP_ACT_SOFTCAP (\d+)\b", h)
    return int(m.group(1)) if m and "act_limit2" in h else None


def load():
    """The fused kernel wrapper, or None (disabled, exllamav3 older than 1.6.8 or the check failed)."""
    global _mod, _checked
    if os.environ.get("VLLM_QUANTPACK_INKLING2_COOP", "1") == "0":
        return None
    with _lock:
        if _checked:
            return _mod
        _checked = True
        try:
            import exllamav3
            quant = os.path.join(os.path.dirname(exllamav3.__file__), "exllamav3_ext", "quant")
            act = _native(quant)
            if act is None:
                log.warning("vllm-quantpack: exllamav3 %s has no softcapped exl3_moe_coop (needs 1.6.8+); "
                            "Inkling2 experts use exl3_mgemm", getattr(exllamav3, "__version__", "?"))
                return None
            from exllamav3.ext import exllamav3_ext as ext
            log.info("vllm-quantpack: Inkling2 fused EXL3 MoE uses exllamav3's native softcap activation (%d)", act)
            _mod = _Native(ext, act)
        except Exception as e:      # keep serving with the exl3_mgemm path
            log.warning("vllm-quantpack: Inkling2 fused EXL3 MoE kernel unavailable (%s: %s); using exl3_mgemm",
                        type(e).__name__, e)
        return _mod


class Scratch:
    """Shared per-device buffers of the fused kernel (layers run one after another on the stream)."""

    _by_dev: dict = {}

    def __init__(self, device, hi: int, inter: int, ho: int, topk: int):
        slots = MAX_ROWS * topk
        smax = 4 * slots                       # room for split-k partial rows, as exllamav3's module allocates
        kw = dict(device=device)
        self.had_g = torch.empty((slots, hi), dtype=torch.half, **kw)
        self.had_u = torch.empty_like(self.had_g)
        self.gu_g = torch.empty((smax, 1, inter), dtype=torch.float, **kw)    # fp32 gate/up: the caps act on them
        self.gu_u = torch.empty_like(self.gu_g)
        self.act_out = torch.empty((smax, 1, inter), dtype=torch.half, **kw)
        self.d_out = torch.empty((smax, 1, ho), dtype=torch.float, **kw)
        self.out = torch.zeros((MAX_ROWS, ho), dtype=torch.float, **kw)
        self.ctr = torch.zeros((smax * (inter // 128) + MAX_ROWS * (ho // 128) + 2 * smax + 3,),
                               dtype=torch.int, **kw)

    @classmethod
    def get(cls, device, hi, inter, ho, topk):
        key = (str(device), hi, inter, ho, topk)
        if key not in cls._by_dev:
            cls._by_dev[key] = cls(device, hi, inter, ho, topk)
        return cls._by_dev[key]

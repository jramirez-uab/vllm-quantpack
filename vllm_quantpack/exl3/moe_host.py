"""Routed EXL3 experts in host RAM, read by the GPU kernels in place (zero-copy UVA).

The fused MoE kernels address every expert through pointer tables (one pointer per expert and projection), so an
expert's trellis can live in pinned host memory: its pointer is then a UVA view of that memory and the kernel reads the
weights over PCIe each time the expert is routed. Nothing else changes (same kernels, CUDA graphs, coop decode, virtual
and reconstruct prefill paths). The GPU still does all the compute; only the trellis (the bulk of the expert's bytes)
moves; suh/svh stay in VRAM.

Which experts go to host RAM is the placement policy. The PCIe traffic per token is the routed mass of the host experts,
so the policy decides the speed cost of a given amount of freed VRAM:

  * ``layers`` (what vLLM's ``--cpu-offload-gb`` does): whole layers from the first one. Every token routes k experts in
    each offloaded layer, so the traffic is k experts per offloaded layer per token, whatever the routing;
  * ``freq`` (default when a frequency file is given): the least-routed experts of the whole model, ranked by their
    share of their layer's routing in a calibration run. With skewed routing the same freed VRAM costs a fraction of
    the ``layers`` traffic.

Environment:
  VLLM_QUANTPACK_MOE_HOST_GB      expert bytes (GiB, trellis) to keep in host RAM; 0 = off (default)
  VLLM_QUANTPACK_MOE_HOST_FREQ    JSON from VLLM_QUANTPACK_MOE_STATS (routing counts per layer); enables ``freq``
  VLLM_QUANTPACK_MOE_HOST_POLICY  ``freq`` or ``layers`` (default: ``freq`` with a frequency file, else ``layers``)
  VLLM_QUANTPACK_MOE_STATS        write routing counts per layer to this JSON (run with --enforce-eager: the counting
                                  is captured in CUDA graphs, but the file is only written from eager steps)

The budget is in expert units: the plan assumes every layer's experts weigh what the first planned layer's do (true
for uniform-bitrate experts; the log line of each layer gives the real bytes).
"""

import json
import os

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.quantpack.exl3.moe_host")

BUDGET = float(os.environ.get("VLLM_QUANTPACK_MOE_HOST_GB", "0") or 0) * 2**30
FREQ_FILE = os.environ.get("VLLM_QUANTPACK_MOE_HOST_FREQ") or None
POLICY = os.environ.get("VLLM_QUANTPACK_MOE_HOST_POLICY") or ("freq" if FREQ_FILE else "layers")
STATS_FILE = os.environ.get("VLLM_QUANTPACK_MOE_STATS") or None

if POLICY not in ("freq", "layers"):
    raise ValueError(f"vllm-quantpack: VLLM_QUANTPACK_MOE_HOST_POLICY={POLICY!r} (expected freq or layers)")
if POLICY == "freq" and BUDGET > 0 and not FREQ_FILE:
    raise ValueError("vllm-quantpack: VLLM_QUANTPACK_MOE_HOST_POLICY=freq needs VLLM_QUANTPACK_MOE_HOST_FREQ")

_state = {"left": None, "plan": None, "host_bytes": 0, "host_experts": 0}


def _freq_plan(n_experts: int) -> dict:
    """The n_experts least-routed (layer, expert) pairs of the frequency file, by share of their layer's routing."""
    with open(FREQ_FILE) as f:
        layers = json.load(f)["layers"]
    ranked = []
    for prefix, counts in layers.items():
        total = sum(counts) or 1
        ranked += [(c / total, prefix, e) for e, c in enumerate(counts)]
    ranked.sort()
    plan: dict = {}
    routed = 0.0
    for share, prefix, e in ranked[:n_experts]:
        plan.setdefault(prefix, set()).add(e)
        routed += share
    n_layers = max(1, len(layers))
    logger.info("vllm-quantpack: MoE host plan (freq): %d experts over %d layers, %.2f%% of the routing "
                "(the 'layers' policy would move %.2f%%)", sum(map(len, plan.values())), len(plan),
                100 * routed / n_layers, 100 * min(n_experts, len(ranked)) / max(1, len(ranked)))
    return plan


def host_experts(prefix: str, n_experts: int, bytes_per_expert: int) -> set:
    """Experts of this layer to keep in host RAM (called once per layer, in load order)."""
    if BUDGET <= 0 or bytes_per_expert <= 0:
        return set()
    if POLICY == "layers":
        if _state["left"] is None:
            _state["left"] = BUDGET
        n = int(min(n_experts, _state["left"] // bytes_per_expert))
        _state["left"] -= n * bytes_per_expert
        return set(range(n))
    if _state["plan"] is None:
        _state["plan"] = _freq_plan(int(BUDGET // bytes_per_expert))
    return set(_state["plan"].get(prefix, ()))


def note(prefix: str, n: int, nbytes: int) -> None:
    if n:
        _state["host_bytes"] += nbytes
        _state["host_experts"] += n
        logger.info("vllm-quantpack: %s: %d experts in host RAM (%.1f MiB; total %d experts, %.2f GiB)", prefix, n,
                    nbytes / 2**20, _state["host_experts"], _state["host_bytes"] / 2**30)


def to_host(t: torch.Tensor) -> torch.Tensor:
    """Pinned host copy of t, returned as a device tensor that views it (UVA, zero-copy)."""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    return get_accelerator_view_from_cpu_tensor(t.to("cpu").contiguous().pin_memory())


class Stats:
    """Routing counts per MoE layer, written to STATS_FILE every WRITE_EVERY eager calls of the first layer (default 1:
    a long prefill is only a few dozen steps; the write syncs, which only matters in this diagnostic mode)."""
    WRITE_EVERY = max(1, int(os.environ.get("VLLM_QUANTPACK_MOE_STATS_EVERY", "1") or 1))

    def __init__(self):
        self.counts: dict = {}   # prefix -> (E + 1,) long tensor on the GPU (last bin = padding)
        self.calls = 0

    def add(self, prefix: str, n_experts: int, topk_ids: torch.Tensor) -> None:
        c = self.counts.get(prefix)
        if c is None:
            c = self.counts[prefix] = torch.zeros(n_experts + 1, dtype=torch.long, device=topk_ids.device)
            if len(self.counts) == 1:
                self.first = prefix
        ids = topk_ids.reshape(-1).long()
        ids = torch.where(ids < 0, torch.full_like(ids, n_experts), ids)
        c.scatter_add_(0, ids, torch.ones_like(ids))
        if prefix == self.first and not torch.cuda.is_current_stream_capturing():
            self.calls += 1
            if self.calls % self.WRITE_EVERY == 0:
                self.write()

    def write(self) -> None:
        data = {"layers": {p: c[:-1].tolist() for p, c in self.counts.items()},
                "routed": int(self.counts[self.first][:-1].sum().item())}
        tmp = f"{STATS_FILE}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, STATS_FILE)


STATS = Stats() if STATS_FILE else None

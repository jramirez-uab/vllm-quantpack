"""INT8 prefill path of quantpack::exl3_gemm (GPU).

Set VLLM_QUANTPACK_TEST_MOE to an EXL3 checkpoint. Above GEMM_MAX_ROWS the INT8 path (int8 rotated input, int8
reconstructed weight, int8 tensor cores) is compared with the fp16 reconstruct + hgemm path on real shards.
"""
import os
import time

import pytest

torch = pytest.importorskip("torch")
from test_exl3_sliced import CKPTS, _groups  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("ckpt", CKPTS or [None], ids=lambda p: os.path.basename(p) if p else "none")
def test_int8_prefill_matches_fp16_path(ckpt, monkeypatch):
    if not ckpt:
        pytest.skip("set VLLM_QUANTPACK_TEST_MOE to an EXL3 checkpoint")
    pytest.importorskip("exllamav3")
    from exllamav3.ext import exllamav3_ext as ext
    if not getattr(ext, "HAS_INT8_PREFILL", False):
        pytest.skip("exllamav3 without the INT8 prefill path")
    from vllm_quantpack.exl3 import ops
    dev = torch.device("cuda", torch.cuda.current_device())
    tested = 0
    for shards in _groups(ckpt, dev):
        for s in shards:
            if not s["mul1"] or s["mcg"]:
                continue
            for rows in (512, 4096):
                x = torch.randn(rows, s["ic"], device=dev, dtype=torch.half)
                run = lambda: torch.ops.quantpack.exl3_gemm(x, s["trellis"], s["suh"], s["svh"], s["oc"], float(s["K"]),
                                                            s["mcg"], s["mul1"])
                times = {}
                outs = {}
                for flag in (False, True):
                    monkeypatch.setattr(ops, "INT8_PREFILL", flag)
                    outs[flag] = run()
                    torch.cuda.synchronize(); t = time.perf_counter()
                    for _ in range(10):
                        run()
                    torch.cuda.synchronize(); times[flag] = (time.perf_counter() - t) / 10
                err = ((outs[True].float() - outs[False].float()).norm() / outs[False].float().norm()).item()
                print(f"ic {s['ic']} oc {s['oc']} K {s['K']} rows {rows}: fp16 {times[False]*1e6:.0f}us int8 "
                      f"{times[True]*1e6:.0f}us x{times[True]/times[False]:.2f} rel err {err:.4f}")
                assert err < 3e-2
                tested += 1
    if not tested:
        pytest.skip("no mul1 tensor in the checkpoint (the INT8 prefill path takes mul1 tensors only)")

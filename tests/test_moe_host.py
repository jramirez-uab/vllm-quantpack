"""Placement plan of routed EXL3 experts in host RAM (moe_host.py) and its routing counter. No GPU, no checkpoint."""
import importlib
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")


def _load(monkeypatch, gb=0.0, policy=None, freq=None, stats=None):
    for k, v in (("VLLM_QUANTPACK_MOE_HOST_GB", gb), ("VLLM_QUANTPACK_MOE_HOST_POLICY", policy),
                 ("VLLM_QUANTPACK_MOE_HOST_FREQ", freq), ("VLLM_QUANTPACK_MOE_STATS", stats)):
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, str(v))
    from vllm_quantpack.exl3 import moe_host
    return importlib.reload(moe_host)


def test_off_by_default(monkeypatch):
    mh = _load(monkeypatch)
    assert mh.host_experts("layers.0.mlp.experts", 8, 1 << 20) == set()
    assert mh.STATS is None


def test_layers_policy_fills_whole_layers_from_the_first(monkeypatch):
    # budget of 10 experts of 0.1 GiB: 8 in the first layer, 2 in the second, none after
    mh = _load(monkeypatch, gb=1.0)
    per = 2**30 // 10
    assert mh.POLICY == "layers"
    assert mh.host_experts("layers.0.mlp.experts", 8, per) == set(range(8))
    assert mh.host_experts("layers.1.mlp.experts", 8, per) == {0, 1}
    assert mh.host_experts("layers.2.mlp.experts", 8, per) == set()


def test_freq_policy_takes_the_least_routed_experts_of_the_model(monkeypatch, tmp_path):
    f = tmp_path / "freq.json"
    # shares within each layer: layer 0 = .4 .3 .2 .1, layer 1 = .7 .1 .1 .1 (expert 0 of layer 1 is hot)
    f.write_text(json.dumps({"layers": {"layers.0.mlp.experts": [40, 30, 20, 10],
                                        "layers.1.mlp.experts": [70, 10, 10, 10]}}))
    mh = _load(monkeypatch, gb=4 / 1024, freq=f)            # 4 experts of 1 MiB
    assert mh.POLICY == "freq"
    got = {p: mh.host_experts(p, 4, 2**20) for p in ("layers.0.mlp.experts", "layers.1.mlp.experts")}
    assert got == {"layers.0.mlp.experts": {3}, "layers.1.mlp.experts": {1, 2, 3}}
    assert mh.host_experts("layers.9.mlp.experts", 4, 2**20) == set()   # a layer absent from the file stays in VRAM


def test_bad_settings_fail_at_import(monkeypatch):
    with pytest.raises(ValueError, match="POLICY"):
        _load(monkeypatch, gb=1, policy="random")
    with pytest.raises(ValueError, match="FREQ"):
        _load(monkeypatch, gb=1, policy="freq")
    _load(monkeypatch)   # leave a clean module for the other tests


def test_stats_count_routing_with_padding_in_its_own_bin(monkeypatch, tmp_path):
    out = tmp_path / "stats.json"
    mh = _load(monkeypatch, stats=out)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    mh.STATS.add("layers.0.mlp.experts", 4, torch.tensor([[0, 1], [1, -1]]))
    mh.STATS.add("layers.1.mlp.experts", 4, torch.tensor([[3, 3]]))
    mh.STATS.add("layers.0.mlp.experts", 4, torch.tensor([[2, 1]]))    # second call of the first layer writes again
    d = json.loads(out.read_text())
    assert d["layers"] == {"layers.0.mlp.experts": [1, 3, 1, 0], "layers.1.mlp.experts": [0, 0, 0, 2]}
    assert d["routed"] == 5
    _load(monkeypatch)

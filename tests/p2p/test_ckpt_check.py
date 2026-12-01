# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""checkpoint 核对（缺权重 / 数值不同 / NaN）与 launch smoke 的坏输出判定。"""
import json

import torch
from safetensors.torch import save_file

from vllm.p2p import ckpt_check as K
from vllm.p2p import launch as L


def _ckpt(d, tensors):
    d.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(d / "model.safetensors"))
    return d


def test_check_finds_missing_nan_and_diff(tmp_path):
    base = {"model.embed_tokens.weight": torch.ones(4, 2), "model.norm.weight": torch.ones(2),
            "lm_head.weight": torch.ones(4, 2)}
    for l in range(4):
        base[f"model.layers.{l}.mlp.w"] = torch.full((2, 2), float(l))
    ref = _ckpt(tmp_path / "ref", base)
    chans = {"channels": [{"name": "any-0", "stages": [{"node": "A", "layers": [1, 2]}, {"node": "B", "layers": [3, 4]}]}]}
    cj = tmp_path / "channels.json"
    cj.write_text(json.dumps(chans))
    # B：最后一级，层 2..3 + norm + lm_head；做坏：缺 lm_head、层 3 有 NaN、层 2 数值不同
    bad = {"model.norm.weight": torch.ones(2), "model.layers.2.mlp.w": torch.full((2, 2), 9.0),
           "model.layers.3.mlp.w": torch.tensor([[float("nan"), 3.0], [3.0, 3.0]])}
    test = _ckpt(tmp_path / "test", bad)
    assert K.node_scope(chans, "B") == ("any-0", 2, 4, False, True)
    assert K.main(["--test", str(test), "--ref", str(ref), "--channels", str(cj), "--node", "B"]) == 1
    tmap, rmap = K.weight_map(test), K.weight_map(ref)
    want = K.expected_keys(rmap, 2, 4, False, True)
    assert [k for k in want if k not in tmap] == ["lm_head.weight"]
    res = K.compare(test, ref, want, tmap, rmap)
    assert [k for k, _ in res["nonfinite"]] == ["model.layers.3.mlp.w"]
    assert [k for k, _ in res["differ"]] == ["model.layers.2.mlp.w", "model.layers.3.mlp.w"]
    good = _ckpt(tmp_path / "good", {k: v for k, v in base.items() if not k.startswith("model.layers.0")
                                      and not k.startswith("model.layers.1") and "embed" not in k})
    assert K.main(["--test", str(good), "--ref", str(ref), "--channels", str(cj), "--node", "B"]) == 0


def test_degenerate_output():
    assert L.degenerate("!!!!!!!!!!!!") is not None
    assert L.degenerate("   ") is not None
    assert L.degenerate("x y", [5] * 9 + [6]) is not None
    assert L.degenerate(" Paris. It is the largest city", list(range(10))) is None


def test_empty_reference_scope_is_an_error(tmp_path, capsys):
    ref = _ckpt(tmp_path / "ref", {"model.layers.0.mlp.experts.3.w": torch.ones(2)})
    test = _ckpt(tmp_path / "test", {"model.layers.5.mlp.w": torch.ones(2)})
    cj = tmp_path / "c.json"
    cj.write_text(json.dumps({"channels": [{"name": "x", "stages": [{"node": "B", "layers": [5, 6]}]}]}))
    assert K.main(["--test", str(test), "--ref", str(ref), "--channels", str(cj), "--node", "B"]) == 1
    out = capsys.readouterr().out
    assert "层 0；" in out and "每层专家数 [1]" in out and "不是完整 checkpoint" in out


def test_hash_and_cross_check(tmp_path, capsys):
    good = {"model.layers.0.a": torch.ones(2, dtype=torch.float16), "lm_head.weight": torch.ones(3, dtype=torch.bfloat16)}
    r1 = _ckpt(tmp_path / "r1", {"model.layers.0.a": torch.ones(2, dtype=torch.float16)})
    r2 = _ckpt(tmp_path / "r2", {"lm_head.weight": torch.ones(3, dtype=torch.bfloat16)})
    t_ok = _ckpt(tmp_path / "t1", good)
    t_bad = _ckpt(tmp_path / "t2", {"model.layers.0.a": torch.tensor([1.0, float("inf")], dtype=torch.float16),
                                     "lm_head.weight": torch.tensor([1.0, float("nan"), 1.0], dtype=torch.bfloat16),
                                     "model.layers.9.b": torch.ones(1)})
    h = {n: K.tensor_hashes(d) for n, d in (("R1", r1), ("R2", r2), ("T1", t_ok), ("T2", t_bad))}
    assert h["T2"]["model.layers.0.a"]["nonfinite"] == 1 and h["T2"]["lm_head.weight"]["nonfinite"] == 1
    assert K.cross_check({"T1": h["T1"]}, {"R1": h["R1"], "R2": h["R2"]}) == 0
    assert K.cross_check({"T2": h["T2"]}, {"R1": h["R1"], "R2": h["R2"]}) == 1
    out = capsys.readouterr().out
    assert "不同 2" in out and "参考里没有 1" in out and "含 NaN/Inf 2" in out
    f = tmp_path / "h.json"
    assert K.main(["hash", str(t_ok), "--out", str(f)]) == 0
    assert K.main(["cross", "--test", f"T1={f}", "--ref", f"T1={f}"]) == 0

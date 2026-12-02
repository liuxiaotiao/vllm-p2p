# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""数值模拟器：每层查表（专家数在实测档之间插值）、请求时间 = TTFT + Σ TPOT、槽位一条接一条。"""
import json

from vllm.p2p import numsim as N
from vllm.p2p.sim import GpuPerf, Net


def _tab(base):
    dec = {str(c): {str(b): round(base * b * (1 + c / 1024), 6) for b in (1, 2, 4)} for c in (128, 1024)}
    pf = {str(p): round(base * p / 64, 6) for p in (128, 1024)}
    oh = {str(c): {str(b): 1.0 for b in (1, 2, 4)} for c in (128, 1024)}
    return dec, pf, oh


def _perf():
    out = {}
    for g, base in (("A30", 0.1), ("RTX6000", 0.3)):
        d32, p32, oh = _tab(base)
        d64, p64, _ = _tab(2 * base)
        out[g] = GpuPerf(g, {"32": d32, "64": d64}, {"32": p32, "64": p64}, {"32": oh, "64": oh})
    return out


def _cmd(experts):
    ov = {"p2p_layer_experts": {str(l): list(range(e)) for l, e in experts.items()}}
    return {"cmd": "python -m x --hf-overrides '" + json.dumps(ov) + "'"}


STAGES = {
    "kind": "tiered", "n_experts": 64,
    "channels": [
        {"name": "front-F", "role": "front", "task": None, "nodes": ["F"], "layers": [0, 2], "partition": [2],
         "commands": []},
        {"name": "back-a-0", "role": "back", "task": "a", "nodes": ["A", "B"], "layers": [2, 5], "partition": [2, 1],
         "commands": [_cmd({2: 32, 3: 48, 4: 64})]},
        {"name": "back-b-0", "role": "back", "task": "b", "nodes": ["A"], "layers": [2, 5], "partition": [3],
         "commands": [_cmd({2: 32, 3: 32, 4: 32})]},
    ]}
GPU = {"F": "A30", "A": "A30", "B": "RTX6000"}


def _model():
    return N.Model(N.PerfLookup(_perf()), Net(ip={"F": "10.0.1.1", "A": "10.0.1.2", "B": "10.0.2.1"}))


def test_expert_interpolation_and_stage_parsing():
    pl = N.PerfLookup(_perf())
    a32, a64 = pl.decode("A30", 32, 128, 1), pl.decode("A30", 64, 128, 1)
    assert abs(pl.decode("A30", 48, 128, 1) - (a32 + a64) / 2) < 1e-9          # 32 与 64 正中间
    eng = N.engines_from_stages(STAGES, GPU)
    assert [s.experts for s in eng["back-a-0"].stages] == [[32.0, 48.0], [64.0]]
    assert [s.gpu for s in eng["back-a-0"].stages] == ["A30", "RTX6000"]
    assert eng["front-F"].stages[0].experts == [64.0, 64.0]


def test_request_time_is_ttft_plus_sum_of_tpot():
    m = _model()
    eng = N.engines_from_stages(STAGES, GPU)
    q = m.request(eng["back-b-0"], eng["front-F"], 100, 5, 1)
    m.ctx_step = 1
    q1 = m.request(eng["back-b-0"], eng["front-F"], 100, 5, 1)
    exact = sum(m.step_decode(eng["back-b-0"], 100 + j, 1) + m.step_decode(eng["front-F"], 100 + j, m.front_batch)
                + m.hop("F", "A", m.hidden_bytes) + m.hop("A", "F", 8) for j in range(1, 5))
    assert abs(q1["decode"] - exact) < 1e-9 and abs(q["decode"] - exact) < 1e-6     # 分段积分与逐 token 一致
    assert abs(q1["total"] - (q1["ttft"] + q1["decode"])) < 1e-9
    # 跨网段的 PP 跳比同网段慢
    assert m.pp_hops(eng["back-a-0"], 4096) > 3.0


def test_simulate_slots_run_one_after_another():
    reqs = []
    for i, u in enumerate(["a", "a", "a", "b", "b"]):
        reqs.append({"req": f"req{i}", "case_id": f"{u}{i}", "true_task": u, "task": u, "channel": f"back-{u}-0",
                     "n_prompt": 50, "n_generated": 20, "correct": True})
    real = {"requests": reqs, "run": {"saturate": {"by": "task", "caps": {"a": 1, "b": 1}}}}
    doc = N.simulate(STAGES, real, _model(), GPU)
    rows = {r["case_id"]: r for r in doc["requests"]}
    a = sorted((r["t_submit_s"], r["t_done_s"]) for r in doc["requests"] if r["true_task"] == "a")
    assert a[0][0] == 0.0 and all(abs(a[i + 1][0] - a[i][1]) < 1e-9 for i in range(2))   # 做完一条才提交下一条
    assert rows["a0"]["tiered"]["wait_back_ms"] == 0.0
    assert doc["run"]["saturate"]["by"] == "task" and doc["run"]["saturate"]["target"] == 2
    assert {r["phase"] for r in doc["requests"]} <= {"ramp", "steady", "tail"}
    assert doc["numsim"]["engines"]["back-a-0"]["experts_mean"] == [40.0, 64.0]


def test_simulate_global_inflight_from_replay():
    """bench --inflight 1（不满载）：整个系统同一时刻只有 1 条，两个后段也是一条接一条。"""
    reqs = [{"req": f"req{i}", "case_id": f"{u}{i}", "true_task": u, "task": u, "channel": f"back-{u}-0",
             "n_prompt": 50, "n_generated": 20, "correct": True} for i, u in enumerate("abab")]
    doc = N.simulate(STAGES, {"requests": reqs, "run": {"inflight": 1}}, _model(), GPU)
    iv = sorted((r["t_submit_s"], r["t_done_s"]) for r in doc["requests"])
    assert all(iv[i + 1][0] >= iv[i][1] - 1e-9 for i in range(3))
    doc2 = N.simulate(STAGES, {"requests": reqs, "run": {}}, _model(), GPU)         # 没记 → 后段数（老行为）
    assert sum(1 for r in doc2["requests"] if r["t_submit_s"] == 0.0) == 2


def test_prefill_uses_measured_prefill_overhead():
    perf = _perf()
    for g in perf.values():
        g.pf_overhead = {"32": {"128": 30.0, "1024": 50.0}, "64": {"128": 30.0, "1024": 50.0}}
    m = N.Model(N.PerfLookup(perf), Net(ip={"F": "10.0.1.1", "A": "10.0.1.2", "B": "10.0.2.1"}))
    eng = N.engines_from_stages(STAGES, GPU)
    e = eng["back-a-0"]                                            # 两级：A30 + RTX6000
    base = sum(m.stage_prefill(s, 128) for s in e.stages) + m.pp_hops(e, 128 * m.hidden_bytes)
    assert abs(m.step_prefill(e, 128) - (base + 2 * 30.0)) < 1e-9    # 每一级各一次
    m.pf_overhead_per = "engine"
    assert abs(m.step_prefill(e, 128) - (base + 30.0)) < 1e-9
    m.use_pf_overhead = False                                        # 退回 decode 每步固定开销（1.0）
    assert abs(m.step_prefill(e, 128) - (base + 1.0)) < 1e-9
    old = N.Model(N.PerfLookup(_perf()), m.net)                       # 旧表没有 prefill 固定开销
    assert abs(old.step_prefill(e, 128) - (base + 1.0)) < 1e-9


def test_hybrid_layers_use_per_type_tables():
    """Qwen3-Next：每级按自己那几层里线性 / 全注意力的个数分别查表。"""
    perf = _perf()
    for g in perf.values():
        lin = {e: {c: {b: 0.1 for b in row} for c, row in t.items()} for e, t in g.decode.items()}
        full = {e: {c: {b: 1.0 for b in row} for c, row in t.items()} for e, t in g.decode.items()}
        g.by_type = {"decode": {"linear_attention": lin, "full_attention": full},
                     "prefill": {"linear_attention": g.prefill, "full_attention": g.prefill}}
    st = {"kind": "full", "family": "qwen3_next", "n_layers": 8, "n_experts": 64,
          "channels": [{"name": "any-0", "task": "any",
                        "stages": [{"node": "A", "layers": [1, 3]}, {"node": "B", "layers": [4, 8]}]}]}
    assert N.model_layer_types(st) == ["linear_attention"] * 3 + ["full_attention"] + \
        ["linear_attention"] * 3 + ["full_attention"]
    e = N.engines_from_stages(st, GPU)["any-0"]
    assert e.stages[0].types == ["linear_attention"] * 3
    assert e.stages[1].types == ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]
    m = _model()
    m.perf = N.PerfLookup(perf)
    assert abs(m.stage_decode(e.stages[0], 256, 1) - 0.3) < 1e-9
    assert abs(m.stage_decode(e.stages[1], 256, 1) - (2 * 1.0 + 3 * 0.1)) < 1e-9
    assert N.model_layer_types({"n_layers": 47, "n_experts": 64}) is None          # GLM：不分层型

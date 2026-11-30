# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""部署校正：非负最小二乘、按卡型 / 架构取系数、numsim 用校正后的 prefill 与后段 decode。"""
from vllm.p2p import numsim as N
from vllm.p2p import servecal as C

from test_numsim import GPU, STAGES, _model


def test_nnls_recovers_and_clips():
    X = [[x, 1.0] for x in range(1, 20)]
    y = [3.0 * x + 7.0 for x in range(1, 20)]
    a, c = C.nnls(X, y)
    assert abs(a - 3.0) < 1e-9 and abs(c - 7.0) < 1e-9
    y2 = [3.0 * x - 5.0 for x in range(1, 20)]              # 截距为负 → 去掉那一列
    a2, c2 = C.nnls(X, y2)
    assert c2 == 0.0 and a2 > 0


def test_cal_lookup_falls_back_by_arch():
    part = {"T4": {"scale": 2.0, "fixed_ms": 100.0}, "A30": {"scale": 1.5, "fixed_ms": 3.0}}
    assert N.cal_lookup(part, "RTX6000") == {"scale": 2.0, "fixed_ms": 100.0}   # 同为 Turing
    assert N.cal_lookup(part, "H100") is None
    assert N.cal_lookup({"A30": 0.8}, "A100") == 0.8


def test_numsim_applies_calibration():
    m = _model()
    eng = N.engines_from_stages(STAGES, GPU)
    front, back = eng["front-F"], eng["back-a-0"]
    tf = m.step_prefill_table(front, 128)
    m.cal = {"front_prefill": {"A30": {"scale": 2.0, "fixed_ms": 50.0}},
             "back_prefill": {"scale": {"A30": 1.0, "RTX6000": 3.0}, "stage_ms": 10.0},
             "back_decode": {"scale": {"A30": 1.0, "RTX6000": 2.0}, "stage_ms": 1.0}}
    assert abs(m.step_prefill(front, 128) - (2.0 * tf + 50.0)) < 1e-9
    a, r = back.stages
    want = m.stage_prefill(a, 128) + 3.0 * m.stage_prefill(r, 128) + 20.0 + m.pp_hops(back, 128 * m.hidden_bytes)
    assert abs(m.step_prefill(back, 128) - want) < 1e-9
    m2 = _model()
    d0 = m2.step_decode(back, 256, 1)
    m2.cal = {"back_decode": {"scale": {"A30": 1.0, "RTX6000": 2.0}, "stage_ms": 1.0}}
    assert abs(m2.step_decode(back, 256, 1) - (d0 + m2.stage_decode(r, 256, 1) + 2.0)) < 1e-9
    assert abs(m2.step_decode(eng["front-F"], 256, 4) - _model().step_decode(eng["front-F"], 256, 4)) < 1e-9


def test_link_class():
    assert N.link_class("10.0.1.1", "10.0.1.9") == "intra"
    assert N.link_class("10.0.2.1", "10.0.1.2") == "10.0.1-10.0.2"


def test_fit_recovers_pp_link_costs_and_front_gap():
    rows = {"front_pf": [], "back_pf": [], "back_dec": [], "gap": []}
    truth = {"intra": 1.5, "a-b": 6.0, "b-c": 11.0}
    combos = [({"A30": 15.0}, {"intra": 1}), ({"A30": 8.0, "RTX6000": 40.0}, {"a-b": 1}),
              ({"RTX6000": 85.0}, {"intra": 2}), ({"A30": 15.0, "RTX6000": 2.0}, {"b-c": 2}),
              ({"A30": 15.0}, {"a-b": 1, "intra": 1})]
    for x, lk in combos:
        for f in (0.9, 1.0, 1.1):
            xx = {g: v * f for g, v in x.items()}
            y = 1.1 * xx.get("A30", 0) + 1.05 * xx.get("RTX6000", 0) + sum(n * truth[k] for k, n in lk.items())
            rows["back_dec"].append({"x": xx, "links": lk, "y": y})
            rows["back_pf"].append({"x": xx, "S": 1 + sum(lk.values()), "links": lk, "xfer": 0.5,
                                    "y": 2.0 * sum(xx.values()) + 20.0 * (1 + sum(lk.values())) + 0.5
                                    + sum(n * truth[k] for k, n in lk.items())})
    rows["gap"] = [{"gpu": "T4", "y": v} for v in (7.0, 8.0, 9.0)] + [{"gpu": "A30", "y": -1.0}]
    cal = C.fit_cal(rows)
    for k, v in truth.items():
        assert abs(cal["pp_link_ms"][k] - v) < 1e-6
    assert abs(cal["back_decode"]["scale"]["RTX6000"] - 1.05) < 1e-6
    assert abs(cal["back_prefill"]["stage_ms"] - 20.0) < 1e-6
    assert cal["front_gap_ms"] == {"T4": 8.0, "A30": 0.0}


def test_numsim_uses_pp_links_and_front_gap():
    m = _model()                                          # A 10.0.1.2，B 10.0.2.1，F 10.0.1.1
    eng = N.engines_from_stages(STAGES, GPU)
    back, front = eng["back-a-0"], eng["front-F"]
    base = m.step_decode(back, 256, 1)
    m.cal = {"pp_link_ms": {"intra": 1.0, "10.0.1-10.0.3": 4.0, "10.0.1-10.0.5": 8.0}}
    a, r = back.stages
    want = (m.stage_decode(a, 256, 1) + m.stage_decode(r, 256, 1) + 6.0 + m.net.xfer("A", "B", m.hidden_bytes)
            + m.perf.overhead("RTX6000", back.mean_experts, 256, 1))  # 没见过 1-2 → 跨网段均值 6；不再加回首级那跳
    assert abs(m.step_decode(back, 256, 1) - want) < 1e-9 and want != base
    m.cal["front_gap_ms"] = {"T4": 7.0}                    # 前段 A30 没有、同架构也没有 → 仍按两跳算
    q0 = m.request(back, front, 100, 2, 1)
    m.cal["front_gap_ms"] = {"A30": 7.0}
    q1 = m.request(back, front, 100, 2, 1)
    hops = m.hop("F", "A", m.hidden_bytes) + m.hop("B", "F", 8)          # 前段 → 首级，末级 → 前段
    assert abs((q1["tpot_mid"] - q0["tpot_mid"]) - (7.0 - hops)) < 1e-9


def test_front_pad_fit_and_use():
    tab = {"128": 40.0, "256": 73.5, "512": 148.7, "1024": 311.8}
    v = {"pad_from": 64, "pad_to": 600, "small_scale": 2.0}
    assert abs(N.front_pad_ms(tab, v, 100) - N.bench_ms(tab, 600)) < 1e-9          # 补到 600
    assert abs(N.front_pad_ms(tab, v, 1024) - 311.8) < 1e-9                        # 长的照实际长度
    assert abs(N.front_pad_ms(tab, v, 40) - 2.0 * N.bench_ms(tab, 40)) < 1e-9
    rows = [{"n": n, "y": N.front_pad_ms(tab, v, n)} for n in (20, 30, 40, 70, 100, 150, 250, 400, 800, 1024)]
    got = C.fit_front_pad(rows, tab)
    assert got["pad_to"] == 600 and abs(got["small_scale"] - 2.0) < 1e-9 and 40 < got["pad_from"] <= 70
    m = _model()
    eng = N.engines_from_stages(STAGES, GPU)
    m.cal = {"front_pad": {"A30": v}, "front_bench_ms": {"A30": tab}}
    assert abs(m.step_prefill(eng["front-F"], 100) - N.bench_ms(tab, 600)) < 1e-9
    m.cal = {"front_pad": {"A30": v}, "front_bench_ms": {"T4": tab}}               # 这张卡没量过 → 不用补齐
    assert abs(m.step_prefill(eng["front-F"], 100) - _model().step_prefill(eng["front-F"], 100)) < 1e-9

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""部署条件下的校正：拿真机每条请求里「引擎内」实测的 prefill / decode 用时，对 layer_bench 的每层耗时表
按卡型标定倍数和固定开销，写成一个小 JSON，给数值模拟器（numsim.py --serve-cal）用。**按文件路径运行**，
只用标准库。

layer_bench 是一个引擎单独、空着、不开路由统计时量的；部署时前段要给 LR 收集特征、prefill 和别的请求的
decode 挤在同一步里，后段是多机 PP、收的是前段交来的 hidden。这些让 prefill 慢了几倍、decode 慢一两成，
而在表里看不到。这里用的是真机结果里网关记下的引擎内用时（不含网络与网关），所以标出来的是「同一张卡、
同一类角色，部署时比表慢多少」，换个方案也成立：

* 前段 prefill（按前段卡型 g）：引擎内 = a_g × 查表（前段各层） + c_g；
* 后段 prefill：引擎内 − PP 各跳 = Σ_g a_g × 查表（这条后段里卡型为 g 的那几级） + s × 级数；
* 后段每 token：引擎内 p50 − 每步固定开销 = Σ_g d_g × 查表 + Σ_链路类 h_k × 跳数。PP 一跳按两台所在网段
  （/24）分类：同网段 "intra"，跨网段 "192.168.1-192.168.2" 这样一对一类 —— PP 走 NCCL，跨网段每跳贵好几 ms，
  而且不同网段对差得很多，Net 的「同 / 跨网段两档」估不出来。标出来的 h_k 也用在后段 prefill 的 PP 跳上；
* 后段 prefill：引擎内 − PP 各跳（h_k + 按带宽传输）= Σ_g a_g × 查表 + s × 级数；
* 前后段之间：每 token 实测 − 前段引擎 − 后段引擎（两段之间的消息、代理、网关），按前段卡型取中位。

训练集里没有的卡型，按架构（Turing / Ampere …）借同架构卡型的系数；都没有就不校正。没见过的网段对用已知
跨网段各类的均值。最小二乘，系数不许为负。

不要 --topo 也行（按 hosts 的 IP 分网段）；给 --topo 时只用它的带宽算 prefill 的传输。拓扑文件得是当前集群的。

    python3 vllm/p2p/servecal.py fit \\
        --case $VP/p2p_channels_glm47_vllm_1f/stages.json='results/glm47_theory_1f_lr_r[0-9]*.json' \\
        --case $VP/p2p_channels_glm47_vllm_ff/stages.json='results/glm47_ff_lr_r[0-9]*.json' \\
        --layer-bench results/layer_bench_glm47/summary_by_gpu.json --hosts $PF/task/hosts.txt \\
        --out results/serve_cal_glm47.json
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    import types as _types
    _root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_root))
    if "vllm" not in sys.modules:
        _pkg = _types.ModuleType("vllm")
        _pkg.__path__ = [str(_root / "vllm")]
        sys.modules["vllm"] = _pkg
    __package__ = "vllm.p2p"

from vllm.p2p import numsim as N  # noqa: E402
from vllm.p2p.numsim import cal_lookup as lookup  # noqa: E402
from vllm.p2p.sim import Net, load_perf  # noqa: E402

__all__ = ["nnls", "collect_rows", "fit_cal", "lookup", "main"]


# --------------------------------------------------------------------------- #
# 小规模非负最小二乘（列数 ≤ 6；正规方程 + 去掉为负的列重解）
# --------------------------------------------------------------------------- #
def _solve(A: list[list[float]], b: list[float]) -> list[float] | None:
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def nnls(X: Sequence[Sequence[float]], y: Sequence[float]) -> list[float]:
    k = len(X[0]) if X else 0
    active = [j for j in range(k) if any(abs(r[j]) > 1e-12 for r in X)]
    coef = [0.0] * k
    while active:
        A = [[sum(r[i] * r[j] for r in X) for j in active] for i in active]
        b = [sum(r[i] * yy for r, yy in zip(X, y)) for i in active]
        sol = _solve(A, b)
        if sol is None:
            active = active[:-1]
            continue
        neg = [j for j, v in zip(active, sol) if v < 0]
        if not neg:
            for j, v in zip(active, sol):
                coef[j] = v
            return coef
        worst = min(zip(active, sol), key=lambda t: t[1])[0]
        active.remove(worst)
    return coef


def _r2(X, y, coef) -> float:
    pred = [sum(c * x for c, x in zip(coef, r)) for r in X]
    my = sum(y) / len(y)
    ss = sum((a - my) ** 2 for a in y) or 1e-12
    return 1 - sum((a - p) ** 2 for a, p in zip(y, pred)) / ss


# --------------------------------------------------------------------------- #
# 从真机结果里取每条请求的引擎内用时，配上查表值
# --------------------------------------------------------------------------- #
def _links(model: N.Model, e: N.Engine) -> dict[str, int]:
    out: dict[str, int] = {}
    for x, y in zip(e.stages, e.stages[1:]):
        if x.node != y.node:
            k = N.link_class(model.net.ip.get(x.node, ""), model.net.ip.get(y.node, ""))
            out[k] = out.get(k, 0) + 1
    return out


def collect_rows(stages: Mapping, results: Sequence[Mapping], model: N.Model, node_gpu: Mapping[str, str]) -> dict:
    eng = N.engines_from_stages(stages, node_gpu)
    fronts = [e for e in eng.values() if e.role == "front"]
    out = {"front_pf": [], "back_pf": [], "back_dec": [], "gap": []}
    for res in results:
        for r in res.get("requests") or []:
            if r.get("phase") != "steady":
                continue
            en = r.get("engine") or {}
            e = eng.get(r.get("channel"))
            if e is None or e.role != "back":
                continue
            n_p = int(r.get("n_prompt") or 1)
            fe = next((f for f in fronts if f.name == (r.get("front_engine") or en.get("front"))), fronts[0] if fronts else None)
            if fe is not None and en.get("front_prefill_engine_ms") is not None:
                g = fe.stages[0].gpu
                out["front_pf"].append({"gpu": g, "x": model.step_prefill_table(fe, n_p), "y": float(en["front_prefill_engine_ms"])})
            per_gpu_pf, per_gpu_dec = {}, {}
            ctx = n_p + max(1, int(r.get("n_generated") or 1)) / 2
            for s in e.stages:
                per_gpu_pf[s.gpu] = per_gpu_pf.get(s.gpu, 0.0) + model.stage_prefill(s, n_p)
                per_gpu_dec[s.gpu] = per_gpu_dec.get(s.gpu, 0.0) + model.stage_decode(s, ctx, 1)
            S = len(e.stages)
            links = _links(model, e)
            if en.get("back_prefill_engine_ms") is not None:
                xfer = sum(model.net.xfer(x.node, y.node, n_p * model.hidden_bytes)
                           for x, y in zip(e.stages, e.stages[1:]) if x.node != y.node)
                out["back_pf"].append({"x": per_gpu_pf, "S": S, "links": links, "xfer": xfer,
                                       "y": float(en["back_prefill_engine_ms"]), "back": e.name})
            if en.get("back_engine_ms_p50") is not None:
                y = float(en["back_engine_ms_p50"]) - model.perf.overhead(e.stages[-1].gpu, e.mean_experts, ctx, 1)
                out["back_dec"].append({"x": per_gpu_dec, "links": links, "y": y, "back": e.name})
                tp, fr = en.get("tpot_ms"), en.get("front_engine_ms_p50")
                if fe is not None and tp is not None and fr is not None:
                    out["gap"].append({"gpu": fe.stages[0].gpu,
                                       "y": float(tp) - float(fr) - float(en["back_engine_ms_p50"])})
    return out


def _link_value(links: Mapping[str, float], k: str) -> float:
    if k in links:
        return links[k]
    cross = [v for kk, v in links.items() if kk != "intra"]
    return sum(cross) / len(cross) if cross else links.get("intra", 0.0)


def fit_cal(rows: Mapping) -> dict:
    cal: dict = {"front_prefill": {}, "back_prefill": {}, "back_decode": {}, "pp_link_ms": {},
                 "front_gap_ms": {}, "fit": {}}
    # 前段 prefill：每种卡各自 y = a·x + c
    by: dict[str, list] = {}
    for r in rows["front_pf"]:
        by.setdefault(r["gpu"], []).append(r)
    for g, rs in by.items():
        X = [[r["x"], 1.0] for r in rs]
        y = [r["y"] for r in rs]
        a, c = nnls(X, y)
        cal["front_prefill"][g] = {"scale": round(a, 4), "fixed_ms": round(c, 3)}
        cal["fit"][f"front_prefill:{g}"] = {"n": len(rs), "r2": round(_r2(X, y, [a, c]), 3),
                                            "table_ms_p50": round(st.median(r["x"] for r in rs), 2),
                                            "real_ms_p50": round(st.median(y), 2)}
    # 后段每 token：Σ_g 倍数 × 该卡型查表 + Σ_链路类 每跳用时 × 跳数（PP 跳按两台所在网段分类）
    rs = rows["back_dec"]
    if rs:
        gpus = sorted({g for r in rs for g in r["x"]})
        lks = sorted({k for r in rs for k in r["links"]})
        X = [[r["x"].get(g, 0.0) for g in gpus] + [float(r["links"].get(k, 0)) for k in lks] for r in rs]
        y = [r["y"] for r in rs]
        coef = nnls(X, y)
        cal["back_decode"] = {"scale": {g: round(v, 4) for g, v in zip(gpus, coef)}, "stage_ms": 0.0}
        cal["pp_link_ms"] = {k: round(v, 3) for k, v in zip(lks, coef[len(gpus):])}
        cal["fit"]["back_decode"] = {"n": len(rs), "r2": round(_r2(X, y, coef), 3), "gpus": gpus, "links": lks}
    # 后段 prefill：减去 PP 各跳（上面标的每跳 + 按带宽的传输）后，Σ_g 倍数 × 查表 + 每级固定
    rs = rows["back_pf"]
    if rs:
        gpus = sorted({g for r in rs for g in r["x"]})
        X = [[r["x"].get(g, 0.0) for g in gpus] + [float(r["S"])] for r in rs]
        y = [r["y"] - r["xfer"] - sum(n * _link_value(cal["pp_link_ms"], k) for k, n in r["links"].items())
             for r in rs]
        coef = nnls(X, y)
        cal["back_prefill"] = {"scale": {g: round(v, 4) for g, v in zip(gpus, coef)}, "stage_ms": round(coef[-1], 3)}
        cal["fit"]["back_prefill"] = {"n": len(rs), "r2": round(_r2(X, y, coef), 3), "gpus": gpus}
    # 前后段之间：每 token 实测 − 前段引擎 − 后段引擎（两段之间的消息、代理、网关），按前段卡型取中位
    by = {}
    for r in rows.get("gap") or []:
        by.setdefault(r["gpu"], []).append(r["y"])
    for g, ys in by.items():
        cal["front_gap_ms"][g] = round(max(0.0, st.median(ys)), 3)
        cal["fit"][f"front_gap:{g}"] = {"n": len(ys), "p10": round(sorted(ys)[len(ys) // 10], 2),
                                        "p90": round(sorted(ys)[(len(ys) * 9) // 10], 2)}
    return cal


# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--case", action="append", required=True, metavar="STAGES=通配",
                   help="一个方案：它的 stages.json = 真机结果（通配加引号，如 'results/x_r[0-9]*.json'），可重复")
    f.add_argument("--layer-bench", required=True, nargs="+")
    f.add_argument("--hosts", default=None)
    f.add_argument("--topo", default=None)
    f.add_argument("--node-gpu", action="append", default=[])
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    perf = N.PerfLookup(load_perf(a.layer_bench))
    rows = {"front_pf": [], "back_pf": [], "back_dec": [], "gap": []}
    for spec in a.case:
        sp, _, pat = spec.partition("=")
        files = sorted(glob.glob(pat))
        if not files:
            print(f"✗ {pat} 一个文件都没匹配上", file=sys.stderr)
            return 2
        stages = json.loads(Path(sp).read_text(encoding="utf-8"))
        ns = argparse.Namespace(hosts=a.hosts, topo=a.topo, node_gpu=a.node_gpu)
        node_gpu, nm = N._node_maps(ns, stages)
        ip = dict(nm["ip"])
        for ch in stages.get("channels") or []:
            api = ch.get("api") or ""
            if api.startswith("http://") and ch.get("nodes"):
                ip.setdefault(ch["nodes"][0], api.split("//", 1)[1].split(":", 1)[0])
        model = N.Model(perf, Net(ip=ip, lat=nm["lat"], bw=nm["bw"]))
        res = [json.loads(Path(x).read_text(encoding="utf-8")) for x in files]
        got = collect_rows(stages, res, model, node_gpu)
        for k in rows:
            rows[k] += got[k]
        print(f"{Path(sp).parent.name}：{len(files)} 轮，前段 prefill {len(got['front_pf'])} 条、"
              f"后段 prefill {len(got['back_pf'])} 条、后段每 token {len(got['back_dec'])} 条")
    cal = fit_cal(rows)
    cal["layer_bench"] = list(map(str, a.layer_bench))
    cal["cases"] = list(a.case)
    Path(a.out).write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n前段 prefill：引擎内 = 倍数 × 查表 + 固定")
    for g, v in cal["front_prefill"].items():
        ft = cal["fit"][f"front_prefill:{g}"]
        print(f"  {g:<8} × {v['scale']:.2f} + {v['fixed_ms']:.1f} ms   （{ft['n']} 条，R² {ft['r2']}，"
              f"查表中位 {ft['table_ms_p50']} → 实测中位 {ft['real_ms_p50']} ms）")
    v = cal.get("back_decode") or {}
    if v:
        sc = "，".join(f"{g} × {x:.2f}" for g, x in v["scale"].items())
        print(f"后段每 token：{sc}   （{cal['fit']['back_decode']['n']} 条，R² {cal['fit']['back_decode']['r2']}）")
        print("  PP 每跳：" + "，".join(f"{k} {x:.2f} ms" for k, x in cal["pp_link_ms"].items()))
    v = cal.get("back_prefill") or {}
    if v:
        sc = "，".join(f"{g} × {x:.2f}" for g, x in v["scale"].items())
        print(f"后段 prefill：{sc}，每级 + {v['stage_ms']:.2f} ms   （{cal['fit']['back_prefill']['n']} 条，"
              f"R² {cal['fit']['back_prefill']['r2']}）")
    if cal.get("front_gap_ms"):
        print("前后段之间每 token：" + "，".join(
            f"前段 {g} {x:.1f} ms（p10–p90 {cal['fit'][f'front_gap:{g}']['p10']}–{cal['fit'][f'front_gap:{g}']['p90']}）"
            for g, x in cal["front_gap_ms"].items()))
    print(f"\n已写 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

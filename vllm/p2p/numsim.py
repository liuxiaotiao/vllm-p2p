# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""数值模拟器：只用每层耗时表（layer_bench 实测，或按理论算力换算的那张）把每条请求的时间直接算出来。
**按文件路径运行**（或 `python -m vllm.p2p.numsim`）。

与 sim.py（离散事件模拟器）完全分开，也不拟合任何参数。模型：

* 一个槽位一次只跑一条请求：一条做完，这个槽位才开始下一条（与 bench --saturate --per-back 1 的
  「每个后段始终 1 条」一致；整条流水线的槽位数 = 真机的 per-back）；
* 一条请求的时间 = TTFT + Σ_k TPOT(上下文 = prompt + k)，k = 1 … 生成长度 − 1；
  - TTFT = 前段 prefill（前段各层 × prefill 表）+ 前段 → 后段传 prompt 的 hidden + 后段各级 prefill
    + PP 各跳 + 每一步的固定开销（layer_bench 的 decode_overhead_ms）；
  - TPOT(c) = 前段一步（前段层数 × decode 表，批 = 前段同时服务的条数）+ 前段 → 后段一跳
    + 后段各级（每层按它自己的驻留专家数查表，专家数在实测档之间线性插值）+ PP 各跳 + 每步固定开销
    + token 回前段一跳；
  - 整条流水线（Petals）：没有前段，TPOT = 各级之和 + PP 各跳 + 固定开销（批 = 每条流水线的槽位数）；
* 网络：拓扑里的单向时延 + 字节 ÷ 带宽（没拓扑：同网段 0.1 ms、跨网段 3.15 ms），可再加每跳软件开销；
* 请求的提交与真机同口径：按类闭环（每类在途 = 真机记的槽位，做完一条补同类下一条）或全局闭环；
  请求去它被判成的那一类里最先空出来的后段（--route least-free，与网关 --bind least-free 一致；
  整条流水线 = 所有流水线里最先空出来的）；--route replay = 照真机去的那一个。

不模拟的东西（这正是它和 sim.py 的差别）：批处理里请求之间互相拖慢、前段排队、调度与网关开销。
输出与 bench 结果同格式（requests + run.saturate），rounds.py / simerr.py 直接能用。

    python3 vllm/p2p/numsim.py run --stages $OUT/stages.json --replay results/x_r1.json \\
        --layer-bench results/layer_bench_glm47/summary_by_gpu.json --hosts $PF/task/hosts.txt \\
        --topo $PF/task/topo_fabric_mbps.json --out results/numsim/profile_x_r1.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics as st
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    # 按文件路径运行（python3 vllm/p2p/numsim.py …）：注册一个空壳 vllm 包，跳过 vllm/__init__.py
    # （它会 import torch 等整套依赖），这样在没装 vLLM / torch 的本机上也能跑。
    import types as _types
    _root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_root))
    if "vllm" not in sys.modules:
        _pkg = _types.ModuleType("vllm")
        _pkg.__path__ = [str(_root / "vllm")]
        sys.modules["vllm"] = _pkg
    __package__ = "vllm.p2p"

from vllm.p2p.sim import (GPU_ARCH, GpuPerf, Net, _overrides, gpu_key, load_hosts, load_perf,  # noqa: E402
                          load_topo, saturate_window)


def cal_lookup(part: Mapping, gpu: str, default=None):
    """部署校正（servecal.py）里按卡型取系数；没有就借同架构卡型的（取均值）；再没有返回 default。"""
    if not part:
        return default
    if gpu in part:
        return part[gpu]
    arch = GPU_ARCH.get(gpu)
    same = [v for g, v in part.items() if arch and GPU_ARCH.get(g) == arch]
    if not same:
        return default
    if isinstance(same[0], Mapping):
        return {k: sum(v[k] for v in same) / len(same) for k in same[0]}
    return sum(same) / len(same)

def bench_ms(table: Mapping, n: float) -> float:
    """front_bench 量的单条 prefill（{长度: ms}）按长度插值，两端外推，不小于 0.5 ms。"""
    pts = sorted((int(k), float(v)) for k, v in table.items())
    xs, ys = [a for a, _ in pts], [b for _, b in pts]
    if len(xs) == 1:
        return ys[0]
    i = 1 if n <= xs[0] else min(bisect.bisect_left(xs, n), len(xs) - 1)
    return max(0.5, ys[i - 1] + (n - xs[i - 1]) * (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]))


def front_pad_ms(table: Mapping, v: Mapping, n: float) -> float:
    """部署时前段 prefill：prompt ≥ pad_from 个 token 时，按「补到 pad_to 个 token」的单条 prefill 算
    （Turing 上实测是这样：几十到几百 token 都差不多，长了才随长度涨）；更短的按单条 × small_scale。"""
    if n >= float(v["pad_from"]):
        return float(v.get("scale", 1.0)) * bench_ms(table, max(n, float(v["pad_to"])))
    return float(v["small_scale"]) * bench_ms(table, n)


def link_class(ip_a: str, ip_b: str) -> str:
    """两台机器之间是哪一类链路：同一个 /24 网段 = "intra"，否则 "网段a-网段b"（小的在前）。"""
    na, nb = ip_a.rsplit(".", 1)[0], ip_b.rsplit(".", 1)[0]
    if not ip_a or not ip_b or na == nb:
        return "intra"
    return "-".join(sorted((na, nb)))


__all__ = ["Stage", "Engine", "PerfLookup", "cal_lookup", "link_class", "bench_ms", "front_pad_ms", "engines_from_stages", "model_layer_types", "simulate", "main"]


# --------------------------------------------------------------------------- #
# 每层耗时：专家数在实测档之间线性插值
# --------------------------------------------------------------------------- #
class PerfLookup:
    def __init__(self, perf: Mapping[str, GpuPerf]):
        self.perf = perf
        self._cache: dict = {}

    def _bracket(self, g: GpuPerf, experts: float) -> tuple[int, int, float]:
        es = sorted(int(k) for k in g.decode if g.decode[k])
        if experts <= es[0]:
            return es[0], es[0], 0.0
        if experts >= es[-1]:
            return es[-1], es[-1], 0.0
        for a, b in zip(es, es[1:]):
            if a <= experts <= b:
                return a, b, (experts - a) / (b - a)
        return es[-1], es[-1], 0.0

    def decode(self, gpu: str, experts: float, ctx: float, batch: int, ltype: str | None = None) -> float:
        g = self.perf[gpu].for_type(ltype)
        a, b, w = self._bracket(g, experts)
        va = g.decode_ms(a, ctx, batch)
        return va if w == 0 else va + w * (g.decode_ms(b, ctx, batch) - va)

    def prefill(self, gpu: str, experts: float, n: int, ltype: str | None = None) -> float:
        g = self.perf[gpu].for_type(ltype)
        a, b, w = self._bracket(g, experts)
        va = g.prefill_ms(a, n)
        return va if w == 0 else va + w * (g.prefill_ms(b, n) - va)

    def prefill_overhead(self, gpu: str, experts: float, n: int) -> float | None:
        """layer_bench 测的一次 prefill 的固定开销（新版才有）；没有就 None。"""
        g = self.perf[gpu]
        a, b, w = self._bracket(g, experts)
        va = g.prefill_overhead_ms(a, n)
        if va is None:
            return None
        vb = g.prefill_overhead_ms(b, n) if w else va
        return va + w * ((vb if vb is not None else va) - va)

    def overhead(self, gpu: str, experts: float, ctx: float, batch: int) -> float:
        g = self.perf[gpu]
        a, b, w = self._bracket(g, experts)
        va = g.overhead_ms(a, ctx, batch)
        return va if w == 0 else va + w * (g.overhead_ms(b, ctx, batch) - va)


# --------------------------------------------------------------------------- #
# 部署 → 引擎（每一级：节点、卡型、每层驻留专家数）
# --------------------------------------------------------------------------- #
@dataclass
class Stage:
    node: str
    gpu: str
    experts: list[float]                 # 这一级每层的驻留专家数
    types: list[str] | None = None       # 这一级每层的注意力类型（混合注意力模型才有；查分层型的表）


@dataclass
class Engine:
    name: str
    role: str                            # front | back | full
    task: str | None
    stages: list[Stage]
    slots: int = 1
    free: list[float] = field(default_factory=list)   # 每个槽位空出来的时刻（ms）

    @property
    def n_layers(self) -> int:
        return sum(len(s.experts) for s in self.stages)

    @property
    def mean_experts(self) -> float:
        xs = [e for s in self.stages for e in s.experts]
        return sum(xs) / len(xs) if xs else 0.0


def _layer_experts(ch: Mapping, lo: int, n_total: int) -> dict[int, int]:
    le = (_overrides(ch).get("p2p_layer_experts") or {})
    if not le and ch.get("overrides") and Path(ch["overrides"]).is_file():
        try:
            le = json.loads(Path(ch["overrides"]).read_text(encoding="utf-8")).get("p2p_layer_experts") or {}
        except ValueError:
            le = {}
    return {int(k): len(v) for k, v in le.items() if v}


def model_layer_types(stages: Mapping) -> list[str] | None:
    """整模型每层的注意力类型（0-based）：stages 里写了 layer_types 就用；Qwen3-Next（family 或
    48 层 × 512 专家）按每 4 层第 4 层是全注意力；别的模型 None（每层都一样，用合并的表）。"""
    from vllm.p2p import models
    if isinstance(stages.get("layer_types"), list):
        return [str(x) for x in stages["layer_types"]]
    n, E = int(stages.get("n_layers") or 0), int(stages.get("n_experts") or 0)
    if stages.get("family") == "qwen3_next" or (n, E) == (48, 512):
        return models.layer_types({"num_hidden_layers": n or 48, "full_attention_interval": 4})
    return None


def engines_from_stages(stages: Mapping, node_gpu: Mapping[str, str]) -> dict[str, Engine]:
    """stages.json（分段：fronts / backs）或 channels.json（整条流水线：channels）→ {名字: Engine}。"""
    E = int(stages.get("n_experts") or 64)
    out: dict[str, Engine] = {}
    LT = model_layer_types(stages)

    def types(lo: int, k: int) -> list[str] | None:              # 0-based 起层、层数
        return [LT[l] if l < len(LT) else LT[-1] for l in range(lo, lo + k)] if LT else None

    def gpu_of(n: str) -> str:
        g = node_gpu.get(n)
        if not g:
            raise SystemExit(f"不知道节点 {n} 是什么卡 —— 给 --hosts（注释写卡型）、--topo（role）或 --node-gpu")
        return g

    if stages.get("kind") == "tiered":
        for ch in stages.get("channels") or []:
            lo, _hi = (int(x) for x in ch["layers"])
            le = _layer_experts(ch, lo, E) if ch["role"] == "back" else {}
            sts, cur = [], lo
            for node, k in zip(ch["nodes"], ch["partition"]):
                sts.append(Stage(node, gpu_of(node), [float(le.get(l, E)) for l in range(cur, cur + int(k))],
                                 types(cur, int(k))))
                cur += int(k)
            out[ch["name"]] = Engine(ch["name"], ch["role"], ch.get("task"), sts)
    else:
        for ch in stages.get("channels") or []:
            sts = []
            if ch.get("stages"):
                for s in ch["stages"]:
                    a, b = (int(x) for x in s["layers"])             # 1-based、含两端
                    sts.append(Stage(s["node"], gpu_of(s["node"]), [float(s.get("n_experts") or E)] * (b - a + 1),
                                     types(a - 1, b - a + 1)))
            else:
                le = _layer_experts(ch, 0, E)
                cur = 0
                for node, k in zip(ch["nodes"], ch["partition"]):
                    sts.append(Stage(node, gpu_of(node), [float(le.get(l, E)) for l in range(cur, cur + int(k))],
                                     types(cur, int(k))))
                    cur += int(k)
            out[ch["name"]] = Engine(ch["name"], "full", ch.get("task"), sts)
    return out


# --------------------------------------------------------------------------- #
# 一条请求的时间
# --------------------------------------------------------------------------- #
@dataclass
class Model:
    perf: PerfLookup
    net: Net
    hidden_bytes: int = 2048 * 2
    hop_ms: float = 0.0                  # 每次跨进程 / 跨机消息另加的软件开销
    pp_hop_ms: float = 0.0               # 每次 PP 传输另加
    front_batch: int = 1
    use_overhead: bool = True            # 加 layer_bench 的每步固定开销
    use_pf_overhead: bool = True         # prefill 用 layer_bench 测的 prefill 固定开销（新表才有）
    pf_overhead_per: str = "stage"       # stage = PP 每一级各一次；engine = 每个引擎一次
    cal: dict | None = None              # 部署校正（servecal.py fit 写的 JSON）；None = 只用表
    ctx_step: int = 16                   # 对上下文积分的步长（TPOT 对上下文分段线性，步长小就几乎精确）

    def stage_decode(self, s: Stage, ctx: float, b: int) -> float:
        ts = s.types or [None] * len(s.experts)
        return sum(self.perf.decode(s.gpu, e, ctx, b, t) for e, t in zip(s.experts, ts))

    def stage_prefill(self, s: Stage, n: int) -> float:
        ts = s.types or [None] * len(s.experts)
        return sum(self.perf.prefill(s.gpu, e, n, t) for e, t in zip(s.experts, ts))

    def hop(self, a: str, b: str, nbytes: float) -> float:
        if a == b:
            return 0.0
        return self.net.one_way(a, b) + self.net.xfer(a, b, nbytes) + self.hop_ms

    def pp_link_ms(self, a: str, b: str) -> float | None:
        """部署校正里 PP 一跳（decode 那么小的消息）的用时，按两台所在网段（/24）；同网段 = "intra"。
        校正里没有这一对网段 → 用已知跨网段的均值；没有校正 → None（走 Net 的估计）。"""
        links = (self.cal or {}).get("pp_link_ms")
        if not links:
            return None
        k = link_class(self.net.ip.get(a, ""), self.net.ip.get(b, ""))
        if k in links:
            return float(links[k])
        cross = [float(v) for kk, v in links.items() if kk != "intra"]
        return sum(cross) / len(cross) if cross else float(links.get("intra", 0.0))

    def pp_hop(self, a: str, b: str, nbytes: float) -> float:
        if a == b:
            return 0.0
        v = self.pp_link_ms(a, b)
        if v is None:
            return self.hop(a, b, nbytes) + self.pp_hop_ms
        return v + self.net.xfer(a, b, nbytes)

    def pp_hops(self, e: Engine, nbytes: float) -> float:
        return sum(self.pp_hop(x.node, y.node, nbytes) for x, y in zip(e.stages, e.stages[1:]))

    def step_decode(self, e: Engine, ctx: float, b: int) -> float:
        """引擎一步 decode（批 b）：各级 + PP 各跳 + 采样那一级的每步固定开销 + token 回首级。"""
        bd = (self.cal or {}).get("back_decode") if e.role != "front" else None
        if bd:
            t = (sum(cal_lookup(bd.get("scale"), s.gpu, 1.0) * self.stage_decode(s, ctx, b) for s in e.stages)
                 + float(bd.get("stage_ms") or 0.0) * len(e.stages))
        else:
            t = sum(self.stage_decode(s, ctx, b) for s in e.stages)
        t += self.pp_hops(e, b * self.hidden_bytes)
        if len(e.stages) > 1 and not (self.cal or {}).get("pp_link_ms"):   # 校正过的 PP 跳已含 token 回首级
            t += self.hop(e.stages[-1].node, e.stages[0].node, 8 * b)
        if self.use_overhead:
            t += self.perf.overhead(e.stages[-1].gpu, e.mean_experts, ctx, b)
        return t

    def step_prefill_table(self, e: Engine, n: int) -> float:
        """只查表：各级 prefill 之和（不含 PP 跳与固定开销）。"""
        return sum(self.stage_prefill(s, n) for s in e.stages)

    def step_prefill(self, e: Engine, n: int) -> float:
        cal = self.cal or {}
        if e.role == "front" and cal.get("front_pad") and e.stages[0].gpu in (cal.get("front_bench_ms") or {}):
            g = e.stages[0].gpu
            v = cal_lookup(cal["front_pad"], g)
            if v:
                return front_pad_ms(cal["front_bench_ms"][g], v, n) + self.pp_hops(e, n * self.hidden_bytes)
        if e.role == "front" and cal.get("front_prefill"):
            v = cal_lookup(cal["front_prefill"], e.stages[0].gpu)
            if v:
                return (float(v["scale"]) * self.step_prefill_table(e, n) + float(v["fixed_ms"])
                        + self.pp_hops(e, n * self.hidden_bytes))
        bp = cal.get("back_prefill") if e.role != "front" else None
        if bp:
            return (sum(cal_lookup(bp.get("scale"), s.gpu, 1.0) * self.stage_prefill(s, n) for s in e.stages)
                    + float(bp.get("stage_ms") or 0.0) * len(e.stages) + self.pp_hops(e, n * self.hidden_bytes))
        t = sum(self.stage_prefill(s, n) for s in e.stages) + self.pp_hops(e, n * self.hidden_bytes)
        if self.use_overhead:
            t += self.prefill_fixed(e, n)
        return t

    def prefill_fixed(self, e: Engine, n: int) -> float:
        """一次 prefill 的固定开销：layer_bench 新表里的 prefill_overhead_ms（按每一级的卡型，各级各一次，
        --pf-overhead-per engine 时只算最后一级）；旧表没有这一项时，退回 decode 每步固定开销。"""
        if self.pf_overhead_per == "stage":
            vals = [self.perf.prefill_overhead(s.gpu, sum(s.experts) / len(s.experts), n) for s in e.stages]
        else:
            vals = [self.perf.prefill_overhead(e.stages[-1].gpu, e.mean_experts, n)]
        if any(v is None for v in vals) or not self.use_pf_overhead:
            return self.perf.overhead(e.stages[-1].gpu, e.mean_experts, 1.0, 1)
        return sum(max(0.0, v) for v in vals)

    def request(self, back: Engine, front: Engine | None, n_prompt: int, n_gen: int, b: int) -> dict:
        """一条请求：TTFT、各 token 的平均与中位间隔、总时长（ms）。"""
        if front is not None:
            fp = self.step_prefill(front, n_prompt)
            ttft = (fp + self.hop(front.stages[-1].node, back.stages[0].node, n_prompt * self.hidden_bytes)
                    + self.step_prefill(back, n_prompt))
        else:
            fp = None
            ttft = self.step_prefill(back, n_prompt)
        ttft += self.hop_ms                                  # 网关 → 首个引擎

        def tpot(c: float) -> float:
            t = self.step_decode(back, c, b)
            if front is not None:
                t += self.step_decode(front, c, self.front_batch)
                gap = cal_lookup((self.cal or {}).get("front_gap_ms") or {}, front.stages[0].gpu)
                if gap is not None:                          # 校正：前后段之间每 token 实测多出来的
                    t += float(gap)
                else:
                    t += (self.hop(front.stages[-1].node, back.stages[0].node, self.hidden_bytes)
                          + self.hop(back.stages[-1].node, front.stages[0].node, 8))
            return t

        k = n_gen - 1
        dec = 0.0
        if k > 0:                                            # Σ_{j=1..k} tpot(n_prompt + j)，按步长分段
            j = 1
            while j <= k:
                m = min(self.ctx_step, k - j + 1)
                dec += m * tpot(n_prompt + j + (m - 1) / 2)
                j += m
        mid = tpot(n_prompt + max(k, 1) / 2)
        return {"ttft": ttft, "front_prefill": fp, "decode": dec, "tpot_mean": dec / k if k else mid,
                "tpot_mid": mid, "total": ttft + dec}


# --------------------------------------------------------------------------- #
# 回放：槽位一条接一条
# --------------------------------------------------------------------------- #
def _req_index(rid) -> int:
    try:
        return int(str(rid).lstrip("req"))
    except ValueError:
        return 0


def simulate(stages: Mapping, real: Mapping, model: Model, node_gpu: Mapping[str, str], *,
             route: str = "least-free", client_ms: float = 0.0, label: str = "") -> dict:
    eng = engines_from_stages(stages, node_gpu)
    fronts = [e for e in eng.values() if e.role == "front"]
    backs = {n: e for n, e in eng.items() if e.role in ("back", "full")}
    sat = (real.get("run") or {}).get("saturate") or {}
    caps = {str(k): int(v) for k, v in (sat.get("caps") or {}).items() if int(v) > 0}
    by_task = sat.get("by") == "task"
    rows_in = sorted(real.get("requests") or [], key=lambda r: _req_index(r.get("req")))
    if not rows_in:
        raise SystemExit("回放文件里没有 requests")
    if not caps:                                             # 不是满载：bench --inflight N 的全局闭环
        caps = {"None": int((real.get("run") or {}).get("inflight") or 0) or len(backs)}
    target = sum(caps.values())
    # 每个后段 / 流水线的槽位数
    if by_task:
        for t, c in caps.items():
            bs = [e for e in backs.values() if e.task == t]
            for e in bs:
                e.slots = max(1, round(c / len(bs)))
    else:
        for e in backs.values():
            e.slots = max(1, round(target / len(backs)))
    for e in backs.values():
        e.free = [0.0] * e.slots
    model.front_batch = model.front_batch or target
    front = fronts[0] if fronts else None

    # 提交：每类（或全局）一组提交槽，做完一条补下一条
    keyf = (lambda r: str(r.get("true_task"))) if by_task else (lambda r: "None")
    queues: dict[str, list[Mapping]] = {}
    for r in rows_in:
        if keyf(r) in caps:
            queues.setdefault(keyf(r), []).append(r)
    sub_free = {k: [0.0] * caps[k] for k in queues}
    events = []                                              # (提交时刻, 类, 行)
    rows = []
    # 各类之间只通过共享的后段 / 前段相互影响；按全局时间顺序推进
    heads = {k: 0 for k in queues}
    cache: dict = {}
    while True:
        cand = [(min(sub_free[k]), k) for k in queues if heads[k] < len(queues[k])]
        if not cand:
            break
        t_sub, k = min(cand)
        r = queues[k][heads[k]]
        heads[k] += 1
        slot = sub_free[k].index(t_sub)
        # 去哪个后段
        if route == "replay" and r.get("channel") in backs:
            e = backs[r["channel"]]
        else:
            want = (r.get("task") or r.get("true_task")) if by_task else None
            pool = [x for x in backs.values() if want is None or x.task == want] or list(backs.values())
            e = min(pool, key=lambda x: min(x.free))
        bslot = min(range(e.slots), key=lambda i: e.free[i])
        start = max(t_sub, e.free[bslot])
        n_p, n_g = int(r.get("n_prompt") or 1), max(1, int(r.get("n_generated") or 1))
        key = (e.name, n_p, n_g)
        if key not in cache:
            cache[key] = model.request(e, front if e.role == "back" else None, n_p, n_g, e.slots)
        q = cache[key]
        done = start + q["total"]
        e.free[bslot] = done
        sub_free[k][slot] = done + client_ms
        rows.append({
            "req": r.get("req"), "case_id": r.get("case_id"), "true_task": r.get("true_task"),
            "task": r.get("task"), "correct": r.get("correct"), "channel": e.name,
            "n_prompt": n_p, "n_generated": n_g, "stop_reason": r.get("stop_reason"),
            "t_submit_s": round(t_sub / 1e3, 6), "t_done_s": round(done / 1e3, 6),
            "prefill_ms": round(start - t_sub + q["ttft"], 3),
            "per_token_p50_ms": round(q["tpot_mid"], 4), "per_token_mean_ms": round(q["tpot_mean"], 4),
            "total_ms": round(done - t_sub, 3),
            "tiered": ({"front_prefill_ms": round(q["front_prefill"], 3), "wait_back_ms": round(start - t_sub, 3)}
                       if q["front_prefill"] is not None else None),
        })
    # 满载段（与 bench 同规则）
    if by_task:
        last = {}
        for x in rows:
            last[x["true_task"]] = max(last.get(x["true_task"], 0.0), x["t_submit_s"] * 1e3)
        t_end = min(last.values())
    else:
        t_end = max(x["t_submit_s"] for x in rows) * 1e3
    satw = saturate_window(rows, {"by": "task" if by_task else "global", "caps": caps, "target": target,
                                  "t_end_ms": t_end})
    eng_doc = {}
    for n, e in eng.items():
        d = {"role": e.role, "task": e.task, "nodes": [s.node for s in e.stages],
             "gpus": [s.gpu for s in e.stages], "layers": [len(s.experts) for s in e.stages],
             "experts_mean": [round(sum(s.experts) / len(s.experts), 1) for s in e.stages], "slots": e.slots}
        b = e.slots if e.role != "front" else model.front_batch
        d["step_ms_ctx512"] = round(model.step_decode(e, 512, b), 3)
        d["prefill_ms_256"] = round(model.step_prefill(e, 256), 3)
        eng_doc[n] = d
    return {"label": label or "numsim", "requests": rows, "failed": [],
            "run": {"saturate": satw, "simulator": "numsim"},
            "numsim": {"route": route, "front_batch": model.front_batch, "hop_ms": model.hop_ms,
                       "pf_overhead": (model.pf_overhead_per if model.use_pf_overhead else "off"),
                       "serve_cal": bool(model.cal),
                       "pp_hop_ms": model.pp_hop_ms, "use_overhead": model.use_overhead, "engines": eng_doc}}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _node_maps(a, stages: Mapping) -> tuple[dict, dict]:
    ip, gpu = load_hosts(a.hosts)
    lat, bw, roles = load_topo(a.topo)
    node_gpu = {**roles, **gpu}
    for it in a.node_gpu or []:
        for kv in it.split(","):
            n, _, g = kv.partition("=")
            if g:
                node_gpu[n.strip()] = gpu_key(g)
    return node_gpu, {"ip": ip, "lat": lat, "bw": bw}


def _summary(doc: Mapping) -> str:
    rows = [r for r in doc["requests"] if r.get("phase") == "steady"] or doc["requests"]
    sat = doc["run"]["saturate"]
    p = lambda xs: st.median(xs) if xs else float("nan")  # noqa: E731
    return (f"满载段 {len(rows)} 条 · 吞吐 {sat.get('window_tok_per_s') or float('nan'):.1f} tok/s · "
            f"TTFT p50 {p([r['prefill_ms'] for r in rows]):.1f} ms · TPOT p50 "
            f"{p([r['per_token_p50_ms'] for r in rows]):.2f} ms · 端到端 p50 {p([r['total_ms'] for r in rows]):.0f} ms")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="回放一轮真机结果")
    r.add_argument("--stages", required=True, help="stages.json（分段）或 channels.json（整条流水线）")
    r.add_argument("--replay", required=True, help="真机 bench 结果（取请求顺序、长度、去了哪个后段、槽位数）")
    r.add_argument("--layer-bench", required=True, nargs="+", help="每层耗时表（实测 summary_by_gpu.json 或 theory 表）")
    r.add_argument("--hosts", default=None, help="hosts.txt（注释写卡型）")
    r.add_argument("--topo", default=None, help="拓扑 JSON（节点间时延 / 带宽、节点卡型）")
    r.add_argument("--node-gpu", action="append", default=[], metavar="N01=A30,…", help="补 / 覆盖节点卡型")
    r.add_argument("--hop-ms", type=float, default=0.0, help="每次跨进程 / 跨机消息另加的软件开销（默认 0 = 纯数值）")
    r.add_argument("--pp-hop-ms", type=float, default=0.0, help="每次 PP 传输另加（默认 0）")
    r.add_argument("--front-batch", type=int, default=0, help="前段一步的批大小（默认 = 总在途）")
    r.add_argument("--no-overhead", action="store_true", help="不加 layer_bench 的每步固定开销")
    r.add_argument("--no-pf-overhead", action="store_true",
                   help="prefill 不用 layer_bench 测的 prefill 固定开销（退回 decode 每步固定开销，旧行为）")
    r.add_argument("--pf-overhead-per", choices=("stage", "engine"), default="stage",
                   help="prefill 固定开销算几次：PP 每一级各一次（默认），或每个引擎一次")
    r.add_argument("--serve-cal", default=None, metavar="JSON",
                   help="部署校正（servecal.py fit 写的）：按卡型把 prefill / 后段 decode 的查表值换成部署条件下的")
    r.add_argument("--route", choices=("replay", "least-free"), default="least-free",
                   help="replay = 去真机里它去的那个后段；least-free = 同类里最先空出来的")
    r.add_argument("--client-ms", type=float, default=0.0)
    r.add_argument("--label", default="")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    stages = json.loads(Path(a.stages).read_text(encoding="utf-8"))
    real = json.loads(Path(a.replay).read_text(encoding="utf-8"))
    node_gpu, nm = _node_maps(a, stages)
    ip = dict(nm["ip"])
    for ch in stages.get("channels") or []:
        api = ch.get("api") or ""
        if api.startswith("http://") and ch.get("nodes"):
            ip.setdefault(ch["nodes"][0], api.split("//", 1)[1].split(":", 1)[0])
    net = Net(ip=ip, lat=nm["lat"], bw=nm["bw"])
    model = Model(PerfLookup(load_perf(a.layer_bench)), net, hop_ms=a.hop_ms, pp_hop_ms=a.pp_hop_ms,
                  front_batch=a.front_batch, use_overhead=not a.no_overhead,
                  use_pf_overhead=not a.no_pf_overhead, pf_overhead_per=a.pf_overhead_per,
                  cal=json.loads(Path(a.serve_cal).read_text(encoding="utf-8")) if a.serve_cal else None)
    doc = simulate(stages, real, model, node_gpu, route=a.route, client_ms=a.client_ms, label=a.label)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.label or Path(a.out).stem}：{_summary(doc)}")
    print(f"已写 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

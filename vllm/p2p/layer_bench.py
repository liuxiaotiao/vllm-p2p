# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""实测「一层模型」在各型 GPU 上要多少毫秒 —— 给 p2p-framework 的路径规划器用。

规划器（`p2pmoe/planner`）给每个节点一个 `ms_per_layer`（每层每 token 的计算耗时），段的计算时延
= 层数 × ms_per_layer，再和网络时延同量纲相加挑路径。原来它由拓扑里的抽象算力
`compute_capacity` 按反比换算（A30 定为 0.35 ms），而 B1 实测前段每位置的耗时是
A30 4 ms / RTX 6000 15 ms / T4 26 ms（8 层）—— 卡型之间差 3.7–6.5 倍，拓扑里写的是 1.26 / 2.5 倍。
这里用**部署时同一套 vLLM kernel** 直接量。

三个子命令::

    # 1. 在一台节点上量本机的 GPU（vllm-p2p 的 venv；卡要空着）
    python -m vllm.p2p.layer_bench run --model-dir /home/ubuntu/p2p-framework/weights-q3-30b \\
        --out results/layer_bench_N01.json

    # 2. 在控制机上量所有节点（各台同时 ssh 过去跑 run，结果收回来，按卡型取均值）
    python3 vllm/p2p/layer_bench.py cluster --hosts /home/ubuntu/p2p-framework/task/hosts.txt \\
        --out-dir results/layer_bench

    # 3. 把结果写进规划器的拓扑文件（新文件；原文件不动）：每个节点用它这种卡型的均值
    python3 vllm/p2p/layer_bench.py topo --topo /home/ubuntu/p2p-framework/task/topo_fabric_mbps.json \\
        --results results/layer_bench/*.json --out /home/ubuntu/p2p-framework/task/topo_measured.json

怎么量的（`run`）
----------------
不要 checkpoint：拿 `--model-dir` 里的 config.json（层的形状），用 vLLM 的 `load_format=dummy`
（随机权重）起**整模型引擎**，只是把层数改小。同一组参数起两次（默认 2 层、6 层），每次量
「batch B 条请求、上下文 C 个 token 时，一步 decode 的耗时」与「长 P 的 prompt 一次 prefill 的耗时」
（C、P 默认都是 128, 256, …, 1024，`--lengths 起:止:步长`），
两次相减除以层数差 = **一层**的耗时。embed、lm_head、采样、调度这些与层数无关的开销在相减时抵掉了。
kernel 与部署时相同：按 config 的模型族用部分专家架构（`Qwen3MoePartialForCausalLM` /
`Glm4MoeLitePartialForCausalLM`，每层只建 E 个专家，`--experts` 可量几档）、
fp16、模型族的注意力后端（TRITON_ATTN / TRITON_MLA）、CUDA Graph（`--eager` 关掉）。每个配置在单独的子进程里起引擎。

* decode 一步：先发 B 条长 C 的随机 prompt 只生成 1 个 token（= prefill + 1 步），再发同样的
  B 条生成 1+K 个，两者之差 / K = 一步 decode（上下文从 C 涨到 C+K，取的是这一段的平均）。
  重复 `--repeats` 次取中位数。`max_num_batched_tokens` 设成 max(B)×max(C)，让 B 条的 prefill
  一步做完、不和 decode 混在同一步里。
* prefill：B=1、长 P 的 prompt 只生成 1 个 token 的耗时（每条 prompt 都是新随机的，不命中前缀缓存）。

* 混合注意力模型（Qwen3-Next：每 4 层里 3 层 Gated DeltaNet 线性注意力 + 1 层全注意力）：两种层的耗时
  不一样（线性注意力每 token 定长，全注意力随上下文涨），`--layer-design typed`（这类模型默认）分开量 ——
  三次引擎：基础 [线性, 全]、再多 k 层线性、再多 k 层全注意力（每次两种层都有，混合模型的状态槽与 KV 两套
  分配器都在），拟合 T = 截距 + 线性层数·a + 全注意力层数·f。k 按显存自动挑（512 个专家一层约 3.2 GiB，
  A30 / RTX6000 k = 3、T4 k = 1），词表默认改成 32768 省 embed / lm_head 的显存（与层数无关，相减时抵掉）。
  输出多了 `decode_by_type[层型][E][C][B]` / `prefill_by_type[层型][E][P]`；`decode` / `prefill` 是按整模型
  配比（3:1）的每层平均。numsim 按每一级里两种层的实际个数分别查表。

随机权重的路由近似均匀，batch > 1 时碰到的专家数比真实路由（偏斜）略多 —— decode 的单条
（B=1）几乎不受影响，大 batch 的数偏保守。

显存（`memory[E]`）：引擎起好后、量完后各在 worker 里查一次（`collective_rpc`）——
* 每层权重：逐层数参数字节（注意力 + norm / 路由 / 专家，及每个专家多少），是精确值，不是估的；
* 层外权重：embed_tokens + lm_head + 最后的 norm；
* KV：每 token 每层多少字节（按 vLLM 实际分配的 KV 张量算），本次能放多少 token；
* 运行时峰值：PyTorch 分配器的峰值 − 权重 − KV（激活、采样缓冲等），按层数拟合出「每层」与「固定」两部分；
* 整卡非 KV 占用：(显存总量 − 空闲) − KV，同样拟合成每层 + 固定（固定部分含 CUDA 上下文、CUDA Graph 池）。

输出（每台一个 JSON）里 `decode[E][C][B]` / `prefill[E][P]` 是每层毫秒，`memory[E]` 是上面的显存账，
`summary.ms_per_layer` 是给规划器的那个数（默认 E=128、B=1、各上下文长度取均值的 decode）。

多台（`cluster`）：默认量**全部节点**，再按卡型对每一项取**均值**（`summary_by_gpu.json`，另记每台的
`ms_per_layer` 与最快 / 最慢之比，看同型卡之间差多少）；`topo` 默认给每个节点写它这种卡型的均值
（`--per-node` 改用各台自己的）。

`cluster` 与 `topo` 只用标准库，控制机上按文件路径直接跑。

前段（单前段方案：一个前段装前 L₀ 层、全专家，所有流量从它分发）另有三个子命令，实现在
`front_bench.py`（详见那里的说明）::

    # 本机：c = 1、2、4、6 条同时在飞时前段每个 token 的服务 / 等待（均值、p95），
    # prefill 128 / 512 / 1024，固定开销（层数相减、统计开关、词嵌入与拷贝、选择器打分）
    python -m vllm.p2p.layer_bench front --node N13 --out /tmp/front_bench_N13.json
    # 控制机：每种卡一台（A30 / RTX6000 / T4）
    python3 vllm/p2p/layer_bench.py front-cluster --hosts task/hosts.txt --out-dir results/front_bench
    # 控制机：一次 continuous 里前段（和后段）忙的比例、每 token 时延里排队占多少
    python3 vllm/p2p/layer_bench.py front-occ --result results/<TAG>.json --steps results/steps_<TAG>/*.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence

__all__ = ["gpu_key", "fit_per_layer", "parse_lengths", "summarise", "aggregate",
           "topo_with_measurements", "main"]

ARCH = "Qwen3MoePartialForCausalLM"
DEFAULT_LAYERS = (2, 6)
DEFAULT_EXPERTS = (128, 64)
DEFAULT_BATCHES = (1, 2, 4, 8, 16)
DEFAULT_LENGTHS = "128:1024:128"           # prefill 长度与 decode 上下文：128, 256, …, 1024
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
       "-o", "StrictHostKeyChecking=accept-new"]


# --------------------------------------------------------------------------- #
# 纯函数（控制机上也能跑）
# --------------------------------------------------------------------------- #
def gpu_key(name: str) -> str:
    """「NVIDIA A30」「Quadro RTX 6000」「Tesla T4」→ A30 / RTX6000 / T4（与拓扑的 role、hosts 的注释同口径）。"""
    s = str(name or "").upper()
    for p in ("NVIDIA ", "TESLA ", "QUADRO ", "GEFORCE "):
        s = s.replace(p, "")
    return re.sub(r"[\s\-_]", "", s)


def parse_lengths(spec: str) -> list[int]:
    """「128:1024:128」→ [128, 256, …, 1024]；「128,512,1024」→ 原样。"""
    spec = str(spec).strip()
    if ":" in spec:
        parts = [int(x) for x in spec.split(":")]
        if len(parts) == 2:
            parts.append(parts[0])
        a, b, step = parts
        if a <= 0 or b < a or step <= 0:
            raise ValueError(f"长度 {spec!r} 要写成 起:止:步长（正整数，止 ≥ 起）")
        return list(range(a, b + 1, step))
    out = [int(x) for x in spec.split(",") if x.strip()]
    if not out or min(out) <= 0:
        raise ValueError(f"长度 {spec!r} 不对")
    return out


def _mean(xs):
    xs = [float(x) for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def fit_per_layer(points: Mapping[int, float]) -> tuple[float, float]:
    """{层数: 毫秒} → (每层毫秒, 截距)。最小二乘（两个点时就是两点斜率）。"""
    xs = sorted(points)
    if len(xs) < 2:
        raise ValueError("至少要两种层数才能把与层数无关的开销减掉")
    ys = [float(points[x]) for x in xs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope, my - slope * mx


MiB = 1024 ** 2


def _bytes(mod) -> int:
    return sum(p.numel() * p.element_size() for p in mod.parameters()) if mod is not None else 0


def _storage_bytes(tensors) -> int:
    """KV 张量（可能嵌套在 list 里、可能共享存储）的总字节数，按存储去重。"""
    seen, tot = set(), 0

    def walk(x):
        nonlocal tot
        if isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
            return
        if not hasattr(x, "untyped_storage"):
            return
        st_ = x.untyped_storage()
        key = (st_.data_ptr(), st_.nbytes())
        if key not in seen:
            seen.add(key)
            tot += st_.nbytes()
    walk(tensors)
    return tot


def mem_probe(worker) -> dict:
    """在 worker 进程里跑（`LLM.collective_rpc`）：逐层权重、层外权重、KV、PyTorch 与整卡显存。"""
    import torch

    mr = worker.model_runner
    model = mr.get_model() if hasattr(mr, "get_model") else mr.model
    inner = model.model
    layers = []
    for i in range(int(getattr(inner, "start_layer", 0)), int(getattr(inner, "end_layer", len(inner.layers)))):
        lay = inner.layers[i]
        mlp = getattr(lay, "mlp", None)
        experts = getattr(mlp, "experts", None)
        w13 = getattr(experts, "w13_weight", None)
        n_exp = int(w13.shape[0]) if w13 is not None else 0
        # 共享专家（GLM / Qwen3-Next）单独记：SharedFusedMoE 把它挂在 experts._shared_experts 下，
        # 不拆开的话会算进「路由专家」里，规划器按驻留专家数缩放时就多缩了
        shared = [m for m in (getattr(mlp, "shared_experts", None),
                              getattr(mlp, "shared_expert", None),
                              getattr(mlp, "shared_expert_gate", None)) if m is not None]
        sh_ids = {id(p) for m in shared for p in m.parameters()}
        tot, rt = _bytes(lay), _bytes(getattr(mlp, "gate", None))
        ex = (sum(p.numel() * p.element_size() for p in experts.parameters() if id(p) not in sh_ids)
              if experts is not None else 0)
        sh = sum(_bytes(m) for m in shared)
        layers.append({"idx": i, "bytes": tot, "experts_bytes": ex, "router_bytes": rt,
                       "shared_bytes": sh, "attn_norm_bytes": tot - ex - rt - sh, "n_experts": n_exp})
    params = _bytes(model)
    cc = getattr(worker, "cache_config", None) or getattr(mr, "cache_config", None)
    blocks = int(getattr(cc, "num_gpu_blocks", 0) or 0)
    bsz = int(getattr(cc, "block_size", 0) or 0)
    out = {"layers": layers, "param_bytes": params,
           "non_layer_param_bytes": params - sum(l["bytes"] for l in layers),
           "kv_bytes": _storage_bytes(getattr(mr, "kv_caches", [])), "kv_tokens": blocks * bsz,
           "kv_layers": len(layers)}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out.update(torch_allocated=torch.cuda.memory_allocated(), torch_reserved=torch.cuda.memory_reserved(),
                   torch_peak_allocated=torch.cuda.max_memory_allocated(),
                   device_total=total, device_free=free)
    return out


def summarise_memory(runs: Sequence[Mapping]) -> dict:
    """同一档专家数、不同层数的几次 → 每层 / 固定 的显存账（MiB）。runs[i]["mem"] = {"after_init",
    "after_run"}（`mem_probe` 的输出）。"""
    rs = [r for r in runs if (r.get("mem") or {}).get("after_init")]
    if not rs:
        return {}

    def med(xs):
        xs = [x for x in xs if x is not None]
        return round(st.median(xs), 3) if xs else None

    per = []
    for r in rs:
        m = r["mem"]["after_init"]
        ls = m["layers"]
        n = max(len(ls), 1)
        per.append({
            "L": int(r["layers"]),
            "w": sum(l["bytes"] for l in ls) / n / MiB,
            "attn": sum(l["attn_norm_bytes"] for l in ls) / n / MiB,
            "router": sum(l["router_bytes"] for l in ls) / n / MiB,
            "shared": sum(l.get("shared_bytes", 0) for l in ls) / n / MiB,
            "exp": sum(l["experts_bytes"] for l in ls) / n / MiB,
            "per_exp": (sum(l["experts_bytes"] for l in ls) / max(sum(l["n_experts"] for l in ls), 1) / MiB),
            "n_exp": sum(l["n_experts"] for l in ls) / n,
            "nonlayer": m["non_layer_param_bytes"] / MiB,
            "kv_tok_layer": (m["kv_bytes"] / (m["kv_tokens"] * m["kv_layers"])
                             if m.get("kv_tokens") and m.get("kv_layers") else None),
            "kv_tokens": m.get("kv_tokens"),
            "device_non_kv": ((m["device_total"] - m["device_free"] - m["kv_bytes"]) / MiB
                              if m.get("device_total") else None),
            "peak_act": (((r["mem"].get("after_run") or m).get("torch_peak_allocated", 0)
                          - m["param_bytes"] - m["kv_bytes"]) / MiB if m.get("device_total") else None),
            "device_total": m.get("device_total"),
        })
    out = {
        "experts_per_layer": med([p["n_exp"] for p in per]),
        "weight_mib_per_layer": med([p["w"] for p in per]),
        "attn_norm_mib_per_layer": med([p["attn"] for p in per]),
        "router_mib_per_layer": med([p["router"] for p in per]),
        "shared_experts_mib_per_layer": med([p["shared"] for p in per]),
        "experts_mib_per_layer": med([p["exp"] for p in per]),
        "mib_per_expert": med([p["per_exp"] for p in per]),
        "non_layer_weight_mib": med([p["nonlayer"] for p in per]),
        "kv_kib_per_token_per_layer": (round(med([p["kv_tok_layer"] for p in per]) / 1024, 4)
                                       if med([p["kv_tok_layer"] for p in per]) else None),
        "kv_tokens": {str(p["L"]): p["kv_tokens"] for p in per},
        "device_total_mib": med([p["device_total"] / MiB if p["device_total"] else None for p in per]),
    }
    for key, name in (("device_non_kv", "device_non_kv"), ("peak_act", "activation_peak")):
        pts = {p["L"]: p[key] for p in per if p[key] is not None}
        out[f"{name}_mib"] = {str(k): round(v, 1) for k, v in sorted(pts.items())}
        if len(pts) >= 2:
            sl, ic = fit_per_layer(pts)
            out[f"{name}_mib_per_layer"] = round(sl, 2)
            out[f"{name}_mib_fixed"] = round(ic, 1)
    return out


def summarise(raw: Mapping, *, ref_experts: int = 128, ref_batch: int = 1,
              ref_context: str | int = "mean") -> dict:
    """各子进程的原始耗时 → 每层毫秒。raw = {"runs": [{"layers", "experts", "decode": {C: {B: ms}},
    "prefill": {P: ms}, "mem": …}, …], 其余字段原样带上}。"""
    by_e: dict[int, list] = {}
    for r in raw["runs"]:
        by_e.setdefault(int(r["experts"]), []).append(r)
    decode, prefill, overhead, memory, pf_overhead = {}, {}, {}, {}, {}
    typed = any(r.get("layer_types") for r in raw["runs"])
    by_type: dict[str, dict] = {"decode": {}, "prefill": {}}
    mix = raw.get("type_mix") or {"linear_attention": 0.75, "full_attention": 0.25}
    for e, runs in sorted(by_e.items(), reverse=True):
        mem = summarise_memory(runs)
        if mem:
            memory[str(e)] = mem
        if typed:
            _summarise_typed(runs, str(e), mix, decode, prefill, overhead, pf_overhead, by_type)
            continue
        if len({int(r["layers"]) for r in runs}) < 2:
            continue
        cs = sorted({int(c) for r in runs for c in r["decode"]})
        decode[str(e)], overhead[str(e)] = {}, {}
        for c in cs:
            bs = sorted({int(b) for r in runs for b in (r["decode"].get(str(c)) or {})})
            for b in bs:
                pts = {int(r["layers"]): r["decode"][str(c)][str(b)] for r in runs
                       if str(b) in (r["decode"].get(str(c)) or {})}
                if len(pts) >= 2:
                    sl, ic = fit_per_layer(pts)
                    decode[str(e)].setdefault(str(c), {})[str(b)] = round(sl, 4)
                    overhead[str(e)].setdefault(str(c), {})[str(b)] = round(ic, 3)
        ps = sorted({int(p) for r in runs for p in r["prefill"]})
        prefill[str(e)], pf_overhead[str(e)] = {}, {}
        for p in ps:
            pts = {int(r["layers"]): r["prefill"][str(p)] for r in runs if str(p) in r["prefill"]}
            if len(pts) >= 2:
                sl, ic = fit_per_layer(pts)
                prefill[str(e)][str(p)] = round(sl, 4)
                # 截距 = 层数外推到 0 时一次 prefill 请求的耗时：词嵌入 / lm_head / 采样 / 调度与请求进出
                # 引擎的固定开销（与层数无关）。decode 早就记了它（decode_overhead_ms），prefill 以前丢掉了
                pf_overhead[str(e)][str(p)] = round(ic, 3)
    ref = ref_ms(decode, ref_experts=ref_experts, ref_batch=ref_batch, ref_context=ref_context)
    out = {k: v for k, v in raw.items() if k != "runs"}
    if typed:
        # 每种层各自的表（numsim 按每级里两种层的实际个数用）；decode / prefill 是按整模型配比的「每层平均」
        out["decode_by_type"] = by_type["decode"]
        out["prefill_by_type"] = by_type["prefill"]
    out.update(decode=decode, prefill=prefill, decode_overhead_ms=overhead, prefill_overhead_ms=pf_overhead,
               memory=memory,
               runs=raw["runs"],
               summary={"ms_per_layer": ref, "ref_experts": ref_experts, "ref_batch": ref_batch,
                        "ref_context": ref_context,
                        "definition": "decode 一步、每层、毫秒（ref_batch 条请求同时 decode 时每条请求每层"
                                      "等的时间；ref_context = mean 时对各上下文长度取均值）"})
    return out


def _summarise_typed(runs: Sequence[Mapping], e: str, mix: Mapping[str, float], decode: dict, prefill: dict,
                     overhead: dict, pf_overhead: dict, by_type: dict) -> None:
    """混合注意力：每个 (上下文, batch) 用三次引擎的耗时拟合 T = 截距 + 线性层数·a + 全注意力层数·f。"""
    lin, full = TYPED_BASE
    cnt = [(sum(t == lin for t in r["layer_types"]), sum(t == full for t in r["layer_types"]), r)
           for r in runs if r.get("layer_types")]
    if len({(nl, nf) for nl, nf, _ in cnt}) < 3:
        return
    wl, wf = float(mix.get(lin, 0.75)), float(mix.get(full, 0.25))
    s = (wl + wf) or 1.0
    wl, wf = wl / s, wf / s
    dl = by_type["decode"].setdefault(lin, {}).setdefault(e, {})
    df = by_type["decode"].setdefault(full, {}).setdefault(e, {})
    decode[e], overhead[e] = {}, {}
    cs = sorted({int(c) for _, _, r in cnt for c in r["decode"]})
    for c in cs:
        bs = sorted({int(b) for _, _, r in cnt for b in (r["decode"].get(str(c)) or {})})
        for b in bs:
            pts = [(nl, nf, r["decode"][str(c)][str(b)]) for nl, nf, r in cnt
                   if str(b) in (r["decode"].get(str(c)) or {})]
            fit = fit_typed(pts) if len(pts) >= 3 else None
            if fit is None:
                continue
            a_, f_, o_ = fit
            dl.setdefault(str(c), {})[str(b)] = round(a_, 4)
            df.setdefault(str(c), {})[str(b)] = round(f_, 4)
            decode[e].setdefault(str(c), {})[str(b)] = round(wl * a_ + wf * f_, 4)
            overhead[e].setdefault(str(c), {})[str(b)] = round(o_, 3)
    pl = by_type["prefill"].setdefault(lin, {}).setdefault(e, {})
    pf = by_type["prefill"].setdefault(full, {}).setdefault(e, {})
    prefill[e], pf_overhead[e] = {}, {}
    for p in sorted({int(p) for _, _, r in cnt for p in r["prefill"]}):
        pts = [(nl, nf, r["prefill"][str(p)]) for nl, nf, r in cnt if str(p) in r["prefill"]]
        fit = fit_typed(pts) if len(pts) >= 3 else None
        if fit is None:
            continue
        a_, f_, o_ = fit
        pl[str(p)], pf[str(p)] = round(a_, 4), round(f_, 4)
        prefill[e][str(p)] = round(wl * a_ + wf * f_, 4)
        pf_overhead[e][str(p)] = round(o_, 3)


def ref_ms(decode: Mapping, *, ref_experts: int = 128, ref_batch: int = 1,
           ref_context: str | int = "mean") -> float | None:
    """decode[E][C][B] → 给规划器的一个数。ref_context="mean"：各上下文长度取均值。"""
    by_c = decode.get(str(ref_experts)) or {}
    if str(ref_context) == "mean":
        v = _mean([d.get(str(ref_batch)) for d in by_c.values()])
    else:
        v = (by_c.get(str(ref_context)) or {}).get(str(ref_batch))
    return None if v is None else round(v, 4)


def _nested_mean(objs: Sequence) -> object:
    """若干个同构的嵌套 dict（叶子是数）→ 逐叶子取均值；有的台缺某个叶子时按有的算。"""
    vals = [o for o in objs if o is not None]
    if not vals:
        return None
    if all(isinstance(v, Mapping) for v in vals):
        keys = []
        for v in vals:
            keys += [k for k in v if k not in keys]
        return {k: _nested_mean([v.get(k) for v in vals]) for k in keys}
    nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if nums:
        m = sum(nums) / len(nums)
        return round(m, 4)
    return vals[0]


def aggregate(results: Sequence[Mapping], *, ref_experts: int | None = None, ref_batch: int | None = None,
              ref_context: str | int | None = None) -> dict:
    """多台的结果 → 按卡型取均值：{卡型: {n, nodes, decode, prefill, memory, ms_per_layer, …}}。"""
    by: dict[str, list] = {}
    for r in results:
        by.setdefault(gpu_key(r.get("gpu", "")), []).append(r)
    out = {}
    for g, rs in sorted(by.items()):
        sm = rs[0].get("summary") or {}
        re_ = ref_experts if ref_experts is not None else int(sm.get("ref_experts") or 128)
        rb = ref_batch if ref_batch is not None else int(sm.get("ref_batch") or 1)
        rc = ref_context if ref_context is not None else (sm.get("ref_context") or "mean")
        per = {str(r.get("node") or r.get("host")): ref_ms(r.get("decode") or {}, ref_experts=re_,
                                                          ref_batch=rb, ref_context=rc) for r in rs}
        vals = [v for v in per.values() if v is not None]
        out[g] = {
            "gpu": rs[0].get("gpu"), "n": len(rs), "nodes": sorted(per),
            "ms_per_layer": round(sum(vals) / len(vals), 4) if vals else None,
            "ms_per_layer_nodes": per,
            "slowest_over_fastest": round(max(vals) / min(vals), 3) if vals and min(vals) > 0 else None,
            "ref_experts": re_, "ref_batch": rb, "ref_context": rc,
            "decode": _nested_mean([r.get("decode") for r in rs]),
            "prefill": _nested_mean([r.get("prefill") for r in rs]),
            "decode_overhead_ms": _nested_mean([r.get("decode_overhead_ms") for r in rs]),
            "prefill_overhead_ms": _nested_mean([r.get("prefill_overhead_ms") for r in rs]),
            "memory": _nested_mean([r.get("memory") for r in rs]),
        }
        if any(r.get("decode_by_type") for r in rs):
            out[g]["decode_by_type"] = _nested_mean([r.get("decode_by_type") for r in rs])
            out[g]["prefill_by_type"] = _nested_mean([r.get("prefill_by_type") for r in rs])
            out[g]["type_mix"] = rs[0].get("type_mix")
    return out


def topo_with_measurements(topo: Mapping, results: Sequence[Mapping], *, ref_batch: int | None = None,
                           ref_experts: int | None = None, ref_context: str | int | None = None,
                           per_node: bool = False, allow_missing: bool = False
                           ) -> tuple[dict, list[str]]:
    """拓扑 JSON + 若干台的实测结果 → 新拓扑（每个节点加 `ms_per_layer`，`compute_capacity` 按实测
    重算成同比例，原值留在 `compute_capacity_orig`）。返回 (新拓扑, 说明行)。

    默认每个节点用它这种卡型（拓扑的 role）所有已测节点的**均值**；`per_node` 时量过的节点用自己的、
    没量过的用卡型均值。某卡型一台都没量时报错（`allow_missing` 时按原 compute_capacity 相对最近的
    已测节点换算，并在说明里标出来）。"""
    agg = aggregate(results, ref_experts=ref_experts, ref_batch=ref_batch, ref_context=ref_context)
    bad = [f"{g}（{a['nodes']}）" for g, a in agg.items() if a["ms_per_layer"] is None]
    if bad:
        any_a = next(iter(agg.values()))
        raise ValueError(f"{bad} 的结果里没有 E={any_a['ref_experts']}、B={any_a['ref_batch']} 的 decode")
    by_node = {}
    for res in results:
        if res.get("node"):
            g = gpu_key(res.get("gpu", ""))
            by_node[str(res["node"])] = (agg[g]["ms_per_layer_nodes"].get(str(res["node"])), res)
    gpu_ms = {g: a["ms_per_layer"] for g, a in agg.items()}
    any_a = next(iter(agg.values())) if agg else {}
    rb_used, re_used, rc_used = any_a.get("ref_batch"), any_a.get("ref_experts"), any_a.get("ref_context")

    out = json.loads(json.dumps(topo))
    notes, missing = [], []
    nodes = out["nodes"]
    for n in nodes:
        g = gpu_key(n.get("role", ""))
        if per_node and n["id"] in by_node and by_node[n["id"]][0] is not None:
            ms, src = by_node[n["id"]][0], f"本机实测（{by_node[n['id']][1].get('gpu')}）"
        elif g in gpu_ms:
            ms, src = gpu_ms[g], f"{g} 均值（{agg[g]['n']} 台实测）"
        else:
            missing.append(n)
            continue
        n["ms_per_layer"] = round(ms, 4)
        n["ms_per_layer_src"] = src
    if missing:
        if not allow_missing:
            raise ValueError(f"{[n['id'] for n in missing]}（卡型 {sorted({n.get('role') for n in missing})}）"
                             "没有实测 —— 每种卡型至少量一台，或给 --allow-missing 按原算力比例换算")
        done = [n for n in nodes if "ms_per_layer" in n]
        if not done:
            raise ValueError("一台实测都没有对上拓扑里的节点（看 role 与 GPU 名）")
        for n in missing:
            # 拿算力最接近的已测节点做基准，按原 compute_capacity 反比换算
            base = min(done, key=lambda d: abs(float(d["compute_capacity"]) - float(n["compute_capacity"])))
            n["ms_per_layer"] = round(base["ms_per_layer"] * float(base["compute_capacity"])
                                      / float(n["compute_capacity"]), 4)
            n["ms_per_layer_src"] = f"未实测：按原算力比例由 {base['id']} 换算"
            notes.append(f"⚠ {n['id']}（{n.get('role')}）没有实测，按原算力比例由 {base['id']} 换算")
    top = max(float(n["compute_capacity"]) for n in nodes)
    fastest = min(n["ms_per_layer"] for n in nodes)
    for n in nodes:
        n.setdefault("compute_capacity_orig", n["compute_capacity"])
        # 旧版规划器只认 compute_capacity：按实测改成同比例，它算出来的相对快慢也对
        n["compute_capacity"] = round(top * fastest / n["ms_per_layer"], 1)
    out["ms_per_layer_meta"] = {
        "source": "vllm/p2p/layer_bench.py", "ref_batch": rb_used, "ref_experts": re_used,
        "ref_context": rc_used, "per_node": bool(per_node),
        "unit": "ms / 层 / token（decode）", "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpus": {g: round(v, 4) for g, v in sorted(gpu_ms.items())},
        "gpus_n": {g: a["n"] for g, a in sorted(agg.items())},
        # 规划器的显存账（ModelSpec 每层权重 / KV、A2b 的引擎开销）可以拿这个对：每层精确值 + 固定开销
        "memory_mib": {g: a["memory"] for g, a in sorted(agg.items())}}
    return out, notes


# --------------------------------------------------------------------------- #
# run：在本机 GPU 上量
# --------------------------------------------------------------------------- #
def _prepare_model_dir(src: Path, dst: Path) -> Path:
    """只拷 config 类文件：dummy 权重不读 safetensors，引擎也就不会去扫几十 GB 的目录。"""
    dst.mkdir(parents=True, exist_ok=True)
    if not (src / "config.json").is_file():
        raise SystemExit(f"{src} 下没有 config.json")
    for name in ("config.json", "generation_config.json"):
        if (src / name).is_file():
            (dst / name).write_bytes((src / name).read_bytes())
    return dst


def _overrides(n_layers: int, n_experts: int, total_experts: int | None = None,
               cfg: Mapping | None = None, layer_types: Sequence[str] | None = None,
               vocab_size: int | None = None) -> dict:
    """引擎的 hf_overrides：按模型族的部分专家架构、只建 ``n_layers`` 层、每层驻留前 ``n_experts`` 个。

    GLM-4.7-Flash 的第 0 层是稠密层：量的是 **MoE 层**，所以把 ``first_k_dense_replace`` 改成 0
    （随机权重，层的形状只看 config）—— 否则 2 层与 6 层里各有一层稠密，相减虽然抵掉了，但 2 层那次
    只有 1 个 MoE 层，B=1 的小数更容易被噪声盖住。"""
    from vllm.p2p import models
    fam = models.family_of(cfg) if cfg is not None else models.DEFAULT_FAMILY
    total = int(total_experts if total_experts is not None else models.n_experts_of(cfg))
    ov = {"architectures": [fam.arch], "num_hidden_layers": int(n_layers), "p2p_channel": "layer-bench"}
    if fam.name == "glm4_moe_lite":
        ov["first_k_dense_replace"] = 0
        ov["num_nextn_predict_layers"] = 0
    if layer_types is not None:                     # 混合注意力：逐层指定线性 / 全注意力
        ov["num_hidden_layers"] = len(layer_types)
        ov["layer_types"] = list(layer_types)
        n_layers = len(layer_types)
    if vocab_size:                                   # 词表只影响 embed / lm_head（与层数无关，相减时抵掉）
        ov["vocab_size"] = int(vocab_size)
    if n_experts < total:
        ov["p2p_layer_experts"] = {str(l): list(range(n_experts)) for l in range(n_layers)}
    return ov


# --------------------------------------------------------------------------- #
# 混合注意力（Qwen3-Next）：线性注意力层与全注意力层分开量
# --------------------------------------------------------------------------- #
TYPED_BASE = ("linear_attention", "full_attention")


def typed_design(extra: int) -> list[tuple[str, list[str]]]:
    """三次引擎：基础 = [线性, 全]；再各多 ``extra`` 层线性 / 全注意力。每次都两种层都有（混合模型的
    状态与 KV 两套分配器都在），三次的差就分出「一层线性注意力」与「一层全注意力」各多少毫秒。"""
    lin, full = TYPED_BASE
    return [("base", [lin, full]), ("lin", [lin, full] + [lin] * extra), ("full", [lin, full] + [full] * extra)]


def type_mix(cfg: Mapping) -> dict[str, float]:
    """整个模型里两种层各占多少（合并成「每层平均」时的权重；Qwen3-Next 是 3:1）。"""
    from vllm.p2p import models
    lt = models.layer_types(cfg) or []
    n = len(lt) or 1
    return {t: round(sum(x == t for x in lt) / n, 4) for t in TYPED_BASE}


def layer_bytes_estimate(cfg: Mapping, experts: int, dtype_bytes: int = 2) -> int:
    """一层大约多少字节（按 config 估：路由专家 + 共享专家 + 路由 + 注意力 ≈ 4·h²）。只用来挑层数。"""
    h = int(cfg["hidden_size"])
    mi = int(cfg.get("moe_intermediate_size") or cfg.get("intermediate_size") or 0)
    si = int(cfg.get("shared_expert_intermediate_size") or 0)
    from vllm.p2p import models
    tot = models.n_experts_of(cfg)
    return dtype_bytes * (experts * 3 * h * mi + 3 * h * si + h * tot + 4 * h * h)


def pick_type_extra(cfg: Mapping, experts: int, mem_total_mb: float, gpu_mem: float, vocab: int,
                    headroom_gib: float = 2.5, max_extra: int = 3) -> int:
    """在显存里放得下的前提下，多出来的层数尽量多（差越大噪声越小）；放不下 1 层就返回 0。"""
    avail = mem_total_mb * MiB * gpu_mem - headroom_gib * 1024 ** 3 - 2 * 2 * vocab * int(cfg["hidden_size"])
    lb = layer_bytes_estimate(cfg, experts)
    for k in range(max_extra, 0, -1):
        if (len(TYPED_BASE) + k) * lb <= avail:
            return k
    return 0


def _solve(A: list[list[float]], b: list[float]) -> list[float] | None:
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit_typed(points: Sequence[tuple[int, int, float]]) -> tuple[float, float, float] | None:
    """[(线性层数, 全注意力层数, 毫秒)] → (每层线性, 每层全注意力, 截距)。最小二乘。"""
    X = [[1.0, float(nl), float(nf)] for nl, nf, _ in points]
    y = [float(t) for *_, t in points]
    A = [[sum(r[i] * r[j] for r in X) for j in range(3)] for i in range(3)]
    b = [sum(r[i] * t for r, t in zip(X, y)) for i in range(3)]
    sol = _solve(A, b)
    if sol is None:
        return None
    o, a, f = sol
    return a, f, o


def family_defaults(cfg: Mapping) -> tuple[list[int], str]:
    """按 config 的模型族给默认：专家档 [全装, 一半]、注意力后端。"""
    from vllm.p2p import models
    fam = models.family_of(cfg)
    E = models.n_experts_of(cfg)
    return [E, E // 2], fam.attention_backend


def _time_generate(llm, prompts, sp) -> float:
    t0 = time.perf_counter()
    llm.generate(prompts, sp, use_tqdm=False)
    return (time.perf_counter() - t0) * 1e3


def measure(llm, *, batches: Sequence[int], contexts: Sequence[int], decode_steps: int,
            prefill_lens: Sequence[int], repeats: int, vocab: int, seed: int = 0,
            log: Callable[[str], None] = lambda s: None) -> dict:
    """一个已经起好的引擎上：{decode: {C: {B: 一步 decode 毫秒}}, prefill: {P: 毫秒}}。"""
    import random

    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    rng = random.Random(seed)

    def prompts(n, length):
        return [TokensPrompt(prompt_token_ids=[rng.randrange(100, vocab - 100) for _ in range(length)])
                for _ in range(n)]

    def sp(n_out):
        return SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True, detokenize=False)

    out = {"decode": {}, "prefill": {}}
    for c in contexts:
        row = out["decode"][str(c)] = {}
        for b in batches:
            _time_generate(llm, prompts(b, c), sp(1 + min(decode_steps, 8)))   # 预热这个形状
            ds = []
            for _ in range(repeats):
                t1 = _time_generate(llm, prompts(b, c), sp(1))
                tk = _time_generate(llm, prompts(b, c), sp(1 + decode_steps))
                ds.append((tk - t1) / decode_steps)
            row[str(b)] = round(st.median(ds), 4)
        log(f"    decode C={c:<5} " + "  ".join(f"B={b}:{v:.3f}" for b, v in row.items()) + " ms/步")
    for p in prefill_lens:
        _time_generate(llm, prompts(1, p), sp(1))
        ps = [_time_generate(llm, prompts(1, p), sp(1)) for _ in range(repeats)]
        out["prefill"][str(p)] = round(st.median(ps), 4)
        log(f"    prefill P={p:<5} {out['prefill'][str(p)]:.2f} ms")
    return out


def _worker(argv: Sequence[str]) -> int:
    """子进程：起一个 L 层、每层 E 个专家的引擎，量完写 JSON。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--experts", type=int, required=True)
    ap.add_argument("--batches", required=True)
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--decode-steps", type=int, required=True)
    ap.add_argument("--repeats", type=int, required=True)
    ap.add_argument("--gpu-mem", type=float, required=True)
    ap.add_argument("--dtype", default="half")
    ap.add_argument("--attention-backend", default="TRITON_ATTN", help="auto = vLLM 自选")
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--layer-types", default=None, help="逗号分隔的每层类型（混合注意力模型）")
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    # collective_rpc 要把 mem_probe 这个函数发给 worker（按模块路径引用，worker 里同样 import 得到）
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    from vllm import LLM

    cfg = json.loads((Path(a.model_dir) / "config.json").read_text(encoding="utf-8"))
    lts = [x for x in a.layer_types.split(",") if x] if a.layer_types else None
    if lts:
        a.layers = len(lts)
    batches = [int(x) for x in a.batches.split(",") if x]
    prefill = [int(x) for x in a.prefill.split(",") if x]
    contexts = [int(x) for x in a.contexts.split(",") if x]
    mml = max([max(contexts) + a.decode_steps + 8, *(p + 8 for p in prefill)])
    kw = dict(model=a.model_dir, dtype=a.dtype, load_format="dummy", skip_tokenizer_init=True,
              hf_overrides=_overrides(a.layers, a.experts, cfg=cfg, layer_types=lts, vocab_size=a.vocab_size),
              max_model_len=mml, max_num_seqs=max(batches), gpu_memory_utilization=a.gpu_mem,
              # B 条的 prefill 一步做完，不和 decode 混在同一步里（显存账里的峰值也就按这个算）
              max_num_batched_tokens=max(mml, max(batches) * max(contexts)),
              enable_prefix_caching=False, enforce_eager=a.eager, seed=0,
              # 与分段引擎相同（stage_agent 关了异步调度）；也让一步 = CPU + GPU 串行，
              # 层数相减才能干净地只剩 GPU 上那几层
              async_scheduling=False)
    if a.attention_backend and a.attention_backend != "auto":
        kw["attention_backend"] = a.attention_backend
    t0 = time.perf_counter()
    llm = LLM(**kw)
    tag = "".join("F" if t == "full_attention" else "L" for t in lts) if lts else f"L={a.layers}"
    print(f"  [{tag} E={a.experts}] 引擎起好 {time.perf_counter() - t0:.0f}s", flush=True)

    def probe():
        try:
            return llm.collective_rpc(mem_probe)[0]
        except Exception as e:                               # noqa: BLE001 — 显存账查不到不影响计时
            print(f"    （显存查询失败：{type(e).__name__}: {e}）", flush=True)
            return None
    m0 = probe()
    if m0:
        w = sum(l["bytes"] for l in m0["layers"]) / max(len(m0["layers"]), 1) / MiB
        print(f"    显存：每层权重 {w:.1f} MiB，层外权重 {m0['non_layer_param_bytes'] / MiB:.0f} MiB，"
              f"KV {m0['kv_bytes'] / MiB:.0f} MiB（{m0['kv_tokens']} token）", flush=True)
    res = measure(llm, batches=batches, contexts=contexts, decode_steps=a.decode_steps,
                  prefill_lens=prefill, repeats=a.repeats, vocab=int(a.vocab_size or cfg["vocab_size"]),
                  log=lambda s: print(s, flush=True))
    res.update(layers=a.layers, experts=a.experts, mem={"after_init": m0, "after_run": probe()})
    if lts:
        res["layer_types"] = lts
    Path(a.out).write_text(json.dumps(res), encoding="utf-8")
    return 0


def _gpu_info() -> dict:
    try:
        q = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=name,memory.total,memory.used,"
                            "driver_version,clocks.max.sm", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        name, tot, used, drv, clk = [x.strip() for x in q.stdout.strip().split(",")[:5]]
        return {"gpu": name, "mem_total_mb": float(tot), "mem_used_mb": float(used),
                "driver": drv, "sm_clock_max_mhz": clk}
    except Exception as e:                                   # noqa: BLE001
        return {"gpu": "?", "error": f"nvidia-smi: {e}"}


def cmd_run(a) -> int:
    info = _gpu_info()
    if info.get("mem_used_mb", 0) > a.max_used_mb and not a.force:
        print(f"✗ 卡上已经占着 {info['mem_used_mb']:.0f} MiB（> {a.max_used_mb}）—— 别的引擎在跑，"
              "量出来的数不准。先停掉（launch.py … stop all），或 --force", file=sys.stderr)
        return 3
    layers = [int(x) for x in a.layers.split(",")]
    prefill = parse_lengths(a.prefill or a.lengths)
    contexts = parse_lengths(a.contexts or a.lengths)
    cfg = json.loads((Path(a.model_dir) / "config.json").read_text(encoding="utf-8"))
    from vllm.p2p import models
    total_e = models.n_experts_of(cfg)
    def_experts, def_backend = family_defaults(cfg)
    experts = [int(x) for x in a.experts.split(",")] if a.experts else def_experts
    a.attention_backend = a.attention_backend or def_backend
    if a.ref_experts is None:
        a.ref_experts = total_e
    if any(e > total_e or e < models.top_k_of(cfg) for e in experts):
        raise SystemExit(f"--experts 要在 [{cfg['num_experts_per_tok']}, {total_e}] 之间")
    node = a.node or os.environ.get("P2P_NODE") or os.uname().nodename
    # 层的设计：普通 = 同样的层起 2 / 6 层相减；混合注意力（Qwen3-Next）= 线性 / 全注意力分开量
    lts_model = models.layer_types(cfg)
    design = a.layer_design
    if design == "auto":
        design = "typed" if lts_model and len(set(lts_model)) > 1 else "count"
    vocab = a.vocab_size
    if design == "typed":
        if vocab is None and int(cfg["vocab_size"]) > 32768:
            vocab = 32768                       # 省 embed + lm_head 的显存（与层数无关，相减时抵掉）
        k = a.type_extra or pick_type_extra(cfg, max(experts), float(info.get("mem_total_mb") or 24000),
                                            a.gpu_mem, vocab or int(cfg["vocab_size"]))
        if k <= 0:
            raise SystemExit(f"✗ 这张卡放不下 {len(TYPED_BASE) + 1} 层 × {max(experts)} 个专家："
                             "--experts 少给一些，或 --gpu-mem 调高")
        design_runs = typed_design(k)
        mix = type_mix(cfg)
        plan_desc = f"线性 / 全注意力分开量（基础 [线性, 全] + 各多 {k} 层；整模型配比 {mix}）"
    else:
        design_runs = [(f"L{l}", None) for l in layers]
        mix = None
        plan_desc = f"层数 {layers}"
    print(f"[layer_bench] {node}：{info.get('gpu')}，{plan_desc} × 专家 {experts}，batch {a.batches}，"
          f"decode 上下文 {contexts}，prefill {prefill}，{'eager' if a.eager else 'CUDA Graph'}"
          + (f"，词表改成 {vocab}" if vocab else ""), flush=True)
    env = dict(os.environ)
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    for k, v in models.family_env(models.family_of(cfg).name).items():   # 与部署时同一套内核设置
        env.setdefault(k, v)
    runs = []
    with tempfile.TemporaryDirectory(prefix="layer_bench_") as td:
        mdir = _prepare_model_dir(Path(a.model_dir), Path(td) / "model")
        for e in experts:
            for tag, lts in design_runs:
                l = len(lts) if lts else int(tag[1:])
                out = Path(td) / f"{tag}_E{e}.json"
                cmd = [sys.executable, "-m", "vllm.p2p.layer_bench", "_worker", "--model-dir", str(mdir),
                       "--layers", str(l), "--experts", str(e), "--batches", a.batches,
                       "--prefill", ",".join(map(str, prefill)),
                       "--contexts", ",".join(map(str, contexts)),
                       "--decode-steps", str(a.decode_steps), "--repeats", str(a.repeats),
                       "--gpu-mem", str(a.gpu_mem), "--dtype", a.dtype,
                       "--attention-backend", a.attention_backend, "--out", str(out)]
                if a.eager:
                    cmd.append("--eager")
                if lts:
                    cmd += ["--layer-types", ",".join(lts)]
                if vocab:
                    cmd += ["--vocab-size", str(vocab)]
                print(f"  → {tag}（{l} 层）E={e} …", flush=True)
                p = subprocess.run(cmd, env=env, stdout=None if a.verbose else subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
                if p.returncode != 0 or not out.is_file():
                    tail = "\n".join((p.stdout or "").splitlines()[-30:])
                    print(f"✗ {tag}（{l} 层）E={e} 失败（退出码 {p.returncode}）：\n{tail}", file=sys.stderr)
                    return 2
                if not a.verbose:
                    for ln in (p.stdout or "").splitlines():
                        if ln.startswith("  [") or ln.startswith("    "):   # 进度、计时、显存行
                            print(ln, flush=True)
                runs.append(json.loads(out.read_text(encoding="utf-8")))
    try:
        import vllm
        ver = getattr(vllm, "__version__", "?")
    except Exception:                                        # noqa: BLE001
        ver = "?"
    raw = {"node": node, "host": os.uname().nodename, **info, "vllm": ver, "dtype": a.dtype,
           "attention": a.attention_backend, "cuda_graph": not a.eager, "contexts": contexts,
           "prefill_lengths": prefill,
           "decode_steps": a.decode_steps, "repeats": a.repeats, "model": cfg.get("architectures"),
           "model_dir": str(a.model_dir), "layers_measured": layers if design == "count" else None,
           "layer_design": design, "type_mix": mix, "vocab_override": vocab, "runs": runs}
    res = summarise(raw, ref_experts=a.ref_experts, ref_batch=a.ref_batch, ref_context=a.ref_context)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print_table(res)
    print(f"已写 {a.out}")
    return 0


def print_table(res: Mapping, title: str | None = None) -> None:
    print(f"\n{title or (str(res.get('node')) + '  ' + str(res.get('gpu')))}  （每层毫秒）")
    for e, by_c in (res.get("decode") or {}).items():
        bs = sorted({int(b) for d in by_c.values() for b in d})
        print(f"  E={e:<4} decode  上下文\\batch " + "".join(f"{'B=' + str(b):>9}" for b in bs))
        for c, d in by_c.items():
            print(f"  {'':<7}         {c:>8} " + "".join(
                f"{d[str(b)]:>9.3f}" if str(b) in d else f"{'—':>9}" for b in bs))
        pf = (res.get("prefill") or {}).get(e) or {}
        if pf:
            print(f"  E={e:<4} prefill " + "  ".join(f"P={p}:{v:.2f}" for p, v in pf.items()))
    for t, by_e in (res.get("decode_by_type") or {}).items():
        name = "线性注意力" if t == "linear_attention" else "全注意力"
        for e, by_c in by_e.items():
            row = "  ".join(f"C={c}:{(d.get('1') if d.get('1') is not None else float('nan')):.3f}"
                            for c, d in by_c.items())
            pf = ((res.get("prefill_by_type") or {}).get(t) or {}).get(e) or {}
            print(f"  E={e:<4} {name:<6} decode B=1 {row}")
            if pf:
                print(f"  {'':<7}{name:<6} prefill " + "  ".join(f"P={p}:{v:.2f}" for p, v in pf.items()))
    for e, m in (res.get("memory") or {}).items():
        def g(k, fmt="{:.1f}"):
            v = m.get(k)
            return "—" if v is None else fmt.format(v)
        print(f"  E={e:<4} 显存/层  权重 {g('weight_mib_per_layer')} MiB"
              f"（注意力+norm {g('attn_norm_mib_per_layer')}、路由 {g('router_mib_per_layer', '{:.2f}')}、"
              f"专家 {g('experts_mib_per_layer')} = {g('experts_per_layer', '{:.0f}')} × "
              f"{g('mib_per_expert', '{:.2f}')}）  KV {g('kv_kib_per_token_per_layer', '{:.2f}')} KiB/token")
        print(f"  E={e:<4} 显存/固定 层外权重 {g('non_layer_weight_mib', '{:.0f}')} MiB  "
              f"运行时峰值 每层 {g('activation_peak_mib_per_layer')} + 固定 {g('activation_peak_mib_fixed', '{:.0f}')} MiB  "
              f"整卡非 KV 每层 {g('device_non_kv_mib_per_layer')} + 固定 {g('device_non_kv_mib_fixed', '{:.0f}')} MiB"
              f"  （KV 可放 {m.get('kv_tokens')} token）")
    sm = res.get("summary") or res
    if sm.get("ms_per_layer") is not None:
        rc = sm.get("ref_context")
        print(f"  → 规划器用的 ms_per_layer = {sm.get('ms_per_layer')}（E={sm.get('ref_experts')}、"
              f"B={sm.get('ref_batch')}、{'各上下文均值' if str(rc) == 'mean' else f'上下文 {rc}'} 的 decode）")


# --------------------------------------------------------------------------- #
# cluster：每种卡型挑一台（或指定节点），ssh 过去跑 run
# --------------------------------------------------------------------------- #
def parse_hosts(path: str | Path) -> dict[str, tuple[str, str]]:
    """task/hosts.txt：`节点id  地址[:端口]  … # 卡型 …` → {节点: (地址, 卡型)}。"""
    out = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        body, _, comment = raw.partition("#")
        parts = body.split()
        if len(parts) < 2:
            continue
        host = parts[1].rsplit(":", 1)[0] if parts[1].count(":") == 1 else parts[1]
        out[parts[0]] = (host, comment.split()[0] if comment.split() else "")
    return out


def pick_nodes(hosts: Mapping[str, tuple[str, str]], want: str | None) -> list[str]:
    """`want`：None / "all" = 全部；"one-per-gpu" = 每种卡型第一台；否则逗号分隔的节点名。"""
    if want in (None, "all"):
        return sorted(hosts)
    if want != "one-per-gpu":
        names = [x.strip() for x in want.split(",") if x.strip()]
        bad = [x for x in names if x not in hosts]
        if bad:
            raise SystemExit(f"hosts 里没有 {bad}")
        return names
    seen, out = set(), []
    for n in sorted(hosts):
        g = gpu_key(hosts[n][1]) or n
        if g not in seen:
            seen.add(g)
            out.append(n)
    return out


def remote_command(node: str, a) -> str:
    args = ["run", "--model-dir", a.model_dir, "--node", node, "--out", f"/tmp/layer_bench_{node}.json",
            "--layers", a.layers, "--batches", a.batches,
            "--lengths", a.lengths, "--decode-steps", str(a.decode_steps),
            "--repeats", str(a.repeats), "--gpu-mem", str(a.gpu_mem), "--ref-batch", str(a.ref_batch),
            "--ref-context", str(a.ref_context)]
    # 专家档、参考专家数、注意力后端不给就由节点按 config 的模型族定
    if a.experts:
        args += ["--experts", a.experts]
    if a.ref_experts is not None:
        args += ["--ref-experts", str(a.ref_experts)]
    if a.prefill:
        args += ["--prefill", a.prefill]
    if a.contexts:
        args += ["--contexts", a.contexts]
    if a.eager:
        args.append("--eager")
    if a.force:
        args.append("--force")
    if getattr(a, "layer_design", "auto") != "auto":
        args += ["--layer-design", a.layer_design]
    if getattr(a, "type_extra", 0):
        args += ["--type-extra", str(a.type_extra)]
    if getattr(a, "vocab_size", None):
        args += ["--vocab-size", str(a.vocab_size)]
    return (f"cd {shlex.quote(a.repo)} && {shlex.quote(a.python)} -m vllm.p2p.layer_bench "
            + " ".join(shlex.quote(x) for x in args))


def cmd_cluster(a) -> int:
    hosts = parse_hosts(a.hosts)
    nodes = pick_nodes(hosts, a.nodes)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[layer_bench cluster] {len(nodes)} 台：" +
          "，".join(f"{n}（{hosts[n][1] or '?'}）" for n in nodes), flush=True)
    ok: dict[str, bool] = {}
    lock = threading.Lock()

    def one(n):
        host = hosts[n][0]
        cmd = remote_command(n, a)
        t0 = time.perf_counter()
        try:
            p = subprocess.run([*SSH, f"{a.user}@{host}", cmd], capture_output=True, text=True,
                               timeout=a.timeout)
        except subprocess.TimeoutExpired:
            with lock:
                print(f"✗ {n}：{a.timeout:.0f}s 没跑完", flush=True)
                ok[n] = False
            return
        log = (out_dir / f"{n}.log")
        log.write_text(p.stdout + p.stderr, encoding="utf-8")
        got = subprocess.run([*SSH, f"{a.user}@{host}", f"cat /tmp/layer_bench_{n}.json"],
                             capture_output=True, text=True, timeout=60)
        with lock:
            if p.returncode != 0 or got.returncode != 0:
                tail = "\n    ".join((p.stdout + p.stderr).strip().splitlines()[-8:])
                print(f"✗ {n}（{hosts[n][1]}）失败，退出码 {p.returncode}；日志 {log}\n    {tail}", flush=True)
                ok[n] = False
                return
            (out_dir / f"{n}.json").write_text(got.stdout, encoding="utf-8")
            res = json.loads(got.stdout)
            print(f"✓ {n}（{res.get('gpu')}）{time.perf_counter() - t0:.0f}s："
                  f"ms_per_layer = {res['summary']['ms_per_layer']}", flush=True)
            ok[n] = True

    ths = [threading.Thread(target=one, args=(n,)) for n in nodes]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    good = [n for n in nodes if ok.get(n)]
    print(f"\n{len(good)}/{len(nodes)} 台成功，每台的结果在 {out_dir}/<节点>.json")
    if good:
        results = [json.loads((out_dir / f"{n}.json").read_text(encoding="utf-8")) for n in good]
        agg = aggregate(results)
        (out_dir / "summary_by_gpu.json").write_text(json.dumps(agg, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
        print_gpu_summary(agg)
        print(f"\n按卡型的均值已写 {out_dir}/summary_by_gpu.json")
    return 0 if len(good) == len(nodes) else 2


def print_gpu_summary(agg: Mapping) -> None:
    print(f"\n{'卡型':<10}{'台数':>4}{'ms/层（均值）':>14}{'最慢/最快':>10}  各台")
    for g, a in agg.items():
        per = "  ".join(f"{n}:{v}" for n, v in sorted(a["ms_per_layer_nodes"].items()))
        print(f"{g:<10}{a['n']:>4}{a['ms_per_layer'] if a['ms_per_layer'] is not None else '—':>14}"
              f"{a['slowest_over_fastest'] or '—':>10}  {per}")
    for g, a in agg.items():
        print_table(a, title=f"{g} 均值（{a['n']} 台：{','.join(a['nodes'])}）")


# --------------------------------------------------------------------------- #
# 理论算力（fp16 Tensor Core 稠密峰值，TFLOPS；规格书值）。只用到卡型之间的比例
THEORY_TFLOPS = {"A30": 165.0, "RTX6000": 130.5, "T4": 65.0}


def _scale_tree(o, k: float):
    if isinstance(o, Mapping):
        return {kk: _scale_tree(v, k) for kk, v in o.items()}
    if isinstance(o, (int, float)) and not isinstance(o, bool):
        return round(float(o) * k, 6)
    return o


def caps_from_topo(topo: Mapping) -> dict[str, float]:
    """拓扑里每种卡（nodes 的 role）的理论算力：有 compute_capacity_orig（topo 子命令改写过）用它，
    否则用 compute_capacity；同卡型取均值。"""
    by: dict[str, list[float]] = {}
    for n in topo.get("nodes") or []:
        c = n.get("compute_capacity_orig", n.get("compute_capacity"))
        if n.get("role") and c is not None:
            by.setdefault(gpu_key(n["role"]), []).append(float(c))
    if not by:
        raise ValueError("拓扑的 nodes 里没有 role + compute_capacity")
    return {g: sum(v) / len(v) for g, v in by.items()}


def theory_summary(agg: Mapping, caps: Mapping[str, float], ref: str) -> dict:
    """实测的 summary_by_gpu → 「按理论算力」的同格式表：每种卡的 decode / prefill / 每步开销
    = 基准卡 `ref` 的实测 × (算力[ref] / 算力[卡])，即只信基准卡的绝对值，卡型之间的快慢全按理论
    算力比例。显存账（memory）仍用各卡自己的实测（与快慢无关）。"""
    agg = {gpu_key(g): v for g, v in agg.items()}
    caps = {gpu_key(g): float(c) for g, c in caps.items()}
    ref = gpu_key(ref)
    if ref not in agg:
        raise ValueError(f"基准卡 {ref} 没有实测（有的是 {sorted(agg)}）")
    miss = sorted(set(agg) - set(caps)) + ([ref] if ref not in caps else [])
    if miss:
        raise ValueError(f"这些卡型没给理论算力：{sorted(set(miss))}（--caps 卡型=值 补上）")
    base = agg[ref]
    out = {}
    for g, v in agg.items():
        k = caps[ref] / caps[g]
        out[g] = dict(v,
                      decode=_scale_tree(base.get("decode") or {}, k),
                      prefill=_scale_tree(base.get("prefill") or {}, k),
                      decode_overhead_ms=_scale_tree(base.get("decode_overhead_ms"), k),
                      prefill_overhead_ms=_scale_tree(base.get("prefill_overhead_ms"), k),
                      ms_per_layer=(round(base["ms_per_layer"] * k, 4)
                                    if base.get("ms_per_layer") is not None else None),
                      ms_per_layer_measured=v.get("ms_per_layer"),
                      theory={"ref": ref, "cap": caps[g], "cap_ref": caps[ref], "scale": round(k, 4)})
    return out


# --------------------------------------------------------------------------- #
# 给规划器的平滑表：实测有噪声（尤其 Turing、prefill、batch>1），规划时不该被单点抖动带偏
# --------------------------------------------------------------------------- #
def _nnls_small(X: Sequence[Sequence[float]], y: Sequence[float]) -> list[float]:
    """几列的非负最小二乘（正规方程 + 去掉为负的列重解）；第 0 列（截距）也要求非负。"""
    k = len(X[0])
    active = list(range(k))
    coef = [0.0] * k
    while active:
        A = [[sum(r[i] * r[j] for r in X) for j in active] for i in active]
        b = [sum(r[i] * t for r, t in zip(X, y)) for i in active]
        sol = _solve(A, b)
        if sol is None:
            active = active[:-1]
            continue
        if min(sol) >= 0:
            coef = [0.0] * k
            for j, v in zip(active, sol):
                coef[j] = v
            return coef
        active.remove(min(zip(sol, active))[1])
    return coef


def _fit_table(points: Sequence[tuple[Sequence[float], float]]) -> tuple[list[float], float]:
    X = [f for f, _ in points]
    y = [t for _, t in points]
    c = _nnls_small(X, y)
    pred = [sum(a * b for a, b in zip(c, f)) for f in X]
    rms = (sum((a - b) ** 2 for a, b in zip(pred, y)) / max(len(y), 1)) ** 0.5
    return c, rms


def smooth_decode(dec: Mapping, *, ctx_dependent: bool) -> tuple[dict, dict]:
    """decode[E][C][B] → 平滑后的同格式表。每个 batch 拟合 t = a + b·(E/512) + c·(C/1024)（系数非负；
    不随上下文变的层 —— 线性注意力 —— 不要 c）；再保证 batch 越大不越快。返回 (表, {B: 均方根残差})。"""
    Es = sorted({int(e) for e in dec})
    Cs = sorted({int(c) for e in dec for c in dec[e]})
    Bs = sorted({int(b) for e in dec for c in dec[e] for b in dec[e][c]})
    out: dict = {str(e): {str(c): {} for c in Cs} for e in Es}
    rms: dict = {}
    for b in Bs:
        pts = []
        for e in Es:
            for c in Cs:
                v = ((dec.get(str(e)) or {}).get(str(c)) or {}).get(str(b))
                if v is not None:
                    f = [1.0, e / 512] + ([c / 1024] if ctx_dependent else [])
                    pts.append((f, float(v)))
        if len(pts) < 3:
            continue
        coef, r = _fit_table(pts)
        rms[str(b)] = round(r, 4)
        for e in Es:
            for c in Cs:
                f = [1.0, e / 512] + ([c / 1024] if ctx_dependent else [])
                out[str(e)][str(c)][str(b)] = round(sum(a * x for a, x in zip(coef, f)), 4)
    for e in Es:                                       # batch 越大，一步不越快
        for c in Cs:
            row = out[str(e)][str(c)]
            prev = 0.0
            for b in Bs:
                if str(b) in row:
                    row[str(b)] = prev = max(row[str(b)], prev)
    return out, rms


def smooth_prefill(pf: Mapping) -> tuple[dict, float]:
    """prefill[E][P] → 拟合 t = a + d·(E/512) + b·(P/1024) + c·(P/1024)(E/512)（非负）。"""
    def feat(e, p):
        x, y = int(p) / 1024, int(e) / 512
        return [1.0, y, x, x * y]
    pts = [(feat(e, p), float(v)) for e, row in pf.items() for p, v in row.items() if v is not None]
    if len(pts) < 4:
        return {e: dict(r) for e, r in pf.items()}, float("nan")
    coef, r = _fit_table(pts)
    return ({e: {p: round(sum(a * x for a, x in zip(coef, feat(e, p))), 4) for p in row}
             for e, row in pf.items()}, round(r, 4))


def smooth_summary(by_gpu: Mapping) -> dict:
    """summary_by_gpu.json → 给规划器用的平滑版（同格式，加 ``smoothed`` 说明与残差）。"""
    out = {}
    for g, v in by_gpu.items():
        w = dict(v)
        info: dict = {"method": "decode：每个 batch 拟合 a + b·E + c·C（非负；线性注意力无 c），batch 单调；"
                                "prefill：a + d·E + b·P + c·P·E（非负）；固定开销取中位、不为负",
                      "rms_ms": {}}
        bt = v.get("decode_by_type") or {}
        if bt:
            mix = v.get("type_mix") or {"linear_attention": 0.75, "full_attention": 0.25}
            sd, sp = {}, {}
            for t, tab in bt.items():
                sd[t], info["rms_ms"][f"decode:{t}"] = smooth_decode(tab, ctx_dependent=(t == "full_attention"))
            for t, tab in (v.get("prefill_by_type") or {}).items():
                sp[t], info["rms_ms"][f"prefill:{t}"] = smooth_prefill(tab)
            w["decode_by_type"], w["prefill_by_type"] = sd, sp
            wl, wf = float(mix.get("linear_attention", 0.75)), float(mix.get("full_attention", 0.25))
            lin, full = sd.get("linear_attention") or {}, sd.get("full_attention") or {}
            w["decode"] = {e: {c: {b: round(wl * lin[e][c][b] + wf * full[e][c][b], 4) for b in lin[e][c]
                                   if b in (full.get(e, {}).get(c) or {})} for c in lin[e]} for e in lin if e in full}
            pl, pfu = sp.get("linear_attention") or {}, sp.get("full_attention") or {}
            w["prefill"] = {e: {p: round(wl * pl[e][p] + wf * pfu[e][p], 4) for p in pl[e] if p in pfu.get(e, {})}
                            for e in pl if e in pfu}
        else:
            w["decode"], info["rms_ms"]["decode"] = smooth_decode(v.get("decode") or {}, ctx_dependent=True)
            w["prefill"], info["rms_ms"]["prefill"] = smooth_prefill(v.get("prefill") or {})
        oh = v.get("decode_overhead_ms") or {}
        w["decode_overhead_ms"] = {}
        for e, by_c in oh.items():
            bs = sorted({b for row in by_c.values() for b in row}, key=int)
            med = {b: max(0.0, st.median([row[b] for row in by_c.values() if row.get(b) is not None]))
                   for b in bs}
            w["decode_overhead_ms"][e] = {c: {b: round(med[b], 3) for b in bs} for c in by_c}
        if v.get("prefill_overhead_ms"):
            w["prefill_overhead_ms"] = {e: {p: round(max(0.0, x), 3) for p, x in row.items()}
                                        for e, row in v["prefill_overhead_ms"].items()}
        w["ms_per_layer_raw"] = v.get("ms_per_layer")
        w["ms_per_layer"] = ref_ms(w["decode"], ref_experts=int(v.get("ref_experts") or 128),
                                   ref_batch=int(v.get("ref_batch") or 1), ref_context=v.get("ref_context") or "mean")
        w["smoothed"] = info
        out[g] = w
    return out


def cmd_smooth(a) -> int:
    src = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    out = smooth_summary(src)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ref = min((v["ms_per_layer"] for v in out.values() if v.get("ms_per_layer")), default=None)
    print("卡型        ms_per_layer（平滑 / 原始）   相对最快   拟合残差 RMS（ms）")
    for g, v in out.items():
        r = v["smoothed"]["rms_ms"]
        rr = "，".join(f"{k}:{x}" for k, x in r.items() if not isinstance(x, dict))
        rd = "，".join(f"{k}:" + "/".join(str(y) for y in x.values()) for k, x in r.items() if isinstance(x, dict))
        print(f"  {g:<9} {v['ms_per_layer']:>7.3f} / {v.get('ms_per_layer_raw') or float('nan'):>7.3f}"
              f"      ×{v['ms_per_layer'] / ref:.2f}    {rd}；{rr}")
    print(f"已写 {a.out}")
    return 0


def resummarise(res: Mapping) -> dict:
    """一台的结果 JSON（带 runs）→ 用当前的 summarise 重算（新增的 prefill_overhead_ms 等字段补上）。"""
    if not res.get("runs"):
        return dict(res)
    sm = res.get("summary") or {}
    raw = {k: v for k, v in res.items() if k not in ("decode", "prefill", "decode_overhead_ms",
                                                    "prefill_overhead_ms", "memory", "summary",
                                                    "decode_by_type", "prefill_by_type")}
    return summarise(raw, ref_experts=int(sm.get("ref_experts") or 128), ref_batch=int(sm.get("ref_batch") or 1),
                     ref_context=sm.get("ref_context") or "mean")


def cmd_summary(a) -> int:
    results, skipped = [], []
    for f in a.results:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if not isinstance(d, dict) or "runs" not in d:
            skipped.append(f)
            continue
        new = resummarise(d)
        if a.in_place:
            Path(f).write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
        results.append(new)
    for f in skipped:
        print(f"  跳过 {f}：不是带 runs 的单机结果", file=sys.stderr)
    if not results:
        print("✗ 没有可用的单机结果", file=sys.stderr)
        return 2
    agg = aggregate(results)
    Path(a.out).write_text(json.dumps(agg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(results)} 台 → {a.out}")
    for g, v in sorted(agg.items()):
        po = v.get("prefill_overhead_ms") or {}
        e = max(po, key=int) if po else None
        row = "  ".join(f"P={p}:{x:.1f}" for p, x in sorted((po.get(e) or {}).items(), key=lambda t: int(t[0])))
        print(f"  {g:<8} prefill 固定开销（E={e}，ms）{row}")
    return 0


def cmd_theory(a) -> int:
    agg = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    try:
        if a.from_topo:
            caps = caps_from_topo(json.loads(Path(a.from_topo).read_text(encoding="utf-8")))
            src = f"拓扑 {a.from_topo} 的 compute_capacity"
        else:
            caps = dict(THEORY_TFLOPS)
            src = "fp16 Tensor 峰值 TFLOPS"
        for it in a.caps:
            g, _, v = it.partition("=")
            caps[gpu_key(g)] = float(v)
        out = theory_summary(agg, caps, a.ref)
    except (ValueError, KeyError) as e:
        print(f"✗ {e}", file=sys.stderr)
        return 2
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"理论算力（{src}），基准卡 {gpu_key(a.ref)} 用实测：")
    print(f"{'卡型':<10}{'算力':>9}{'倍数':>8}{'理论 ms/层':>12}{'实测 ms/层':>12}")
    for g, v in sorted(out.items()):
        t = v["theory"]
        print(f"{g:<10}{t['cap']:>9g}{t['scale']:>8.3f}{v['ms_per_layer'] or float('nan'):>12.4f}"
              f"{v['ms_per_layer_measured'] or float('nan'):>12.4f}")
    print(f"已写 {a.out}（sim 的 --layer-bench 直接用）")
    return 0


def cmd_topo(a) -> int:
    topo = json.loads(Path(a.topo).read_text(encoding="utf-8"))
    results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.results]
    try:
        out, notes = topo_with_measurements(topo, results, ref_batch=a.ref_batch,
                                            ref_experts=a.ref_experts, ref_context=a.ref_context,
                                            per_node=a.per_node, allow_missing=a.allow_missing)
    except ValueError as e:
        print(f"✗ {e}", file=sys.stderr)
        return 2
    if Path(a.out).resolve() == Path(a.topo).resolve():
        print("✗ --out 不能覆盖原拓扑文件（原文件留作对照）", file=sys.stderr)
        return 2
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = out["ms_per_layer_meta"]
    print(f"按 E={meta['ref_experts']}、B={meta['ref_batch']}、上下文 {meta['ref_context']} 的 decode，"
          f"{'各台自己的值' if meta['per_node'] else '卡型均值'}：{meta['gpus']}（台数 {meta['gpus_n']}）")
    print(f"{'节点':<6}{'卡型':<10}{'ms/层':>8}{'原算力':>10}{'新算力':>10}  来源")
    for n in out["nodes"]:
        print(f"{n['id']:<6}{n.get('role', ''):<10}{n['ms_per_layer']:>8.3f}"
              f"{n['compute_capacity_orig']:>10.0f}{n['compute_capacity']:>10.0f}  {n['ms_per_layer_src']}")
    for s in notes:
        print(s)
    print(f"已写 {a.out}")
    return 0


def _common(ap) -> None:
    ap.add_argument("--model-dir", default="/home/ubuntu/p2p-framework/weights-q3-30b",
                    help="取 config.json 的目录（只读 config，不读权重）")
    ap.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)),
                    help="起几次引擎、各几层（至少两种；层多了 T4 显存不够）")
    ap.add_argument("--experts", default=None,
                    help="每层驻留几个专家，逗号分隔（默认 全装,一半：Qwen3-30B 128,64、GLM-4.7-Flash 64,32）")
    ap.add_argument("--batches", default=",".join(map(str, DEFAULT_BATCHES)),
                    help="decode 时同时几条请求")
    ap.add_argument("--lengths", default=DEFAULT_LENGTHS,
                    help="prefill 长度与 decode 上下文：起:止:步长 或 逗号列表（默认 128:1024:128）")
    ap.add_argument("--prefill", default=None, help="只改 prefill 长度（默认同 --lengths）")
    ap.add_argument("--contexts", default=None, help="只改 decode 上下文（默认同 --lengths）")
    ap.add_argument("--decode-steps", type=int, default=32, help="每次多生成几个 token 来量 decode")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--eager", action="store_true", help="不用 CUDA Graph（部署时是用的）")
    ap.add_argument("--ref-batch", type=int, default=1, help="summary.ms_per_layer 取哪个 batch")
    ap.add_argument("--ref-experts", type=int, default=None,
                    help="summary.ms_per_layer 取哪档专家数（默认全装）")
    ap.add_argument("--ref-context", default="mean",
                    help="summary.ms_per_layer 取哪个上下文长度；mean = 各长度均值（默认）")
    ap.add_argument("--force", action="store_true", help="卡上有别的进程也照量")
    ap.add_argument("--layer-design", default="auto", choices=("auto", "count", "typed"),
                    help="auto：混合注意力模型（Qwen3-Next）用 typed —— 线性 / 全注意力分开量；"
                         "其余用 count —— 同样的层起 --layers 几次相减")
    ap.add_argument("--type-extra", type=int, default=0,
                    help="typed：比基础 [线性, 全] 各多几层（0 = 按显存自动挑，最多 3）")
    ap.add_argument("--vocab-size", type=int, default=None,
                    help="改小词表省显存（只影响 embed / lm_head，相减时抵掉）；typed 默认 32768")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_worker"]:
        return _worker(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="量本机 GPU（vllm-p2p 的 venv 里）")
    _common(r)
    r.add_argument("--node", default=None, help="节点名（默认主机名）")
    r.add_argument("--out", required=True)
    r.add_argument("--dtype", default="half")
    r.add_argument("--attention-backend", default=None,
                   help="默认按模型族（Qwen 系 TRITON_ATTN、GLM-4.7-Flash TRITON_MLA）；auto = vLLM 自选")
    r.add_argument("--max-used-mb", type=float, default=1024, help="卡上已占超过这么多就拒绝量")
    r.add_argument("--verbose", action="store_true", help="把子进程的 vLLM 日志也打出来")

    c = sub.add_parser("cluster", help="控制机上：ssh 到各节点跑 run，结果收回来，按卡型取均值")
    _common(c)
    c.add_argument("--hosts", required=True, help="task/hosts.txt（行尾注释里写卡型）")
    c.add_argument("--nodes", default=None,
                   help="默认全部节点；one-per-gpu = 每种卡型第一台；或 N01,N09,N12")
    c.add_argument("--out-dir", default="results/layer_bench")
    c.add_argument("--repo", default="/home/ubuntu/vllm-p2p")
    c.add_argument("--python", default="/home/ubuntu/venvs/vllm-p2p/bin/python")
    c.add_argument("--user", default="ubuntu")
    c.add_argument("--timeout", type=float, default=7200)

    t = sub.add_parser("topo", help="把实测写进规划器的拓扑文件（写新文件）")
    t.add_argument("--topo", required=True, help="原拓扑，如 task/topo_fabric_mbps.json")
    t.add_argument("--results", nargs="+", required=True,
                   help="run / cluster 的每台结果 JSON（<out-dir>/N*.json；不要把 summary_by_gpu.json 也传进来）")
    t.add_argument("--out", required=True)
    t.add_argument("--ref-batch", type=int, default=None, help="默认用结果里的 summary.ref_batch")
    t.add_argument("--ref-experts", type=int, default=None)
    t.add_argument("--ref-context", default=None, help="mean（默认，各上下文均值）或某个长度")
    t.add_argument("--per-node", action="store_true",
                   help="量过的节点用自己的值（默认：每个节点都用它这种卡型的均值）")
    t.add_argument("--allow-missing", action="store_true",
                   help="没量到的卡型按原算力比例换算（默认报错）")

    # 前段（前 L₀ 层、全专家）的实测：vllm/p2p/front_bench.py
    fb = _front_bench()
    sm = sub.add_parser("summary", help="由每台的结果 JSON（带 runs）重算并写 summary_by_gpu.json（不重测）")
    sm.add_argument("--results", nargs="+", required=True, help="<out-dir>/N*.json")
    sm.add_argument("--out", required=True)
    sm.add_argument("--in-place", action="store_true", help="也把重算后的字段写回每台的 JSON")
    so = sub.add_parser("smooth", help="summary_by_gpu.json → 给规划器用的平滑版（去掉单点抖动、保证单调）")
    so.add_argument("--summary", required=True)
    so.add_argument("--out", required=True)
    th = sub.add_parser("theory", help="实测表 → 按理论算力比例的同格式表（给 sim 做「理论算力」对照）")
    th.add_argument("--summary", required=True, help="cluster 写的 summary_by_gpu.json")
    th.add_argument("--ref", default="A30", help="基准卡：只用它的实测绝对值，其余卡按算力比例换算")
    th.add_argument("--from-topo", default=None,
                    help="理论算力取拓扑里各卡型的 compute_capacity（与规划器的 theory 方案同口径）")
    th.add_argument("--caps", action="append", default=[], metavar="卡型=算力",
                    help="手动给 / 覆盖某卡型的理论算力，可重复（默认 fp16 Tensor TFLOPS："
                         + ", ".join(f"{k}={v:g}" for k, v in THEORY_TFLOPS.items()) + "）")
    th.add_argument("--out", required=True)
    fb.add_run_args(sub.add_parser("front", help="本机 GPU：前段并发单步、prefill、固定开销（front_bench run）"))
    fb.add_run_args(sub.add_parser("front-cluster", help="控制机：每种卡一台跑 front（front_bench cluster）"),
                    cluster=True)
    fb.add_occ_args(sub.add_parser("front-occ", help="控制机：真实运行里前段 / 后段的占用率（front_bench occ）"))

    a = ap.parse_args(argv)
    return {"run": cmd_run, "cluster": cmd_cluster, "topo": cmd_topo, "theory": cmd_theory, "summary": cmd_summary,
            "smooth": cmd_smooth,
            "front": fb.cmd_run,
            "front-cluster": fb.cmd_cluster, "front-occ": fb.cmd_occ}[a.cmd](a)


def _front_bench():
    if __package__:
        from vllm.p2p import front_bench
    else:                                                    # 按文件路径跑（控制机，不 import vllm）
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import front_bench                                   # type: ignore[no-redef]
    return front_bench


if __name__ == "__main__":
    sys.exit(main())

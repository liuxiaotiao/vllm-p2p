# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""核对一台节点上的（部分）checkpoint：该有的权重在不在、数值是不是和参考 checkpoint 一样、有没有 NaN / Inf。
在**节点上**用 vllm-p2p 的 venv 跑（要 torch 与 safetensors），按文件路径或 ``python -m vllm.p2p.ckpt_check``。

为什么要它：vLLM 加载 checkpoint 时只核对「模型要的参数都收到了」，**不核对数值**；一份拷坏 / 拉错版本 /
转换出错的权重能正常起服务，只是输出不对（GLM-4.7-Flash 上典型的样子是 logits 变 NaN、每步都取到
0 号 token，满屏 "!"）。这里拿一份确认没问题的完整 checkpoint（如 ``weights-glm47``）当参考，逐个比：

* 这台负责的层（由 channels.json 里它那一级的层范围定；第一级另要 embed，最后一级另要 norm 与 lm_head）
  在被测目录里缺哪些权重；
* 两边都有的，形状 / dtype 是否一致、数值是否逐位相同（不同则报最大绝对差）、被测的里有没有 NaN / Inf。

    # 在 N10 上：它在 any-0 里负责哪几层由 channels.json 定
    /home/ubuntu/venvs/vllm-p2p/bin/python /home/ubuntu/vllm-p2p/vllm/p2p/ckpt_check.py \\
        --test /home/ubuntu/p2p-framework/weights-glm47-petals --ref /home/ubuntu/p2p-framework/weights-glm47 \\
        --channels /home/ubuntu/vllm-p2p/p2p_channels_glm47_petals/channels.json --node N10

不给 --channels / --node 时比被测目录里**所有**的权重（不查缺失）。退出码：0 = 没问题，1 = 有问题。

各节点上的「完整」checkpoint 其实常常只放了某个方案需要的那几层，单台比不全。这时用跨节点核对：
每台只算哈希（``hash``，标准库 + numpy，不用 torch），拿回控制机后合起来比（``cross``）：

    python3 ckpt_check.py hash /home/ubuntu/p2p-framework/weights-glm47-petals --out /tmp/h_petals.json   # 每台
    python3 ckpt_check.py cross --test N06=h_petals_N06.json … --ref N01=h_ref_N01.json …              # 控制机
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

_LAYER = re.compile(r"^model\.layers\.(\d+)\.")


def weight_map(d: Path) -> dict[str, str]:
    """checkpoint 目录 → {权重名: 所在 safetensors 文件名}。"""
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        return dict(json.loads(idx.read_text(encoding="utf-8"))["weight_map"])
    from safetensors import safe_open
    out: dict[str, str] = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            for k in fh.keys():
                out[k] = f.name
    if not out:
        raise SystemExit(f"✗ {d} 里没有 safetensors")
    return out


def _ranges(xs: Iterable[int]) -> str:
    xs = sorted(set(xs))
    out, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(str(xs[i]) if i == j else f"{xs[i]}..{xs[j]}")
        i = j + 1
    return ",".join(out) or "无"


def inventory(d: Path, wmap: Mapping[str, str]) -> str:
    """一个 checkpoint 目录里有什么：多少个权重 / 文件、哪些层、有没有 embed / norm / lm_head、各层专家数。"""
    layers: dict[int, set] = {}
    for k in wmap:
        m = _LAYER.match(k)
        if m:
            e = re.search(r"\.experts\.(\d+)\.", k)
            layers.setdefault(int(m.group(1)), set()).update([int(e.group(1))] if e else [])
    ne = sorted({len(v) for v in layers.values()})
    has = [n for n, pre in (("embed", "model.embed_tokens."), ("norm", "model.norm."), ("lm_head", "lm_head."))
           if any(k.startswith(pre) for k in wmap)]
    files = sorted(set(wmap.values()))
    size = sum((d / f).stat().st_size for f in files if (d / f).is_file()) / 2**30
    idx = "有" if (d / "model.safetensors.index.json").is_file() else "无"
    return (f"{d}：{len(wmap)} 个权重、{len(files)} 个文件（{size:.1f} GiB，index {idx}）；层 {_ranges(layers)}；"
            f"{'、'.join(has) or '无 embed/norm/lm_head'}；每层专家数 {ne if ne else '—'}")


def node_scope(channels: Mapping, node: str) -> tuple[str, int, int, bool, bool]:
    """channels.json + 节点 → (通道, 0-based 起层, 止层(不含), 是否第一级, 是否最后一级)。"""
    for ch in channels.get("channels") or []:
        sts = ch.get("stages") or []
        for i, s in enumerate(sts):
            if s.get("node") == node:
                lo, hi = (int(x) for x in s["layers"])            # 1-based、含两端
                return ch["name"], lo - 1, hi, i == 0, i == len(sts) - 1
    raise SystemExit(f"✗ channels.json 里没有节点 {node}")


def expected_keys(ref: Iterable[str], lo: int, hi: int, first: bool, last: bool) -> list[str]:
    out = []
    for k in ref:
        m = _LAYER.match(k)
        if m:
            if lo <= int(m.group(1)) < hi:
                out.append(k)
        elif k.startswith("model.embed_tokens."):
            if first:
                out.append(k)
        elif k.startswith("model.norm.") or k.startswith("lm_head."):
            if last:
                out.append(k)
    return sorted(out)


def compare(test_dir: Path, ref_dir: Path, keys: Iterable[str], tmap: Mapping[str, str],
            rmap: Mapping[str, str], max_report: int = 12) -> dict:
    import torch
    from safetensors import safe_open

    res = {"checked": 0, "nonfinite": [], "differ": [], "shape": [], "only_test": []}
    opened: dict[Path, object] = {}

    def get(p: Path, k: str):
        fh = opened.get(p)
        if fh is None:
            fh = opened[p] = safe_open(str(p), framework="pt")
        return fh.get_tensor(k)

    for k in keys:
        if k not in tmap:
            continue
        t = get(test_dir / tmap[k], k)
        bad = int((~torch.isfinite(t.float())).sum()) if t.is_floating_point() else 0
        if bad:
            res["nonfinite"].append((k, bad))
        if k not in rmap:
            res["only_test"].append(k)
            res["checked"] += 1
            continue
        r = get(ref_dir / rmap[k], k)
        if t.shape != r.shape or t.dtype != r.dtype:
            res["shape"].append((k, f"{tuple(t.shape)} {t.dtype} vs 参考 {tuple(r.shape)} {r.dtype}"))
        elif not torch.equal(t, r):
            d = float((t.float() - r.float()).abs().max()) if t.is_floating_point() else float("nan")
            res["differ"].append((k, d))
        res["checked"] += 1
    return res


# --------------------------------------------------------------------------- #
# 跨节点核对：每台把自己目录里每个权重的哈希（原始字节）与 NaN/Inf 个数写成小 JSON，拿回控制机合起来比。
# 各节点上的完整 checkpoint 往往只放了一部分层，单台比不全；把所有节点的参考合起来就覆盖全部层。
# 只用标准库 + numpy（不用 torch），直接读 safetensors 字节。
# --------------------------------------------------------------------------- #
_NONFINITE_MASK = {"F16": 0x7C00, "BF16": 0x7F80}


def _nonfinite(buf: bytes, dtype: str) -> int:
    import numpy as np
    if dtype in _NONFINITE_MASK:
        m = _NONFINITE_MASK[dtype]
        u = np.frombuffer(buf, dtype=np.uint16)
        return int(np.count_nonzero((u & m) == m))
    if dtype == "F32":
        return int(np.count_nonzero(~np.isfinite(np.frombuffer(buf, dtype=np.float32))))
    return 0


def tensor_hashes(d: Path) -> dict[str, dict]:
    """目录里每个 safetensors 张量 → {"sha1", "dtype", "shape", "nonfinite"}。"""
    import hashlib
    import struct
    out: dict[str, dict] = {}
    for f in sorted(d.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
            base = 8 + n
            for k, v in sorted(head.items(), key=lambda kv: (kv[1].get("data_offsets") or [0])[0]
                               if isinstance(kv[1], dict) else -1):
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                fh.seek(base + a)
                buf = fh.read(b - a)
                out[k] = {"sha1": hashlib.sha1(buf).hexdigest(), "dtype": v["dtype"], "shape": v["shape"],
                          "nonfinite": _nonfinite(buf, v["dtype"])}
    return out


def cross_check(test: Mapping[str, Mapping[str, Mapping]], ref: Mapping[str, Mapping[str, Mapping]],
                max_report: int = 12) -> int:
    """test / ref：{节点: tensor_hashes}。被测的每个权重，拿任意一台参考里同名的比。"""
    refs: dict[str, dict] = {}
    for node, hs in ref.items():
        for k, v in hs.items():
            refs.setdefault(k, {}).setdefault(v["sha1"], []).append(node)
    rc = 0
    tot = {"same": 0, "differ": 0, "noref": 0, "nan": 0}
    for node in sorted(test):
        hs = test[node]
        differ, noref, nan, same = [], [], [], 0
        for k, v in sorted(hs.items()):
            if v.get("nonfinite"):
                nan.append((k, v["nonfinite"]))
            r = refs.get(k)
            if not r:
                noref.append(k)
            elif v["sha1"] in r:
                same += 1
            else:
                differ.append((k, sorted({n for ns in r.values() for n in ns})))
        layers = sorted({int(m.group(1)) for k in hs for m in [_LAYER.match(k)] if m})
        flag = "✗" if (differ or nan) else "✓"
        print(f"{flag} {node}：{len(hs)} 个权重（层 {_ranges(layers)}），与参考逐字节相同 {same}，"
              f"不同 {len(differ)}，参考里没有 {len(noref)}，含 NaN/Inf {len(nan)}")
        for k, ns in differ[:max_report]:
            print(f"    不同：{k}（参考在 {','.join(ns)}）")
        for k, c in nan[:max_report]:
            print(f"    NaN/Inf：{k}：{c} 个")
        if noref:
            print(f"    参考里没有：{noref[0]} 等 {len(noref)} 个" if len(noref) > 1 else f"    参考里没有：{noref[0]}")
        rc |= 1 if (differ or nan) else 0
        tot["same"] += same
        tot["differ"] += len(differ)
        tot["noref"] += len(noref)
        tot["nan"] += len(nan)
    # 参考里有没有自相矛盾（同名权重在不同节点上不一样）
    bad_ref = {k: v for k, v in refs.items() if len(v) > 1}
    if bad_ref:
        print(f"⚠ 参考自己就不一致：{len(bad_ref)} 个权重在不同节点上哈希不同，如 {next(iter(bad_ref))}")
    print(f"合计：相同 {tot['same']}，不同 {tot['differ']}，参考里没有 {tot['noref']}，含 NaN/Inf {tot['nan']}")
    return rc


def main_hash(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="ckpt_check.py hash", description="把一个目录里每个权重的哈希写成 JSON")
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    hs = tensor_hashes(a.dir)
    a.out.write_text(json.dumps(hs), encoding="utf-8")
    print(f"{a.dir}：{len(hs)} 个权重 → {a.out}")
    return 0


def main_cross(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="ckpt_check.py cross", description="合起来比：被测各节点 vs 所有节点的参考")
    ap.add_argument("--test", nargs="+", required=True, metavar="节点=哈希.json")
    ap.add_argument("--ref", nargs="+", required=True, metavar="节点=哈希.json")
    a = ap.parse_args(argv)

    def load(specs):
        out = {}
        for sp in specs:
            n, _, f = sp.partition("=")
            out[n] = json.loads(Path(f).read_text(encoding="utf-8"))
        return out
    return cross_check(load(a.test), load(a.ref))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "hash":
        return main_hash(argv[1:])
    if argv and argv[0] == "cross":
        return main_cross(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, type=Path, help="要核对的 checkpoint 目录")
    ap.add_argument("--ref", required=True, type=Path, help="确认没问题的完整 checkpoint")
    ap.add_argument("--channels", type=Path, default=None, help="layout.py 生成的 channels.json")
    ap.add_argument("--node", default=None, help="这台的节点 id（如 N10）")
    ap.add_argument("--max-report", type=int, default=12)
    a = ap.parse_args(argv)

    tmap, rmap = weight_map(a.test), weight_map(a.ref)
    print("被测  " + inventory(a.test, tmap))
    print("参考  " + inventory(a.ref, rmap))
    if a.channels and a.node:
        ch, lo, hi, first, last = node_scope(json.loads(a.channels.read_text(encoding="utf-8")), a.node)
        want = expected_keys(rmap, lo, hi, first, last)
        missing = [k for k in want if k not in tmap]
        if not want:                                      # 参考里连这台该有的都没有 → 参考本身就不完整
            print(f"✗ 参考 {a.ref} 里没有 {a.node} 负责的层（{lo}..{hi - 1}）—— 它不是完整 checkpoint，换一份完整的当参考")
            return 1
        scope = (f"{a.node}（{ch}，层 {lo}..{hi - 1}（0-based）"
                 + ("，含 embed" if first else "") + ("，含 norm + lm_head" if last else "") + "）")
    else:
        want, missing = sorted(tmap), []
        scope = "被测目录里的全部权重"
    print(f"核对 {a.test}  ←参考 {a.ref}：{scope}，应有 {len(want)} 个权重")
    res = compare(a.test, a.ref, want, tmap, rmap)
    n = a.max_report

    def show(title, items, fmt):
        if items:
            print(f"✗ {title}：{len(items)} 个")
            for x in items[:n]:
                print("    " + fmt(x))
            if len(items) > n:
                print(f"    …（另 {len(items) - n} 个）")

    show("缺的权重", missing, str)
    show("有 NaN / Inf", res["nonfinite"], lambda x: f"{x[0]}：{x[1]} 个")
    show("形状 / dtype 不同", res["shape"], lambda x: f"{x[0]}：{x[1]}")
    show("数值与参考不同", res["differ"], lambda x: f"{x[0]}：最大绝对差 {x[1]:.4g}")
    if res["only_test"]:
        print(f"  （{len(res['only_test'])} 个参考里没有，只查了 NaN / Inf）")
    ok = not (missing or res["nonfinite"] or res["shape"] or res["differ"])
    print(("✓ 没问题" if ok else "✗ 有问题") + f"（比了 {res['checked']} 个）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

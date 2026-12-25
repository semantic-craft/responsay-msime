#!/usr/bin/env python3
"""同节奏配对比较引擎即时首选与耗时。--paired 按原句重采样，不代表宿主上屏。"""

import argparse
import json
import math
import operator
import random
import statistics
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from collections import defaultdict
from math import ceil

from sentence_cases import HEADER
from sentence_report import rows


def classify(kind):
    if kind == "clean":
        return "无错"
    if kind in ("neighbor3", "edge3", "dropPlus2"):
        return "同词三错"
    if kind in ("neighbor2", "edge2", "dropPlus1"):
        return "同词两错"
    return "诊断"


def percentile(samples, p):
    return round(sorted(samples)[ceil(len(samples) * p) - 1] / 1_000_000, 6)


def report(groups):
    counts = defaultdict(list)
    timing = defaultdict(list)
    for dataset, before, after in groups:
        inputs = rows(dataset)
        next(inputs)
        for row, off, on in zip(inputs, rows(before), rows(after), strict=True):
            goal, kind, _, raw = row[:4]
            if len(off) < 10 or len(on) < 10:
                raise ValueError("两组回放都需要设置 TIMING=1 和 GAP_US=0")
            label = classify(kind)
            for group in (label, "合计"):
                counts[group].append((off[3] == goal, on[3] == goal, on[8] == "true"))
                for mode, result in (("关", off), ("开", on)):
                    keys = [int(t) for t in result[1].split(",")]
                    if len(keys) != len(raw):
                        raise ValueError("回放的按键数和原文不匹配")
                    timing[group, mode, "逐键"].extend(keys)
                    timing[group, mode, "末键"].append(keys[-1])
                    for name, i in (("末两键间隔", 9), ("空格间隔", 4), ("空格取值", 7)):
                        timing[group, mode, name].append(int(result[i]))
    print("组别 样本 关命中 开命中 改对 改错 提前算完并复用")
    for group, pairs in counts.items():
        off, on, used = zip(*pairs)
        fixed = sum(a < b for a, b in zip(off, on))
        lost = sum(a > b for a, b in zip(off, on))
        print(group, len(pairs), sum(off), sum(on), fixed, lost, sum(used))
    print("组别 增量 按键数 逐键P95 逐键P99 末键P95 末键P99 末两键间隔中位数 空格间隔P95 空格取值P95 (毫秒)")
    for group in counts:
        for mode in ("关", "开"):
            keys = timing[group, mode, "逐键"]
            last = timing[group, mode, "末键"]
            print(group, mode, len(keys), percentile(keys, .95), percentile(keys, .99),
                  percentile(last, .95), percentile(last, .99),
                  round(statistics.median(timing[group, mode, "末两键间隔"]) / 1_000_000, 6),
                  percentile(timing[group, mode, "空格间隔"], .95),
                  percentile(timing[group, mode, "空格取值"], .95))


# 新版配对只读取即时回放。第六列留给离线诊断，不能作为截止时刻入池证据。
@dataclass
class Attempt:
    text: str
    letters: str
    keys: list
    pick: float
    gap: float
    tail: float
    missing: bool
    advanced: bool

    @property
    def failed(self):
        return not self.text or self.missing or self.pick == math.inf or math.inf in self.keys


def timing(field):
    if not field:
        return math.inf
    value = int(field)
    if value < 0:
        raise ValueError("计时值不能为负")
    return value


def load_attempts(path, cases):
    data = {}
    for row in rows(path):
        if not row:
            continue
        if len(row) != 12 or row[5] or (row[0] != row[3] and (row[0].strip() or row[3].strip())):
            raise ValueError("配对需要 TIMING=1、GAP_US=0、ROW_IDS=1，禁止按行数猜测缺失位置")
        index = int(row[10]) - 1
        if not 0 <= index < len(cases) or index in data or row[11] != cases[index]["typed"]:
            raise ValueError(f"{path}: 行号重复、越界或实按串不匹配，行号 {index + 1}")
        keys = [timing(t) for t in row[1].split(",")] if row[1] else []
        if len(keys) > len(row[11]):
            raise ValueError(f"{path}: 逐键时间数超出实按串，行号 {index + 1}")
        keys.extend([math.inf] * (len(row[11]) - len(keys)))
        text = row[3] if row[3].strip() else ""
        data[index] = Attempt(text, row[2], keys, timing(row[7]) if text else math.inf,
                              timing(row[4]), timing(row[9]), False, row[8] == "true")
    for i, case in enumerate(cases):
        if i not in data:
            data[i] = Attempt("", "", [math.inf] * len(case["typed"]), math.inf,
                              math.inf, math.inf, True, False)
    return data


def paired_rows(dataset, before, after):
    inputs = rows(dataset)
    if next(inputs, []) != HEADER:
        raise ValueError("配对需要带原始分词、错误类别和编辑范围的完整评分清单")
    cases = [dict(zip(HEADER, row, strict=True)) for row in inputs]
    if not cases:
        raise ValueError("评分清单为空")
    seen = {}
    for case in cases:
        goal = case["goal"]
        if not goal or seen.setdefault(goal, case["clean"]) != case["clean"]:
            raise ValueError("原句缺失或读音不一致")
    off = load_attempts(before, cases)
    on = load_attempts(after, cases)
    return [(case, off[i], on[i]) for i, case in enumerate(cases)]


def groups_for(case):
    n, scope, family = case["errors"], case["scope"], case["family"]
    base = "clean" if n == "0" else scope + n
    chars = "/10-20" if len(case["goal"]) <= 20 else "/21+"
    yield base
    if n != "0":
        yield "all" + n
        if family == "mixed":
            yield "mixed" + n
            yield base + "/mixed"
        yield "kind/" + case["kind"]
        yield "kind/" + case["kind"] + chars
    size = len(case["typed"])
    band = "<63" if size < 63 else ">65" if size > 65 else str(size)
    yield "keys/" + band
    yield base + "/keys/" + band
    yield base + chars


@lru_cache(maxsize=8)
def weights(count, repeats):
    """按原句成组配对重采样，所有变体及关开两边用相同的抽样次数。"""
    rng = random.Random(20261224)
    result = []
    for _ in range(repeats):
        w = [0] * count
        for i in rng.choices(range(count), k=count):
            w[i] += 1
        result.append(tuple(w))
    return result


def dot(a, b):
    if hasattr(math, "sumprod"):
        return math.sumprod(a, b)
    return sum(map(operator.mul, a, b))


def nearest(ordered, percent):
    return ordered[(len(ordered) * percent + 99) // 100 - 1]


def interval(values):
    values = sorted(values)
    n = len(values)
    return [values[(n + 39) // 40 - 1], values[(39 * n + 39) // 40 - 1]]


def accuracy(pairs, field, repeats):
    # 先平均每句每类中的多种扰动，再对可生成的类别、原句等权。
    buckets = defaultdict(lambda: defaultdict(list))
    raw = []
    for case, a, b in pairs:
        target = case["goal" if field == "text" else "clean"]
        hit = (getattr(a, field) == target, getattr(b, field) == target)
        buckets[case["goal"]][case["scope"], case["family"]].append(hit)
        raw.append(hit)
    means = [[statistics.fmean(statistics.fmean(h[j] for h in hits) for hits in bins.values())
              for bins in buckets.values()] for j in (0, 1)]
    diff = [b - a for a, b in zip(*means)]
    n = len(diff)
    ci = interval(100 * dot(w, diff) / n for w in weights(n, repeats)) if n > 1 else None
    return dict(hits=list(map(sum, zip(*raw))), rates_pct=[100 * statistics.fmean(m) for m in means],
                fixed=sum(a < b for a, b in raw), lost=sum(a > b for a, b in raw),
                delta_pp=100 * statistics.fmean(diff), ci95_pp=ci)


def protected_changes(pairs, clean):
    """只认两臂正拼均正确、两边同长且可按原词区间核对的片段，其余单列。"""
    changed, known, unknown = [0, 0], 0, 0
    for case, *attempts in pairs:
        goal = case["goal"]
        if case["scope"] == "clean" or not case["protected"]:
            continue
        spans = [tuple(map(int, s.split(":"))) for s in case["protected"].split(",")]
        if goal not in clean or any(len(a.text) != len(goal) for a in attempts):
            unknown += len(spans)
            continue
        known += len(spans)
        for j, a in enumerate(attempts):
            changed[j] += sum(a.text[l:r] != goal[l:r] for l, r in spans)
    return dict(known=known, unknown=unknown, changed=changed,
                rates_pct=[100 * c / known if known else None for c in changed])


def quantiles(series, draws):
    """每次抽整句，按实际按键数求 P95。重用分位点两侧的计数，避免重复展开逐键数组。"""
    ordered = sorted(v for group in series for v in group)
    sizes = list(map(len, series))
    for group in series:
        group.sort()
    cache = {}
    samples = []
    for w in draws:
        rank = (95 * dot(sizes, w) + 99) // 100
        lo, hi = 0, len(ordered) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            value = ordered[mid]
            if value not in cache:
                cache[value] = [bisect_right(g, value) for g in series]
            if dot(cache[value], w) < rank:
                lo = mid + 1
            else:
                hi = mid
        samples.append(ordered[lo])
    return dict(n=len(ordered), incomplete=ordered.count(math.inf), p95_ns=nearest(ordered, 95),
                p99_ns=nearest(ordered, 99)), samples


def speed(pairs, metric, repeats):
    by_goal = defaultdict(lambda: ([], []))
    for case, a, b in pairs:
        for group, attempt in zip(by_goal[case["goal"]], (a, b)):
            if metric == "keys":
                group.extend(attempt.keys)
            elif metric == "last":
                group.append(attempt.keys[-1])
            else:
                group.append(attempt.pick)
    n = len(by_goal)
    draws = weights(n, repeats) if n > 1 else []
    (off, x), (on, y) = [quantiles(side, draws) for side in zip(*by_goal.values())]
    delta = on["p95_ns"] - off["p95_ns"]
    ci = None
    if draws and all(math.isfinite(a) and math.isfinite(b) for a, b in zip(x, y)):
        ci = interval(b - a for a, b in zip(x, y))
    if not math.isfinite(delta) or delta > 0 or on["incomplete"] > off["incomplete"]:
        status = "fail"
    elif not ci or ci[1] > 0:
        status = "retest"
    else:
        status = "ok"
    return dict(off=off, on=on, delta_p95_ns=delta, ci95_ns=ci, status=status)


def summarize(pairs, clean, repeats):
    count = len(pairs)
    attempts = list(zip(*[(a, b) for _, a, b in pairs]))
    failures = [sum(a.failed for a in side) for side in attempts]
    result = dict(sentences=len({c["goal"] for c, _, _ in pairs}), attempts=count,
                  immediate=accuracy(pairs, "text", repeats), letters=accuracy(pairs, "letters", repeats),
                  letters_only=[sum(a.letters == c["clean"] and a.text != c["goal"]
                                    for (c, _, _), a in zip(pairs, side)) for side in attempts],
                  failed=failures, failure_pct=[100 * k / count for k in failures],
                  absent=[sum(a.missing for a in side) for side in attempts],
                  blank=[sum(not a.text and not a.missing for a in side) for side in attempts],
                  advanced=[sum(a.advanced for a in side) for side in attempts],
                  protected=protected_changes(pairs, clean))
    result["latency"] = {name: speed(pairs, name, repeats) for name in ("keys", "last", "pick")}
    result["tail_p50_ns"] = [nearest(sorted(a.tail for a in side), 50) for side in attempts]
    result["gap_p95_ns"] = [nearest(sorted(a.gap for a in side), 95) for side in attempts]
    if failures[1] > failures[0] or any(v["status"] == "fail" for v in result["latency"].values()):
        result["speed"] = "fail"
    elif any(result["absent"]) or any(v["status"] == "retest" for v in result["latency"].values()):
        result["speed"] = "retest"
    else:
        result["speed"] = "ok"
    return result


def accuracy_gate(name, result):
    """只检查该组的即时准确率门槛，不替代未改片段、真机可见帧及盲打验收。"""
    minimum = {"clean": -0.5, "all2": 15, "all3": 10, "same2": 0, "same3": 0,
               "mixed2": 0, "mixed3": 0}
    if name not in minimum:
        return "diagnostic"
    hit = result["immediate"]
    if hit["delta_pp"] < minimum[name] - 1e-10:
        return "fail"
    if name.startswith(("all", "same")):
        ci = hit["ci95_pp"]
        if not ci:
            return "retest"
        if ci[0] <= 1e-10:
            return "fail"
    if result["sentences"] < 200 or any(result["absent"]) or not result["coverage"]:
        return "retest"
    return "ok"


def coverage(name, items):
    # 精简回放只含三类同词错误，不能据此通过全组门槛。
    if name in ("all2", "all3", "same2", "same3", "mixed2", "mixed3"):
        scopes = {"same"} if name.startswith("same") else {"same", "cross"}
        families = {"mixed"} if name.startswith("mixed") else {
            "drop", "repeat", "neighbor", "edge", "swap", "mixed"}
        seen = {(c["scope"], c["family"]) for c, _, _ in items}
        return all((s, f) in seen for s in scopes for f in families)
    return True


def printable(item):
    if isinstance(item, dict):
        return {k: printable(v) for k, v in item.items()}
    if isinstance(item, list):
        return [printable(v) for v in item]
    if isinstance(item, float):
        return round(item, 6) if math.isfinite(item) else None
    return item


def paired_report(group, label, repeats):
    pairs = paired_rows(*group)
    clean = {c["goal"] for c, a, b in pairs if c["scope"] == "clean" and a.text == b.text == c["goal"]}
    groups = defaultdict(list)
    for pair in pairs:
        for name in groups_for(pair[0]):
            groups[name].append(pair)
    metrics = {}
    for name, items in groups.items():
        result = summarize(items, clean, repeats)
        result["coverage"] = coverage(name, items)
        result["accuracy_gate"] = accuracy_gate(name, result)
        metrics[name] = result
    return printable(dict(label=label, bootstrap=repeats, unit="ns", groups=metrics))


def print_paired(report):
    print("节奏", "分组", "原句", "尝试", "即时关开", "即时率%关开", "改对", "改错",
          "增幅pp", "95%区间pp", "字母关开", "仅字母对关开", "缺行关开", "空结果关开", "未完成关开", "未完成率%关开",
          "未改词可核", "未改词未知", "误改关开", "误改率%关开", "本组命中门槛", "速度", sep="\t")
    for name, result in report["groups"].items():
        hit, unchanged = result["immediate"], result["protected"]
        print(report["label"], name, result["sentences"], result["attempts"], hit["hits"],
              hit["rates_pct"], hit["fixed"], hit["lost"], hit["delta_pp"], hit["ci95_pp"],
              result["letters"]["hits"], result["letters_only"], result["absent"], result["blank"],
              result["failed"], result["failure_pct"],
              unchanged["known"], unchanged["unknown"], unchanged["changed"], unchanged["rates_pct"],
              result["accuracy_gate"], result["speed"], sep="\t")
    print("节奏", "分组", "指标", "次数", "未完成关开", "关P95", "开P95", "差值", "95%区间",
          "关P99", "开P99", "判定", "单位", sep="\t")
    for name, result in report["groups"].items():
        for kind, latency in result["latency"].items():
            a, b = latency["off"], latency["on"]
            print(report["label"], name, kind, a["n"], [a["incomplete"], b["incomplete"]],
                  a["p95_ns"], b["p95_ns"], latency["delta_p95_ns"], latency["ci95_ns"],
                  a["p99_ns"], b["p99_ns"], latency["status"], "ns", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs=3, action="append", required=True,
                        metavar=("CASES", "OFF", "ON"))
    parser.add_argument("--paired", action="store_true", help="按原句配对，需即时回放并输出行号")
    parser.add_argument("--label", help="配对组的冷暖状态与节奏标记")
    parser.add_argument("--json", type=Path, help="完整配对报告，未完成分位数为 null")
    parser.add_argument("--repeats", type=int, default=2000, help="按原句重采样的次数")
    args = parser.parse_args()
    if args.paired:
        if len(args.group) != 1 or args.repeats < 1:
            parser.error("一次配对一组，重采样次数须为正整数")
        result = paired_report(args.group[0], args.label or "unspecified", args.repeats)
        print_paired(result)
        if args.json:
            args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                 encoding="utf-8")
    else:
        report(args.group)

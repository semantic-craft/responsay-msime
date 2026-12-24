#!/usr/bin/env python3
"""比较相同输入节奏下只算当前键和同时提前算下一键的回放。"""

import argparse
import statistics
from collections import defaultdict
from math import ceil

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
            if len(off) != 10 or len(on) != 10:
                raise ValueError("两组回放都需要设置 TIMING=1 和 GAP_US=0")
            if off[2] != on[2]:
                raise ValueError("两组恢复的读音不同，请先核对逐条结果")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs=3, action="append", required=True,
                        metavar=("CASES", "OFF", "ON"))
    report(parser.parse_args().group)

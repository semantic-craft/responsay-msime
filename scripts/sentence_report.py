#!/usr/bin/env python3
"""比较 sentence_cases.py 的两次同序逐键回放。每句等权，三种噪声一起重采样。"""

import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path


def rows(path):
    with Path(path).open(encoding="utf-8") as file:
        yield from csv.reader(file, delimiter="\t")


def p95(samples):
    return sorted(samples)[math.ceil(len(samples) * 0.95) - 1] / 1_000_000


def interval(items):
    paired = defaultdict(list)
    for uid, old, new, _ in items:
        paired[uid].append(new - old)
    diffs = [sum(v) / len(v) for v in paired.values()]
    rng = random.Random(20261224)
    samples = sorted(
        100 * sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(5000)
    )
    return (round(samples[125], 2), round(samples[4874], 2))


def report(cases, baseline, prototype):
    samples = defaultdict(list)
    times = [[], []]
    last = [[], []]
    inputs = rows(cases)
    next(inputs)
    for case, before, after in zip(inputs, rows(baseline), rows(prototype), strict=True):
        goal, kind, clean, raw, _, uid = case
        for i, row in enumerate([before, after]):
            elapsed = [int(t) for t in row[1].split(",")]
            if len(elapsed) != len(raw):
                raise ValueError(f"{uid} 逐键时间数量不一致")
            times[i].extend(elapsed)
            last[i].append(elapsed[-1])
        pair = (uid, before[0] == goal, after[0] == goal, after[2] == clean)
        samples[kind].append(pair)
        if kind != "clean":
            bucket = "三错" if kind in ("neighbor3", "edge3", "dropPlus2") else "两错"
            samples[bucket].append(pair)
    print("类别 样本 基线整句 原型整句 原型读音 改对 改错 首选变化95%区间(百分点)")
    for kind, items in samples.items():
        _, a, b, pinyin = zip(*items)
        fixed = sum(v > u for u, v in zip(a, b))
        broken = sum(v < u for u, v in zip(a, b))
        print(kind, len(a), sum(a), sum(b), sum(pinyin), fixed, broken, interval(items))
    for label, data in [("逐键", times), ("末键", last)]:
        print(label, len(data[0]), "P95 ms", *map(p95, data))


if __name__ == "__main__":
    report(*sys.argv[1:])

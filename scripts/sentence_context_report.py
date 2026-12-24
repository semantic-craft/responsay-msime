#!/usr/bin/env python3
"""按原句对齐同一构建的对照、即时、异步上屏和完整模型诊断。"""

import argparse
from collections import defaultdict

from sentence_report import interval, p95, rows


def report(cases, baseline, diagnostic, replay):
    inputs = rows(cases)
    next(inputs)
    groups = defaultdict(list)
    keys = [[], []]
    last = [[], []]
    model, gap, poll = [], [], []
    for case, base, diag, actual in zip(
        inputs, rows(baseline), rows(diagnostic), rows(replay), strict=True
    ):
        goal, kind, clean, raw, _, uid = case
        if not (base[2] == diag[2] == actual[2]):
            raise ValueError(f"{uid} 恢复的读音不一致")
        for i, sample in enumerate((base, actual)):
            times = list(map(int, sample[1].split(",")))
            if len(times) != len(raw):
                raise ValueError(f"{uid} 逐键时间数量不一致")
            keys[i].extend(times)
            last[i].append(times[-1])
        if int(diag[4]):
            model.append(int(diag[4]))
        gap.append(int(actual[4]))
        poll.append(int(actual[7]))
        hit = goal in diag[5].split("|") or diag[0] == goal
        item = (uid, base[0] == goal, actual[3] == goal, actual[0] == goal, diag[3] == goal, hit)
        groups[kind].append(item)
        if kind == "clean":
            continue
        triple = kind in ("neighbor3", "edge3", "dropPlus2")
        groups["三错" if triple else "两错"].append(item)
        if triple and base[2] == clean and base[0] != goal:
            groups["三错音对字错"].append(item)
    print("类别 行数 原句数 对照 末键 空格 改对 改错 完整打分 候选命中 空格净变化95%区间(百分点)")
    for kind, values in groups.items():
        ids, old, new, fast, full, recall = zip(*values)
        better = sum(a < b for a, b in zip(old, new))
        worse = sum(a > b for a, b in zip(old, new))
        print(kind, len(values), len(set(ids)), sum(old), sum(fast), sum(new),
              better, worse, sum(full), sum(recall), interval([v[:4] for v in values]))
    print("逐键 P95 ms 对照和回放", *map(p95, keys))
    print("末键 P95 ms 对照和回放", *map(p95, last))
    print("P95 ms 回放间隔、空格取值、离线模型", p95(gap), p95(poll), p95(model) if model else "-")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "baseline", "diagnostic", "replay"):
        parser.add_argument(name)
    report(**vars(parser.parse_args()))

#!/usr/bin/env python3
"""只在离线评分时关联答案。GRAPH_TRACE 与 READY_POOL 分开回放，均不参与正式计时。"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sentence_report import rows


def traces(path):
    batch = None
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "ROW":
                if batch is not None:
                    yield batch
                batch = int(fields[1]), []
            elif batch is not None and fields[0] in {"EDGE", "READ", "RANK", "KEEP", "HOLD"}:
                batch[1].append(fields)
    if batch is not None:
        yield batch


def attempts(path, cases, *, offline=False):
    result = {}
    stages = {"offline"} if offline else {"main", "current", "forecast", "prefix", "early", "headOnly"}
    for row in rows(path):
        if len(row) != 13 or row[12] not in stages:
            raise ValueError(f"{path} 诊断类型不符，离线词图与即时候选须独立回放")
        if not offline and (row[0] != row[3] or (row[12] == "headOnly" and row[5])):
            raise ValueError(f"{path} 即时首选或候选快照不一致")
        key = int(row[10])
        if key in result or not 1 <= key <= len(cases) or row[11] != cases[key - 1][3]:
            raise ValueError(f"{path} 行号重复、越界或实按不匹配 {key}")
        result[key] = row
    return result


def nearest(goal, pool):
    by_distance = {}
    for text in sorted(set(pool) - {""}):
        if len(text) != len(goal):
            continue
        changed = [i for i, (a, b) in enumerate(zip(goal, text), 1) if a != b]
        by_distance.setdefault(len(changed), []).append([text, changed])
    return by_distance[min(by_distance)] if by_distance else []


def analysis(goal, clean, attempt, trace):
    path = {(0, 0, 0): ""}
    main, saved, ranks, blocked = set(), set(), {}, set()
    reading, changes = "", ""
    for row in trace:
        if row[0] == "EDGE":
            parent = tuple(map(int, row[4:7]))
            text = path[parent] + row[8]
            path[tuple(map(int, row[1:4]))] = text
            main.add(text)
        elif row[0] == "READ":
            reading, changes = row[1], row[3]
        elif row[0] == "RANK":
            ranks[row[4]] = int(row[2])
            if row[3] == "true":
                blocked.add(row[4])
        elif row[0] in ("KEEP", "HOLD"):
            saved.add(row[2])

    def prefix_lengths(items):
        return [n for n in range(1, len(goal) + 1) if goal[:n] in items]

    kept = prefix_lengths(saved)
    last = max(kept, default=0)
    next_word = goal[:last + 1] if last < len(goal) else ""
    pool = set(attempt[5].split("|")) - {""}
    if not reading:
        cause = "noReading"
    elif reading.replace("'", "") != clean:
        cause = "wrongReading"
    elif len(reading.split("'")) != len(goal):
        cause = "syllables"
    elif attempt[3] == goal:
        cause = "correct"
    elif goal in pool:
        cause = "order"
    elif not ranks:
        cause = "missingJob"
    elif last == len(goal):
        cause = "finalPrune"
    elif next_word not in ranks:
        cause = "notGenerated"
    elif next_word in blocked:
        cause = "filtered"
    else:
        cause = "cut"
    # 跨词可跳过某个单字前缀。分列报告第一次缺失和实际最后一次仍在束内的位置。
    return {
        "offline": cause, "syllables": reading, "changes": changes,
        "longestMain": max(prefix_lengths(main), default=0),
        "firstMissing": next((k for k in range(1, len(goal) + 1) if k not in kept), ""),
        "lastKept": last, "nextRank": ranks.get(next_word, ""), "lostPrefix": next_word,
        "allRanks": ",".join(str(ranks.get(goal[:k], "-")) for k in range(1, len(goal) + 1)),
        "nearest": json.dumps(nearest(goal, pool), ensure_ascii=False),
        "poolSize": len(pool), "offlineLeader": attempt[3],
    }


def deadline(goal, clean, immediate):
    if immediate is None or not immediate[3]:
        return "noResult"
    if immediate[3] == goal:
        return "correct"
    if immediate[2] and immediate[2] != clean:
        return "wrongReading"
    if not immediate[2] or not immediate[5]:
        return "insufficient"
    if goal in immediate[5].split("|"):
        return "inPoolWrong"
    return "notInPool"


def report(cases, offline, trace, ready=None, baseline=None):
    refs = list(rows(cases))[1:]
    by_id = attempts(offline, refs, offline=True)
    live = attempts(ready, refs) if ready else {}
    compare = attempts(baseline, refs) if baseline else {}
    if baseline and not ready:
        raise ValueError("需要相同节奏的两次 READY_POOL 回放")
    for i, (row, (seq, parts)) in enumerate(zip(refs, traces(trace), strict=True), 1):
        if i != seq or i not in by_id:
            raise ValueError(f"缺少对应的离线记录 {i}")
        goal, kind, clean, typed, _, uid = row[:6]
        data = {"row": i, "id": uid, "kind": kind, "goal": goal, "typed": typed}
        data.update(analysis(goal, clean, by_id[i], parts))
        if ready:
            a = live.get(i)
            cause = deadline(goal, clean, a)
            data.update(immediate=cause, stage=a[12] if a else "", leader=a[3] if a else "",
                        readyPoolSize=len(set(a[5].split("|")) - {""}) if a else "",
                        readyInPool=goal in a[5].split("|") if a and a[5] else "",
                        readyReading=a[2] if a else "", received=a is not None,
                        advanced=a[8] if a else "", offlineOnly=data["offline"] == "correct" and cause != "correct",
                        readyNearest=json.dumps(nearest(goal, a[5].split("|")) if a else [], ensure_ascii=False))
            if baseline:
                old = deadline(goal, clean, compare.get(i))
                data.update(before=old, fixed=old != "correct" == cause, lost=old == "correct" != cause)
        yield data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cases", "offline", "trace", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    output = list(report(args.cases, args.offline, args.trace, args.ready, args.baseline))
    if not output:
        raise ValueError("无可用的评分记录")
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    for key in ("offline", "immediate", "fixed", "lost"):
        if key in output[0]:
            print(key, dict(Counter(row[key] for row in output)))


if __name__ == "__main__":
    main()

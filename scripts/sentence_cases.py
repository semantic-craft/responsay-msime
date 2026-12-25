#!/usr/bin/env python3
"""从仓库有分词标注的语料分区抽取整句，固定扰动生成顺序，输出给 Rust 回放。"""

import argparse
import csv
import itertools
import random
import re
import sys
from pathlib import Path


def sentences(parts=("test",)):
    root = Path(__file__).resolve().parents[1] / "resources/eval"
    for source in ["typing-chat-v1.tsv", "typing-tatoeba-v1.tsv"]:
        for row in (root / source).read_text(encoding="utf-8").splitlines():
            fields = row.split("\t")
            if len(fields) < 5 or fields[2] not in parts:
                continue
            tokens = fields[4].split()
            while tokens and tokens[-1].startswith("~"):
                tokens.pop()
            if not all(re.fullmatch(r"[一-鿿]+=[a-z']+", t) for t in tokens):
                continue
            words = [t.split("=") for t in tokens]
            goal = "".join(t[0] for t in words)
            if 8 <= len(goal) <= 24:
                yield fields[0], goal, words


def cases(batch):
    rng = random.Random(20261224)
    # 后续选词复核排除前两批的全部原句，按同一规则生成新扰动。
    fresh = batch in (3, 4, 5)
    rows = list(sentences(("dev", "warmup"))) if fresh else list(sentences())
    rng.shuffle(rows)
    excluded = {g for _, g, _ in sentences()} if fresh else set()
    # 第四批只用于全程逐键回放，接着第三批同一打乱顺序再取三十二句。第五批接着取一百句，单独检查泛化。
    start, stop = {3: (0, 200), 4: (200, 232), 5: (232, 332)}.get(batch, ((batch - 1) * 200, batch * 200))
    seen = set()
    keyboard = " qwertyuiop asdfghjkl zxcvbnm "
    for uid, goal, words in rows:
        offsets = []
        raw = ""
        for i, (word, spelling) in enumerate(words):
            letters = spelling.replace("'", "")
            if 0 < i < len(words) - 1 and len(word) >= 2 and len(letters) >= 4:
                offsets.append(range(len(raw), len(raw) + len(letters)))
            raw += letters
        if goal in excluded or goal in seen or not offsets or len(raw) > 128:
            continue
        seen.add(goal)
        span = rng.choice(offsets)
        sites = rng.sample(span, 3)
        changed = list(raw)
        group = [(goal, "clean", raw, raw, 0, uid)]
        for n, pos in enumerate(sites, 1):
            key = keyboard.index(raw[pos])
            changed[pos] = rng.choice((keyboard[key - 1] + keyboard[key + 1]).strip())
            if n >= 2:
                typed = "".join(changed)
                for kind in ("neighbor", "edge"):
                    group.append((goal, kind + str(n), raw, typed, span.start, uid))
                dropped = typed[:sites[0]] + typed[sites[0] + 1 :]
                group.append((goal, "dropPlus" + str(n - 1), raw, dropped, span.start, uid))
        if len(seen) > start:
            yield from group
        if len(seen) == stop:
            return
    raise ValueError("满足条件的句子不足")


# 前六列保持历史格式。完整清单只用于事后评分，回放副本只含实按字母和触点。
HEADER = "goal kind clean typed index id dx scope errors family target start end edits affected protected".split()
KEYS = " qwertyuiop asdfghjkl zxcvbnm "


def swap_sites(raw, span, count, rng):
    """交换占相邻两键。优先保留恰跨 64/65 的边界，不能做三次时不伪造变体。"""
    valid = [i for i in span[:-1] if raw[i] != raw[i + 1]]
    choices = [c for c in itertools.combinations(valid, count)
               if all(b > a + 1 for a, b in zip(c, c[1:]))]
    return rng.choice([c for c in choices if 63 in c] or choices) if choices else ()


def distance(a, b):
    """最优字符串对齐距离，交换计一次。排除三次操作相互抵消后只需一两次的情形。"""
    while a and b and a[0] == b[0]:
        a, b = a[1:], b[1:]
    while a and b and a[-1] == b[-1]:
        a, b = a[:-1], b[:-1]
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a):
        row = [i + 1]
        for j, y in enumerate(b):
            d = min(prev[j + 1] + 1, row[-1] + 1, prev[j] + (x != y))
            if i and j and x == b[j - 1] and y == a[i - 1]:
                d = min(d, older[j - 1] + 1)
            row.append(d)
        older, prev = prev, row
    return prev[-1]


def neighbor(key, rng):
    k = KEYS.index(key)
    return rng.choice((KEYS[k - 1] + KEYS[k + 1]).strip())


def variants(clean, spans, target, scope, rng):
    span = spans[target]
    others = [s for s in spans if s != span]
    cross = scope == "cross"
    # 用相同落键生成键心、偏移和漏一键加替换。分散组的每次操作来自不同词。
    for _ in range(64):
        if cross:
            sites = [rng.choice(s) for s in (others[0], others[-1], span)]
        else:
            sites = rng.sample(span, 3)
        substitutions = {i: neighbor(clean[i], rng) for i in sites}
        if all(distance(clean, perturb(clean, edits, False)[0]) == n for n in (2, 3)
               for edits in ({i: substitutions[i] for i in sites[:n]},
                             {i: "drop" if i == sites[0] else substitutions[i] for i in sites[:n]})):
            break
    else:
        raise ValueError("无法在固定位置产生有效的两错、三错")
    for n in (2, 3):
        chosen = sites[:n]
        for family in ("neighbor", "edge", "drop", "repeat", "mixed"):
            edits = {i: family if family in ("drop", "repeat") else substitutions[i] for i in chosen}
            if family == "mixed":
                edits[sites[0]] = "drop"
            yield n, family, edits
        for family in ("swap", "swapMix"):
            for _ in range(32):
                count = n if family == "swap" else 1
                if cross:
                    available = [(s, p[0]) for s in spans if (p := swap_sites(clean, s, 1, rng))]
                    if len(available) < count:
                        break
                    selected = rng.sample(available, count)
                    positions = [i for _, i in selected]
                    rest = [rng.choice(s) for s in spans if s != selected[0][0]]
                else:
                    positions = swap_sites(clean, span, count, rng)
                    if not positions:
                        break
                    rest = [i for i in span if i not in (positions[0], positions[0] + 1)]
                edits = {i: "swap" for i in positions}
                if family == "swapMix":
                    dropped, extra = rng.sample(rest, 2)
                    edits[dropped] = "drop"
                    if n == 3:
                        edits[extra] = neighbor(clean[extra], rng)
                if distance(clean, perturb(clean, edits, False)[0]) == n:
                    yield n, family, edits
                    break


def perturb(clean, edits, edge):
    typed, dx = [], []
    for i, letter in enumerate(clean):
        op = edits.get(i)
        if op == "drop" or edits.get(i - 1) == "swap":
            continue
        if op == "swap":
            replacement = clean[i + 1] + letter
        elif op == "repeat":
            replacement = letter * 2
        else:
            replacement = op or letter
        typed.extend(replacement)
        dx.extend([(KEYS.index(letter) - KEYS.index(k)) * 9 if edge else 0 for k in replacement])
    return "".join(typed), ",".join(map(str, dx))


def heldout_cases(row):
    """读入造错前固定的词序和逐字读音，编辑坐标始终指向原始字母。"""
    uid, target = row["id"], int(row["target_index"])
    words, spans, chars = [], [], []
    clean = goal = ""
    for token in row["tokens"].split():
        word, pinyin = token.split("=")
        if not (re.fullmatch("[一-鿿]+", word) and re.fullmatch("[a-z]+('[a-z]+)*", pinyin)
                and len(pinyin.split("'")) == len(word)):
            raise ValueError(f"{uid} 每字须有一个拼音")
        letters = pinyin.replace("'", "")
        spans.append(range(len(clean), len(clean) + len(letters)))
        chars.append((len(goal), len(goal) + len(word)))
        words.append(word)
        clean += letters
        goal += word
    if not (0 <= target < len(words) and len(words) >= 3 and len(words[target]) >= 2
            and len(spans[target]) >= 4 and 10 <= len(goal) and len(clean) <= 125):
        raise ValueError(f"{uid} 目标词、分词或句长不满足条件")
    span = spans[target]
    for scope in ("clean", "same", "cross"):
        rng = random.Random("sentence-20261224-" + uid + scope)
        changes = [(0, "clean", {})] if scope == "clean" else variants(clean, spans, target, scope, rng)
        for n, family, edits in changes:
            typed, dx = perturb(clean, edits, family == "edge")
            affected = set(edits) | {i + 1 for i, op in edits.items() if op == "swap"}
            unchanged = [f"{a}:{b}" for s, (a, b) in zip(spans, chars)
                         if affected.isdisjoint(s)]
            name = "dropPlus" if family == "mixed" else family
            if scope == "cross":
                name += "Cross"
            if n:
                name += str(n - (family == "mixed"))
            encoded = ",".join(f"{i}:{op}" for i, op in sorted(edits.items()))
            index = min(affected) if scope == "cross" else span.start if n else 0
            bucket = "mixed" if family == "swapMix" else family
            yield (goal, name, clean, typed, index, uid, dx, scope, n, bucket,
                   words[target], span.start, span.stop, encoded, len(affected), ",".join(unchanged))


def generate(source, subset, anonymous):
    with source.open(encoding="utf-8") as file:
        records = list(csv.DictReader(file, delimiter="\t"))
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("输入清单为空或原句编号重复")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(HEADER[:7] if anonymous else HEADER)
    seen = set()
    for record in records:
        for row in heldout_cases(record):
            if row[1] == "clean":
                if row[0] in seen:
                    raise ValueError(f"{record['id']} 原句重复")
                seen.add(row[0])
            elif subset == "compact" and row[1] not in ("edge3", "neighbor3", "dropPlus2"):
                continue
            writer.writerow(("", "", "", row[3], "", "", row[6]) if anonymous else row)


def replay_row(row):
    """旧批次先冻结逐键落点。离线诊断与即时回放只接收相同的实按和落点。"""
    if len(row) < 6 or not re.fullmatch("[a-z]+", row[3]):
        raise ValueError("实按串无效")
    _, kind, clean, typed, start, _ = row[:6]
    if len(row) > 6 and row[6]:
        values = [int(n) for n in row[6].split(",")]
    elif kind.startswith("edge"):
        if len(typed) != len(clean) or not 0 <= int(start) < len(typed):
            raise ValueError("旧样本的偏移与实按串不匹配")
        values = [9 * (KEYS.index(left) - KEYS.index(right)) if i >= int(start) else 0
                  for i, (left, right) in enumerate(zip(clean, typed))]
    else:
        values = [0] * len(typed)
    if len(values) != len(typed) or any(abs(dx) > 10 for dx in values):
        raise ValueError("逐键落点无效")
    return ("", "", "", typed, "", "", ",".join(map(str, values)))


def replay_from(source):
    with source.open(encoding="utf-8", newline="") as file:
        records = csv.reader(file, delimiter="\t")
        if next(records, [])[:6] != HEADER[:6]:
            raise ValueError("回放清单表头不匹配")
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER[:7])
        for row in records:
            writer.writerow(replay_row(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--batch", type=int, choices=[1, 2, 3, 4, 5], default=1)
    data.add_argument("--replay-from", type=Path, help="从已有评分清单生成匿名回放")
    data.add_argument("--source", type=Path, help="独立清单，含 id、target_index、tokens")
    parser.add_argument("--subset", choices=["all", "compact"], default="all")
    parser.add_argument("--anonymous", action="store_true", help="移除目标信息后供回放读取")
    args = parser.parse_args()
    if args.replay_from:
        if args.subset != "all":
            parser.error("--replay-from 保留原有行号，不支持 --subset")
        replay_from(args.replay_from)
    elif args.source:
        generate(args.source, args.subset, args.anonymous)
    elif args.anonymous or args.subset != "all":
        parser.error("--anonymous 和 --subset 需要 --source")
    else:
        print(*HEADER[:6], sep="\t")
        for case in cases(args.batch):
            print(*case, sep="\t")

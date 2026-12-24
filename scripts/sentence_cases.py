#!/usr/bin/env python3
"""从仓库有分词标注的语料分区抽取整句，固定扰动生成顺序，输出给 Rust 回放。"""

import argparse
import random
import re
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=[1, 2, 3, 4, 5], default=1)
    args = parser.parse_args()
    print("goal", "kind", "clean", "typed", "index", "id", sep="\t")
    for case in cases(args.batch):
        print(*case, sep="\t")

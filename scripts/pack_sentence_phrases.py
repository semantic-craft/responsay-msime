#!/usr/bin/env python3
"""离线构建字序表。只接受固定的公开训练语料、万象简体语法表和 msime 拼音字典，无网络访问。

语料来自 https://huggingface.co/datasets/silver/lccc/tree/5bd582fa28cd7143f2f9c852e08e23089d677c44
模型来自 https://github.com/amzxyz/rime-wanxiang-data/releases/tag/LTS
构建需要 rustc 和约 3 GiB 临时内存。运行时只打开最后的只读文件。
"""
import argparse
import gzip
import hashlib
import itertools
import json
import struct
from collections import Counter, defaultdict
import subprocess
import tempfile
from pathlib import Path


CHAT = "2162e0ed923fba62329cabf7e1493fbe59248afc94a62508e4abdea61e624627"
GRAMMAR = "f524299e34277883f36068ec2cd036bac91d16656c39f66279c91408aa0a742b"
LEXICON = "498a5806336c078db08b8282969b70add6adefb4bb4a8e0decfd8c87d38250a8"
PACK = "a7bf9e0615a0686264608e4922e1b188f304d8b85d302d2c32fbfa1ff8438df0"


def checked(path: Path, size: int, digest: str) -> Path:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"{path.name} 必须是指定长度的普通文件")
    with path.open("rb") as source:
        h = hashlib.sha256()
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"{path.name} 与指定版本摘要不符")
    return path.resolve()


def readings(path: Path) -> dict[int, bytes]:
    """在固定的 msime 词库中取每个单字权重最大的完整读音，同分取最先出现的键。"""
    raw = path.read_bytes()
    sections = [
        memoryview(raw)[at : at + length]
        for at, length in struct.iter_unpack("<QQ", raw[64 : 64 + 6 * 16])
    ]
    keys, words, entries, hanzi = sections[2:]
    chosen = {}
    # 末条仅用来标定上一条的结束位置。
    offsets = struct.iter_unpack("<III", words)
    start, first, _ = next(offsets)
    for end, last, _ in offsets:
        letters = bytes(keys[start:end])
        if 1 <= len(letters) <= 6 and letters.isalpha() and letters.islower():
            for packed, weight in struct.iter_unpack("<II", entries[8 * first : 8 * last]):
                at, size = packed >> 8, (packed & 255) >> 1
                if size != 3:
                    continue
                ch = bytes(hanzi[at : at + size]).decode("utf-8")
                if len(ch) != 1 or not "一" <= ch <= "\u9fff":
                    continue
                code = ord(ch) - 0x4DFF
                if code not in chosen or weight > chosen[code][0]:
                    chosen[code] = weight, letters
        start, first = end, last
    return {code: v[1] for code, v in chosen.items()}


def endings(bounds: Path, lexicon: Path) -> bytes:
    """用训练语料中句尾两个字的读音，统计给定末三键时下一、两键的顺序。
    同分按字母顺序，稀疏行用末两键回退。表只指定后台尝试顺序，不参与打分。
    """
    by_id = readings(lexicon)
    ranks = defaultdict(Counter)
    for key, count in struct.iter_unpack("<QI", bounds.read_bytes()):
        if key >> 32 != 1:
            continue
        a = by_id.get(key & 32767)
        b = by_id.get((key >> 15) & 32767)
        if a and b:
            text = a + b
            for past in (3, 2):
                for future in (1, 2):
                    if len(text) >= past + future:
                        suffix = text[-future:]
                        ranks[(text[-past - future : -future], future)][suffix] += count
    order = {k: sorted(v, key=lambda x: (-v[x], x)) for k, v in ranks.items()}

    def top(prefix, width, limit):
        suffixes = list(order.get((prefix, width), ()))
        for tail in order.get((prefix[1:], width), ()):
            if len(suffixes) >= limit:
                break
            if tail not in suffixes:
                suffixes.append(tail)
        return b"".join(suffixes[:limit]).ljust(width * limit, b"\0")

    index = bytearray()
    rows = {}
    for letters in itertools.product(range(97, 123), repeat=3):
        prefix = bytes(letters)
        row = top(prefix, 1, 6) + top(prefix, 2, 4)
        index.extend(struct.pack("<H", rows.setdefault(row, len(rows))))
    return bytes(index) + b"".join(rows)


def build(directory: Path, output: Path, lexicon: Path | None = None) -> None:
    pinyin = checked(lexicon or directory / "msime-pinyin.mmap", 57892664, LEXICON)
    chat = checked(directory / "lccc_base_train.jsonl.gz", 369854377, CHAT)
    grammar = checked(directory / "wanxiang-lts-zh-hans.gram", 383997996, GRAMMAR)
    if output.name != "sentence.local":
        raise ValueError("输出文件名必须为 sentence.local")
    source = Path(__file__).resolve().parent / "sentence_phrases" / "main.rs"
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        compiler = Path(tmp).resolve() / "build"
        subprocess.run(["rustc", "-O", "--edition=2021", source, "-o", compiler], check=True)
        with subprocess.Popen([compiler, grammar], stdin=subprocess.PIPE, cwd=tmp) as job:
            with gzip.open(chat, "rt", encoding="utf-8") as lines, job.stdin as pipe:
                for line in lines:
                    turns = json.loads(line)
                    for turn in turns:
                        pipe.write(turn.encode("utf-8") + b"\n")
            if job.wait() != 0:
                raise RuntimeError("字序统计失败")
        with (Path(tmp) / "sentence.local").open("ab") as file:
            file.write(endings(Path(tmp) / "bounds.bin", pinyin))
        ready = checked(Path(tmp) / "sentence.local", 8393488, PACK)
        ready.replace(output)
        print(f"{PACK}  {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lexicon", type=Path, help="默认为输入目录的 msime-pinyin.mmap")
    args = parser.parse_args()
    build(args.input_dir, args.output, args.lexicon)


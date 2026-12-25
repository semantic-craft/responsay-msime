#!/usr/bin/env python3
"""离线编译法言自有精简只读搭配表（sentence.colloc）。

只接受钉住摘要的开源万象简体 LTS 语法表（wanxiang-lts-zh-hans.gram）与 msime 拼音词库（msime-pinyin.mmap）。
零网络访问、零 Rime 运行时依赖、零 .lokeypack 依赖、零评测数据参与。
输出末尾附 32 字节整包 SHA-256 自校验摘要，运行时仅只读 mmap 映射。
"""
import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

GRAMMAR = "f524299e34277883f36068ec2cd036bac91d16656c39f66279c91408aa0a742b"
LEXICON = "498a5806336c078db08b8282969b70add6adefb4bb4a8e0decfd8c87d38250a8"


def checked(path: Path, size: int, digest: str) -> Path:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"{path.name} 必须是指定长度（{size} 字节）的普通文件")
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"{path.name} 与钉住版本摘要不符")
    return path.resolve()


def build(grammar_path: Path, lexicon_path: Path, output: Path) -> None:
    if output.name != "sentence.colloc":
        raise ValueError("输出文件名必须为 sentence.colloc")
    grammar = checked(grammar_path, 383997996, GRAMMAR)
    pinyin = checked(lexicon_path, 57892664, LEXICON)
    source = Path(__file__).resolve().parent / "sentence_collocations" / "main.rs"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp_dir = Path(tmp).resolve()
        compiler = tmp_dir / "build_colloc"
        staged = tmp_dir / "sentence.colloc"
        subprocess.run(["rustc", "-O", "--edition=2021", str(source), "-o", str(compiler)], check=True)
        subprocess.run([str(compiler), str(grammar), str(pinyin), str(staged)], check=True)
        payload = staged.read_bytes()
        if not payload.startswith(b"MSQCLM01"):
            raise RuntimeError("生成的搭配表魔数异常")
        body_digest = hashlib.sha256(payload).digest()
        with staged.open("ab") as f:
            f.write(body_digest)
        full_digest = hashlib.sha256(staged.read_bytes()).hexdigest()
        size = staged.stat().st_size
        staged.replace(output)
        print(f"{full_digest}  {size}  {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grammar", type=Path, required=True, help="wanxiang-lts-zh-hans.gram 路径")
    parser.add_argument("--lexicon", type=Path, required=True, help="msime-pinyin.mmap 路径")
    parser.add_argument("output", type=Path, help="输出 sentence.colloc 路径")
    args = parser.parse_args()
    build(args.grammar, args.lexicon, args.output)


if __name__ == "__main__":
    main()

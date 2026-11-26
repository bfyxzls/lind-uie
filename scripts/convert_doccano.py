"""包装/指引：把 doccano 导出数据转成 UIE 训练文件。

官方转换脚本随 PaddleNLP 版本变化，本脚本做两件事：
1. 检查标注文件是否存在、是否像 JSONL
2. 若本机已配置官方 doccano.py，则代为调用；否则打印可复制命令

用法：
    python scripts/convert_doccano.py --doccano_file data/annotated/doccano_ext.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert doccano export for UIE")
    parser.add_argument(
        "--doccano_file",
        default=str(ROOT / "data" / "annotated" / "doccano_ext.json"),
        help="doccano JSONL(relation) export file",
    )
    parser.add_argument(
        "--save_dir",
        default=str(ROOT / "data"),
        help="Output directory for train/dev/test",
    )
    parser.add_argument("--splits", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    parser.add_argument("--negative_ratio", type=int, default=5)
    parser.add_argument(
        "--official_script",
        default=os.getenv("UIE_DOCCANO_SCRIPT", ""),
        help="Path to PaddleNLP official doccano.py",
    )
    return parser.parse_args()


def validate_jsonl(path: Path) -> int:
    if not path.exists():
        raise SystemExit(f"找不到标注文件: {path}")
    count = 0
    with path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"第 {line_no} 行不是合法 JSON: {exc}") from exc
            if "text" not in obj:
                raise SystemExit(f"第 {line_no} 行缺少 text 字段")
            if "entities" not in obj:
                raise SystemExit(
                    f"第 {line_no} 行缺少 entities。请确认导出类型为 JSONL(relation)。"
                )
            count += 1
    if count == 0:
        raise SystemExit("标注文件为空")
    return count


def main() -> None:
    args = parse_args()
    doccano_file = Path(args.doccano_file)
    n = validate_jsonl(doccano_file)
    print(f"校验通过：共 {n} 条标注样本")

    official = Path(args.official_script) if args.official_script else None
    cmd = [
        sys.executable,
        str(official) if official else "doccano.py",
        "--doccano_file",
        str(doccano_file),
        "--save_dir",
        str(args.save_dir),
        "--splits",
        str(args.splits[0]),
        str(args.splits[1]),
        str(args.splits[2]),
        "--task_type",
        "ext",
        "--negative_ratio",
        str(args.negative_ratio),
        "--seed",
        "1000",
    ]

    if official and official.exists():
        print("调用官方脚本:")
        print(" ", " ".join(cmd))
        subprocess.check_call(cmd)
        print(f"完成。请检查 {args.save_dir} 下的 train.txt / dev.txt / test.txt")
        return

    print("\n未配置官方 doccano.py，请任选其一：")
    print("1) 设置环境变量 UIE_DOCCANO_SCRIPT 指向 PaddleNLP 的 doccano.py 后重跑")
    print("2) 手动执行（参数名以你本地脚本 --help 为准）：\n")
    print(" ".join(cmd))
    print("\n详细步骤见 docs/06-模型微调.md")


if __name__ == "__main__":
    main()

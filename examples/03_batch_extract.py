"""批量抽取：从文本文件逐行抽取并写出 JSONL。

用法：
    python examples/03_batch_extract.py --schema configs/schemas/expense.json --input data/samples/expense.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.uie_service import UIEExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch UIE extraction")
    parser.add_argument("--schema", required=True, help="Schema JSON path")
    parser.add_argument("--input", required=True, help="Input txt, one text per line")
    parser.add_argument(
        "--output",
        default=str(ROOT / "output" / "predictions.jsonl"),
        help="Output JSONL path",
    )
    parser.add_argument("--task-path", default=None, help="Fine-tuned model directory")
    parser.add_argument("--model", default=None, help="Base model name, e.g. uie-base")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extractor = UIEExtractor.from_schema_file(
        args.schema,
        model=args.model,
        task_path=args.task_path,
    )

    lines = Path(args.input).read_text(encoding="utf-8").splitlines()
    texts = [line.strip() for line in lines if line.strip()]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, text in enumerate(texts, start=1):
            result = extractor.extract(text)
            row = result.to_dict()
            row["id"] = str(idx)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{idx}/{len(texts)}] done, need_human_review={result.need_human_review}")

    print(f"已写入: {out_path}")


if __name__ == "__main__":
    main()

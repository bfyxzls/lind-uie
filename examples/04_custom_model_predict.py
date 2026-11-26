"""使用微调后的模型做预测。

用法：
    python examples/04_custom_model_predict.py --task_path checkpoint/model_best --schema configs/schemas/expense.json --text "10月22日从公司到首都机场38元过路费"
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
    parser = argparse.ArgumentParser(description="Predict with a fine-tuned UIE model")
    parser.add_argument("--task_path", required=True, help="Fine-tuned model directory")
    parser.add_argument("--schema", required=True, help="Schema JSON path")
    parser.add_argument("--text", required=True, help="Input text")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_path = Path(args.task_path)
    if not task_path.exists():
        raise SystemExit(
            f"找不到模型目录: {task_path}\n"
            "请先按 docs/06-模型微调.md 完成训练，或确认路径是否正确。"
        )

    extractor = UIEExtractor.from_schema_file(args.schema, task_path=str(task_path))
    result = extractor.extract(args.text)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

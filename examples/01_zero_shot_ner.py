"""零样本实体抽取演示：报销短文本。

用法（在项目根目录）：
    python examples/01_zero_shot_ner.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.uie_service import UIEExtractor


def main() -> None:
    extractor = UIEExtractor.from_schema_file(ROOT / "configs" / "schemas" / "expense.json")
    samples = (ROOT / "data" / "samples" / "expense.txt").read_text(encoding="utf-8").splitlines()
    samples = [line.strip() for line in samples if line.strip()]

    print(f"模型: {extractor.model}")
    print(f"Schema: {extractor.schema}")
    print("-" * 60)

    for text in samples:
        result = extractor.extract(text)
        print(f"文本: {text}")
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        print("-" * 60)


if __name__ == "__main__":
    main()

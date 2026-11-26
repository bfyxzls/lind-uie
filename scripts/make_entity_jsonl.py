"""从简易 CSV 生成实体任务的 doccano 风格 JSONL（无关系）。

CSV 表头固定为：
    text,label,start,end

同一条 text 可多行（多个实体）。start/end 为 Python 切片风格。

用法：
    python scripts/make_entity_jsonl.py --csv data/raw/demo_entities.csv --output data/annotated/doccano_ext.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List


def main() -> None:
    parser = argparse.ArgumentParser(description="CSV -> entity JSONL for UIE")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    grouped: "OrderedDict[str, List[dict]]" = OrderedDict()
    with Path(args.csv).open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        required = {"text", "label", "start", "end"}
        if not required.issubset(reader.fieldnames or []):
            raise SystemExit(f"CSV 表头必须包含: {sorted(required)}")
        for row in reader:
            text = row["text"]
            grouped.setdefault(text, []).append(
                {
                    "label": row["label"],
                    "start_offset": int(row["start"]),
                    "end_offset": int(row["end"]),
                }
            )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    entity_id = 1
    with out.open("w", encoding="utf-8") as fout:
        for idx, (text, ents) in enumerate(grouped.items(), start=1):
            entities = []
            for ent in ents:
                span = text[ent["start_offset"] : ent["end_offset"]]
                if not span:
                    raise SystemExit(
                        f"文本「{text}」上偏移 [{ent['start_offset']}:{ent['end_offset']}] 为空"
                    )
                entities.append(
                    {
                        "id": entity_id,
                        "start_offset": ent["start_offset"],
                        "end_offset": ent["end_offset"],
                        "label": ent["label"],
                    }
                )
                entity_id += 1
            obj = {
                "id": idx,
                "text": text,
                "entities": entities,
                "relations": [],
            }
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"已生成 {len(grouped)} 条 -> {out}")


if __name__ == "__main__":
    main()

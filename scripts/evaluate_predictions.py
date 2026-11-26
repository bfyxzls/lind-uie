"""简易字段级评估：对比预测 JSONL 与标准答案 JSONL。

标准答案格式（每行）：
{"id":"1","text":"...","fields":{"时间":["10月16日"],"出发地":["杭州"]}}

预测格式可用 examples/03_batch_extract.py 的输出，或手工整理为：
{"id":"1","fields":{"时间":[{"value":"10月16日"}]}}
也兼容 {"fields":{"时间":["10月16日"]}}

用法：
    python scripts/evaluate_predictions.py --gold data/samples/expense_gold.jsonl --pred output/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


def load_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = str(obj.get("id") or obj.get("text") or line_no)
            rows[key] = obj
    return rows


def normalize_values(fields: Dict[str, Any]) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = {}
    for name, values in (fields or {}).items():
        bucket: Set[str] = set()
        for value in values or []:
            if isinstance(value, dict):
                text = value.get("value") or value.get("text") or ""
            else:
                text = str(value)
            text = text.strip()
            if text:
                bucket.add(text)
        result[name] = bucket
    return result


def score_pair(
    gold_fields: Dict[str, Set[str]], pred_fields: Dict[str, Set[str]]
) -> Tuple[int, int, int]:
    """Return tp, fp, fn over field values."""
    tp = fp = fn = 0
    names = set(gold_fields) | set(pred_fields)
    for name in names:
        g = gold_fields.get(name, set())
        p = pred_fields.get(name, set())
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    return tp, fp, fn


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate UIE field-level predictions")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", required=True)
    args = parser.parse_args()

    gold_rows = load_jsonl(Path(args.gold))
    pred_rows = load_jsonl(Path(args.pred))

    total_tp = total_fp = total_fn = 0
    per_field = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    missing_pred = 0

    for key, gold in gold_rows.items():
        gold_fields = normalize_values(gold.get("fields", {}))
        pred = pred_rows.get(key)
        if pred is None:
            missing_pred += 1
            # all gold values are false negatives
            for name, values in gold_fields.items():
                per_field[name]["fn"] += len(values)
                total_fn += len(values)
            continue

        pred_fields = normalize_values(pred.get("fields", {}))
        tp, fp, fn = score_pair(gold_fields, pred_fields)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        names = set(gold_fields) | set(pred_fields)
        for name in names:
            g = gold_fields.get(name, set())
            p = pred_fields.get(name, set())
            per_field[name]["tp"] += len(g & p)
            per_field[name]["fp"] += len(p - g)
            per_field[name]["fn"] += len(g - p)

    def fmt(tp: int, fp: int, fn: int) -> str:
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        return f"P={precision:.4f} R={recall:.4f} F1={f1:.4f} (tp={tp}, fp={fp}, fn={fn})"

    print("=== Overall ===")
    print(fmt(total_tp, total_fp, total_fn))
    if missing_pred:
        print(f"警告: 有 {missing_pred} 条 gold 在 pred 中找不到（按 id/text 对齐）")

    print("\n=== Per field ===")
    for name in sorted(per_field):
        s = per_field[name]
        print(f"[{name}] {fmt(s['tp'], s['fp'], s['fn'])}")


if __name__ == "__main__":
    main()

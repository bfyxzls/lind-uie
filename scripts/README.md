# 脚本说明

| 脚本 | 作用 |
| --- | --- |
| `convert_doccano.py` | 校验 doccano 导出，并调用/提示官方转换命令 |
| `evaluate_predictions.py` | 字段级 P/R/F1 简易评估（不依赖 Paddle） |
| `make_entity_jsonl.py` | 从 CSV 生成实体 JSONL（临时方案，正式请用 doccano） |

示例：

```powershell
python scripts/make_entity_jsonl.py --csv data/raw/demo_entities.csv --output data/annotated/doccano_ext.json
python scripts/convert_doccano.py --doccano_file data/annotated/doccano_ext.json
python scripts/evaluate_predictions.py --gold data/samples/expense_gold.jsonl --pred output/predictions.jsonl
```

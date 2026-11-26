# 示例脚本说明

在项目根目录执行。

| 脚本 | 作用 | 是否需要已安装 PaddleNLP |
| --- | --- | --- |
| `01_zero_shot_ner.py` | 报销实体零样本演示 | 是 |
| `02_zero_shot_relation.py` | 合同关系零样本演示 | 是 |
| `03_batch_extract.py` | 批量抽取并写 JSONL | 是 |
| `04_custom_model_predict.py` | 加载微调模型预测 | 是（且需有 checkpoint） |
| `05_fastapi_server.py` | 最小 HTTP 服务 | 是 + fastapi/uvicorn |

推荐顺序：`01` → `03` →（微调后）`04` → `05`。

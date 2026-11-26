# Schema 配置说明

每个业务一条 JSON：

| 字段 | 含义 |
| --- | --- |
| `name` | 业务名，接口里用它引用 |
| `version` | 版本，便于回滚 |
| `task` | `entity` 或 `relation` |
| `schema` | 传给 UIE 的抽取目标 |
| `required_fields` | 业务必填（用于是否转人工） |
| `prob_threshold` | 默认置信度阈值 |

新增业务：复制一份改名字即可，并在 `data/samples/` 放几条样例文本。

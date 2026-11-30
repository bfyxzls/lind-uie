# FAQ

## 先看这张图：报错时怎么查

```mermaid
flowchart TD
  A[出问题了] --> B{哪一类?}
  B -->|装不上 / SSL| C[Q0.1 / Q1.2<br/>镜像与 trusted-host]
  B -->|import 失败| D[Q1 / Q1.1<br/>依赖版本锁]
  B -->|找不到 pdmodel| E[Q2.1<br/>降到 paddle 2.6.x]
  B -->|模型下不来| F[Q2<br/>download_uie_model.py]
  B -->|doccano 导入卡住| G[Q0<br/>再开 doccano task]
  B -->|抽取效果差| H[回 03/04/05<br/>Schema→零样本→标注]
```

## 安装与运行

### Q0. doccano 上传后一直 `{"ready":false,"result":null,"error":null}`

导入/导出是异步任务。请**另开一个终端**，激活同一虚拟环境后执行：

```powershell
doccano task
```

保持该窗口不关，再回到网页重新 Import。  
同时确认上传类型选 **TextLine**，txt 为 UTF-8、一行一条。

### Q0.1 `doccano init` 报 `marshmallow` 没有 `__version_info__`

`marshmallow 4.x` 与 `doccano==1.6.2` 不兼容。执行：

```powershell
pip install "marshmallow>=3.13,<4"
doccano init
```

更稳妥：单独建 `.venv-doccano` 安装 doccano，不要和 UIE 的 `.venv` 混用。见 [02-环境安装.md](02-环境安装.md) 第 8 节。

### Q1. `ModuleNotFoundError: No module named 'paddlenlp'`

虚拟环境没激活，或装到别的 Python 了。

```powershell
.\.venv\Scripts\Activate.ps1
pip show paddlenlp
python -c "import paddlenlp; print(paddlenlp.__version__)"
```

### Q1.1 `cannot import name 'repo_type_and_id_from_hf_id' from 'huggingface_hub'`

依赖版本打架（常见于 `huggingface_hub` / `datasets` 过新）。在虚拟环境中执行：

```powershell
pip install "huggingface_hub>=0.23,<0.24" "datasets>=2.14,<3"
python -c "from paddlenlp import Taskflow; print('OK')"
```

本仓库 `requirements.txt` 已锁定兼容范围。

### Q1.2 `SSL: CERTIFICATE_VERIFY_FAILED` / pip 装不上包

公司网或本机证书链问题。虚拟环境一般没坏，换镜像并信任主机：

```powershell
python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip config set global.trusted-host "pypi.tuna.tsinghua.edu.cn pypi.org files.pythonhosted.org"
python -m pip install -U pip
pip install -r requirements.txt
```

临时单次命令写法见 [02-环境安装.md](02-环境安装.md) 第 3.1 节。

### Q2. 第一次运行卡在下载模型 / `bj.bcebos.com` SSL 失败

模型较大，且公司网常拦百度云下载。可手动下载到本机缓存：

```powershell
python scripts/download_uie_model.py
# 或更小模型：
python scripts/download_uie_model.py --model uie-mini
```

然后重新运行 `python examples/01_zero_shot_ner.py`。

### Q2.1 `Cannot open file ... inference.pdmodel`

多半装了 **PaddlePaddle 3.x**，和本仓库默认的 **PaddleNLP 2.6.x** 不兼容（3.x 导出 `inference.json`）。请降级：

```powershell
pip uninstall paddlepaddle -y
python -m pip install paddlepaddle==2.6.2 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ --trusted-host www.paddlepaddle.org.cn
Remove-Item -Recurse -Force "$env:USERPROFILE\.paddlenlp\taskflow\information_extraction\uie-base\static" -ErrorAction SilentlyContinue
```

### Q3. GPU 装了但没用上

检查：

```powershell
python -c "import paddle; print(paddle.is_compiled_with_cuda()); print(paddle.device.get_device())"
```

若为 False，说明装的是 CPU 包或 CUDA 不匹配，回 [02-环境安装.md](02-环境安装.md)。

### Q4. Windows 下路径太长 / 编码报错

- 路径尽量用英文目录
- 文本文件统一 UTF-8
- PowerShell 读文件乱码时：`Get-Content -Encoding utf8 ...`

## Schema 与效果

### Q5. 零样本完全抽不对

按顺序排查：

1. Schema 是否中文自然语言？
2. 答案是否在原文连续出现？
3. 换 `uie-base` 再试
4. 人工看 20 条，统计是「全错」还是「边界小错」
5. 进入标注微调

### Q6. 有的对有的不对，如何快速提升？

优先改 Schema 名字、补后处理、再小样本微调。不要先碰复杂分布式训练。

### Q7. 微调后反而更差？

常见原因：

- 标注边界乱
- 训练/验证泄露或划分不当
- epoch 过多过拟合
- `task_path` 指错目录，实际还在用旧模型

回到错例分类，见 [07-效果评估与调优.md](07-效果评估与调优.md)。

### Q8. 长文章只抽到前面

输入超长会被截断。按段落/条款切分后分别抽取，再合并（`UIEExtractor.extract_long_text`）。

### Q9. 能否一次抽 50 个字段？

可以定义，但效果与速度通常变差。建议拆成多组 Schema 多次调用，或拆多个专家模型。

## 标注与数据

### Q10. 实体任务是否必须勾选 relation？

官方 UIE 流程建议创建序列标注项目时勾选重叠实体与关系标注，便于统一导出 `JSONL(relation)`。纯实体时 `relations` 为空即可。

### Q11. 标注数据能不能提交 Git？

脱敏后的少量样例可以。真实客户原文、证件、手机号不要进库。见 `.gitignore`。

### Q12. 中英文混合文本怎么办？

Schema 语言与 `schema_lang` 保持一致；字段名尽量与文本主导语言一致。复杂双语场景建议分模型或先语言检测。

## 业务落地

### Q13. 抽到的金额要写成 `48.00` 这种标准格式？

UIE 负责抽取原文；标准化用你们业务代码做（单位换算、小数位、币种码）。

### Q14. 如何做灰度？

按业务线 / 流量比例切：先 5% 流量 + 全量人工抽检，再放大。模型与 Schema 必须可回滚。

### Q15. 和大模型 Chat API 比，为什么还用 UIE？

| 维度 | UIE | 通用对话大模型 |
| --- | --- | --- |
| 输出稳定性 | 更易约束成字段 | 需大量提示词/校验 |
| 成本与时延 | 通常更可控 | 往往更高 |
| 可微调性 | 小样本路径成熟 | 也能，但工程更重 |
| 原文定位 | 自带 span | 不一定可靠 |

很多团队最终是「UIE 抽字段 + 规则校验 + 少量大模型兜底」。

# Lind-UIE：用百度 UIE 做业务信息抽取（新手版）

面向**有软件开发经验、但几乎没有机器学习经验**的同学。目标不是学论文，而是让你能稳定地把业务文本里的关键信息抽成结构化 JSON，接到现有系统里。

---

## 一句话理解 UIE

把 UIE 当成一个「**可配置字段的文本解析器**」：

1. 你告诉它要抽哪些字段（叫 **Schema**）
2. 你给它一段文本（报销单、合同条款、工单描述……）
3. 它返回结构化结果（字段名 → 原文片段）

和写正则 / 规则引擎的差别：

| 对比项 | 规则 / 正则 | UIE |
| --- | --- | --- |
| 写法 | 穷举格式 | 用自然语言定义字段名 |
| 新说法 | 经常要改规则 | 多数情况改 Schema 或补几条标注即可 |
| 复杂句 | 难写 | 更擅长 |

你不需要先懂「预训练 / 反向传播」。先把下面这条业务流水线跑通即可。

### 整条链路长什么样？（先看图）

```mermaid
flowchart TD
  A[① 搞清概念<br/>Schema / 零样本 / 微调] --> B[② 安装环境<br/>Python + 飞桨 + PaddleNLP]
  B --> C[③ 定义 Schema<br/>要抽哪些字段]
  C --> D[④ 零样本试抽<br/>不训练先看效果]
  D --> E{效果够用?}
  E -->|够用| H[⑦ 封装服务上线]
  E -->|不够| F[⑤ 按规范标注数据]
  F --> G[⑥ 微调模型 + 评估]
  G --> E
  H --> I[⑧ 抽检与持续迭代]

  style A fill:#e8f4ff
  style D fill:#fff4e0
  style F fill:#ffe8e8
  style H fill:#e8ffe8
```

**新手口诀：** 先安装 → 先定字段 → 先零样本 → 不够再标注微调 → 最后才接业务系统。  
更细的分步图见各篇文档开头的「先看这张图」，或总览：[docs/00-总览图解.md](docs/00-总览图解.md)。

---

## PaddlePaddle 和 PaddleNLP 是什么？

做 UIE 之前，先分清这两个名字——安装和报错时经常一起出现。

### 用开发同学熟悉的类比

| 名称 | 它是什么 | 可以类比成 |
| --- | --- | --- |
| **PaddlePaddle（飞桨）** | 百度开源的**深度学习框架** | 类似 **PyTorch / TensorFlow**：负责张量计算、在 CPU/GPU 上跑模型 |
| **PaddleNLP** | 基于飞桨的**自然语言处理工具库** | 类似 **HuggingFace Transformers**：里面有现成的 NLP 模型、任务接口 |
| **UIE** | PaddleNLP 里的一种**信息抽取方案/模型** | 你们真正用来「按字段抽文本」的能力 |

关系可以记成：

```text
PaddlePaddle（底层引擎）
    └── PaddleNLP（NLP 工具箱）
            └── UIE / Taskflow（本项目直接调用的抽取能力）
```

### 各自干什么、你要不要深挖？

**PaddlePaddle**

- 作用：让模型能在电脑上算起来（加载参数、前向计算等）
- 安装：必须先装它，再装 PaddleNLP（见 [02-环境安装](docs/02-环境安装.md)）
- 新手要做的事：按 CPU/GPU 选对安装包即可；**不用先学框架原理**

**PaddleNLP**

- 作用：提供中文 NLP 常用能力；UIE 通过它的 `Taskflow` 一键调用
- 安装：`pip install paddlenlp`（本仓库 `requirements.txt` 已包含）
- 新手要做的事：会调用 `Taskflow('information_extraction', ...)` 就够用

**一句话：**  
PaddlePaddle 是「发动机」，PaddleNLP 是「装好的 NLP 零件箱」，UIE 是箱子里专门用来做信息抽取的那一套。

### 和本项目代码的对应关系

```python
# 这两行能 import，说明环境基本 OK
import paddle          # ← PaddlePaddle
from paddlenlp import Taskflow   # ← PaddleNLP

# 真正干活的是 UIE（通过 Taskflow 暴露）
ie = Taskflow("information_extraction", schema=["时间", "费用"])
```

官方入口：

- 飞桨安装：[https://www.paddlepaddle.org.cn/install/quick](https://www.paddlepaddle.org.cn/install/quick)
- PaddleNLP 文档：[https://paddlenlp.readthedocs.io/](https://paddlenlp.readthedocs.io/)

---

## 推荐学习路线（按天）

| 顺序 | 文档 | 你要完成的事 |
| --- | --- | --- |
| 0 | [00-总览图解](docs/00-总览图解.md) | 先看全局流程图，建立先后顺序 |
| 1 | [01-概念入门](docs/01-概念入门.md) | 搞清 Schema、零样本、微调分别是什么 |
| 2 | [02-环境安装](docs/02-环境安装.md) | 装好 Python + PaddlePaddle + PaddleNLP |
| 3 | [03-定义Schema](docs/03-定义Schema.md) | 为自己的业务写出第一版字段表 |
| 4 | [04-零样本抽取](docs/04-零样本抽取.md) | 不训练，直接抽几条真实样本 |
| 5 | [05-数据标注](docs/05-数据标注.md) | 效果不够时，学会标注 50～200 条 |
| 6 | [06-模型微调](docs/06-模型微调.md) | 用标注数据微调，提升准确率 |
| 7 | [07-效果评估与调优](docs/07-效果评估与调优.md) | 用可量化指标判断「能不能上线」 |
| 8 | [08-业务接入](docs/08-业务接入.md) | 封装成服务，接到你们现有后端 |

配套文档：

- [标注规范](docs/标注规范.md) —— 多人标注时必须统一
- [FAQ](docs/FAQ.md) —— 常见报错与效果问题
- [业务落地检查清单](docs/业务落地检查清单.md) —— 上线前自检

---

## 5 分钟快速体验

```bash
# 1. 创建虚拟环境（建议）
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# 2. 先装 PaddlePaddle（务必看 docs/02-环境安装.md），再装本项目依赖
pip install -r requirements.txt

# 3. 零样本实体抽取演示
python examples/01_zero_shot_ner.py
```

首次运行会自动下载模型，需要一些时间和磁盘空间。

---

## 项目结构

```text
lind-uie/
├── README.md                 # 你正在看的入口
├── requirements.txt
├── configs/schemas/          # 业务 Schema 模板（可直接改）
├── data/
│   ├── samples/              # 示例文本（可直接跑）
│   ├── raw/                  # 待标注原始文本（一行一条）
│   └── annotated/            # doccano 导出数据放这里
├── docs/                     # 新手文档（按编号阅读）
├── examples/                 # 可运行示例脚本
├── scripts/                  # 数据转换 / 简易评估
└── src/                      # 业务侧可复用封装
```

---

## 业务落地标准流程（团队照这个做）

```text
① 明确要抽的字段（Schema）
        ↓
② 用零样本跑 20～50 条真实文本，看错在哪
        ↓
③ 效果够用？──是──→ 封装服务上线
        │
        否
        ↓
④ 写标注规范，用 doccano 标 50～200 条
        ↓
⑤ 微调模型，用验证集看 F1 / 业务准确率
        ↓
⑥ 不够再补数据 / 改 Schema / 调阈值
        ↓
⑦ 封装 API，接入业务系统；保留人工抽检
```

**经验法则（给开发同学）：**

- 通用字段（人名、日期、金额、地名）→ 先试零样本
- 专有名词、内部黑话、奇怪格式 → 基本都要微调
- 准确率目标建议先定业务口径，例如「关键字段准确率 ≥ 90%」

---

## 两个内置业务模板

| 模板 | Schema 文件 | 适用场景 |
| --- | --- | --- |
| 报销工单 | `configs/schemas/expense.json` | 出发地、目的地、费用、时间 |
| 合同关键信息 | `configs/schemas/contract.json` | 甲方、乙方、金额、签署日期、履约期限 |

复制一份改成你们自己的字段名即可。字段名请用**中文自然语言**，例如用「签署日期」而不是 `sign_dt`。

---

## 官方资料（需要时再查）

- PaddleNLP Taskflow 信息抽取：[文档](https://paddlenlp.readthedocs.io/zh/latest/model_zoo/taskflow.html)
- PP-UIE 大模型版：[文档](https://paddlenlp.readthedocs.io/zh/latest/llm/application/information_extraction/README.html)
- doccano 标注指南：[文档](https://paddlenlp.readthedocs.io/zh/latest/llm/application/information_extraction/doccano.html)

本仓库默认推荐 **经典 UIE（`uie-base` / `uie-mini`）+ Taskflow**，对新手更友好、机器要求更低。资源充足时再考虑 PP-UIE 大模型系列。

---

## 贡献约定

1. 新增业务场景时，先加 Schema，再加 `data/samples` 样例，最后补文档小节。
2. 不要提交真实客户原文、证件号、手机号等敏感数据。
3. 标注规范有变更，必须同步更新 `docs/标注规范.md`。

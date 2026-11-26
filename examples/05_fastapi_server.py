"""最小 FastAPI 服务示例。

安装：
    pip install fastapi uvicorn

启动（在项目根目录）：
    uvicorn examples.05_fastapi_server:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.uie_service import UIEExtractor

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise SystemExit("请先安装: pip install fastapi uvicorn") from exc


SCHEMA_DIR = ROOT / "configs" / "schemas"
_EXTRACTORS: Dict[str, UIEExtractor] = {}


def get_extractor(schema_name: str, task_path: Optional[str] = None) -> UIEExtractor:
    key = f"{schema_name}::{task_path or 'base'}"
    if key not in _EXTRACTORS:
        schema_file = SCHEMA_DIR / f"{schema_name}.json"
        if not schema_file.exists():
            raise HTTPException(status_code=404, detail=f"未知 schema: {schema_name}")
        _EXTRACTORS[key] = UIEExtractor.from_schema_file(schema_file, task_path=task_path)
    return _EXTRACTORS[key]


class ExtractRequest(BaseModel):
    text: str = Field(..., description="待抽取原文")
    schema_name: str = Field("expense", description="configs/schemas 下的配置名")
    request_id: Optional[str] = None
    task_path: Optional[str] = Field(None, description="微调模型目录，可选")
    options: Dict[str, Any] = Field(default_factory=dict)


app = FastAPI(title="Lind-UIE Extract Service", version="0.1.0")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/extract")
def extract(req: ExtractRequest) -> Dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text 不能为空")

    extractor = get_extractor(req.schema_name, req.task_path)
    threshold = req.options.get("prob_threshold")
    if threshold is not None:
        extractor.prob_threshold = float(threshold)

    result = extractor.extract(req.text)
    payload = result.to_dict()
    payload["request_id"] = req.request_id
    return payload

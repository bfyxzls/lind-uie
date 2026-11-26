"""Business-facing UIE extractor wrapper.

Designed for software engineers: load schema JSON once, reuse the model,
normalize outputs, and apply simple confidence / required-field checks.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union


SchemaType = Union[List[str], Dict[str, List[str]]]


@dataclass
class FieldSpan:
    value: str
    confidence: float
    start: Optional[int] = None
    end: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "value": self.value,
            "confidence": self.confidence,
        }
        if self.start is not None:
            data["start"] = self.start
        if self.end is not None:
            data["end"] = self.end
        return data


@dataclass
class ExtractResult:
    text: str
    fields: Dict[str, List[FieldSpan]]
    model: str
    schema_name: str
    schema_version: str
    warnings: List[str] = field(default_factory=list)
    need_human_review: bool = False
    raw: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "fields": {
                name: [span.to_dict() for span in spans]
                for name, spans in self.fields.items()
            },
            "model": self.model,
            "schema_name": self.schema_name,
            "schema_version": self.schema_version,
            "warnings": self.warnings,
            "need_human_review": self.need_human_review,
        }


class UIEExtractor:
    """Thin wrapper over paddlenlp.Taskflow information_extraction."""

    def __init__(
        self,
        schema: SchemaType,
        *,
        schema_name: str = "custom",
        schema_version: str = "v1",
        required_fields: Optional[Iterable[str]] = None,
        prob_threshold: float = 0.5,
        model: Optional[str] = None,
        task_path: Optional[str] = None,
        batch_size: int = 1,
    ) -> None:
        self.schema = schema
        self.schema_name = schema_name
        self.schema_version = schema_version
        self.required_fields = list(required_fields or [])
        self.prob_threshold = float(prob_threshold)
        self.model = model or os.getenv("UIE_MODEL", "uie-base")
        self.task_path = task_path
        self.batch_size = batch_size
        self._ie = None

    @classmethod
    def from_schema_file(
        cls,
        schema_file: Union[str, Path],
        *,
        model: Optional[str] = None,
        task_path: Optional[str] = None,
    ) -> "UIEExtractor":
        path = Path(schema_file)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            schema=cfg["schema"],
            schema_name=cfg.get("name", path.stem),
            schema_version=cfg.get("version", "v1"),
            required_fields=cfg.get("required_fields", []),
            prob_threshold=cfg.get("prob_threshold", 0.5),
            model=model,
            task_path=task_path,
        )

    def _ensure_model(self) -> None:
        if self._ie is not None:
            return
        try:
            from paddlenlp import Taskflow
        except ImportError as exc:
            hint = (
                "无法导入 paddlenlp.Taskflow。常见原因：\n"
                "1) 未安装 paddlenlp → 见 docs/02-环境安装.md\n"
                "2) huggingface_hub 版本过新 → 执行: "
                'pip install "huggingface_hub>=0.23,<0.24"\n'
                f"原始错误: {exc}"
            )
            raise ImportError(hint) from exc

        kwargs: Dict[str, Any] = {
            "schema": self.schema,
            "batch_size": self.batch_size,
        }
        if self.task_path:
            kwargs["task_path"] = self.task_path
        else:
            kwargs["model"] = self.model
        self._ie = Taskflow("information_extraction", **kwargs)

    def set_schema(self, schema: SchemaType) -> None:
        self.schema = schema
        self._ensure_model()
        self._ie.set_schema(schema)

    def extract(self, text: str) -> ExtractResult:
        self._ensure_model()
        raw = self._ie(text)
        item = raw[0] if isinstance(raw, list) and raw else {}
        return self._normalize(text, item, raw)

    def extract_batch(self, texts: List[str]) -> List[ExtractResult]:
        self._ensure_model()
        raw_list = self._ie(texts)
        results: List[ExtractResult] = []
        for text, item in zip(texts, raw_list):
            results.append(self._normalize(text, item or {}, raw_list))
        return results

    def extract_long_text(
        self,
        text: str,
        *,
        max_chars: int = 400,
        separators: Optional[List[str]] = None,
    ) -> ExtractResult:
        """Split long text, extract per chunk, then merge spans."""
        chunks = _split_text(text, max_chars=max_chars, separators=separators)
        merged: Dict[str, List[FieldSpan]] = {}
        warnings: List[str] = []
        cursor = 0
        for chunk in chunks:
            pos = text.find(chunk, cursor)
            if pos < 0:
                pos = cursor
            part = self.extract(chunk)
            warnings.extend(part.warnings)
            for name, spans in part.fields.items():
                merged.setdefault(name, [])
                for span in spans:
                    merged[name].append(
                        FieldSpan(
                            value=span.value,
                            confidence=span.confidence,
                            start=(span.start + pos) if span.start is not None else None,
                            end=(span.end + pos) if span.end is not None else None,
                        )
                    )
            cursor = pos + len(chunk)

        for name, spans in list(merged.items()):
            uniq = []
            seen = set()
            for span in spans:
                key = (span.value, span.start, span.end)
                if key in seen:
                    continue
                seen.add(key)
                uniq.append(span)
            merged[name] = uniq

        need_review, extra_warnings = self._review_flags(merged)
        warnings.extend(extra_warnings)
        return ExtractResult(
            text=text,
            fields=merged,
            model=self.model if not self.task_path else f"custom:{self.task_path}",
            schema_name=self.schema_name,
            schema_version=self.schema_version,
            warnings=warnings,
            need_human_review=need_review,
            raw=None,
        )

    def _normalize(self, text: str, item: Dict[str, Any], raw: Any) -> ExtractResult:
        fields, warnings = _flatten_uie_item(item or {}, self.prob_threshold)
        need_review, extra = self._review_flags(fields)
        warnings.extend(extra)
        return ExtractResult(
            text=text,
            fields=fields,
            model=self.model if not self.task_path else f"custom:{self.task_path}",
            schema_name=self.schema_name,
            schema_version=self.schema_version,
            warnings=warnings,
            need_human_review=need_review,
            raw=raw,
        )

    def _review_flags(
        self, fields: Dict[str, List[FieldSpan]]
    ) -> tuple[bool, List[str]]:
        warnings: List[str] = []
        need_review = False
        for name in self.required_fields:
            if name not in fields or not fields[name]:
                warnings.append(f"缺少必填字段: {name}")
                need_review = True
        if warnings:
            need_review = True
        return need_review, warnings


def _append_span(
    fields: Dict[str, List[FieldSpan]],
    warnings: List[str],
    name: str,
    value: Dict[str, Any],
    prob_threshold: float,
) -> None:
    conf = float(value.get("probability", 1.0))
    text_value = value.get("text", "")
    if conf < prob_threshold:
        warnings.append(
            f"字段[{name}]值「{text_value}」置信度 {conf:.3f} 低于阈值 {prob_threshold}"
        )
        return
    fields.setdefault(name, []).append(
        FieldSpan(
            value=text_value,
            confidence=conf,
            start=value.get("start"),
            end=value.get("end"),
        )
    )


def _flatten_uie_item(
    item: Dict[str, Any], prob_threshold: float
) -> tuple[Dict[str, List[FieldSpan]], List[str]]:
    """Flatten both entity and relation Taskflow outputs into field -> spans.

    Relation example raw shape:
      {"合同名称": [{"text": "...", "relations": {"甲方": [{"text": "..."}]}}]}
    becomes flat fields: 合同名称 / 甲方 / ...
    """
    fields: Dict[str, List[FieldSpan]] = {}
    warnings: List[str] = []

    for name, values in item.items():
        for value in values or []:
            if not isinstance(value, dict):
                continue
            _append_span(fields, warnings, name, value, prob_threshold)
            relations = value.get("relations") or {}
            for rel_name, rel_values in relations.items():
                for rel_value in rel_values or []:
                    if isinstance(rel_value, dict):
                        _append_span(
                            fields, warnings, rel_name, rel_value, prob_threshold
                        )
    return fields, warnings


def _split_text(
    text: str,
    *,
    max_chars: int = 400,
    separators: Optional[List[str]] = None,
) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    seps = separators or ["\n\n", "\n", "。", "；", ";", "！", "？"]
    parts = [text]
    for sep in seps:
        next_parts: List[str] = []
        for part in parts:
            if len(part) <= max_chars:
                next_parts.append(part)
                continue
            pieces = [p for p in part.split(sep) if p.strip()]
            if len(pieces) == 1:
                next_parts.append(part)
                continue
            buf = ""
            for piece in pieces:
                candidate = piece if not buf else buf + sep + piece
                if len(candidate) <= max_chars:
                    buf = candidate
                else:
                    if buf:
                        next_parts.append(buf)
                    buf = piece
            if buf:
                next_parts.append(buf)
        parts = next_parts

    final: List[str] = []
    for part in parts:
        if len(part) <= max_chars:
            final.append(part)
        else:
            for i in range(0, len(part), max_chars):
                final.append(part[i : i + max_chars])
    return final


_AMOUNT_RE = re.compile(r"^\d+(\.\d+)?\s*(元|块|块钱|万元|万)?$")


def looks_like_amount(value: str) -> bool:
    return bool(_AMOUNT_RE.match(value.replace(" ", "")))

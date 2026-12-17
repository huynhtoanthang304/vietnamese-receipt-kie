"""Prompt templates, Unsloth VLM conversation builders, and safe JSON parsing."""

import json
import re
from typing import Any

from .config import TARGET_FIELDS

SYSTEM_PROMPT = (
    "Bạn là hệ thống trích xuất thông tin hóa đơn tiếng Việt chính xác (Vietnamese Receipt KIE). "
    "Hãy đọc ảnh hóa đơn và trả về DUY NHẤT một JSON object hợp lệ (không giải thích, không markdown) "
    "với đúng 4 khóa: \"SELLER\", \"ADDRESS\", \"TIMESTAMP\", \"TOTAL_COST\". "
    "Nếu trường nào không có hoặc không thể đọc được trên hóa đơn, đặt giá trị là null."
)

USER_PROMPT = (
    f"{SYSTEM_PROMPT}\n\n"
    "Trích xuất 4 trường thông tin từ ảnh hóa đơn này dưới dạng JSON chuẩn:\n"
    "- SELLER: Tên cửa hàng / đơn vị bán\n"
    "- ADDRESS: Địa chỉ cửa hàng\n"
    "- TIMESTAMP: Ngày giờ giao dịch\n"
    "- TOTAL_COST: Tổng tiền thanh toán"
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _normalize_target_dict(fields: dict[str, Any]) -> dict[str, str | None]:
    """Normalize a dictionary so it has exactly TARGET_FIELDS in order."""
    normalized: dict[str, str | None] = {}
    for key in TARGET_FIELDS:
        val = fields.get(key)
        if val is None:
            normalized[key] = None
        else:
            text = str(val).strip()
            normalized[key] = text if text and text.lower() not in {"null", "none"} else None
    return normalized


def format_target_json(fields: dict[str, Any]) -> str:
    """Format ground-truth fields as compact UTF-8 JSON with fixed key ordering."""
    ordered = _normalize_target_dict(fields)
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))


def build_user_message(image: Any, prompt_text: str = USER_PROMPT) -> dict[str, Any]:
    """Build a single user message containing the receipt image and extraction prompt."""
    return {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt_text},
        ],
    }


def build_conversation(
    image: Any,
    target_fields: dict[str, Any],
    prompt_text: str = USER_PROMPT,
) -> dict[str, list[dict[str, Any]]]:
    """Build an Unsloth FastVisionModel training sample in conversational format."""
    return {
        "messages": [
            build_user_message(image=image, prompt_text=prompt_text),
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": format_target_json(target_fields)},
                ],
            },
        ]
    }


def _extract_outermost_json_object(text: str) -> str | None:
    """Extract the first balanced {...} substring if present."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def parse_prediction_json(raw_text: str | None) -> tuple[dict[str, str | None] | None, bool]:
    """Parse raw VLM output into normalized TARGET_FIELDS dict and validity flag.

    Handles `<think>...</think>` reasoning blocks, markdown ```json fences,
    surrounding prose, and trailing commas before closing braces.
    """
    if raw_text is None:
        return None, False

    cleaned = str(raw_text).strip()
    if not cleaned:
        return None, False

    cleaned = _THINK_BLOCK_RE.sub("", cleaned).strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    candidate = _extract_outermost_json_object(cleaned)
    if candidate is None:
        return None, False

    parsed: Any = None
    for attempt in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
        try:
            parsed = json.loads(attempt)
            break
        except json.JSONDecodeError:
            parsed = None

    if not isinstance(parsed, dict):
        return None, False

    # Case-insensitive key lookup fallback while preserving exact TARGET_FIELDS keys.
    upper_map = {str(k).strip().upper(): v for k, v in parsed.items()}
    normalized: dict[str, str | None] = {}
    for key in TARGET_FIELDS:
        val = parsed[key] if key in parsed else upper_map.get(key)
        if val is None:
            normalized[key] = None
        else:
            text = str(val).strip()
            normalized[key] = text if text and text.lower() not in {"null", "none"} else None

    return normalized, True

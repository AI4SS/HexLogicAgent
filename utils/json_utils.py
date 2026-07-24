import json
import re
from typing import Any


def _sanitize_json_candidate(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text.strip())


def extract_json_value(payload: Any) -> Any:
    if isinstance(payload, (dict, list)):
        return payload

    text = str(payload).strip()
    if not text:
        raise ValueError("Empty response")

    fenced_patterns = [
        r"```json\s*(.*?)\s*```",
        r"```JSON\s*(.*?)\s*```",
        r"```\s*(.*?)\s*```",
    ]
    for pattern in fenced_patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            candidate = _sanitize_json_candidate(match.group(1))
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    direct_candidate = _sanitize_json_candidate(text)
    try:
        return json.loads(direct_candidate)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
            return parsed
        except json.JSONDecodeError:
            continue

    raise ValueError("No valid JSON object or array found in response")


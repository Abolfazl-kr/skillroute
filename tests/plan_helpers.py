import json
from typing import Any


def step(
    key: str, skill: str, text: str | None = None, *, ref: str = "one"
) -> dict[str, Any]:
    return {
        "id": key,
        "skill": skill,
        "arguments": {"target_language": "fa"} if skill == "translator" else {},
        "source": {"kind": "literal", "text": text}
        if text is not None
        else {"kind": "step", "step_id": ref},
    }


def plan(*steps: dict[str, Any]) -> str:
    return json.dumps({"status": "ready", "steps": steps}, ensure_ascii=False)

import json

CONTRACT = {
    "reasoning": {"type": "str", "nullable": False},
    "customer_name": {"type": "str", "nullable": True},
    "product": {"type": "str", "nullable": True},
    "issue_type": {
        "type": "str",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "str",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "bool", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text: str) -> str:
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    parts = [
        "Write only valid JSON following this contract:",
        json.dumps(CONTRACT),
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw: str) -> dict:
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def check(result: dict) -> list[str]:
    problems = []
    if not isinstance(result, dict):
        return ["result must be a JSON object"]

    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        val = result[key]
        if val is None:
            if not spec["nullable"]:
                problems.append(f"{key} must not be null")
            continue

        expected_type = spec["type"]
        if expected_type == "str":
            if not isinstance(val, str):
                problems.append(f"{key} must be a string")
                continue
        elif expected_type == "bool":
            if not isinstance(val, bool):
                problems.append(f"{key} must be a boolean")
                continue
        elif expected_type == "number":
            # In Python, isinstance(True, int) is True; explicitly exclude bool
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                problems.append(f"{key} must be a number")
                continue

        if "allowed" in spec and val not in spec["allowed"]:
            problems.append(f"{key} must be one of {spec['allowed']}")

    return problems

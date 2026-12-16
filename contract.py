import json
import math

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "description": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {
        "type": "string",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "string",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    """Normalize customer text before it is embedded in an extraction prompt.

    Input: the original ticket text. Output: a whitespace-normalized string
    without exclamation marks. Preserve letter case, numbers, and every other
    punctuation character.

    1. Remove every `!` with `text.replace("!", "")`.
    2. Split on arbitrary whitespace.
    3. Join tokens with one ordinary space.
    4. Return the normalized text without truncating or lowercasing it.
    """
    raw = "" if text is None else str(text)
    return " ".join(raw.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the strict extraction prompt from the shared contract and ticket text.

    Input: raw ticket text and optional retry feedback. Output: one prompt whose
    final line is always `MESSAGE: <cleaned text>`. The prompt must use the
    module-level `CONTRACT` dictionary as its sole schema source.

    1. Clean `text` with `clean_for_prompt`.
    2. Add an instruction containing `Write only valid JSON following this contract`.
    3. Serialize the shared `CONTRACT` with `json.dumps`.
    4. Include non-empty retry feedback before the message line.
    5. Make `MESSAGE: <cleaned text>` the final line; add nothing after it.
    """
    cleaned = clean_for_prompt(text)
    lines = [
        "Write only valid JSON following this contract:",
        json.dumps(CONTRACT),
    ]
    if feedback and str(feedback).strip():
        lines.append(f"FEEDBACK: {str(feedback).strip()}")
    lines.append(f"MESSAGE: {cleaned}")
    return "\n".join(lines)


def parse(raw):
    """Strictly decode one model response as a JSON object.

    Input: raw model text. Output: the decoded dictionary. Raise `ValueError`
    when the response is malformed JSON or when it decodes to anything other
    than a JSON object.

    1. Call `json.loads(raw)` without stripping fences or extracting a substring.
    2. Convert JSON parsing failures into `ValueError`.
    3. Reject lists, strings, numbers, booleans, and null values.
    4. Return the dictionary unchanged so `check` can validate its schema.
    """
    try:
        decoded = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Malformed JSON response: {exc}") from exc

    if not isinstance(decoded, dict):
        raise ValueError(f"Expected JSON object, got {type(decoded).__name__}")
    return decoded


def check(result):
    """Validate one parsed extraction result against the shared contract.

    Input: a decoded JSON dictionary. Output: a list of readable validation
    problems; an empty list means the result satisfies every required rule.
    Never repair, coerce, or add values to `result`.

    1. Report every missing required key from `CONTRACT`.
    2. Validate field types, allowing `None` only for nullable fields.
    3. Require `issue_type` to be billing, technical, cancellation, or other.
    4. Require `urgency` to be urgent, normal, or low.
    5. Require `refund_requested` to be a real boolean.
    6. Require `amount_inr` to be an int, float, or null, explicitly rejecting
       booleans because Python considers them integers.
    7. Ignore extra keys unless you choose to report them as non-blocking detail.
    """
    if not isinstance(result, dict):
        return ["Result must be a JSON object"]

    errors = []
    for key, spec in CONTRACT.items():
        if key not in result:
            errors.append(f"Missing required key: '{key}'")
            continue

        val = result[key]
        if val is None:
            if not spec["nullable"]:
                errors.append(f"'{key}' must not be null")
            continue

        expected_type = spec["type"]
        if expected_type == "string":
            if not isinstance(val, str):
                errors.append(f"'{key}' must be a string")
                continue
        elif expected_type == "boolean":
            if not isinstance(val, bool):
                errors.append(f"'{key}' must be a boolean")
                continue
        elif expected_type == "number":
            is_valid_number = (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
            )
            if not is_valid_number:
                errors.append(f"'{key}' must be an int or float (not bool)")
                continue

        if "allowed" in spec and val not in spec["allowed"]:
            allowed_list = ", ".join(spec["allowed"])
            errors.append(f"'{key}' must be one of: {allowed_list}")

    return errors

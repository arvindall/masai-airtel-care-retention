from collections import Counter
import csv
import math
import os

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = ("", "NA", "null", "None")

def _is_missing(val):
    return val is None or str(val).strip() in MISSING_TOKENS

def safe_int(val):
    """Parse val as an int; return None for missing values, booleans, floats, or invalid inputs."""
    try:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, int):
            return val
        text = str(val).strip()
        if text in MISSING_TOKENS:
            return None
        return int(text)
    except (ValueError, TypeError):
        return None


def safe_float(val):
    """Parse val as a finite float; return None for missing values, booleans, nan/inf, or invalid inputs."""
    try:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            num = float(val)
        else:
            text = str(val).strip()
            if text in MISSING_TOKENS:
                return None
            num = float(text)
        return num if math.isfinite(num) else None
    except (ValueError, TypeError):
        return None
def validate_rules(parsed, rules):
    min_val = rules.get("min")
    max_val = rules.get("max")
    allowed_values=rules.get("allowed")

    if min_val is not None and parsed < min_val:
        return "min"
    if max_val is not None and parsed > max_val:
        return "max"
    if allowed_values is not None and parsed not in allowed_values:
        return "allowed"
    return None

def validate_record(record, schema=SCHEMA):
    """Return list of (field, rule) tuples for violations. Empty list on success."""
    violations = []

    for field, rules in schema.items():
        raw = record.get(field)
        if _is_missing(raw):
            if rules.get("required", False):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        if expected_type == "int":
            parsed = safe_int(raw)
        elif expected_type == "float":
            parsed = safe_float(raw)
        else:
            parsed = str(raw)

        if parsed is None:
            violations.append((field, "type"))
            continue

        rule_violation = validate_rules(parsed, rules)
        if rule_violation:
            violations.append((field, rule_violation))

    return violations

def evaluate_csv(csv_path, stage, schema=SCHEMA):
    counts = Counter()
    rows_with_any = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            violations = validate_record(row, schema)
            if violations:
                rows_with_any += 1
                for pair in violations:
                    counts[pair] += 1
    out = [
        {"stage": stage, "field": field, "rule": rule, "violations": count}
        for (field, rule), count in sorted(counts.items())
    ]
    out.append(
        {"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any}
    )
    return out


def run_validation_report(
    raw_path="data/raw_subscribers.csv",
    clean_path="data/clean/subscribers.csv",
    out_path="outputs/validation_report.csv",
):
    rows = evaluate_csv(raw_path, "raw")
    if os.path.exists(clean_path):
        rows.extend(evaluate_csv(clean_path, "clean"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run_validation_report()
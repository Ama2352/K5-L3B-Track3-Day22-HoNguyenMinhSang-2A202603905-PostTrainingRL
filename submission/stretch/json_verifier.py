"""Strict JSON contract for a net-inventory answer."""
import json


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def verify_json(text: str, answer: str) -> float:
    """Score a single JSON object containing exactly one integer field."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    try:
        obj = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(obj, dict) or obj.keys() != {"net_quantity"}:
        return 0.0
    quantity = obj["net_quantity"]
    return float(type(quantity) is int and str(quantity) == answer)

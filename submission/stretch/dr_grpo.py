"""Scalar masked reduction with Dr. GRPO's fixed length normalizer."""
import math


def aggregate_dr_grpo(per_token, mask, max_completion_length: int) -> float:
    """Divide the active token loss sum by batch size times the length cap."""
    if type(max_completion_length) is not int or max_completion_length <= 0:
        raise ValueError("Expected a positive integer length cap")
    if len(per_token) != len(mask):
        raise ValueError("Loss and mask batch sizes differ")
    total = 0.0
    for losses, flags in zip(per_token, mask, strict=True):
        if len(losses) != len(flags) or len(losses) > max_completion_length:
            raise ValueError("Loss or mask row has invalid length")
        for loss, flag in zip(losses, flags, strict=True):
            if type(flag) is not int or flag not in (0, 1):
                raise ValueError("Mask values must be integer 0 or 1")
            if type(loss) not in (int, float) or not math.isfinite(loss):
                raise ValueError("Token losses must be finite numbers")
            if flag:
                total += loss
    return total / (len(per_token) * max_completion_length) if per_token else 0.0

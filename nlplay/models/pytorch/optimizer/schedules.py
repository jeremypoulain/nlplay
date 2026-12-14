import math
from collections.abc import Callable


def linear_decay(total_steps: int, warmup_steps: int = 0) -> Callable[[int], float]:
    """
    :param total_steps: total number of optimizer steps.
    :param warmup_steps: steps of linear warmup from 0, 0 as in fastText.
    :returns: LambdaLR multiplier, linear warmup then linear decay to 0 (fastText lr * (1 - progress)).
    """
    def factor(step: int) -> float:
        if step >= total_steps:
            return 0.0
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, 1.0 - (step - warmup_steps) / max(1, total_steps - warmup_steps))

    return factor


def cosine_decay(total_steps: int, warmup_steps: int = 0, min_factor: float = 0.0) -> Callable[[int], float]:
    """
    :param total_steps: total number of optimizer steps.
    :param warmup_steps: steps of linear warmup from 0.
    :param min_factor: multiplier reached at the last step.
    :returns: LambdaLR multiplier, linear warmup then cosine decay from 1 to min_factor.
    """
    def factor(step: int) -> float:
        if step >= total_steps:
            return min_factor
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


from dataclasses import dataclass


@dataclass(frozen=True)
class AdaptiveCache:
    plan_ids: tuple
    states: tuple
    prefix_length: int

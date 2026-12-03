import math
from dataclasses import dataclass


@dataclass
class SParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0 or self.max_tokens < 1:
            raise ValueError("top_k must be nonnegative and max_tokens positive")
        if not all(
            math.isfinite(x) for x in (self.presence_penalty, self.frequency_penalty)
        ):
            raise ValueError("penalties must be finite")

from pathlib import Path
from typing import Callable, NamedTuple

from lib.shared.prompt_strategies.prompt_strategy import PromptStrategy


class QaExperimentParameters(NamedTuple):
    output_directory: Path

    context_length: int

    class MemoryStrategyParameters(NamedTuple):
        prefer_cuda: bool

    memory_strategy: Callable[[MemoryStrategyParameters], PromptStrategy]
    prefer_cuda: bool
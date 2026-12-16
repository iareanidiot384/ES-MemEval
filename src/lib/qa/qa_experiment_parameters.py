from pathlib import Path
from typing import NamedTuple

from lib.qa.qa_context import HistoryContext, Mem0Context


class QaExperimentParameters(NamedTuple):
    output_directory: Path
    context: HistoryContext | Mem0Context
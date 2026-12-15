from pathlib import Path
from typing import NamedTuple

from lib.qa.qa_context import HistoryContext


class QaExperimentParameters(NamedTuple):
    output_directory: Path
    context: HistoryContext
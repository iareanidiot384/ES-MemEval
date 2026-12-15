import pathlib as _pathlib
import csdir as _csdir
import csfile as _csfile
from transformers.utils import is_torch_cuda_available as _is_torch_cuda_available

from lib.shared.chat_models.openai_model_indicator import OpenaiModelIndicator as _OpenaiModelIndicator


# Setting to False ensures that the GPUs are not used.
prefer_cuda: bool = _is_torch_cuda_available()

# DeepSeek ignores temperature in thinking mode.
answer_model: _OpenaiModelIndicator = _OpenaiModelIndicator(
    "deepseek-flash",
    _csfile.read_all_text("./secrets/deepseek_api_key.txt").strip(),
    base_url="https://api.deepseek.com",
    context_window=1_048_576,
    temperature=0,
    reasoning_effort="none",
)

# The judge rejects temperature=0; omit temperature to use OpenAI's default.
judge_model: _OpenaiModelIndicator = _OpenaiModelIndicator(
    "gpt-6.2-sol",
    _csfile.read_all_text("./secrets/open_ai_api_key.txt").strip(),
    base_url="https://api.openai.com/v1",
    context_window=128_000,  # Local token budget; the model's API limit is unverified.
)

# Experiments will output to a sub-directory of this directory.
output_directory: _pathlib.Path = _csdir.create_directory("./outputs")

# Path of our dataset.
data_path: _pathlib.Path = _pathlib.Path("./data/evo_emo.json")

# Setting to a value greater than zero will enable multiprocessing.
# Setting to zero will disable it, which can be helpful in certain situations.
# (Setting to one will still enable multiprocessing, but it generally does not offer any benefits.)
# (It is recommended to disable multiprocessing on the first run, as some models may need to be downloaded.)
multiprocessing_workers: int = 0

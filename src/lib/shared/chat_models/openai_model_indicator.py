from typing import Sequence

from lib.shared.basic_tools.chat_logger import ChatLogger
from lib.shared.chat_models.chat_model_indicator import ChatModelIndicator
from lib.shared.chat_models.openai_model import OpenaiModel


class OpenaiModelIndicator(ChatModelIndicator):
    def __init__(self,
                 model: str,
                 api_key: str,
                 retry: Sequence[float] = (1, 4, 16, 64),
                 *,
                 base_url: str,
                 context_window: int,
                 temperature: float | None = None,
                 reasoning_effort: str | None = None) -> None:
        self.__model: str = model
        self.__api_key: str = api_key
        self.__retry: list[float] = list(retry)
        self.__base_url: str = base_url
        self.__context_window: int = context_window
        self.__temperature: float | None = temperature
        self.__reasoning_effort: str | None = reasoning_effort
    
    def model(self) -> str:
        return self.__model

    def api_key(self) -> str:
        return self.__api_key

    def retry(self) -> Sequence[float]:
        return self.__retry

    def create_model(self, logger: ChatLogger, max_tokens: int | None = None, *,
                     retry: bool = True) -> OpenaiModel:
        return OpenaiModel(self.api_key(), logger, self.model(), self.retry() if retry else (), max_tokens,
                           base_url=self.__base_url, context_window=self.__context_window,
                           temperature=self.__temperature, reasoning_effort=self.__reasoning_effort)
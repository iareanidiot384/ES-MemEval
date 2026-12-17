from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import Executor, Future
import csv
from pathlib import Path
import re
from statistics import mean, median
import time
from typing import NamedTuple, Sequence
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from openai import APIError, APIStatusError

from lib.qa.qa_context import MemoryContext, MemoryRecall, MemoryRequestError
from lib.qa.qa_experiment_parameters import QaExperimentParameters
from lib.shared.basic_tools.chat_logger import ChatLogger
from lib.shared.basic_tools.csv_file_writer import CsvFileWriter
from lib.shared.basic_tools.csv_merger import CsvMerger
from lib.shared.basic_tools.executor_selector import ExecutorSelector
from lib.shared.chat_models.chat_model import ChatModel
from lib.shared.chat_rooms.chat_room import ChatRoom
from lib.shared.data_provider.raw_question import RawQuestion
from lib.shared.data_provider.raw_seeker import RawSeeker
from lib.shared.prompt_strategies.fixed_strategy import FixedStrategy


class QaResult(NamedTuple):
    seeker_id: str
    question_id: str
    condition: str
    capability: str
    answer: str
    score: int | None
    abstained: str
    latency: float | None
    input_tokens: int | None
    output_tokens: int | None
    error: str
    judge_score_1: int | None
    judge_score_2: int | None
    judge_score_3: int | None


type JudgeScores = tuple[int | None, int | None, int | None]

MEMORY_RESULT_FIELDS = ("memory_text", "ingestion_time", "failed_writes", "recall_latency")
RECALL_RESULT_FIELDS = ("recalled_item_count", "memory_text_tokens")


class QaSummary(NamedTuple):
    mean_score: float | None
    mean_score_by_capability: dict[str, float | None]
    abstention_rate: float | None


def summarize_results(path: Path) -> QaSummary:
    """Summarize one condition's CSV. Blank scores are pending, not zero."""
    scores: list[int] = []
    by_capability: dict[str, list[int]] = defaultdict(list)
    total = abstained = 0
    with path.open(newline="", encoding="utf8") as file:
        for row in csv.DictReader(file):
            total += 1
            abstained += row["abstained"] == "yes"
            capability_scores = by_capability[row["capability"]]
            if row["score"] != "":
                score = int(row["score"])
                scores.append(score)
                capability_scores.append(score)
    return QaSummary(
        mean(scores) if scores else None,
        {capability: mean(values) if values else None for capability, values in by_capability.items()},
        abstained / total if total else None,
    )


_CALL_ERRORS = (APIError, OSError, RuntimeError, ValueError)


def _error_detail(error: Exception) -> str:
    # Provider error text can contain credentials.
    name = type(error).__name__
    return f"{name} (HTTP {error.status_code})" if isinstance(error, APIStatusError) else name


class QaExperiment:
    def __init__(self, parameters: QaExperimentParameters) -> None:
        self.__parameters = parameters

    def start(self, data: list[RawSeeker], workers: int, *, condition: str,
              preingested: Mapping[str, tuple[float, int]] | None = None) -> None:
        """Run one named condition and write results with answer latency in seconds."""
        if not condition.strip():
            raise ValueError("A non-empty QA condition is required.")
        if preingested is not None:
            context = self.__parameters.context
            if not isinstance(context, MemoryContext) or context.relaxed or preingested.keys() != {
                seeker["id"] for seeker in data
            }:
                raise ValueError("Preingested metrics must cover the selected seekers in a writing condition.")
        futures: list[tuple[Future[Path | str], RawSeeker]] = []

        executor: Executor
        with ExecutorSelector.create(workers) as executor:
            seeker: RawSeeker
            for seeker in data:
                ingestion = None if preingested is None else preingested[seeker["id"]]
                future: Future[Path | str] = executor.submit(self._run_for_seeker, seeker, condition, ingestion)
                futures.append((future, seeker))
            
            executor.shutdown(wait=True, cancel_futures=False)

        paths: list[Path] = []
        failed: bool = False

        exception_file: CsvFileWriter
        with CsvFileWriter(self.__parameters.output_directory / "exceptions.csv") as exception_file:
            exception_file.write_row(["seeker", "exception"])

            for future, seeker in futures:
                current_path: Path | str = future.result()
                if isinstance(current_path, str):
                    failed = True
                    exception_file.write_row([seeker["id"], current_path])
                    continue

                exception_file.write_row([seeker["id"], ""])
                paths.append(current_path)
            
        CsvMerger.merge(self.__parameters.output_directory / "result.csv", paths)

        if failed:
            print(f"Some of the tasks has failed. For more details, see {exception_file.path()}")
    
    def _create_room(self, data: RawSeeker, *, memory_text: str | None = None) -> ChatRoom:
        system_prompt_str: str = """## Task Description
You are given a user question and a set of retrieved memory fragments.
Your task is to filter and summarize the relevant information from the memory fragments and generate a concise, accurate answer to the user's question based on the most pertinent details.
You may need to evaluate the relevance and accuracy of each memory fragment, and if needed, disregard irrelevant or incorrect information.
If the question cannot be answered with the available information, return "unknown."

## Input Format
Question: What did Sarah experience on her birthday in 2024?
Relevant Memory: 
1. [2024-08-15] Sarah spent her birthday with her family at a beach resort.
2. [2024-08-15] Sarah was surprised with a birthday cake from her friends.
3. [2024-08-14] Sarah was stressed at work before her birthday, dealing with tight deadlines.
4. [2024-08-15] Sarah enjoyed a quiet dinner with close friends on her birthday evening.

## Output Format
Answer: On her birthday in 2024, Sarah celebrated with family at a beach resort and was surprised with a birthday cake from her friends."""
        if memory_text is None:
            context = self.__parameters.context
            if isinstance(context, MemoryContext):
                raise ValueError(f"{context.name} context must be retrieved per question.")
            memory_text = context(data["dialog_history"])
        prompt = FixedStrategy([SystemMessage(system_prompt_str)], memory_text or None, [])

        def inplace_behavior(prompts: Sequence[BaseMessage], memory: str | None) -> Sequence[BaseMessage]:
            assert len(prompts) == 1
            assert isinstance(prompts[0], HumanMessage)
            assert isinstance(prompts[0].content, str)

            content: str = f"Question: {prompts[0].content}"
            if memory is not None:
                content = f"Relevant Memory:\n{memory}\n\n{content}"

            result: HumanMessage = prompts[0].model_copy()
            result.content = content
            return [result]

        return ChatRoom(prompt, inplace_behavior=inplace_behavior)

    def _generate_answer(self, model: ChatModel, room: ChatRoom, question: str) -> AIMessage:
        room.begin_session()
        try:
            room.append(HumanMessage(question))
            _, reply = room.generate(model)
            return reply
        finally:
            room.drop_session()

    @staticmethod
    def llm_as_a_judge(gold: str, prediction: str, question: str,
                       model: ChatModel, prompt_cache_key: str | None = None) -> int:
        _, reply = model.generate(
            [
                SystemMessage("You are a strict evaluator."),
                HumanMessage(f"""You are an impartial evaluator.
Your task is to score a model's answer to a given question against a gold (reference) answer. 

Scoring criteria:
- 0: Completely wrong or irrelevant
- 1: Partially correct but incomplete, vague, or missing key information
- 2: Completely correct and contextually accurate
If the gold answer is unknown, correctly answering "unknown" earns 2.

Question: {question}
Gold Answer: {gold}
Model Answer: {prediction}

## Output Instructions
- Output only one line. 
- The line must be in the exact format: "Score: X" where X is 0, 1, or 2. 
- Do not generate explanations or additional text.

## Output Format
Score: 1""")],
            prompt_cache_key,
        )
        match = re.fullmatch(r"Score: ([012])", reply.text().strip())
        if match is None:
            raise ValueError("Expected an integer judge score in the format 'Score: X'.")
        return int(match[1])

    @classmethod
    def grade_answer(cls, question: RawQuestion, answer: str, judge: ChatModel, cache_key: str,
                     previous: JudgeScores = (None, None, None)) -> tuple[int | None, JudgeScores]:
        def grade_once() -> int | None:
            for _ in range(4):
                try:
                    return cls.llm_as_a_judge(question["answer"], answer, question["question"], judge, cache_key)
                except _CALL_ERRORS:
                    continue
            return None

        first, second, third = (saved if saved is not None else grade_once() for saved in previous)
        score = None
        if first is not None and second is not None and third is not None:
            score = int(median((first, second, third)))
        return score, (first, second, third)

    def _score_question(self, seeker_id: str, group_id: str, question: RawQuestion, condition: str,
                        room: ChatRoom, model: ChatModel, judge: ChatModel, cache_key: str) -> QaResult:
        answer = ""
        input_tokens = output_tokens = None
        error = ""
        started = time.perf_counter()
        try:
            reply = self._generate_answer(model, room, question["question"])
        except _CALL_ERRORS as failure:
            error = f"answer_failed: {_error_detail(failure)}"
        else:
            answer = re.sub(r"^answer:\s*", "", reply.text().strip(), flags=re.IGNORECASE)
            if reply.usage_metadata is not None:
                input_tokens = reply.usage_metadata["input_tokens"]
                output_tokens = reply.usage_metadata["output_tokens"]
            if not answer:
                error = "empty_answer"
        latency = time.perf_counter() - started

        score: int | None = 0
        raw_scores: JudgeScores = (None, None, None)
        if not error:
            score, raw_scores = self.grade_answer(question, answer, judge, cache_key)
            if score is None:
                error = "judge_failed"

        abstained = "yes" if answer.casefold().removesuffix(".") == "unknown" else "no"
        return QaResult(seeker_id, f"{group_id}:{question['idx']}", condition, question["capability"],
                        answer, score, abstained, latency, input_tokens, output_tokens, error, *raw_scores)

    @staticmethod
    def _create_models(logger: ChatLogger) -> tuple[ChatModel, ChatModel]:
        from exe import common_configurations

        return (common_configurations.answer_model.create_model(logger),
                common_configurations.judge_model.create_model(logger, retry=False))

    def _run_for_seeker(self, seeker: RawSeeker, condition: str,
                        preingested: tuple[float, int] | None = None) -> Path | str:
        try:
            output_directory: Path = self.__parameters.output_directory / f"{seeker["id"]}"
            logger: ChatLogger = ChatLogger(output_directory / "logs_chat")
    
            context = self.__parameters.context
            backend = context if isinstance(context, MemoryContext) else None
            if backend is not None:
                if preingested is not None:
                    ingestion = preingested
                else:
                    ingestion = () if backend.relaxed else backend.ingest(seeker["id"], seeker["dialog_history"])
                room = None
            else:
                ingestion = ()
                room = self._create_room(seeker)
            model, judge = self._create_models(logger)
            judge_cache_key = str(uuid.uuid4())
            with CsvFileWriter(output_directory / "result.csv") as output:
                output.write_row(QaResult._fields + (
                    MEMORY_RESULT_FIELDS + RECALL_RESULT_FIELDS if backend is not None else ()
                ))
                for question_group in seeker["questions"]:
                    for question in question_group["questions"]:
                        metrics = ()
                        if backend is None:
                            assert room is not None
                            row = self._score_question(seeker["id"], question_group["id"], question, condition,
                                                       room, model, judge, judge_cache_key)
                        else:
                            started = time.perf_counter()
                            try:
                                memory = backend.recall_with_metrics(seeker["id"], question["question"])
                            except MemoryRequestError as error:
                                recall_latency = time.perf_counter() - started
                                memory = MemoryRecall("", 0, 0)
                                row = QaResult(seeker["id"], f"{question_group['id']}:{question['idx']}", condition,
                                               question["capability"], "", 0, "no", None, None, None,
                                               f"recall_failed: {error}", None, None, None)
                            else:
                                recall_latency = time.perf_counter() - started
                                row = self._score_question(
                                    seeker["id"], question_group["id"], question, condition,
                                    self._create_room(seeker, memory_text=memory.text), model, judge, judge_cache_key,
                                )
                            metrics = (memory.text, *(ingestion or ("", "")), recall_latency,
                                       memory.recalled_item_count, memory.memory_text_tokens)
                            ingestion = ()
                        output.write_row(value if value is not None else "" for value in (*row, *metrics))
                return output.path()
        except _CALL_ERRORS as exception:
            return _error_detail(exception)


import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx
from langchain_core.messages import AIMessage
from openai import RateLimitError

from lib.qa.qa_experiment import QaExperiment, QaSummary, summarize_results
from lib.qa.qa_experiment_parameters import QaExperimentParameters
from lib.shared.basic_tools.chat_logger import ChatLogger
from lib.shared.chat_models.chat_model import ChatModel
from lib.shared.chat_models.openai_model_indicator import OpenaiModelIndicator
from lib.shared.chat_rooms.chat_room import ChatRoom
from lib.shared.data_provider.raw_question import RawQuestion
from lib.shared.data_provider.raw_seeker import RawSeeker
from lib.shared.prompt_strategies.no_prompt_strategy import NoPromptStrategy


def question(idx: int, capability: str, gold: str) -> RawQuestion:
    return {"idx": idx, "capability": capability, "question": "What happened?", "answer": gold, "evidence": []}


class QaScoringTest(unittest.TestCase):
    def test_retains_all_questions_and_summarizes_scored_rows(self):
        seeker: RawSeeker = {
            "id": "example",
            "basic_info": {"name": "Example", "age": 30, "gender": "unspecified", "job": "writer",
                           "education": "unspecified", "nationality": "unspecified", "location": "unspecified"},
            "event_experience": [],
            "social_relationship": [],
            "dialog_history": [],
            "questions": [
                {"id": "g1", "questions": [question(0, "information extraction", "Read a book"),
                                           question(1, "abstention", "unknown")]},
                {"id": "g2", "questions": [question(0, "information extraction", "Went for a walk"),
                                           question(1, "conflict detection", "Left early")]},
            ],
            "summaries": [],
            "subsequent_topics": [],
        }
        model = Mock(spec=ChatModel)
        model.generate.side_effect = [
            ("log", AIMessage(content="Answer: Read a book",
                              usage_metadata={"input_tokens": 20, "output_tokens": 4, "total_tokens": 24})),
            ("log", AIMessage(content="Answer: UNKNOWN.")),
            RuntimeError("private provider error"),
            ("log", AIMessage(content="  \n ")),
        ]
        judge = Mock(spec=ChatModel)
        judge.generate.side_effect = [
            RuntimeError("transient judge error"),
            ("log", AIMessage(content="Score: 2.0")),
            ("log", AIMessage(content="Score: 2")),
            *(RuntimeError("judge down") for _ in range(4)),
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = QaExperiment(QaExperimentParameters(root, 2000, lambda _: NoPromptStrategy(), False))
            with (patch.object(experiment, "get_encoding_with_retry"),
                  patch.object(experiment, "_create_room", return_value=ChatRoom(NoPromptStrategy())),
                  patch.object(experiment, "_create_models", return_value=(model, judge))):
                experiment.start([seeker], workers=0, condition="no memory")

            result = root / "result.csv"
            with result.open(newline="", encoding="utf8") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames,
                                 ["seeker_id", "question_id", "condition", "capability", "answer", "score",
                                  "abstained", "latency", "input_tokens", "output_tokens", "error"])
                rows = list(reader)

            self.assertEqual([row["question_id"] for row in rows], ["g1:0", "g1:1", "g2:0", "g2:1"])
            self.assertTrue(all(row["seeker_id"] == "example" and row["condition"] == "no memory" for row in rows))
            self.assertTrue(all(float(row["latency"]) >= 0 for row in rows))
            self.assertEqual([row["answer"] for row in rows], ["Read a book", "UNKNOWN.", "", ""])
            self.assertEqual([row["score"] for row in rows], ["2", "", "0", "0"])
            self.assertEqual([row["abstained"] for row in rows], ["no", "yes", "no", "no"])
            self.assertEqual([row["error"] for row in rows],
                             ["", "judge_failed", "answer_failed: RuntimeError", "empty_answer"])
            self.assertEqual((rows[0]["input_tokens"], rows[0]["output_tokens"]), ("20", "4"))
            self.assertEqual((rows[2]["input_tokens"], rows[2]["output_tokens"]), ("", ""))
            self.assertEqual(model.generate.call_count, 4)
            self.assertEqual(judge.generate.call_count, 7)
            self.assertEqual(summarize_results(result),
                             QaSummary(2 / 3, {"information extraction": 1, "abstention": None,
                                               "conflict detection": 0}, 1 / 4))

    def test_single_judge_attempt_disables_sdk_and_wrapper_retries(self):
        indicator = OpenaiModelIndicator("test-judge", "test-key", base_url="https://example.test/v1",
                                         context_window=1024)
        model = indicator.create_model(Mock(spec=ChatLogger), retry=False)
        request_count = 0

        def fail(request: httpx.Request) -> httpx.Response:
            nonlocal request_count
            request_count += 1
            self.assertEqual(json.loads(request.content)["model"], "test-judge")
            return httpx.Response(429, json={"error": {"message": "Please try again in 1ms."}})

        with httpx.Client(transport=httpx.MockTransport(fail)) as client:
            with patch.object(model.client.root_client, "_client", client):
                with self.assertRaises(RateLimitError):
                    QaExperiment.llm_as_a_judge("Blue", "Blue", "What color?", model)

        self.assertEqual(request_count, 1)

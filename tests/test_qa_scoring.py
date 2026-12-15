import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx
from langchain_core.messages import AIMessage
from openai import RateLimitError

from exe.qa.regrade_qa import regrade
from exe.qa.run_qa import first_questions
from lib.qa.qa_context import CONDITIONS
from lib.qa.qa_experiment import QaExperiment, QaSummary, summarize_results
from lib.qa.qa_experiment_parameters import QaExperimentParameters
from lib.shared.basic_tools.chat_logger import ChatLogger
from lib.shared.chat_models.chat_model import ChatModel
from lib.shared.chat_models.openai_model_indicator import OpenaiModelIndicator
from lib.shared.data_provider.raw_data_provider import RawDataProvider
from lib.shared.data_provider.raw_question import RawQuestion
from lib.shared.data_provider.raw_seeker import RawSeeker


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
            ("log", AIMessage(content="Score: 0")),
            ("log", AIMessage(content="Score: 2")),
            ("log", AIMessage(content="Score: 1")),
            *(RuntimeError("judge down") for _ in range(4)),
            ("log", AIMessage(content="Score: 2")),
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = QaExperiment(QaExperimentParameters(root, CONDITIONS["no_memory"]))
            with patch.object(experiment, "_create_models", return_value=(model, judge)):
                experiment.start([seeker], workers=0, condition="no memory")

            result = root / "result.csv"
            with result.open(newline="", encoding="utf8") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames,
                                 ["seeker_id", "question_id", "condition", "capability", "answer", "score",
                                  "abstained", "latency", "input_tokens", "output_tokens", "error",
                                  "judge_score_1", "judge_score_2", "judge_score_3"])
                rows = list(reader)

            self.assertEqual([row["question_id"] for row in rows], ["g1:0", "g1:1", "g2:0", "g2:1"])
            self.assertTrue(all(row["seeker_id"] == "example" and row["condition"] == "no memory" for row in rows))
            self.assertTrue(all(float(row["latency"]) >= 0 for row in rows))
            self.assertEqual([row["answer"] for row in rows], ["Read a book", "UNKNOWN.", "", ""])
            self.assertEqual([row["score"] for row in rows], ["2", "", "0", "0"])
            self.assertEqual([row["abstained"] for row in rows], ["no", "yes", "no", "no"])
            self.assertEqual([row["error"] for row in rows],
                             ["", "judge_failed", "answer_failed: RuntimeError", "empty_answer"])
            self.assertEqual(
                [(row["judge_score_1"], row["judge_score_2"], row["judge_score_3"]) for row in rows],
                [("2", "0", "2"), ("1", "", "2"), ("", "", ""), ("", "", "")],
            )
            self.assertEqual((rows[0]["input_tokens"], rows[0]["output_tokens"]), ("20", "4"))
            self.assertEqual((rows[2]["input_tokens"], rows[2]["output_tokens"]), ("", ""))
            self.assertEqual(model.generate.call_count, 4)
            self.assertEqual(judge.generate.call_count, 11)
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


class QaBaselinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = Path(__file__).resolve().parents[1] / "data"
        cls.seekers = {seeker["id"]: seeker for seeker in RawDataProvider.load(cls.data_dir / "evo_emo.json")}
        cls.saved_ids = (cls.data_dir / "qa_seeker_ids.txt").read_text(encoding="utf8").splitlines()
        cls.seeker = cls.seekers[cls.saved_ids[0]]

    def test_saved_sample_and_question_limit_keep_dataset_order(self):
        self.assertEqual(self.saved_ids, random.Random(42).sample(sorted(self.seekers), 3))
        first, second, *_ = self.seeker["questions"]
        limited = first_questions(self.seeker, len(first["questions"]) + 1)
        self.assertEqual(limited["questions"], [first, {"id": second["id"], "questions": second["questions"][:1]}])

    def test_regrade_reuses_matching_saved_scores(self):
        group = self.seeker["questions"][0]
        question = group["questions"][0]
        fields = ("seeker_id", "question_id", "condition", "capability", "answer", "score",
                  "abstained", "latency", "input_tokens", "output_tokens", "error")
        judge = Mock(spec=ChatModel)
        judge.generate.return_value = ("log", AIMessage(content="Score: 0"))
        with TemporaryDirectory() as directory:
            first = Path(directory) / "result.csv"
            second = Path(directory) / "regraded.csv"

            def write_legacy(path: Path, answer: str, score: int) -> None:
                with path.open("w", newline="", encoding="utf8") as file:
                    writer = csv.writer(file)
                    writer.writerow(fields)
                    writer.writerow([self.seeker["id"], f"{group['id']}:{question['idx']}", "no_memory",
                                     question["capability"], answer, score, "no", 1, 2, 3, ""])

            write_legacy(first, "saved answer", 0)
            write_legacy(second, "different answer", 2)
            with self.assertRaisesRegex(ValueError, "same saved answers"):
                regrade(first, [self.seeker], judge, second)
            judge.generate.assert_not_called()

            write_legacy(second, "saved answer", 2)
            output = regrade(first, [self.seeker], judge, second)
            with output.open(newline="", encoding="utf8") as file:
                row = next(csv.DictReader(file))
            self.assertEqual([row["judge_score_1"], row["judge_score_2"], row["judge_score_3"], row["score"]],
                             ["0", "2", "0", "0"])
            self.assertIn("Model Answer: saved answer", judge.generate.call_args.args[0][-1].text())
            regrade(output, [self.seeker], judge)
            judge.generate.assert_called_once()

    def test_baselines_send_only_their_intended_context_before_the_question(self):
        messages = {}
        for condition in ("no_memory", "full_history"):
            model = Mock(spec=ChatModel)
            model.generate.return_value = ("log", AIMessage(content="unknown"))
            experiment = QaExperiment(QaExperimentParameters(Path("."), CONDITIONS[condition]))
            experiment._generate_answer(model, experiment._create_room(self.seeker), "What happened?")
            messages[condition] = [message.text() for message in model.generate.call_args.args[0]]

        system, no_memory = messages["no_memory"]
        full_system, full_history = messages["full_history"]
        self.assertEqual(full_system, system)
        self.assertEqual(no_memory, "Question: What happened?")
        prefix, separator, question_text = full_history.rpartition("\n\n")
        self.assertEqual(separator + question_text, "\n\nQuestion: What happened?")
        self.assertTrue(prefix.startswith("Relevant Memory:\n"))
        sessions = prefix.removeprefix("Relevant Memory:\n")
        for session in self.seeker["dialog_history"]:
            timestamp = f"[{session['timestamp']}]\n"
            self.assertTrue(sessions.startswith(timestamp))
            sessions = sessions[len(timestamp):]
            for turn in session["dialogue"]:
                line = f"{turn['role']}: {turn['content']}"
                self.assertTrue(sessions.startswith(line))
                sessions = sessions[len(line):].removeprefix("\n")
            sessions = sessions.removeprefix("\n")
        self.assertEqual(len(sessions), 0)

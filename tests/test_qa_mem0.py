from contextlib import contextmanager
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from exe.qa.regrade_qa import regrade
from lib.qa.qa_context import Mem0Context, Mem0SetupError
from lib.qa.qa_experiment import QaExperiment
from lib.qa.qa_experiment_parameters import QaExperimentParameters
from lib.shared.data_provider.raw_dialog_history import RawDialogHistory
from lib.shared.data_provider.raw_seeker import RawSeeker


SCOPE = "prod_mem0_u0_c17"
HISTORY: list[RawDialogHistory] = [
    {"id": "s1", "timestamp": "2025-01-01", "emotion": "", "topic": "", "summary": "", "observation": [],
     "dialogue": [{"idx": 0, "role": "seeker", "content": "Notebook is turquoise."},
                  {"idx": 1, "role": "supporter", "content": "Good choice."}]},
    {"id": "s2", "timestamp": "2025-01-02", "emotion": "", "topic": "", "summary": "", "observation": [],
     "dialogue": [{"idx": 0, "role": "seeker", "content": "Notebook label is orchid."}]},
]


@contextmanager
def fake_mem0(respond):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            status, result = respond(self.path, payload)
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield Mem0Context(server.server_port), requests
        finally:
            server.shutdown()
            thread.join()


def write_payload(text: str) -> tuple[str, dict[str, object]]:
    return "/memories", {"user_id": SCOPE, "messages": [{"role": "user", "content": text}]}


class Mem0Test(unittest.TestCase):
    def test_ingests_only_user_turns_in_order_and_logs_permanent_write_failure(self):
        def respond(path, payload):
            if path == "/memories" and payload["messages"][0]["content"] == "Notebook is turquoise.":
                return 503, {"detail": "must not be logged"}
            return 200, {"results": []}

        with fake_mem0(respond) as (mem0, requests), self.assertLogs(level="WARNING") as logs:
            elapsed, failed = mem0.ingest("p17", HISTORY)
        self.assertGreater(elapsed, 0)
        self.assertEqual(failed, 1)
        self.assertIn("p17, session s1, turn 0 after 4 attempts: HTTP 503", logs.output[0])
        self.assertNotIn("must not be logged", logs.output[0])
        self.assertEqual(
            requests,
            [("/search", {"query": "Mem0 benchmark scope check", "user_id": SCOPE, "limit": 5}),
             *[write_payload("Notebook is turquoise.")] * 4,
             write_payload("Notebook label is orchid.")],
        )
        with fake_mem0(lambda *_: (200, {"results": []})) as (mem0, requests):
            _, failed = mem0.ingest("p17", HISTORY, limit=1)
        self.assertEqual(failed, 0)
        self.assertEqual(requests[1:], [write_payload("Notebook is turquoise.")])

    def test_refuses_missing_dates_and_existing_memory_without_writing(self):
        with fake_mem0(lambda *_: (200, {"results": [{"user_id": SCOPE, "memory": "Keep me"}]})) as (mem0, requests):
            with self.assertRaisesRegex(Mem0SetupError, "Missing session date"):
                mem0.ingest("p17", [{**HISTORY[0], "timestamp": ""}])
            self.assertFalse(requests)
            with self.assertRaisesRegex(Mem0SetupError, "already contains data"):
                mem0.ingest("p17", HISTORY)
        self.assertEqual([path for path, _ in requests], ["/search"])

    def test_recall_limits_items_characters_and_tokens(self):
        hits = [{"user_id": SCOPE, "memory": ch * 401} for ch in "abcdef"]
        with fake_mem0(lambda *_: (200, {"results": hits})) as (mem0, _):
            # Simulate an encoding of 1 token per ASCII character, without downloading a vocabulary.
            encoding = Mock()
            encoding.encode_ordinary.side_effect = lambda text: list(text.encode())
            encoding.decode.side_effect = lambda tokens, **_: bytes(tokens).decode()
            with patch("lib.qa.qa_context.tiktoken.get_encoding", return_value=encoding):
                result = mem0.recall("p17", "Notebook?")
        self.assertEqual(result.splitlines(), ["a" * 400, "b" * 400, "c" * 400, "d" * 400, "e" * 396])
        self.assertEqual(len(result), 2000)

    def test_runner_saves_question_memory_and_regrades_without_dropping_metrics(self):
        def respond(path, payload):
            if path == "/memories" or payload["query"] == "Mem0 benchmark scope check":
                return 200, {"results": []}
            if payload["query"] == "What color?":
                return 200, {"results": [{"user_id": SCOPE, "memory": "Notebook is turquoise."}]}
            return 503, {}

        seeker: RawSeeker = {
            "id": "p17",
            "basic_info": {"name": "", "age": 30, "gender": "", "job": "",
                           "education": "", "nationality": "", "location": ""},
            "event_experience": [],
            "social_relationship": [],
            "dialog_history": HISTORY,
            "questions": [{"id": "g1", "questions": [
                {"idx": 0, "capability": "information extraction", "question": "What color?", "answer": "Turquoise",
                 "evidence": []},
                {"idx": 1, "capability": "information extraction", "question": "What label?", "answer": "Orchid",
                 "evidence": []},
            ]}],
            "summaries": [],
            "subsequent_topics": [],
        }
        model, judge = Mock(), Mock()
        model.generate.return_value = ("log", AIMessage(content="Answer: Turquoise"))
        judge.generate.return_value = ("log", AIMessage(content="Score: 2"))
        with TemporaryDirectory() as directory, fake_mem0(respond) as (mem0, requests):
            root = Path(directory)
            experiment = QaExperiment(QaExperimentParameters(root, mem0))
            with patch.object(experiment, "_create_models", return_value=(model, judge)):
                experiment.start([seeker], workers=0, condition="mem0")
            original = root / "result.csv"
            with original.open(newline="", encoding="utf8") as file:
                rows = list(csv.DictReader(file))
            regraded = regrade(original, [seeker], judge)
            with regraded.open(newline="", encoding="utf8") as file:
                self.assertEqual(list(csv.DictReader(file)), rows)

        self.assertEqual(requests[-2:], [
            ("/search", {"query": "What color?", "user_id": SCOPE, "limit": 5}),
            ("/search", {"query": "What label?", "user_id": SCOPE, "limit": 5}),
        ])
        first, second = rows
        self.assertEqual((first["memory_text"], first["score"], first["failed_writes"]),
                         ("Notebook is turquoise.", "2", "0"))
        self.assertGreater(float(first["ingestion_time"]), 0)
        self.assertTrue(all(float(row["recall_latency"]) > 0 for row in rows))
        self.assertEqual((second["memory_text"], second["score"], second["ingestion_time"], second["error"]),
                         ("", "0", "", "recall_failed: HTTP 503"))
        model.generate.assert_called_once()
        self.assertEqual(model.generate.call_args.args[0][-1].text(),
                         "Relevant Memory:\nNotebook is turquoise.\n\nQuestion: What color?")
        self.assertEqual(judge.generate.call_count, 3)

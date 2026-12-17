from contextlib import contextmanager
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from exe.qa.regrade_qa import regrade
from lib.qa.qa_context import CogneeContext, GraphitiContext, Mem0Context, MemoryRequestError, MemorySetupError, ReMeContext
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
def fake_memory_service(respond, context_at_port=Mem0Context, *, api_key=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            if api_key is not None and self.headers.get("X-API-Key") != api_key:
                status, result = 401, {}
            else:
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
            yield context_at_port(server.server_port), requests
        finally:
            server.shutdown()
            thread.join()


def write_payload(text: str) -> tuple[str, dict[str, object]]:
    return "/memories", {"user_id": SCOPE, "messages": [{"role": "user", "content": text}]}


class Mem0Test(unittest.TestCase):
    def test_relaxed_recall_preserves_long_items_and_refuses_ingestion(self):
        hits = [{"user_id": SCOPE, "memory": ch * 610} for ch in "abcde"]
        encoding = Mock()
        encoding.encode_ordinary.side_effect = lambda text: list(text.encode())
        encoding.decode.side_effect = lambda tokens, **_: bytes(tokens).decode()
        with fake_memory_service(lambda *_: (200, {"results": hits}),
                                 lambda port: Mem0Context(port, relaxed=True)) as (mem0, requests):
            with self.assertRaisesRegex(MemorySetupError, "cannot ingest"):
                mem0.ingest("p17", HISTORY)
            with patch("lib.qa.qa_context.tiktoken.get_encoding", return_value=encoding):
                result = mem0.recall_with_metrics("p17", "Notebook?")
        self.assertEqual(requests, [("/search", {"query": "Notebook?", "user_id": SCOPE, "limit": 20})])
        self.assertEqual(result.text.splitlines(), ["a" * 610, "b" * 610, "c" * 610, "d" * 167])
        self.assertEqual((result.recalled_item_count, result.memory_text_tokens), (5, 2000))

    def test_ingests_only_user_turns_in_order_and_logs_permanent_write_failure(self):
        def respond(path, payload):
            if path == "/memories" and payload["messages"][0]["content"] == "Notebook is turquoise.":
                return 503, {"detail": "must not be logged"}
            return 200, {"results": []}

        with fake_memory_service(respond) as (mem0, requests), self.assertLogs(level="WARNING") as logs:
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
        with fake_memory_service(lambda *_: (200, {"results": []})) as (mem0, requests):
            _, failed = mem0.ingest("p17", HISTORY, limit=1)
        self.assertEqual(failed, 0)
        self.assertEqual(requests[1:], [write_payload("Notebook is turquoise.")])

    def test_refuses_missing_dates_and_existing_memory_without_writing(self):
        with fake_memory_service(
            lambda *_: (200, {"results": [{"user_id": SCOPE, "memory": "Keep me"}]})
        ) as (mem0, requests):
            with self.assertRaisesRegex(MemorySetupError, "Missing session date"):
                mem0.ingest("p17", [{**HISTORY[0], "timestamp": ""}])
            self.assertFalse(requests)
            with self.assertRaisesRegex(MemorySetupError, "already contains data"):
                mem0.ingest("p17", HISTORY)
        self.assertEqual([path for path, _ in requests], ["/search"])

    def test_recall_limits_items_characters_and_tokens(self):
        hits = [{"user_id": SCOPE, "memory": ch * 401} for ch in "abcdef"]
        with fake_memory_service(lambda *_: (200, {"results": hits})) as (mem0, _):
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
        with TemporaryDirectory() as directory, fake_memory_service(respond) as (mem0, requests):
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


REME_SCOPE = "prod_reme_u0_c17"
REME_STORE = Path("reme/text-embedding-3-small-1536/local_vector_store")


class ReMeTest(unittest.TestCase):
    def test_copies_lab_payloads_retries_failed_write_and_clips_recall(self):
        def respond(path, payload):
            if path == "/summary_personal_memory":
                text = payload["trajectories"][0]["messages"][0]["content"]
                return 200, {"success": text != "Notebook is turquoise."}
            return 200, {"success": True, "metadata": {"memory_list": [
                {"workspace_id": REME_SCOPE, "content": ch * (395 if ch == "e" else 401)} for ch in "abcdef"
            ]}}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / REME_STORE).mkdir(parents=True)
            with fake_memory_service(respond, lambda port: ReMeContext(root, port)) as (reme, requests):
                with self.assertLogs(level="WARNING") as logs:
                    elapsed, failed = reme.ingest("p17", HISTORY)
                result = reme.recall("p17", "Notebook?")
        self.assertGreater(elapsed, 0)
        self.assertEqual(failed, 1)
        self.assertIn("ReMe write failed for p17, session s1, turn 0 after 4 attempts", logs.output[0])

        def write(text):
            return "/summary_personal_memory", {
                "workspace_id": REME_SCOPE,
                "trajectories": [{"score": 1.0, "messages": [{"role": "user", "content": text}]}],
            }

        self.assertEqual(requests, [
            *[write("Notebook is turquoise.")] * 4,
            write("Notebook label is orchid."),
            ("/retrieve_personal_memory", {"query": "Notebook?", "workspace_id": REME_SCOPE, "top_k": 5}),
        ])
        self.assertEqual(result.splitlines(), [*[ch * 400 for ch in "abcd"], "e" * 395])

    def test_existing_workspace_stops_before_any_request_even_if_search_would_be_empty(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / REME_STORE / f"{REME_SCOPE}.jsonl"
            workspace.parent.mkdir(parents=True)
            workspace.write_text('{"content":"Keep me"}\n', encoding="utf8")
            empty = {"success": True, "metadata": {"memory_list": []}}
            with fake_memory_service(lambda *_: (200, empty), lambda port: ReMeContext(root, port)) as (reme, requests):
                with self.assertRaisesRegex(MemorySetupError, "bench_reme_p17 .*already contains data"):
                    reme.ingest("p17", HISTORY)
                self.assertFalse(requests)
            self.assertEqual(workspace.read_text(encoding="utf8"), '{"content":"Keep me"}\n')

    def test_rejects_unscoped_recall(self):
        result = {"success": True, "metadata": {"memory_list": [{"workspace_id": "other", "content": "Elsewhere"}]}}
        with fake_memory_service(lambda *_: (200, result), lambda port: ReMeContext(port=port)) as (reme, _):
            with self.assertRaisesRegex(MemoryRequestError, "unscoped"):
                reme.recall("p17", "Notebook?")


COGNEE_SCOPE = "prod_cognee_u0_c17"
COGNEE_INDEX = Path("cognee/system/databases/cognee_db")
FAKE_COGNEE_KEY = "fake-local-key-for-offline-testing-only"


class CogneeTest(unittest.TestCase):
    def test_copies_authenticated_payloads_with_stable_ids_and_session_dates(self):
        def respond(path, payload):
            if path == "/recall":
                return 200, {"results": [{"scope": COGNEE_SCOPE, "content": "Notebook is turquoise."}]}
            if payload["message_id"] == 1:
                return 503, {}
            return 200, {"success": True}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cognee").mkdir()
            with fake_memory_service(respond, lambda port: CogneeContext(root, FAKE_COGNEE_KEY, port),
                                     api_key=FAKE_COGNEE_KEY) as (cognee, requests):
                with self.assertLogs(level="WARNING") as logs:
                    elapsed, failed = cognee.ingest("p17", HISTORY)
                self.assertEqual(cognee.recall("p17", "Notebook?"), "Notebook is turquoise.")
        self.assertGreater(elapsed, 0)
        self.assertEqual(failed, 1)
        self.assertIn("after 4 attempts: HTTP 503", logs.output[0])
        self.assertEqual(requests, [
            *[("/write", {"scope": COGNEE_SCOPE, "text": "Notebook is turquoise.", "message_id": 1,
                          "timestamp": "2025-01-01T00:00:00Z"})] * 4,
            ("/write", {"scope": COGNEE_SCOPE, "text": "Notebook label is orchid.", "message_id": 2,
                        "timestamp": "2025-01-02T00:00:00Z"}),
            ("/recall", {"scope": COGNEE_SCOPE, "text": "Notebook?"}),
        ])

    def test_refuses_existing_or_unverifiable_dataset_before_writing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / COGNEE_INDEX
            db.parent.mkdir(parents=True)
            connection = sqlite3.connect(db)
            try:
                with fake_memory_service(lambda *_: (200, {"success": True}),
                                         lambda port: CogneeContext(root, FAKE_COGNEE_KEY, port)) as (cognee, requests):
                    with self.assertRaisesRegex(MemorySetupError, "Could not verify an empty Cognee scope"):
                        cognee.ingest("p17", HISTORY)
                    connection.execute("CREATE TABLE datasets (name TEXT)")
                    connection.execute("INSERT INTO datasets VALUES (?)", (COGNEE_SCOPE,))
                    connection.commit()
                    with self.assertRaisesRegex(MemorySetupError, "bench_cognee_p17 .*already contains data"):
                        cognee.ingest("p17", HISTORY)
                    self.assertFalse(requests)
                self.assertEqual(connection.execute("SELECT name FROM datasets").fetchall(), [(COGNEE_SCOPE,)])
            finally:
                connection.close()


class GraphitiTest(unittest.TestCase):
    def test_preingested_scope_never_writes_and_empty_recall_still_answers(self):
        seeker: RawSeeker = {
            "id": "p17",
            "basic_info": {"name": "", "age": 30, "gender": "", "job": "",
                           "education": "", "nationality": "", "location": ""},
            "event_experience": [],
            "social_relationship": [],
            "dialog_history": HISTORY,
            "questions": [{"id": "g1", "questions": [
                {"idx": 0, "capability": "abstention", "question": "What color?", "answer": "unknown",
                 "evidence": []},
            ]}],
            "summaries": [],
            "subsequent_topics": [],
        }
        model, judge = Mock(), Mock()
        model.generate.return_value = ("log", AIMessage(content="Answer: unknown"))
        judge.generate.return_value = ("log", AIMessage(content="Score: 2"))

        def graphiti_at_port(port: int) -> GraphitiContext:
            return GraphitiContext(FAKE_COGNEE_KEY, port)

        with TemporaryDirectory() as directory, fake_memory_service(
            lambda *_: (200, {"results": []}), graphiti_at_port, api_key=FAKE_COGNEE_KEY,
        ) as (graphiti, requests):
            with self.assertRaisesRegex(MemorySetupError, "episode-index checkpoint"):
                graphiti.ingest("p17", HISTORY)
            root = Path(directory)
            experiment = QaExperiment(QaExperimentParameters(root, graphiti))
            with patch.object(experiment, "_create_models", return_value=(model, judge)):
                experiment.start([seeker], workers=0, condition="graphiti", preingested={"p17": (17.5, 0)})
            with (root / "result.csv").open(newline="", encoding="utf-8") as file:
                row, = csv.DictReader(file)

        self.assertEqual(requests, [("/recall", {"scope": "prod_graphiti_u0_c17", "text": "What color?"})])
        self.assertEqual(model.generate.call_args.args[0][-1].text(), "Question: What color?")
        self.assertEqual(judge.generate.call_count, 3)
        self.assertEqual(
            (row["score"], row["memory_text"], row["recalled_item_count"], row["ingestion_time"], row["failed_writes"]),
            ("2", "", "0", "17.5", "0"),
        )

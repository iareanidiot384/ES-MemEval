from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import date
from http.client import HTTPConnection, HTTPException
from itertools import islice
import json
import logging
from pathlib import Path
import re
import sqlite3
from time import perf_counter
from typing import NamedTuple

import tiktoken

from lib.shared.data_provider.raw_dialog_history import RawDialogHistory


type HistoryContext = Callable[[Sequence[RawDialogHistory]], str]


def no_memory(_history: Sequence[RawDialogHistory]) -> str:
    return ""


def full_history(history: Sequence[RawDialogHistory]) -> str:
    return "\n\n".join(
        f"[{session['timestamp']}]\n" + "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in session["dialogue"]
        )
        for session in history
    )


class MemoryRequestError(RuntimeError):
    pass


class MemorySetupError(Exception):
    pass


class MemoryRecall(NamedTuple):
    text: str
    recalled_item_count: int
    memory_text_tokens: int


class MemoryContext(ABC):
    backend: str
    name: str
    body: str

    def __init__(self, port: int, *, api_key: str = "", relaxed: bool = False) -> None:
        self.port = port
        self._api_key = api_key
        self.relaxed = relaxed

    def _scope(self, seeker_id: str) -> str:
        match = re.fullmatch(r"p([0-9]+)", seeker_id)
        if match is None:
            raise MemorySetupError(f"Cannot map {self.name} scope for seeker {seeker_id}.")
        return f"prod_{self.backend}_u0_c{match[1]}"

    def _post(self, path: str, payload: dict[str, object], *, timeout: int = 30) -> dict[str, object]:
        connection = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        try:
            connection.request("POST", path, json.dumps(payload), headers)
            with connection.getresponse() as response:
                if not 200 <= response.status < 300:
                    raise MemoryRequestError(f"HTTP {response.status}")
                result = json.loads(response.read())
        except (OSError, HTTPException, ValueError) as error:
            raise MemoryRequestError(type(error).__name__) from None
        finally:
            connection.close()
        if not isinstance(result, dict) or result.get("success") is False:
            raise MemoryRequestError("invalid response")
        return result

    @staticmethod
    def _scoped_results(results: object, owner: str, scope: str) -> list[dict[str, object]]:
        if not isinstance(results, list) or any(
            not isinstance(item, dict) or item.get(owner) != scope for item in results
        ):
            raise MemoryRequestError("invalid or unscoped search results")
        return results

    @abstractmethod
    def _search(self, scope: str, query: str) -> list[dict[str, object]]:
        ...

    @abstractmethod
    def _write(self, scope: str, text: str, timestamp: str, message_id: int) -> None:
        ...

    def _scope_has_data(self, scope: str) -> bool:
        return bool(self._search(scope, f"{self.name} benchmark scope check"))

    def ingest(self, seeker_id: str, history: Sequence[RawDialogHistory], *,
               limit: int | None = None) -> tuple[float, int]:
        if self.relaxed:
            raise MemorySetupError(f"{self.name} relaxed recall cannot ingest or modify a store.")
        scope = self._scope(seeker_id)
        if any(not isinstance(date := session.get("timestamp"), str) or not date.strip() for session in history):
            raise MemorySetupError(f"Missing session date for {seeker_id}; confirm the dates before running {self.name}.")
        try:
            existing = self._scope_has_data(scope)
        except MemoryRequestError as error:
            raise MemorySetupError(f"Could not verify an empty {self.name} scope for {seeker_id}: {error}.") from None
        if existing:
            raise MemorySetupError(
                f"{self.name} scope bench_{self.backend}_{seeker_id} ({scope}) already contains data. "
                "Ingestion stopped; confirm a fresh run folder before retrying. Nothing was deleted."
            )

        started = perf_counter()
        failed = 0
        turns = ((session, turn) for session in history
                 for turn in session["dialogue"] if turn["role"] == "seeker")
        for message_id, (session, turn) in enumerate(islice(turns, limit), start=1):
            for attempt in range(4):
                try:
                    self._write(scope, turn["content"], session["timestamp"], message_id)
                    break
                except MemoryRequestError as error:
                    if attempt == 3:
                        failed += 1
                        logging.warning("%s write failed for %s, session %s, turn %s after 4 attempts: %s",
                                        self.name, seeker_id, session["id"], turn["idx"], error)
        return perf_counter() - started, failed

    def recall(self, seeker_id: str, question: str) -> str:
        return self.recall_with_metrics(seeker_id, question).text

    def recall_with_metrics(self, seeker_id: str, question: str) -> MemoryRecall:
        results = self._search(self._scope(seeker_id), question)
        selected = results[:30] if self.relaxed else results[:5]
        text = "\n".join(memory if self.relaxed else memory[:400] for item in selected
                         if isinstance(memory := item.get(self.body), str) and memory.strip())
        if not text:
            return MemoryRecall(text, len(results), 0)
        encoding = tiktoken.get_encoding("o200k_base")
        while len(tokens := encoding.encode_ordinary(text)) > 2000:
            text = encoding.decode(tokens[:2000], errors="ignore")
        return MemoryRecall(text, len(results), len(tokens))


class Mem0Context(MemoryContext):
    backend = "mem0"
    name = "Mem0"
    body = "memory"

    def __init__(self, port: int = 18761, *, relaxed: bool = False) -> None:
        super().__init__(port, relaxed=relaxed)

    def _search(self, scope: str, query: str) -> list[dict[str, object]]:
        results = self._post("/search", {
            "query": query, "user_id": scope, "limit": 20 if self.relaxed else 5,
        }).get("results")
        return self._scoped_results(results, "user_id", scope)

    def _write(self, scope: str, text: str, timestamp: str, message_id: int) -> None:
        self._post("/memories", {"user_id": scope, "messages": [{"role": "user", "content": text}]})


class ReMeContext(MemoryContext):
    backend = "reme"
    name = "ReMe"
    body = "content"

    def __init__(self, run_dir: Path | None = None, port: int = 18762, *, relaxed: bool = False) -> None:
        super().__init__(port, relaxed=relaxed)
        self._run_dir = run_dir

    def _scope_has_data(self, scope: str) -> bool:
        if self._run_dir is None:
            raise MemoryRequestError("the ReMe service's run folder is required")
        # ReMe's ranked recall can omit stored items. Check FlowLLM's local workspace file instead.
        store = self._run_dir / "reme" / "text-embedding-3-small-1536" / "local_vector_store"
        try:
            if not store.is_dir():
                raise MemoryRequestError("local ReMe vector store not found under the supplied run folder")
            workspace = store / f"{scope}.jsonl"
            return workspace.lstat().st_size != 0
        except FileNotFoundError:
            return False
        except OSError as error:
            raise MemoryRequestError(type(error).__name__) from None

    def _search(self, scope: str, query: str) -> list[dict[str, object]]:
        result = self._post("/retrieve_personal_memory", {
            "query": query, "workspace_id": scope, "top_k": 20 if self.relaxed else 5,
        })
        metadata = result.get("metadata")
        return self._scoped_results(
            metadata.get("memory_list") if isinstance(metadata, dict) else None, "workspace_id", scope
        )

    def _write(self, scope: str, text: str, timestamp: str, message_id: int) -> None:
        result = self._post("/summary_personal_memory", {
            "workspace_id": scope, "trajectories": [{"messages": [{"role": "user", "content": text}], "score": 1.0}],
        })
        if result.get("success") is not True:
            raise MemoryRequestError("invalid ReMe write acknowledgement")


class GraphMemoryContext(MemoryContext):
    body = "content"

    def _search(self, scope: str, query: str) -> list[dict[str, object]]:
        results = self._post("/recall", {"scope": scope, "text": query},
                             timeout=60 if self.relaxed else 12).get("results")
        return self._scoped_results(results, "scope", scope)

    def _write(self, scope: str, text: str, timestamp: str, message_id: int) -> None:
        try:
            session_date = date.fromisoformat(timestamp).isoformat()
        except ValueError:
            raise MemorySetupError(f"Invalid ISO session date for {scope}.") from None
        result = self._post("/write", {
            "scope": scope, "text": text, "timestamp": f"{session_date}T00:00:00Z", "message_id": message_id,
        }, timeout=180)
        if result.get("success") is not True:
            raise MemoryRequestError(f"invalid {self.name} write acknowledgement")


class CogneeContext(GraphMemoryContext):
    backend = "cognee"
    name = "Cognee"

    def __init__(self, disk: Path | None = None, api_key: str = "", port: int = 18763, *,
                 relaxed: bool = False) -> None:
        super().__init__(port, api_key=api_key, relaxed=relaxed)
        self._disk = disk

    def _scope_has_data(self, scope: str) -> bool:
        if self._disk is None or len(self._api_key) < 32:
            raise MemoryRequestError("the Cognee service's disk and local API key are required")
        data = self._disk / "cognee"
        database = data / "system" / "databases" / "cognee_db"
        try:
            if not data.is_dir():
                raise MemoryRequestError("Cognee data directory not found under the supplied disk")
            # Recall is ranked, so check the dataset index even if recall could be empty.
            if not database.exists():
                return False
            with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
                return connection.execute("SELECT 1 FROM datasets WHERE name = ? LIMIT 1", (scope,)).fetchone() is not None
        except (OSError, sqlite3.Error) as error:
            raise MemoryRequestError(type(error).__name__) from None


class GraphitiContext(GraphMemoryContext):
    backend = "graphiti"
    name = "Graphiti"

    def __init__(self, api_key: str, port: int = 18764, *, relaxed: bool = False) -> None:
        super().__init__(port, api_key=api_key, relaxed=relaxed)

    def _scope_has_data(self, scope: str) -> bool:
        raise MemoryRequestError("Graphiti ingestion requires a local episode-index checkpoint")


CONDITIONS: dict[str, HistoryContext | MemoryContext] = {
    "no_memory": no_memory,
    "full_history": full_history,
    "mem0": Mem0Context(),
    "reme": ReMeContext(),
    "cognee": CogneeContext(),
    "mem0_relaxed": Mem0Context(relaxed=True),
    "reme_relaxed": ReMeContext(relaxed=True),
    "cognee_relaxed": CogneeContext(relaxed=True),
}

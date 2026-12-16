from collections.abc import Callable, Sequence
from http.client import HTTPConnection, HTTPException
from itertools import islice
import json
import logging
import re
from time import perf_counter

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


class Mem0RequestError(RuntimeError):
    pass


class Mem0SetupError(Exception):
    pass


class Mem0Context:
    def __init__(self, port: int = 18761) -> None:
        self.port = port

    @staticmethod
    def _scope(seeker_id: str) -> str:
        match = re.fullmatch(r"p([0-9]+)", seeker_id)
        if match is None:
            raise Mem0SetupError(f"Cannot map Mem0 scope for seeker {seeker_id}.")
        return f"prod_mem0_u0_c{match[1]}"

    def _post(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        connection = HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if not 200 <= response.status < 300:
                    raise Mem0RequestError(f"HTTP {response.status}")
                result = json.loads(response.read())
        except (OSError, HTTPException, ValueError) as error:
            raise Mem0RequestError(type(error).__name__) from None
        finally:
            connection.close()
        if not isinstance(result, dict) or result.get("success") is False:
            raise Mem0RequestError("invalid response")
        return result

    def _search(self, scope: str, query: str) -> list[dict[str, object]]:
        results = self._post("/search", {"query": query, "user_id": scope, "limit": 5}).get("results")
        if not isinstance(results, list) or any(
            not isinstance(item, dict) or item.get("user_id") != scope for item in results
        ):
            raise Mem0RequestError("invalid or unscoped search results")
        return results

    def ingest(self, seeker_id: str, history: Sequence[RawDialogHistory], *,
               limit: int | None = None) -> tuple[float, int]:
        scope = self._scope(seeker_id)
        if any(not isinstance(date := session.get("timestamp"), str) or not date.strip() for session in history):
            raise Mem0SetupError(f"Missing session date for {seeker_id}; confirm the dates before running Mem0.")
        try:
            existing = self._search(scope, "Mem0 benchmark scope check")
        except Mem0RequestError as error:
            raise Mem0SetupError(f"Could not verify an empty Mem0 scope for {seeker_id}: {error}.") from None
        if existing:
            raise Mem0SetupError(
                f"Mem0 scope bench_mem0_{seeker_id} ({scope}) already contains data. "
                "Ingestion stopped; confirm a fresh run folder before retrying. Nothing was deleted."
            )

        started = perf_counter()
        failed = 0
        turns = ((session["id"], turn) for session in history
                 for turn in session["dialogue"] if turn["role"] == "seeker")
        for session_id, turn in islice(turns, limit):
            payload = {"user_id": scope, "messages": [{"role": "user", "content": turn["content"]}]}
            for attempt in range(4):
                try:
                    self._post("/memories", payload)
                    break
                except Mem0RequestError as error:
                    if attempt == 3:
                        failed += 1
                        logging.warning("Mem0 write failed for %s, session %s, turn %s after 4 attempts: %s",
                                        seeker_id, session_id, turn["idx"], error)
        return perf_counter() - started, failed

    def recall(self, seeker_id: str, question: str) -> str:
        results = self._search(self._scope(seeker_id), question)
        text = "\n".join(memory[:400] for item in results[:5]
                         if isinstance(memory := item.get("memory"), str) and memory.strip())
        if len(text.encode("utf-8")) > 2000:
            encoding = tiktoken.get_encoding("o200k_base")
            while len(tokens := encoding.encode_ordinary(text)) > 2000:
                text = encoding.decode(tokens[:2000], errors="ignore")
        return text


CONDITIONS: dict[str, HistoryContext | Mem0Context] = {
    "no_memory": no_memory,
    "full_history": full_history,
    "mem0": Mem0Context(),
}

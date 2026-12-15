from collections.abc import Callable, Sequence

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


CONDITIONS: dict[str, HistoryContext] = {
    "no_memory": no_memory,
    "full_history": full_history,
}

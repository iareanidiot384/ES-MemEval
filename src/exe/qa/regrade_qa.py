import argparse
import csv
from pathlib import Path
from uuid import uuid4

from lib.qa.qa_experiment import MEMORY_RESULT_FIELDS, RECALL_RESULT_FIELDS, JudgeScores, QaExperiment, QaResult
from lib.shared.basic_tools.chat_logger import ChatLogger
from lib.shared.chat_models.chat_model import ChatModel
from lib.shared.data_provider.raw_data_provider import RawDataProvider
from lib.shared.data_provider.raw_seeker import RawSeeker


_RAW_FIELDS = QaResult._fields[-3:]
_LEGACY_FIELDS = QaResult._fields[:-3]


def _read_results(path: Path) -> tuple[bool, list[dict[str, str]]]:
    with path.open(newline="", encoding="utf8") as source:
        reader = csv.DictReader(source)
        legacy = reader.fieldnames == list(_LEGACY_FIELDS)
        if not legacy and reader.fieldnames not in (
            list(QaResult._fields),
            list(QaResult._fields + MEMORY_RESULT_FIELDS),
            list(QaResult._fields + MEMORY_RESULT_FIELDS + RECALL_RESULT_FIELDS),
        ):
            raise ValueError(f"Expected a QA result CSV: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No QA rows to regrade: {path}")
    return legacy, rows


def _saved_score(value: str) -> int | None:
    if value == "":
        return None
    if value not in ("0", "1", "2"):
        raise ValueError("A saved judge score must be blank, 0, 1, or 2.")
    return int(value)


def regrade(path: Path, seekers: list[RawSeeker], judge: ChatModel, second_pass: Path | None = None) -> Path:
    questions = {
        (seeker["id"], f"{group['id']}:{question['idx']}"): question
        for seeker in seekers for group in seeker["questions"] for question in group["questions"]
    }
    legacy, rows = _read_results(path)
    second_scores: list[int | None] = [None] * len(rows)
    if second_pass is not None:
        second_legacy, second_rows = _read_results(second_pass)
        if not (legacy and second_legacy) or path.samefile(second_pass):
            raise ValueError("The second pass must be a separate single-grading QA CSV.")
        match_fields = [field for field in _LEGACY_FIELDS if field not in ("score", "error")]
        if len(rows) != len(second_rows) or any(
            first[field] != second[field]
            for first, second in zip(rows, second_rows) for field in match_fields
        ):
            raise ValueError("The two passes must contain the same saved answers in the same order.")
        second_scores = [_saved_score(row["score"]) for row in second_rows]

    prior_scores: list[JudgeScores] = []
    for row, second_score in zip(rows, second_scores, strict=True):
        if not row["answer"]:
            prior_scores.append((None, None, None))
        elif legacy:
            prior_scores.append((_saved_score(row["score"]), second_score, None))
        else:
            first, second, third = (_saved_score(row[field]) for field in _RAW_FIELDS)
            prior_scores.append((first, second, third))
    reference = [questions[row["seeker_id"], row["question_id"]] for row in rows]

    destination = path.with_name(f"{path.stem}_median.csv")
    cache_key = str(uuid4())
    with destination.open("x", newline="", encoding="utf8") as output:
        fields = QaResult._fields + (MEMORY_RESULT_FIELDS if "memory_text" in rows[0] else ())
        if "recalled_item_count" in rows[0]:
            fields += RECALL_RESULT_FIELDS
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row, question, previous in zip(rows, reference, prior_scores, strict=True):
            scores = previous
            if row["answer"]:
                score, scores = QaExperiment.grade_answer(question, row["answer"], judge, cache_key, previous)
                row["score"] = "" if score is None else str(score)
                row["error"] = "judge_failed" if score is None else ""
            row.update((field, "" if score is None else str(score)) for field, score in zip(_RAW_FIELDS, scores))
            writer.writerow(row)
            output.flush()
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Regrade a saved QA CSV without generating new answers.")
    parser.add_argument("result", type=Path)
    parser.add_argument("--second-pass", type=Path, help="Reuse a second matching single-grading CSV.")
    args = parser.parse_args()
    if not args.result.is_file():
        parser.error("result CSV does not exist")

    from exe import common_configurations as config

    logger = ChatLogger(args.result.parent / "logs_regrade")
    judge = config.judge_model.create_model(logger, retry=False)
    print(regrade(args.result, RawDataProvider.load(config.data_path), judge, args.second_pass))


if __name__ == "__main__":
    main()

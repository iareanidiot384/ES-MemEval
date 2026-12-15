import argparse
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean, quantiles


type QuestionKey = tuple[str, str]
type ConditionRows = dict[QuestionKey, dict[str, str]]

_REQUIRED = {"seeker_id", "question_id", "condition", "capability", "score", "abstained",
             "latency", "input_tokens", "output_tokens", "error"}


def load_results(paths: list[Path]) -> dict[str, ConditionRows]:
    pending: list[str] = []
    rows: list[tuple[str, dict[str, str]]] = []
    for path in paths:
        with path.open(newline="", encoding="utf8") as file:
            reader = csv.DictReader(file)
            missing = _REQUIRED.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
            for row in reader:
                source = f"{path}:{reader.line_num}"
                if row["error"] == "judge_failed":
                    pending.append(f"{source}: {row['condition']} / {row['seeker_id']} / {row['question_id']}")
                rows.append((source, row))
    if pending:
        raise ValueError("judge_failed rows; analysis stopped:\n" + "\n".join(pending))
    if not rows:
        raise ValueError("No QA result rows.")

    conditions: dict[str, ConditionRows] = defaultdict(dict)
    for source, row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{source}: incorrect number of CSV fields")
        condition = row["condition"]
        key = (row["seeker_id"], row["question_id"])
        if not all((*key, condition, row["capability"])):
            raise ValueError(f"{source}: missing condition, question identity, or capability")
        if row["score"] not in ("0", "1", "2") or row["abstained"] not in ("yes", "no"):
            raise ValueError(f"{source}: expected a score of 0, 1, or 2 and abstained yes or no")
        if key in conditions[condition]:
            raise ValueError(f"{source}: duplicate result for {condition} / {key[0]} / {key[1]}")
        conditions[condition][key] = row
    return conditions


def paired_interval(gaps: list[int]) -> tuple[float, float]:
    rng = Random(42)
    samples = (sum(rng.choices(gaps, k=len(gaps))) / len(gaps) for _ in range(10_000))
    cuts = quantiles(samples, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def mean_metric(rows: ConditionRows, column: str) -> str:
    values: list[float] = []
    for row in rows.values():
        raw = row.get(column, "")
        if raw == "":
            continue
        value = float(raw)
        if not isfinite(value) or value < 0:
            raise ValueError(f"Invalid {column} for {row['condition']} / {row['seeker_id']} / {row['question_id']}")
        values.append(value)
    return f"{mean(values):.3f}" if values else "n/a"


def analysis_lines(results: dict[str, ConditionRows], eligible: set[str] | None) -> list[str]:
    unknown = (eligible or set()) - results.keys()
    if unknown:
        raise ValueError(f"Unknown eligible conditions: {', '.join(sorted(unknown))}")

    means = {condition: mean(int(row["score"]) for row in rows.values()) for condition, rows in results.items()}
    ranking = sorted(results, key=lambda condition: (-means[condition], condition))
    lines: list[str] = []
    for condition in ranking:
        rows = results[condition]
        by_capability: dict[str, list[int]] = defaultdict(list)
        for row in rows.values():
            by_capability[row["capability"]].append(int(row["score"]))
        capability_means = ", ".join(f"{capability}={mean(scores):.3f}"
                                     for capability, scores in sorted(by_capability.items()))
        abstention_rate = sum(row["abstained"] == "yes" for row in rows.values()) / len(rows)
        lines.extend([
            f"{condition} ({len(rows)} questions)",
            f"  Mean score: {means[condition]:.3f}",
            f"  Mean score by capability: {capability_means}",
            f"  Abstention rate: {abstention_rate:.2%}",
            f"  Mean latency (s): {mean_metric(rows, 'latency')}",
            f"  Mean input tokens: {mean_metric(rows, 'input_tokens')}",
            f"  Mean output tokens: {mean_metric(rows, 'output_tokens')}",
        ])
        if any("ingestion_time" in row for row in rows.values()):
            lines.append(f"  Mean ingestion time: {mean_metric(rows, 'ingestion_time')}")

    candidates = [condition for condition in ranking if eligible is None or condition in eligible]
    if len(candidates) < 2:
        return [*lines, "Comparison not run: fewer than two eligible conditions."]
    lead, second = candidates[:2]
    first_rows, second_rows = results[lead], results[second]
    if first_rows.keys() != second_rows.keys():
        return [*lines, f"Comparison not run: {lead} and {second} do not cover the same seeker/question pairs."]
    gaps = [int(first_rows[key]["score"]) - int(second_rows[key]["score"]) for key in sorted(first_rows)]
    low, high = paired_interval(gaps)
    return [
        *lines,
        f"Comparison: {lead} vs {second} ({len(gaps)} paired questions)",
        f"  Mean score gap: {mean(gaps):.6f}",
        f"  95% paired-bootstrap interval: [{low:.6f}, {high:.6f}]",
        f"winner: {lead}" if low > 0 else "tie",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize QA median CSVs and compare the two best eligible conditions.")
    parser.add_argument("csvs", nargs="+", type=Path, metavar="CSV")
    parser.add_argument("--eligible", action="append", metavar="CONDITION",
                        help="Enter a condition in the comparison (repeatable; default: all).")
    args = parser.parse_args()
    try:
        lines = analysis_lines(load_results(args.csvs), set(args.eligible) if args.eligible else None)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

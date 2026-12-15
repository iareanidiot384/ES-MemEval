import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


_SCRIPT = Path(__file__).resolve().parents[1] / "src/exe/qa/analyze_qa.py"
_FIELDS = ("seeker_id", "question_id", "condition", "capability", "score", "abstained", "latency",
           "input_tokens", "output_tokens", "error")


def write_results(path: Path, rows: list[tuple], *, ingestion: bool = False) -> Path:
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow((*_FIELDS, "ingestion_time") if ingestion else _FIELDS)
        writer.writerows(rows)
    return path


def run_analysis(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(_SCRIPT), *map(str, args)], capture_output=True, text=True)


class QaAnalysisTest(unittest.TestCase):
    def test_summaries_include_every_condition_but_bootstrap_uses_eligible_pairs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = write_results(root / "a.csv", [
                ("s1", "q1", "a", "retrieval", 2, "no", 1, 10, 4, "", 3),
                ("s2", "q1", "a", "time", 1, "yes", 3, "", 8, "", ""),
            ], ingestion=True)
            second = write_results(root / "other.csv", [
                ("s2", "q1", "b", "time", 0, "no", 1, "", "", "answer_failed"),
                ("s1", "q1", "b", "retrieval", 1, "no", 1, 20, 5, ""),
                ("s1", "q1", "excluded", "retrieval", 2, "no", 1, 20, 5, ""),
                ("s2", "q1", "excluded", "time", 2, "no", 1, 20, 5, ""),
            ])
            result = run_analysis(first, second, "--eligible", "a", "--eligible", "b")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("excluded (2 questions)\n  Mean score: 2.000", result.stdout)
        self.assertIn("a (2 questions)\n  Mean score: 1.500\n  Mean score by capability: retrieval=2.000, time=1.000",
                      result.stdout)
        self.assertIn("Abstention rate: 50.00%\n  Mean latency (s): 2.000\n  Mean input tokens: 10.000"
                      "\n  Mean output tokens: 6.000\n  Mean ingestion time: 3.000", result.stdout)
        self.assertIn("b (2 questions)\n  Mean score: 0.500", result.stdout)
        self.assertIn("Comparison: a vs b (2 paired questions)", result.stdout)
        self.assertIn("95% paired-bootstrap interval: [1.000000, 1.000000]\nwinner: a", result.stdout)

    def test_interval_crossing_zero_is_a_tie_and_unmatched_coverage_is_not_compared(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            a = [("s1", f"q{i}", "a", "retrieval", score, "no", 1, 2, 3, "")
                 for i, score in enumerate((2, 1, 2))]
            b = [("s1", f"q{i}", "b", "retrieval", score, "no", 1, 2, 3, "")
                 for i, score in enumerate((1, 2, 1))]
            tied = run_analysis(write_results(path, a + b))
            unmatched = run_analysis(write_results(path, a + b[:-1]))
        self.assertEqual(tied.returncode, 0, tied.stderr)
        self.assertIn("95% paired-bootstrap interval: [-1.000000, 1.000000]\ntie", tied.stdout)
        self.assertEqual(unmatched.returncode, 0, unmatched.stderr)
        self.assertIn("b (2 questions)", unmatched.stdout)
        self.assertIn("do not cover the same seeker/question pairs", unmatched.stdout)
        self.assertNotIn("95% paired-bootstrap interval", unmatched.stdout)

    def test_lists_all_failed_judgements_even_if_condition_is_ineligible(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = write_results(root / "first.csv", [
                ("s1", "q1", "a", "retrieval", "", "no", 1, 1, 1, "judge_failed"),
            ])
            second = write_results(root / "second.csv", [
                ("s2", "q7", "b", "time", "", "yes", 1, 1, 1, "judge_failed"),
            ])
            result = run_analysis(first, second, "--eligible", "a")
        self.assertEqual(result.stdout, "")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"{first}:2: a / s1 / q1", result.stderr)
        self.assertIn(f"{second}:2: b / s2 / q7", result.stderr)

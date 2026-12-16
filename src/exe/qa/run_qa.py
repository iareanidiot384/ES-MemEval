import argparse
from pathlib import Path

from lib.qa.qa_context import CONDITIONS, MemorySetupError, ReMeContext
from lib.qa.qa_experiment import QaExperiment
from lib.qa.qa_experiment_parameters import QaExperimentParameters
from lib.shared.basic_tools.output_path_builder import OutputPathBuilder
from lib.shared.data_provider.raw_data_provider import RawDataProvider
from lib.shared.data_provider.raw_question_group import RawQuestionGroup
from lib.shared.data_provider.raw_seeker import RawSeeker


def first_questions(seeker: RawSeeker, limit: int) -> RawSeeker:
    groups: list[RawQuestionGroup] = []
    for group in seeker["questions"]:
        if not limit:
            break
        questions = group["questions"][:limit]
        if questions:
            groups.append({"id": group["id"], "questions": questions})
            limit -= len(questions)
    return {**seeker, "questions": groups}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one QA condition for a seeker.")
    parser.add_argument("condition", choices=sorted(CONDITIONS))
    parser.add_argument("seeker_id")
    parser.add_argument("--limit", type=int, help="Only run the first N questions in dataset order.")
    parser.add_argument("--reme-run-dir", type=Path, help="The ReMe launcher's --data folder.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if (args.condition == "reme") != (args.reme_run_dir is not None):
        parser.error("--reme-run-dir is required for ReMe and only applies to ReMe")

    from exe import common_configurations as config

    seekers = RawDataProvider.load(config.data_path)
    seeker = next((seeker for seeker in seekers if seeker["id"] == args.seeker_id), None)
    if seeker is None:
        parser.error(f"unknown seeker ID: {args.seeker_id}")
    if args.limit is not None:
        seeker = first_questions(seeker, args.limit)

    output = OutputPathBuilder.arg0_time(config.output_directory / "qa_baselines" / args.condition, seeker["id"])
    context = ReMeContext(args.reme_run_dir) if args.condition == "reme" else CONDITIONS[args.condition]
    experiment = QaExperiment(QaExperimentParameters(output, context))
    try:
        experiment.start([seeker], config.multiprocessing_workers, condition=args.condition)
    except MemorySetupError as error:
        parser.exit(1, f"{error}\n")
    print(output / "result.csv")


if __name__ == "__main__":
    main()

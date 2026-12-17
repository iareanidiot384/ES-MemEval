import argparse
import os
from pathlib import Path

from lib.qa.qa_context import CONDITIONS, CogneeContext, MemorySetupError, ReMeContext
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
    parser.add_argument("--cognee-disk", type=Path, help="The Cognee launcher's mounted MEMORY_DISK folder.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if (args.condition == "reme") != (args.reme_run_dir is not None):
        parser.error("--reme-run-dir is required for ReMe and only applies to ReMe")
    if (args.condition == "cognee") != (args.cognee_disk is not None):
        parser.error("--cognee-disk is required for Cognee and only applies to Cognee")
    if args.condition in ("cognee", "cognee_relaxed"):
        api_key = os.getenv("EMOBOT_COGNEE_API_KEY", "")
        if len(api_key) < 32:
            parser.error("EMOBOT_COGNEE_API_KEY must be set to the service's local key")
        context = CogneeContext(args.cognee_disk, api_key, relaxed=args.condition == "cognee_relaxed")
    elif args.condition == "reme":
        context = ReMeContext(args.reme_run_dir)
    else:
        context = CONDITIONS[args.condition]

    from exe import common_configurations as config

    seekers = RawDataProvider.load(config.data_path)
    seeker = next((seeker for seeker in seekers if seeker["id"] == args.seeker_id), None)
    if seeker is None:
        parser.error(f"unknown seeker ID: {args.seeker_id}")
    if args.limit is not None:
        seeker = first_questions(seeker, args.limit)

    output = OutputPathBuilder.arg0_time(config.output_directory / "qa_baselines" / args.condition, seeker["id"])
    experiment = QaExperiment(QaExperimentParameters(output, context))
    try:
        experiment.start([seeker], config.multiprocessing_workers, condition=args.condition)
    except MemorySetupError as error:
        parser.exit(1, f"{error}\n")
    print(output / "result.csv")


if __name__ == "__main__":
    main()

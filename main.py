
"""
Trustworthy AI Decision Support System
Unified Execution Pipeline
Version 4.0
"""

import os
import sys
import argparse
import subprocess
import time

from pathlib import Path


ROOT = Path(__file__).resolve().parent


V3_STAGES = [

    ("Data Generation", "src.data_generator"),

    ("Database Integration", "src.database"),

    ("Data Corruption", "src.corruption"),

    ("Data Validation", "src.validation"),

    ("Machine Learning", "src.imputation"),

    ("Decision Ranking", "src.ranking"),

    ("Decision Evaluation", "src.evaluation"),

    ("Human Review", "src.review")
]


V4_STAGES = [

    ("Multi-source Provenance", "src.provenance"),

    ("Conflict Detection", "src.conflicts"),

    ("Advanced Corruption", "src.advanced_corruption"),

    ("Conflict Resolution", "src.resolution"),

    ("Source Reliability Learning", "src.reliability"),

    ("Decision Impact Evaluation", "src.decision_impact")
]


def run_stage(title, arguments):

    print("\n" + "=" * 65, flush=True)
    print(title.upper(), flush=True)
    print("=" * 65, flush=True)

    start = time.perf_counter()

    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"

    subprocess.run(

        [sys.executable, *arguments],

        cwd=ROOT,

        env=environment,

        check=True
    )

    elapsed = time.perf_counter() - start

    print(
        f"\nStage completed in {elapsed:.2f} seconds.",
        flush=True
    )


def main():

    parser = argparse.ArgumentParser(

        description=(
            "Trustworthy AI Decision Support System"
        )
    )

    parser.add_argument(

        "--version",

        choices=["3", "4"],

        default="4",

        help="Select experimental pipeline version"
    )

    parser.add_argument(

        "--quick",

        action="store_true",

        help="Skip extended robustness experiments"
    )

    args = parser.parse_args()

    start = time.perf_counter()

    print("=" * 65)
    print("TRUSTWORTHY AI DECISION SUPPORT SYSTEM")
    print(f"EXPERIMENTAL PIPELINE V{args.version}.0")
    print("=" * 65, flush=True)

    # Run all automated software tests
    stages = [

        (
            "Automated Testing",

            [
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-v"
            ]
        )
    ]

    # Select experimental pipeline
    if args.version == "3":

        selected_stages = V3_STAGES.copy()

        if not args.quick:

            selected_stages.append(
                ("Stress Testing", "src.experiments")
            )

    else:

        selected_stages = V4_STAGES.copy()

        if not args.quick:

            selected_stages.append(
                ("Advanced Robustness Testing", "src.robustness")
            )

    for title, module in selected_stages:

        stages.append(
            (title, ["-m", module])
        )

    # Execute selected stages
    try:

        for index, (title, arguments) in enumerate(
            stages, start=1
        ):

            run_stage(

                f"Stage {index}/{len(stages)}: {title}",

                arguments
            )

    except subprocess.CalledProcessError as error:

        print(
            f"\nPipeline failed: {error}",
            file=sys.stderr
        )

        return 1

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 65)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Version: {args.version}.0")

    print(f"Completed stages: {len(stages)}")

    print(
        f"Total execution time: {elapsed:.2f} seconds"
    )

    print(
        f"Results directory: "
        f"{ROOT / 'results' / ('v' + args.version)}"
    )

    return 0


if __name__ == "__main__":

    sys.exit(main())

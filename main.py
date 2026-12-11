
"""
Trustworthy AI Decision Support System
Unified Execution Pipeline
Version 5.0

Supports V3, V4 and V5 experimental pipelines.
"""

import os
import sys
import argparse
import subprocess
import time

from pathlib import Path


ROOT = Path(__file__).resolve().parent


# ==========================================================
# VERSION 3 - MODULAR AI PIPELINE
# ==========================================================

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


# ==========================================================
# VERSION 4 - MULTI-SOURCE DATA PROVENANCE
# ==========================================================

V4_STAGES = [

    ("Multi-source Provenance", "src.provenance"),

    ("Conflict Detection", "src.conflicts"),

    ("Advanced Corruption", "src.advanced_corruption"),

    ("Conflict Resolution", "src.resolution"),

    ("Source Reliability Learning", "src.reliability"),

    ("Decision Impact Evaluation", "src.decision_impact")
]


# ==========================================================
# VERSION 5 - UNCERTAINTY QUANTIFICATION
# ==========================================================

V5_STAGES = [

    ("Uncertainty Quantification", "src.uncertainty"),

    ("Monte Carlo Simulation", "src.monte_carlo"),

    ("Decision Risk Analysis", "src.decision_risk")
]


# ==========================================================
# PIPELINE CONFIGURATION
# ==========================================================

PIPELINES = {

    "3": {
        "stages": V3_STAGES,
        "extended": (
            "Stress Testing",
            "src.experiments"
        )
    },

    "4": {
        "stages": V4_STAGES,
        "extended": (
            "Advanced Robustness Testing",
            "src.robustness"
        )
    },

    "5": {
        "stages": V5_STAGES,
        "extended": (
            "Uncertainty Robustness Testing",
            "src.uncertainty_robustness"
        )
    }
}


# ==========================================================
# EXECUTE INDIVIDUAL STAGE
# ==========================================================

def run_stage(title, arguments):

    print("\n" + "=" * 65, flush=True)
    print(title.upper(), flush=True)
    print("=" * 65, flush=True)

    start = time.perf_counter()

    environment = os.environ.copy()

    # Use a non-interactive plotting backend
    environment["MPLBACKEND"] = "Agg"

    # Ensure immediate terminal output
    environment["PYTHONUNBUFFERED"] = "1"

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

    return elapsed


# ==========================================================
# MAIN EXECUTION PIPELINE
# ==========================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Trustworthy AI Decision Support System"
        )
    )

    parser.add_argument(

        "--version",

        choices=["3", "4", "5"],

        default="5",

        help="Select experimental pipeline version"
    )

    parser.add_argument(

        "--quick",

        action="store_true",

        help="Skip extended robustness experiments"
    )

    args = parser.parse_args()

    start = time.perf_counter()

    mode = "Quick" if args.quick else "Full"

    print("=" * 65)

    print("TRUSTWORTHY AI DECISION SUPPORT SYSTEM")

    print(f"EXPERIMENTAL PIPELINE V{args.version}.0")

    print(f"Execution mode: {mode}")

    print("=" * 65, flush=True)

    # ------------------------------------------------------
    # 1. Automated software testing
    # ------------------------------------------------------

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

    # ------------------------------------------------------
    # 2. Select the requested pipeline
    # ------------------------------------------------------

    configuration = PIPELINES[args.version]

    selected_stages = configuration["stages"].copy()

    # Include extended experiments in full mode
    if not args.quick:

        selected_stages.append(
            configuration["extended"]
        )

    for title, module in selected_stages:

        stages.append(
            (title, ["-m", module])
        )

    # ------------------------------------------------------
    # 3. Execute all selected stages
    # ------------------------------------------------------

    completed_stages = []

    current_stage = None

    try:

        for index, (title, arguments) in enumerate(
            stages,
            start=1
        ):

            current_stage = title

            elapsed = run_stage(

                f"Stage {index}/{len(stages)}: {title}",

                arguments
            )

            completed_stages.append(
                (title, elapsed)
            )

    except subprocess.CalledProcessError as error:

        print("\n" + "=" * 65)

        print(
            "PIPELINE FAILED",
            file=sys.stderr
        )

        print(
            f"Failed stage: {current_stage}",
            file=sys.stderr
        )

        print(
            f"Exit code: {error.returncode}",
            file=sys.stderr
        )

        print(
            f"Completed stages: {len(completed_stages)}"
        )

        return 1

    except KeyboardInterrupt:

        print("\nPipeline interrupted by user.")

        return 130

    # ------------------------------------------------------
    # 4. Execution summary
    # ------------------------------------------------------

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 65)

    print("PIPELINE COMPLETED SUCCESSFULLY")

    print("=" * 65)

    print("\nSTAGE EXECUTION SUMMARY")

    for title, duration in completed_stages:

        print(
            f"{title:<40} {duration:>8.2f}s"
        )

    print("\n" + "-" * 65)

    print(f"Version: {args.version}.0")

    print(f"Execution mode: {mode}")

    print(
        f"Completed stages: "
        f"{len(completed_stages)}/{len(stages)}"
    )

    print(
        f"Total execution time: {elapsed:.2f} seconds"
    )

    print(
        f"Results directory: "
        f"{ROOT / 'results' / ('v' + args.version)}"
    )

    print("=" * 65)

    return 0


# ==========================================================
# PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    sys.exit(main())

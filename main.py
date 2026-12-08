
"""
Main Execution Pipeline
Trustworthy AI Decision Support System
Version 3.0
"""

import os
import sys
import argparse
import subprocess
import time

from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_stage(title, arguments):
    """Execute a pipeline stage."""

    print("\n" + "=" * 65, flush=True)
    print(title, flush=True)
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
        description="Trustworthy AI Decision Support System"
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip full stress testing"
    )

    args = parser.parse_args()

    start = time.perf_counter()

    print("=" * 65)
    print("TRUSTWORTHY AI DECISION SUPPORT SYSTEM")
    print("VERSION 3.0")
    print("=" * 65, flush=True)

    stages = [
        (
            "STAGE 1: AUTOMATED TESTING",
            ["-m", "unittest", "discover", "-s", "tests", "-v"]
        ),
        (
            "STAGE 2: DATA GENERATION",
            ["-m", "src.data_generator"]
        ),
        (
            "STAGE 3: DATABASE INTEGRATION",
            ["-m", "src.database"]
        ),
        (
            "STAGE 4: DATA CORRUPTION",
            ["-m", "src.corruption"]
        ),
        (
            "STAGE 5: DATA VALIDATION",
            ["-m", "src.validation"]
        ),
        (
            "STAGE 6: MACHINE LEARNING",
            ["-m", "src.imputation"]
        ),
        (
            "STAGE 7: DECISION RANKING",
            ["-m", "src.ranking"]
        ),
        (
            "STAGE 8: DECISION EVALUATION",
            ["-m", "src.evaluation"]
        ),
        (
            "STAGE 9: HUMAN REVIEW",
            ["-m", "src.review"]
        )
    ]

    if not args.quick:

        stages.append(
            (
                "STAGE 10: STRESS TESTING",
                ["-m", "src.experiments"]
            )
        )

    try:

        for title, arguments in stages:

            run_stage(title, arguments)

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

    print(f"Completed stages: {len(stages)}")
    print(f"Total execution time: {elapsed:.2f} seconds")
    print(f"Results directory: {ROOT / 'results' / 'v3'}")

    return 0


if __name__ == "__main__":

    sys.exit(main())

from pathlib import Path
from datetime import datetime

import logging
import subprocess
import sys
import time


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

LOG_DIR = BASE_DIR / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

LOG_FILE = (
    LOG_DIR / f"pipeline_{TIMESTAMP}.log"
)


# ==========================================
# 2. LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    ),
    handlers=[
        logging.FileHandler(
            LOG_FILE,
            encoding="utf-8"
        ),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# 3. EXECUTE PIPELINE STAGE
# ==========================================

def run_stage(stage_name, command):

    logger.info("=" * 60)
    logger.info("STARTING: %s", stage_name)

    start_time = time.perf_counter()

    process = subprocess.Popen(
        command,
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    for line in process.stdout:

        logger.info(line.rstrip())

    process.stdout.close()

    return_code = process.wait()

    elapsed = (
        time.perf_counter() - start_time
    )

    if return_code != 0:

        logger.error(
            "FAILED: %s | Exit code: %s",
            stage_name,
            return_code
        )

        raise RuntimeError(
            f"{stage_name} failed."
        )

    logger.info(
        "COMPLETED: %s | Duration: %.2f seconds",
        stage_name,
        elapsed
    )


# ==========================================
# 4. MAIN PIPELINE
# ==========================================

def main():

    pipeline_start = time.perf_counter()

    logger.info("=" * 60)
    logger.info(
        "CUSTOMER CHURN ANALYTICS PIPELINE"
    )
    logger.info("=" * 60)

    stages = [

        (
            "Exploratory Data Analysis",
            [
                sys.executable,
                "-u",
                "src/exploratory_analysis.py"
            ]
        ),

        (
            "Data Cleaning and Transformation",
            [
                sys.executable,
                "-u",
                "src/data_transformation.py"
            ]
        ),

        (
            "MySQL Connection Verification",
            [
                sys.executable,
                "-u",
                "src/test_connection.py"
            ]
        ),

        (
            "MySQL Data Loading",
            [
                sys.executable,
                "-u",
                "src/load_data.py"
            ]
        ),

        (
            "Machine Learning Model Training",
            [
                sys.executable,
                "-u",
                "src/train_churn_model.py"
            ]
        ),

        (
            "Automated Testing",
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/",
                "-v"
            ]
        )

    ]

    completed_stages = 0

    try:

        for stage_name, command in stages:

            run_stage(
                stage_name,
                command
            )

            completed_stages += 1

        total_time = (
            time.perf_counter() -
            pipeline_start
        )

        logger.info("=" * 60)
        logger.info(
            "PIPELINE COMPLETED SUCCESSFULLY"
        )

        logger.info(
            "Stages completed: %s/%s",
            completed_stages,
            len(stages)
        )

        logger.info(
            "Total execution time: %.2f seconds",
            total_time
        )

        logger.info(
            "Log file: %s",
            LOG_FILE
        )

        logger.info("=" * 60)

        return 0

    except Exception:

        logger.exception(
            "PIPELINE EXECUTION FAILED"
        )

        logger.error(
            "Stages completed: %s/%s",
            completed_stages,
            len(stages)
        )

        logger.error(
            "Check log file: %s",
            LOG_FILE
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
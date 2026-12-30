
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


# =====================================================
# LOG DIRECTORY
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Tests point this elsewhere so they never write to the real logs.
LOG_DIR = Path(os.getenv("AI_CLEANER_LOG_DIR") or PROJECT_ROOT / "logs")

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LOG_FILE = LOG_DIR / "agent.log"


# =====================================================
# LOGGER CONFIGURATION
# =====================================================

def setup_logger(name: str = "ai_data_cleaning_agent"):

    logger = logging.getLogger(name)

    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers.
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # File logging.
    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8"
    )

    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    # Console logging.
    console_handler = logging.StreamHandler()

    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.propagate = False

    return logger


logger = setup_logger()


# =====================================================
# AGENT EXECUTION LOGGING
# =====================================================

def log_agent_start(
    agent_name: str,
    details: str = ""
):

    logger.info(
        "AGENT STARTED | %s | %s",
        agent_name,
        details
    )


def log_agent_success(
    agent_name: str,
    details: str = ""
):

    logger.info(
        "AGENT COMPLETED | %s | %s",
        agent_name,
        details
    )


def log_agent_failure(
    agent_name: str,
    error: Exception
):

    logger.exception(
        "AGENT FAILED | %s | %s",
        agent_name,
        error
    )


# =====================================================
# PIPELINE MONITORING
# =====================================================

def log_pipeline_start(dataset_name: str = "Unknown"):

    logger.info(
        "PIPELINE STARTED | Dataset: %s",
        dataset_name
    )


def log_pipeline_success(
    execution_time: float,
    details: str = ""
):

    logger.info(
        "PIPELINE COMPLETED | Execution time: %.2f seconds | %s",
        execution_time,
        details
    )


def log_pipeline_failure(
    execution_time: float,
    error: Exception
):

    logger.exception(
        "PIPELINE FAILED | Execution time: %.2f seconds | %s",
        execution_time,
        error
    )


# =====================================================
# EXECUTION TIME TRACKING
# =====================================================

@contextmanager
def monitor_execution(agent_name: str):

    start_time = time.perf_counter()

    log_agent_start(agent_name)

    try:

        yield

        execution_time = (
            time.perf_counter() - start_time
        )

        log_agent_success(
            agent_name,
            f"Execution time: {execution_time:.4f} seconds"
        )

    except Exception as error:

        execution_time = (
            time.perf_counter() - start_time
        )

        logger.exception(
            "AGENT FAILED | %s | Execution time: %.4f seconds | %s",
            agent_name,
            execution_time,
            error
        )

        raise


# =====================================================
# DATASET AUDIT LOGGING
# =====================================================

def log_dataset_audit(
    operation: str,
    rows_before: int,
    rows_after: int,
    columns_before: int,
    columns_after: int
):

    logger.info(
        (
            "DATASET AUDIT | Operation: %s | "
            "Rows: %d -> %d | "
            "Columns: %d -> %d"
        ),
        operation,
        rows_before,
        rows_after,
        columns_before,
        columns_after
    )


# =====================================================
# CUSTOM WARNING LOGGING
# =====================================================

def log_warning(
    message: str,
    details: Any = ""
):

    logger.warning(
        "%s | %s",
        message,
        details
    )


# =====================================================
# CUSTOM INFORMATION LOGGING
# =====================================================

def log_information(
    message: str,
    details: Any = ""
):

    logger.info(
        "%s | %s",
        message,
        details
    )

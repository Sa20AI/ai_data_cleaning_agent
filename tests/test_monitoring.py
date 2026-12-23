
from pathlib import Path

import pytest

from src.monitoring import (
    setup_logger,
    log_agent_start,
    log_agent_success,
    log_agent_failure,
    log_pipeline_start,
    log_pipeline_success,
    log_dataset_audit,
    log_warning,
    log_information,
    monitor_execution,
    LOG_FILE
)


def test_logger_is_created():

    logger = setup_logger("test_logger")

    assert logger is not None
    assert logger.name == "test_logger"


def test_log_file_exists():

    assert LOG_FILE.exists()


def test_agent_logging():

    log_agent_start("Cleaning Agent")

    log_agent_success("Cleaning Agent")

    log_information("Testing agent logging")

    assert LOG_FILE.exists()


def test_pipeline_logging():

    log_pipeline_start("cafe_sales.csv")

    log_pipeline_success(
        2.5,
        "Pipeline completed successfully"
    )

    assert LOG_FILE.exists()


def test_dataset_audit_logging():

    log_dataset_audit(
        "Duplicate removal",
        100,
        90,
        5,
        5
    )

    assert LOG_FILE.exists()


def test_warning_logging():

    log_warning(
        "Missing values detected",
        "Column: customer_name"
    )

    assert LOG_FILE.exists()


def test_execution_monitor():

    with monitor_execution("Cleaning Agent"):
        result = 10 + 20

    assert result == 30


def test_execution_monitor_handles_errors():

    with pytest.raises(ValueError):

        with monitor_execution("Test Agent"):
            raise ValueError("Test error")


def test_agent_failure_logging():

    try:
        raise RuntimeError("Example failure")

    except RuntimeError as error:
        log_agent_failure("Test Agent", error)

    assert LOG_FILE.exists()

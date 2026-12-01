"""
This module is used to write out the results.
"""

import csv
from pathlib import Path

from src.logger import setup_logger

logger = setup_logger(__name__)


def write_csv(file_path, data):
    """
    Write demographic analysis records to a CSV file.

    Creates parent directories automatically when they do not exist.

    :param file_path: Path to the output CSV file.
    :param data: List of dictionaries containing the data to write.
    """
    if not data:
        logger.warning("No data to write.")
        return

    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = list(data[0].keys())

    with open(output_path, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(data)
    logger.info("Data successfully written to %s", output_path)

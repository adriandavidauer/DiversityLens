import csv

from src.data_writing import write_csv


def test_write_csv_creates_missing_parent_directories(tmp_path):
    output_file = tmp_path / "nested" / "results" / "out.csv"
    records = [
        {"file": "a.jpg", "age": 24.5, "gender": "Female", "race": "White"},
        {"file": "b.jpg", "age": 44.5, "gender": "Male", "race": "Black"},
    ]

    write_csv(output_file, records)

    assert output_file.is_file()
    with open(output_file, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["gender"] == "Female"


def test_write_csv_handles_empty_data(tmp_path):
    output_file = tmp_path / "empty" / "out.csv"
    write_csv(output_file, [])
    assert not output_file.exists()

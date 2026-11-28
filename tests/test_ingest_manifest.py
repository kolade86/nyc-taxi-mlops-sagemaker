"""Manifest verification in scripts/ingest_data.py, on small local files.

No network and no AWS: each test writes a tiny Parquet or CSV file to a
temporary directory and checks it against a hand-built manifest entry.
"""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ingest_data import ManifestError, describe, verify_file


@pytest.fixture
def parquet_file(tmp_path):
    path = tmp_path / "yellow_tripdata_2099-01.parquet"
    table = pa.table({"PULocationID": [1, 2, 3], "trip_distance": [1.5, 0.0, 3.2]})
    pq.write_table(table, path)
    return path


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "taxi_zone_lookup.csv"
    path.write_text('"LocationID","Borough"\n1,"EWR"\n2,"Queens"\n', encoding="utf-8")
    return path


@pytest.mark.parametrize("fixture", ["parquet_file", "csv_file"])
def test_good_file_passes(fixture, request):
    path = request.getfixturevalue(fixture)
    expected = describe(path)
    verify_file(path, expected)  # no exception


def test_row_counts_are_data_rows(parquet_file, csv_file):
    assert describe(parquet_file)["rows"] == 3
    assert describe(csv_file)["rows"] == 2  # header not counted


def test_wrong_checksum_fails(parquet_file):
    expected = {**describe(parquet_file), "sha256": "0" * 64}
    with pytest.raises(ManifestError, match="SHA-256"):
        verify_file(parquet_file, expected)


def test_wrong_row_count_fails(parquet_file):
    expected = describe(parquet_file)
    expected["rows"] += 1
    with pytest.raises(ManifestError, match="3 rows, manifest says 4"):
        verify_file(parquet_file, expected)


def test_wrong_size_fails(csv_file):
    expected = {**describe(csv_file), "size_bytes": 1}
    with pytest.raises(ManifestError, match="size"):
        verify_file(csv_file, expected)


def test_changed_content_fails(csv_file):
    """Same size and row count, one byte different: only the checksum catches it."""
    expected = describe(csv_file)
    csv_file.write_text(
        csv_file.read_text(encoding="utf-8").replace("EWR", "EWX"), encoding="utf-8"
    )
    with pytest.raises(ManifestError) as err:
        verify_file(csv_file, expected)
    assert "SHA-256" in str(err.value)
    assert "size" not in str(err.value)


def test_missing_file_fails(tmp_path):
    with pytest.raises(ManifestError, match="not found"):
        verify_file(tmp_path / "nope.parquet", {"sha256": "", "size_bytes": 0, "rows": 0})

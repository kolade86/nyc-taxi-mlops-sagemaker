"""Model features for one month, built with the pipeline's own features.py.

Used by drift_analysis.py and send_traffic.py, so the drift demo sends
exactly the features the model would see for that month.

    rows = month_features("2026-01", source)   # source: S3 or local processed data

Lags for the first hours of a month come from the previous month when it is
in the processed data (2026-09 gets its lags from 2026-08, as in the
pipeline's test set). Otherwise (2026-01: December was never processed) the
month stands alone and its first ~8 days, which have no full lag history,
are dropped, the same rule as for the training month.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "pipeline"))

import features as F  # noqa: E402

PREFIX = "processed/zone_hourly"


class ProcessedData:
    """Reads processed/zone_hourly/year=YYYY/month=M from S3 or a local copy."""

    def __init__(self, bucket: str | None = None, local_dir: str | None = None, region: str | None = None):
        if not (bucket or local_dir):
            raise ValueError("bucket or local_dir required")
        self.bucket, self.local_dir, self.region = bucket, local_dir, region

    def has_month(self, year: int, month: int) -> bool:
        if self.local_dir:
            return Path(self.local_dir, f"year={year}", f"month={month}").is_dir()
        return bool(self._s3_files(year, month))

    def load(self, year: int, month: int) -> pd.DataFrame:
        if self.local_dir:
            return F.load_month(self.local_dir, year, month)
        files = self._s3_files(year, month)
        if not files:
            raise FileNotFoundError(f"s3://{self.bucket}/{PREFIX}/year={year}/month={month}/ has no Parquet files")
        df = pd.concat(pd.read_parquet(f, filesystem=self._fs(), columns=["zone_id", "pickup_hour", "trips"]) for f in files)
        df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])
        return df

    def _fs(self):
        from pyarrow import fs

        region = self.region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
        return fs.S3FileSystem(region=region)

    def _s3_files(self, year: int, month: int) -> list[str]:
        from pyarrow import fs

        selector = fs.FileSelector(f"{self.bucket}/{PREFIX}/year={year}/month={month}", allow_not_found=True)
        return sorted(i.path for i in self._fs().get_file_info(selector) if i.path.endswith(".parquet"))


def previous(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def training_features(train_month: str, test_month: str, source: ProcessedData) -> pd.DataFrame:
    """The pipeline's training + validation rows, exactly as features.build makes
    them (zone grid from both months, split after the features)."""
    train_ym, test_ym = F.parse_month(train_month), F.parse_month(test_month)
    months = {ym: source.load(*ym) for ym in sorted({train_ym, test_ym})}
    rows = F.drop_incomplete(F.add_features(F.complete_grid(months)))
    train, validation, _ = F.split(rows, train_ym, test_ym)
    return pd.concat([train, validation], ignore_index=True)


def month_features(month: str, source: ProcessedData) -> pd.DataFrame:
    """Feature rows (pickup_hour, trips, features...) for one YYYY-MM month."""
    target = F.parse_month(month)
    months = {target: source.load(*target)}
    prev = previous(*target)
    if source.has_month(*prev):
        months[prev] = source.load(*prev)
    rows = F.drop_incomplete(F.add_features(F.complete_grid(months)))
    in_month = (rows["pickup_hour"].dt.year == target[0]) & (rows["pickup_hour"].dt.month == target[1])
    return rows[in_month].reset_index(drop=True)

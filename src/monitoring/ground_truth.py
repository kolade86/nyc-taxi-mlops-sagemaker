"""Ground truth for the model-quality check: actual trips per zone and hour,
and the inference ID that joins a prediction to it (pure Python).

Inference ID: what a request forecasts, sent as InvokeEndpoint's InferenceId
so data capture stores it with the request and response:

    "<zone>|<pickup hour>"     e.g. "161|2026-09-15T07:00:00"

The hour is the data's own clock (NYC local time, no offset), exactly as
pickup_hour in the processed data and the features. 1-64 printable
characters, as InvokeEndpoint requires.

Ground truth file, one per month (built by scripts/build_ground_truth.py from
the processed Glue output; about 0.45 MB):

    s3://<artifacts>/monitoring/ground_truth/<YYYY-MM>.json
    {"month": "2026-09", "first_hour": "2026-09-01T00:00:00", "hours": 720,
     "source": "...", "built": "...",
     "zones": {"1": [trips at hour 0, hour 1, ...], ...}}

Every zone seen in any processed month has a full row of hours, zero-filled
like the features (a zone with no trips in an hour has a true count of 0).
"""

from __future__ import annotations

from datetime import datetime, timedelta

DEFAULT_PREFIX = "monitoring/ground_truth/"
SEPARATOR = "|"
HOUR_FORMAT = "%Y-%m-%dT%H:%M:%S"
MAX_ID_LENGTH = 64


class BadInferenceId(ValueError):
    pass


def inference_id(zone: int, hour: datetime) -> str:
    value = f"{int(zone)}{SEPARATOR}{hour:{HOUR_FORMAT}}"
    assert len(value) <= MAX_ID_LENGTH
    return value


def parse_inference_id(value: str | None) -> tuple[int, datetime]:
    try:
        zone, hour = (value or "").split(SEPARATOR)
        parsed = int(zone), datetime.strptime(hour, HOUR_FORMAT)
    except ValueError:
        raise BadInferenceId(f"not <zone>|<YYYY-MM-DDTHH:MM:SS>: {value!r}") from None
    if parsed[1].minute or parsed[1].second:
        raise BadInferenceId(f"not on the hour: {value!r}")
    return parsed


def month_of(hour: datetime) -> str:
    return f"{hour:%Y-%m}"


def key(month: str, prefix: str = DEFAULT_PREFIX) -> str:
    return f"{prefix.rstrip('/')}/{month}.json"


def build_doc(month: str, first_hour: datetime, hours: int, zones: dict[int, list[int]],
              source: str, built: str) -> dict:
    for zone, counts in zones.items():
        if len(counts) != hours:
            raise ValueError(f"zone {zone}: {len(counts)} hours, expected {hours}")
    return {
        "month": month,
        "first_hour": f"{first_hour:{HOUR_FORMAT}}",
        "hours": hours,
        "source": source,
        "built": built,
        "zones": {str(z): [int(c) for c in counts] for z, counts in sorted(zones.items())},
    }


class GroundTruth:
    """One month's actual trips, looked up by zone and hour."""

    def __init__(self, doc: dict):
        self.month = doc["month"]
        self.first_hour = datetime.strptime(doc["first_hour"], HOUR_FORMAT)
        self.hours = int(doc["hours"])
        self.zones = doc["zones"]

    def actual(self, zone: int, hour: datetime) -> int | None:
        """Trips in that zone and hour, or None if this month has no such cell."""
        index, rest = divmod(hour - self.first_hour, timedelta(hours=1))
        counts = self.zones.get(str(zone))
        if counts is None or rest or not 0 <= index < self.hours:
            return None
        return counts[index]

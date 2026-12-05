"""Which months a pipeline run uses: the one rule, for scripts/run_pipeline.py
and the continuous-training flow (pure Python, standard library only).

The rule lives in config/data.yaml ("training"):

    test month   = the month just released, or by default the newest "data" month
    train months = the train_months months right before it

and a run is planned only from months listed there. The router Lambda gets
the same configuration as JSON (Terraform renders it from config/data.yaml
and config/data-manifest.json), so both sides apply the same rule to the
same list.

    cfg = {"train_months": 1,
           "months": {"2026-09": {"role": "data", "s3_key": "raw/yellow/...", "size_bytes": 67374896}, ...}}
"""

from __future__ import annotations

import re

KEY = re.compile(r"^raw/yellow/year=(\d{4})/month=(\d{2})/[^/]+$")


def parse(month: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d{4})-(\d{2})", month or "")
    if not match or not 1 <= int(match.group(2)) <= 12:
        raise ValueError(f"not a YYYY-MM month: {month!r}")
    return int(match.group(1)), int(match.group(2))


def fmt(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def shift(month: str, by: int) -> str:
    year, mon = parse(month)
    index = year * 12 + (mon - 1) + by
    return fmt(index // 12, index % 12 + 1)


def train_window(test_month: str, train_months: int) -> list[str]:
    """The train_months months right before the test month, oldest first."""
    if train_months < 1:
        raise ValueError("train_months must be at least 1")
    return [shift(test_month, -k) for k in range(train_months, 0, -1)]


def month_of_key(key: str) -> str | None:
    """'raw/yellow/year=2026/month=09/x.parquet' -> '2026-09' (None if not that layout)."""
    match = KEY.match(key or "")
    return fmt(int(match.group(1)), int(match.group(2))) if match else None


def default_test_month(cfg: dict) -> str:
    """The newest "data" month (run_pipeline.py's default)."""
    data = [m for m, info in cfg["months"].items() if info["role"] == "data"]
    if not data:
        raise ValueError("no data months in config/data.yaml")
    return max(data, key=parse)


def plan(test_month: str, cfg: dict) -> dict:
    """What to do with a month: train/test on it, only process it, or nothing.

    action:
      pipeline  process the test month and its train months, then start the
                pipeline (train on train_months, test on test_month)
      process   only process this month (a drift month, or a month whose
                train months are not all listed)
      reject    not a listed month: do nothing
    """
    info = cfg["months"].get(test_month)
    if info is None:
        return {"month": test_month, "action": "reject",
                "reason": f"{test_month} is not in config/data.yaml / the manifest"}
    if info["role"] == "drift":
        return {"month": test_month, "action": "process", "glue_months": [test_month],
                "reason": f"{test_month} is a drift month: never trained or tested on"}
    window = train_window(test_month, int(cfg["train_months"]))
    usable = [m for m in window if cfg["months"].get(m, {}).get("role") == "data"]
    if usable != window:
        missing = [m for m in window if m not in usable]
        return {"month": test_month, "action": "process", "glue_months": [test_month],
                "reason": f"train month(s) {', '.join(missing)} not listed as data months: no pipeline run"}
    return {"month": test_month, "action": "pipeline", "train_months": window, "test_month": test_month,
            "glue_months": window + [test_month],
            "reason": f"train on {', '.join(window)}, test on {test_month}"}


def from_yaml(config: dict) -> dict:
    """The rule configuration from a parsed config/data.yaml (roles only)."""
    return {
        "train_months": int(config.get("training", {}).get("train_months", 1)),
        "months": {fmt(int(m["year"]), int(m["month"])): {"role": m["role"]} for m in config["months"]},
    }

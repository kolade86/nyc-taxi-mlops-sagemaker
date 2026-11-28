"""Glue 5.0 job: NYC yellow taxi trips -> trips per pickup zone per hour.

Input:  raw TLC Parquet files, one folder per month
        <input_path>/year=YYYY/month=MM/*.parquet
Output: one row per (zone, hour) for every active zone and every hour of
        each month, written to
        <output_path>/year=YYYY/month=M/part-*.parquet

Job arguments (all required):
    --input_path   s3://<data bucket>/raw/yellow/
    --output_path  s3://<data bucket>/processed/zone_hourly/
    --months       comma-separated YYYY-MM list, e.g. 2026-08,2026-09,2026-01

Rerunning the job replaces only the months it was given; other months
already in the output are left alone.

The transformation is split into small functions (select_columns,
drop_outside_month, ... build_full_grid) so each step can be read, explained
and tested on its own. main() at the bottom wires them together.
"""

from __future__ import annotations

import sys
from datetime import datetime

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# TLC zone IDs run from 1 to 265. 264 ("Unknown") and 265 ("Outside of NYC")
# are not real pickup zones, so they are excluded along with anything out of
# range.
MIN_ZONE_ID = 1
MAX_ZONE_ID = 263


# ---------------------------------------------------------------------------
# Step 1: read and tidy one month of raw trips
# ---------------------------------------------------------------------------


def read_month(spark: SparkSession, input_path: str, year: int, month: int) -> DataFrame:
    """Read one month's raw Parquet folder.

    Each month is read on its own because the TLC has changed column types
    between files over the years (for example integer widths); reading
    months separately and casting in select_columns avoids schema clashes.
    """
    path = f"{input_path.rstrip('/')}/year={year:04d}/month={month:02d}/"
    return spark.read.parquet(path)


def select_columns(trips: DataFrame) -> DataFrame:
    """Keep only the four columns this job needs, with fixed names and types.

    - pickup_ts:     when the meter started (local New York time)
    - zone_id:       TLC zone where the trip started (PULocationID)
    - trip_distance: miles, as reported by the meter
    - fare_amount:   metered fare in dollars
    """
    return trips.select(
        # Cast to a plain timestamp. The session time zone is UTC (see
        # main), so the clock time in the file is kept exactly as written:
        # 08:15 in the file stays 08:15 here.
        F.col("tpep_pickup_datetime").cast("timestamp").alias("pickup_ts"),
        F.col("PULocationID").cast("int").alias("zone_id"),
        F.col("trip_distance").cast("double").alias("trip_distance"),
        F.col("fare_amount").cast("double").alias("fare_amount"),
    )


# ---------------------------------------------------------------------------
# Step 2: the filters. Each one removes a single kind of bad row.
# ---------------------------------------------------------------------------


def month_bounds(year: int, month: int) -> tuple[datetime, datetime]:
    """First instant of the month, and first instant of the next month."""
    start = datetime(year, month, 1)
    end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
    return start, end


def drop_outside_month(trips: DataFrame, year: int, month: int) -> DataFrame:
    """Keep trips whose pickup time falls inside the file's month.

    Every monthly file contains a few trips stamped days, months or even
    years away (meter clock errors). Left in, they would create stray hours
    outside the month. Trips with no pickup time are dropped here too.
    """
    start, end = month_bounds(year, month)
    return trips.filter(
        (F.col("pickup_ts") >= F.lit(start)) & (F.col("pickup_ts") < F.lit(end))
    )


def drop_invalid_zones(trips: DataFrame) -> DataFrame:
    """Keep trips that start in a real NYC taxi zone (IDs 1 to 263).

    264 means "unknown" and 265 "outside NYC": a demand forecast per zone
    has nowhere to put them. Missing IDs are dropped too.
    """
    return trips.filter(F.col("zone_id").between(MIN_ZONE_ID, MAX_ZONE_ID))


def drop_zero_distance(trips: DataFrame) -> DataFrame:
    """Keep trips that actually moved (trip_distance > 0).

    Zero-distance records are mostly cancelled trips, meter tests or
    data-entry errors rather than real rides.
    """
    return trips.filter(F.col("trip_distance") > 0)


def drop_negative_fares(trips: DataFrame) -> DataFrame:
    """Keep trips with fare_amount >= 0.

    Negative fares are refunds, voids or corrections of an earlier record,
    not separate rides; counting them would double-count demand.
    """
    return trips.filter(F.col("fare_amount") >= 0)


# The filters in the order they run. Each name appears in the job log next to
# the number of rows it removed.
FILTERS = [
    ("pickup outside month", drop_outside_month),
    ("invalid zone", drop_invalid_zones),
    ("trip_distance <= 0", drop_zero_distance),
    ("fare_amount < 0", drop_negative_fares),
]


def apply_filters(trips: DataFrame, year: int, month: int, log) -> DataFrame:
    """Run every filter in turn and log how many rows each one dropped.

    Counting after each step costs an extra pass over the data, which is
    cheap here because the input is cached in main().
    """
    rows_before = trips.count()
    log(f"{year}-{month:02d}: input rows {rows_before:,}")
    for name, step in FILTERS:
        if step is drop_outside_month:
            trips = step(trips, year, month)
        else:
            trips = step(trips)
        rows_after = trips.count()
        log(f"{year}-{month:02d}: dropped {rows_before - rows_after:,} ({name})")
        rows_before = rows_after
    log(f"{year}-{month:02d}: valid trips {rows_before:,}")
    return trips


# ---------------------------------------------------------------------------
# Step 3: count trips per zone per hour
# ---------------------------------------------------------------------------


def count_trips_per_zone_hour(trips: DataFrame) -> DataFrame:
    """One row per (zone, hour) that had at least one trip, with its count.

    date_trunc("hour") rounds each pickup time down to the start of its hour,
    so 08:15 and 08:59 both land in the 08:00 bucket.
    """
    return (
        trips.withColumn("pickup_hour", F.date_trunc("hour", F.col("pickup_ts")))
        .groupBy("zone_id", "pickup_hour")
        .agg(F.count("*").alias("trips"))
    )


# ---------------------------------------------------------------------------
# Step 4: fill in the zero hours
# ---------------------------------------------------------------------------


def hours_of_month(spark: SparkSession, year: int, month: int) -> DataFrame:
    """A one-column table with every hour of the month, e.g. 744 for August."""
    start, end = month_bounds(year, month)
    return spark.sql(
        f"""
        SELECT explode(sequence(
                   to_timestamp('{start:%Y-%m-%d %H:%M:%S}'),
                   to_timestamp('{end:%Y-%m-%d %H:%M:%S}') - INTERVAL 1 HOUR,
                   INTERVAL 1 HOUR)) AS pickup_hour
        """
    )


def build_full_grid(counts: DataFrame, all_hours: DataFrame) -> DataFrame:
    """Every active zone x every hour, with 0 where no trip happened.

    The counts table only has rows for hours that had trips, so a quiet hour
    is simply missing. A forecasting model needs to see those hours as
    "0 trips", otherwise it never learns that demand can be zero.

    1. active zones = zones with at least one valid trip this month
    2. cross join them with every hour of the month (the full grid)
    3. left join the real counts onto the grid; no match means 0
    """
    active_zones = counts.select("zone_id").distinct()
    grid = active_zones.crossJoin(all_hours)
    return grid.join(counts, on=["zone_id", "pickup_hour"], how="left").fillna(
        0, subset=["trips"]
    )


# ---------------------------------------------------------------------------
# Glue entry point
# ---------------------------------------------------------------------------


def parse_months(value: str) -> list[tuple[int, int]]:
    """'2026-08,2026-09' -> [(2026, 8), (2026, 9)]"""
    months = []
    for item in value.split(","):
        year, month = item.strip().split("-")
        months.append((int(year), int(month)))
    return months


def transform_month(spark: SparkSession, input_path: str, year: int, month: int, log) -> DataFrame:
    """All four steps for one month, ready to write."""
    raw = select_columns(read_month(spark, input_path, year, month)).cache()
    valid = apply_filters(raw, year, month, log)
    counts = count_trips_per_zone_hour(valid)
    grid = build_full_grid(counts, hours_of_month(spark, year, month))
    return grid.select(
        "zone_id",
        # Written as a timestamp without time zone: the values are New York
        # clock times, and this stops readers from treating them as UTC.
        F.col("pickup_hour").cast("timestamp_ntz").alias("pickup_hour"),
        F.col("trips").cast("int").alias("trips"),
        F.lit(year).alias("year"),
        F.lit(month).alias("month"),
    )


def main() -> None:
    from awsglue.context import GlueContext
    from awsglue.job import Job
    from awsglue.utils import getResolvedOptions
    from pyspark.context import SparkContext

    args = getResolvedOptions(sys.argv, ["JOB_NAME", "input_path", "output_path", "months"])

    glue_context = GlueContext(SparkContext.getOrCreate())
    spark = glue_context.spark_session
    job = Job(glue_context)
    job.init(args["JOB_NAME"], args)
    logger = glue_context.get_logger()

    def log(message: str) -> None:
        logger.info(message)
        print(message)  # also in the continuous log's output stream

    # UTC session time zone: no daylight-saving shifts, so clock times are
    # kept as written and every day has exactly 24 hours in the grid.
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    # "dynamic" overwrite replaces only the year/month partitions being
    # written, instead of wiping the whole output folder.
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

    output = None
    for year, month in parse_months(args["months"]):
        month_df = transform_month(spark, args["input_path"], year, month, log)
        output = month_df if output is None else output.unionByName(month_df)

    output = output.cache()
    for row in output.groupBy("year", "month").agg(
        F.count("*").alias("rows"),
        F.countDistinct("zone_id").alias("zones"),
        F.sum("trips").alias("trips"),
    ).orderBy("year", "month").collect():
        log(
            f"{row['year']}-{row['month']:02d}: output rows {row['rows']:,} "
            f"({row['zones']} zones), trips {row['trips']:,}"
        )

    (
        output.repartition("year", "month")
        .write.mode("overwrite")
        .partitionBy("year", "month")
        .parquet(args["output_path"])
    )
    log(f"Wrote {args['output_path']}")
    job.commit()


if __name__ == "__main__":
    main()

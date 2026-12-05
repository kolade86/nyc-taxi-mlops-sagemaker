#!/usr/bin/env python3
"""Download the NYC TLC source files, verify them, and upload them to S3.

Sources are listed in config/data.yaml; the expected SHA-256, size and row
count of each file are pinned in config/data-manifest.json, so every session
ingests exactly the same bytes.

    python scripts/ingest_data.py                  # download, verify, upload
    python scripts/ingest_data.py --dry-run        # download, verify, print plan
    python scripts/ingest_data.py --bucket NAME    # skip the terraform lookup
    python scripts/ingest_data.py --write-manifest # (re)pin the manifest
    python scripts/ingest_data.py --hold-back 2026-09
                                     # everything except that month, which
                                     # scripts/release_month.py releases later

Each month uploaded to raw/yellow/ starts the continuous-training flow
(EventBridge -> router Lambda -> Step Functions): Glue processes it and,
when the month rule allows, the pipeline trains on the months before it
and tests on it. Nothing is approved or deployed automatically.

S3 layout (data bucket):
    raw/yellow/year=YYYY/month=MM/yellow_tripdata_YYYY-MM.parquet
    raw/reference/taxi_zone_lookup.csv

Files already in data/ are not downloaded again. Objects already in S3 with
the same SHA-256 (stored as object metadata) are not uploaded again, so a
rerun after a partial failure is quick.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "data.yaml"
MANIFEST_PATH = REPO_ROOT / "config" / "data-manifest.json"
DATA_DIR = REPO_ROOT / "data"

CHUNK = 1024 * 1024


class ManifestError(Exception):
    """A local file does not match its manifest entry, or has no entry."""


@dataclass(frozen=True)
class SourceFile:
    name: str  # file name, also the manifest key
    url: str
    s3_key: str
    role: str  # train, drift or reference

    @property
    def local_path(self) -> Path:
        return DATA_DIR / self.name

    @property
    def month(self) -> str | None:
        """'2026-09' for a trip file, None for the zone lookup."""
        if not self.s3_key.startswith("raw/yellow/"):
            return None
        year, month = (part.split("=")[1] for part in self.s3_key.split("/")[2:4])
        return f"{year}-{month}"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_sources(config_path: Path = CONFIG_PATH) -> list[SourceFile]:
    """Turn config/data.yaml into the list of files to ingest."""
    import yaml  # only needed here; tests of the verification code skip it

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sources = []
    for m in config["months"]:
        year, month = int(m["year"]), int(m["month"])
        name = config["file_pattern"].format(year=year, month=month)
        sources.append(
            SourceFile(
                name=name,
                url=f"{config['base_url']}/{name}",
                s3_key=f"raw/yellow/year={year:04d}/month={month:02d}/{name}",
                role=m["role"],
            )
        )
    zones = config["zone_lookup"]
    sources.append(
        SourceFile(
            name=zones["file"],
            url=zones["url"],
            s3_key=f"raw/reference/{zones['file']}",
            role="reference",
        )
    )
    return sources


# ---------------------------------------------------------------------------
# File facts: checksum, size, rows
# ---------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def count_rows(path: Path) -> int:
    """Data rows in a Parquet file (from its footer) or a CSV (minus header)."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).metadata.num_rows
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            return max(sum(1 for _ in csv.reader(f)) - 1, 0)
    raise ValueError(f"Don't know how to count rows in {path.name}")


def describe(path: Path) -> dict:
    """The facts pinned in the manifest for one file."""
    return {
        "sha256": sha256_of(path),
        "size_bytes": path.stat().st_size,
        "rows": count_rows(path),
    }


def verify_file(path: Path, expected: dict) -> None:
    """Raise ManifestError unless the file matches its manifest entry.

    Size is checked first (instant), then the checksum, then the row count.
    All mismatches are reported together.
    """
    if not path.is_file():
        raise ManifestError(f"{path.name}: file not found at {path}")

    problems = []
    size = path.stat().st_size
    if size != expected["size_bytes"]:
        problems.append(f"size {size} bytes, manifest says {expected['size_bytes']}")
    sha = sha256_of(path)
    if sha != expected["sha256"]:
        problems.append(f"SHA-256 {sha}, manifest says {expected['sha256']}")
    rows = count_rows(path)
    if rows != expected["rows"]:
        problems.append(f"{rows} rows, manifest says {expected['rows']}")

    if problems:
        raise ManifestError(
            f"{path.name} does not match config/data-manifest.json:\n  - "
            + "\n  - ".join(problems)
            + f"\nDelete {path} and rerun to download it again. If the TLC has "
            "republished the file on purpose, regenerate the manifest with "
            "--write-manifest and review the diff."
        )


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    if not path.is_file():
        raise ManifestError(f"{path} not found. Create it with --write-manifest.")
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_entry(manifest: dict, name: str) -> dict:
    try:
        return manifest["files"][name]
    except KeyError:
        raise ManifestError(
            f"{name} is in config/data.yaml but not in config/data-manifest.json. "
            "Regenerate the manifest with --write-manifest."
        ) from None


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download(src: SourceFile) -> None:
    """Download to data/ unless the file is already there.

    Writes to a temporary file first and renames it at the end, so an
    interrupted download never leaves a partial file that looks complete.
    """
    if src.local_path.exists():
        print(f"  present     {src.name}")
        return
    DATA_DIR.mkdir(exist_ok=True)
    print(f"  downloading {src.url}")
    fd, tmp = tempfile.mkstemp(dir=DATA_DIR, prefix=f".{src.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(src.url, timeout=60) as resp:
            for block in iter(lambda: resp.read(CHUNK), b""):
                out.write(block)
        os.replace(tmp, src.local_path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


def bucket_from_terraform() -> str:
    """Read the data bucket name from terraform output (needs state access).

    See tf_output.py for how the terraform binary is chosen (TERRAFORM_BIN).
    """
    from tf_output import terraform_output

    return terraform_output("data_bucket_name")


def upload(src: SourceFile, sha256: str, bucket: str, s3, force: bool = False) -> bool:
    """Upload one file, skipping it if S3 already has the same content
    (unless force). Returns True if it was uploaded."""
    from botocore.exceptions import ClientError

    try:
        head = s3.head_object(Bucket=bucket, Key=src.s3_key)
        if head.get("Metadata", {}).get("sha256") == sha256 and not force:
            print(f"  unchanged   s3://{bucket}/{src.s3_key}")
            return False
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
            raise
    print(f"  uploading   s3://{bucket}/{src.s3_key}")
    s3.upload_file(
        str(src.local_path),
        bucket,
        src.s3_key,
        ExtraArgs={"Metadata": {"sha256": sha256, "source-url": src.url}},
    )
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def write_manifest(sources: list[SourceFile]) -> None:
    files = {}
    for src in sources:
        download(src)
        facts = describe(src.local_path)
        files[src.name] = {"url": src.url, "role": src.role, "s3_key": src.s3_key, **facts}
        print(f"  pinned      {src.name}: {facts['rows']:,} rows, {facts['size_bytes']:,} bytes")
    manifest = {"generated": date.today().isoformat(), "files": files}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {MANIFEST_PATH.relative_to(REPO_ROOT)}. Review the diff before committing.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bucket", help="data bucket name (default: terraform output data_bucket_name)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="download and verify, then print the uploads instead of making them (no AWS calls)",
    )
    parser.add_argument(
        "--hold-back",
        action="append",
        default=[],
        metavar="YYYY-MM",
        help="leave this month out (repeatable); release it later with scripts/release_month.py",
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="download and pin SHA-256, size and row count in config/data-manifest.json (no upload)",
    )
    args = parser.parse_args(argv)

    sources = load_sources()

    if args.write_manifest:
        write_manifest(sources)
        return 0
    unknown = set(args.hold_back) - {src.month for src in sources}
    if unknown:
        print(f"ERROR: --hold-back {', '.join(sorted(unknown))}: not a month in config/data.yaml", file=sys.stderr)
        return 1
    held = [src for src in sources if src.month in args.hold_back]
    sources = [src for src in sources if src.month not in args.hold_back]
    for src in held:
        print(f"Held back {src.name}: release it with python scripts/release_month.py {src.month}")

    try:
        manifest = load_manifest()
        print("Download and verify:")
        verified = {}
        for src in sources:
            expected = manifest_entry(manifest, src.name)
            if expected["url"] != src.url:
                raise ManifestError(
                    f"{src.name}: URL in config/data.yaml differs from the manifest. "
                    "Regenerate the manifest with --write-manifest."
                )
            download(src)
            verify_file(src.local_path, expected)
            verified[src.name] = expected["sha256"]
            print(f"  verified    {src.name} ({expected['rows']:,} rows)")
    except ManifestError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        bucket = args.bucket or "<data-bucket>"
        print("Dry run, would upload:")
        for src in sources:
            print(f"  {src.local_path.relative_to(REPO_ROOT)} -> s3://{bucket}/{src.s3_key}")
        return 0

    import boto3

    bucket = args.bucket or bucket_from_terraform()
    s3 = boto3.client("s3")
    print(f"Upload to s3://{bucket}:")
    for src in sources:
        upload(src, verified[src.name], bucket, s3)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

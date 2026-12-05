#!/usr/bin/env python3
"""Release one month of trip data: verify it against the manifest, upload it to raw/.

    python scripts/release_month.py 2026-09            # verify, upload
    python scripts/release_month.py 2026-09 --dry-run  # verify only
    python scripts/release_month.py 2026-09 --force    # upload again even if S3 has it

The upload to raw/yellow/ is what starts continuous training: S3 sends an
Object Created event to EventBridge, the router Lambda checks the month
against the manifest and starts the Step Functions flow (Glue for the month
and its train months, then the pipeline with the computed months). A month
already handled is ignored, so --force only demonstrates that.

Only months in config/data.yaml and config/data-manifest.json can be
released, and only files whose SHA-256, size and row count match the
manifest (the same checks as ingest_data.py). Adding a new month means
adding it to config/data.yaml, pinning it with
`python scripts/ingest_data.py --write-manifest`, and merging that change
through a pull request first: the manifest is reviewed in Git, and Terraform
gives the router the same list.
"""

from __future__ import annotations

import argparse
import sys

import ingest_data as I


def find(month: str, sources: list[I.SourceFile]) -> I.SourceFile:
    for src in sources:
        if src.month == month:
            return src
    known = ", ".join(src.month for src in sources if src.month)
    raise I.ManifestError(f"{month} is not a month in config/data.yaml (known: {known})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("month", help="YYYY-MM, a month listed in config/data.yaml and the manifest")
    parser.add_argument("--bucket", help="data bucket name (default: terraform output data_bucket_name)")
    parser.add_argument("--dry-run", action="store_true", help="download and verify only; no AWS calls")
    parser.add_argument("--force", action="store_true", help="upload even if S3 already has this content")
    args = parser.parse_args(argv)

    try:
        src = find(args.month, I.load_sources())
        expected = I.manifest_entry(I.load_manifest(), src.name)
        if expected["url"] != src.url:
            raise I.ManifestError(f"{src.name}: URL in config/data.yaml differs from the manifest")
        I.download(src)
        I.verify_file(src.local_path, expected)
    except I.ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Verified {src.name}: {expected['rows']:,} rows, SHA-256 {expected['sha256'][:16]}..., matches the manifest")

    if args.dry_run:
        print(f"Dry run, would upload to s3://{args.bucket or '<data-bucket>'}/{src.s3_key}")
        return 0

    import boto3

    bucket = args.bucket or I.bucket_from_terraform()
    if I.upload(src, expected["sha256"], bucket, boto3.client("s3"), force=args.force):
        print(f"Released {args.month}. Continuous training starts from the upload event; follow it with:\n"
              "  aws stepfunctions list-executions --state-machine-arn "
              '"$(terraform -chdir=terraform/environments/dev output -raw ct_state_machine_arn)" --max-results 5')
    else:
        print(f"{args.month} is already in S3 with the same content: no new event. Use --force to upload it again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

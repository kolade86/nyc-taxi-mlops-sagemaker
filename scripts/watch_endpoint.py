#!/usr/bin/env python3
"""Follow the endpoint until it is InService (with the expected version) or Failed.

    python scripts/watch_endpoint.py                # until InService or Failed
    python scripts/watch_endpoint.py --version 3    # until version 3 is serving

Right after an approval the endpoint may not exist yet, or may still serve
the previous version until the Lambda has run; both are waited out. Read-only.
Exit code 0 = InService with the expected version, 1 = Failed or timed out.
"""

from __future__ import annotations

import argparse
import sys
import time

import boto3

from endpoint_info import deployed, from_terraform, region


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", help="default: terraform output endpoint_name")
    parser.add_argument("--version", type=int, help="wait until this model version is serving")
    parser.add_argument("--timeout", type=int, default=30, help="minutes (default 30)")
    parser.add_argument("--interval", type=int, default=30, help="seconds between checks")
    parser.add_argument("--region")
    args = parser.parse_args(argv)

    endpoint = from_terraform(args.endpoint, "endpoint_name")
    sm = boto3.client("sagemaker", region_name=region(args.region))
    deadline = time.time() + args.timeout * 60
    last = None
    print(f"Watching {endpoint}" + (f" for version {args.version}" if args.version else ""))

    while True:
        state = deployed(sm, endpoint)
        if state is None:
            line = "endpoint not created yet (waiting for the deployment Lambda)"
        else:
            line = f"{state['status']:<10} version {state['version']}  ({state['config']})"
        if line != last:
            print(f"  {time.strftime('%H:%M:%S')}  {line}")
            last = line

        if state and state["status"] == "Failed":
            print(f"Failed: {state['failure_reason']}")
            return 1
        if state and state["status"] == "InService" and args.version in (None, state["version"]):
            capture = "on" if state["capture"] else "OFF"
            print(f"InService: {endpoint} serves version {state['version']} (model {state['model']}), data capture {capture}")
            return 0
        if time.time() > deadline:
            print(f"Timed out after {args.timeout} min. Check the Lambda logs: "
                  "terraform output deploy_function_name -> /aws/lambda/<name>")
            return 1
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())

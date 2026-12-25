#!/usr/bin/env python3
"""Merge per-platform hardware benchmark JSON files into benches/data/cross_hardware.json.

Usage:
  python3 scripts/merge_hardware_benchmarks.py
  python3 scripts/merge_hardware_benchmarks.py --inputs artifacts/*/hw_*.json --output benches/data/cross_hardware.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

from run_hardware_benchmarks import PLATFORM_META, WORKLOADS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "benches" / "data"
DEFAULT_OUT = DEFAULT_DATA_DIR / "cross_hardware.json"
PLATFORM_ORDER = ("nvidia", "amd", "intel", "apple")


def git_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def summarize_platform(pdata: dict[str, Any]) -> dict[str, Any]:
    counts = {"ok": 0, "unsupported": 0, "unavailable": 0, "error": 0}
    for precs in pdata.get("results", {}).values():
        for contenders in precs.values():
            for cell in contenders.values():
                st = cell.get("status", "error")
                counts[st] = counts.get(st, 0) + 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="*",
        type=Path,
        default=None,
        help="Input hw_<platform>.json files (default: benches/data/hw_*.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT,
        help="Merged JSON output path (default: benches/data/cross_hardware.json)",
    )
    parser.add_argument(
        "--preserve-existing",
        action="store_true",
        help="Keep existing platform entries in --output that are not overwritten by --inputs",
    )
    args = parser.parse_args()

    platforms: dict[str, Any] = {}
    if args.preserve_existing and args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        platforms.update(existing.get("platforms", {}))

    input_paths = (
        args.inputs
        if args.inputs
        else sorted(DEFAULT_DATA_DIR.glob("hw_*.json"))
    )

    for path in input_paths:
        if not path.exists():
            print(f"Skipping missing input: {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        pid = data["platform"]["id"]
        platforms[pid] = {
            "id": pid,
            "label": data["platform"]["label"],
            "short_label": data["platform"].get("short_label", PLATFORM_META[pid]["short_label"]),
            "gpu_class": data["platform"].get("gpu_class", PLATFORM_META[pid]["gpu_class"]),
            "hardware": data["hardware"],
            "contenders": data["contenders"],
            "results": data["results"],
            "summary": summarize_platform(data),
        }

    ordered_platforms = {
        pid: platforms[pid] for pid in PLATFORM_ORDER if pid in platforms
    }
    for pid, pdata in platforms.items():
        if pid not in ordered_platforms:
            ordered_platforms[pid] = pdata

    merged = {
        "schema_version": 1,
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha(),
        "platform_order": list(ordered_platforms.keys()),
        "workloads": WORKLOADS,
        "platforms": ordered_platforms,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote merged cross-hardware JSON ({len(ordered_platforms)} platforms) to {args.output}")
    for pid, pdata in ordered_platforms.items():
        s = pdata["summary"]
        print(
            f"  {pid:<8}: ok={s['ok']}, unsupported={s['unsupported']}, "
            f"unavailable={s['unavailable']}, error={s['error']} | {pdata['hardware']['gpu']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

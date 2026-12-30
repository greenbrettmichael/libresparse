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

from deep_workloads import DEEP_WORKLOADS
from run_hardware_benchmarks import PLATFORM_META, WORKLOADS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "benches" / "data"
DEFAULT_OUT = DEFAULT_DATA_DIR / "cross_hardware.json"
DEFAULT_DEEP_OUT = DEFAULT_DATA_DIR / "cross_hardware_deep.json"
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


def seed_pending_deep_platform(pid: str, core_plat: dict[str, Any]) -> dict[str, Any]:
    all_contenders = list(core_plat.get("contenders", []))
    reason = "Pending deep suite run (trigger hardware-verify.yml with run_benchmarks=true, benchmark_suite=deep or all)"
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for w in DEEP_WORKLOADS:
        wid = w["id"]
        results[wid] = {
            prec: {
                c["id"]: {"status": "unavailable", "reason": reason}
                for c in all_contenders
            }
            for prec in ("f32", "f64")
        }
    entry = {
        "id": pid,
        "label": core_plat["label"],
        "short_label": core_plat.get("short_label", PLATFORM_META[pid]["short_label"]),
        "gpu_class": core_plat.get("gpu_class", PLATFORM_META[pid]["gpu_class"]),
        "hardware": core_plat["hardware"],
        "contenders": all_contenders,
        "results": results,
    }
    entry["summary"] = summarize_platform(entry)
    return entry


def summarize_contender(pdata: dict[str, Any], cid: str) -> dict[str, int]:
    counts = {"ok": 0, "unsupported": 0, "unavailable": 0, "error": 0}
    for precs in pdata.get("results", {}).values():
        for contenders in precs.values():
            if cid in contenders:
                st = contenders[cid].get("status", "error")
                counts[st] = counts.get(st, 0) + 1
    return counts


def preserve_broken_contenders(
    pid: str,
    existing_plat: dict[str, Any],
    incoming_plat: dict[str, Any],
) -> dict[str, Any]:
    """Keep prior contender cells if an incoming contender suffered a total build/launch error."""
    existing_results = existing_plat.get("results", {})
    incoming_results = incoming_plat.get("results", {})
    for c in incoming_plat.get("contenders", []):
        cid = c["id"]
        inc_sum = summarize_contender(incoming_plat, cid)
        if inc_sum["ok"] == 0 and inc_sum["error"] > 0:
            prev_sum = summarize_contender(existing_plat, cid)
            if prev_sum["ok"] > 0:
                print(
                    f"WARNING: preserving prior results for {pid}/{cid} "
                    f"(incoming had ok=0, error={inc_sum['error']}; existing had ok={prev_sum['ok']})"
                )
                for wid, precs in incoming_results.items():
                    prev_precs = existing_results.get(wid)
                    if not prev_precs:
                        continue
                    for prec, contenders in precs.items():
                        prev_cell = prev_precs.get(prec, {}).get(cid)
                        if prev_cell is not None:
                            contenders[cid] = prev_cell
    incoming_plat["summary"] = summarize_platform(incoming_plat)
    return incoming_plat


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=["core", "deep"],
        default="core",
        help="Suite to merge: core (12 workloads) or deep (99 workloads)",
    )
    parser.add_argument(
        "--inputs",
        nargs="*",
        type=Path,
        default=None,
        help="Input hw_<platform>[_deep].json files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Merged JSON output path (default: benches/data/cross_hardware[_deep].json)",
    )
    parser.add_argument(
        "--preserve-existing",
        action="store_true",
        help="Keep existing platform entries in --output that are not overwritten by --inputs",
    )
    parser.add_argument(
        "--seed-pending",
        action="store_true",
        help="For deep suite, seed missing platforms from cross_hardware.json metadata with status=unavailable",
    )
    args = parser.parse_args()

    workloads = DEEP_WORKLOADS if args.suite == "deep" else WORKLOADS
    out_path = args.output or (DEFAULT_DEEP_OUT if args.suite == "deep" else DEFAULT_OUT)

    platforms: dict[str, Any] = {}
    if args.preserve_existing and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        platforms.update(existing.get("platforms", {}))

    if args.inputs is not None:
        input_paths = args.inputs
    elif args.suite == "deep":
        input_paths = sorted(DEFAULT_DATA_DIR.glob("hw_*_deep.json"))
    else:
        input_paths = sorted(
            p for p in DEFAULT_DATA_DIR.glob("hw_*.json") if not p.stem.endswith("_deep")
        )

    for path in input_paths:
        if not path.exists():
            print(f"Skipping missing input: {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        pid = data["platform"]["id"]
        incoming = {
            "id": pid,
            "label": data["platform"]["label"],
            "short_label": data["platform"].get("short_label", PLATFORM_META[pid]["short_label"]),
            "gpu_class": data["platform"].get("gpu_class", PLATFORM_META[pid]["gpu_class"]),
            "hardware": data["hardware"],
            "contenders": data["contenders"],
            "results": data["results"],
            "summary": summarize_platform(data),
        }
        if args.preserve_existing and pid in platforms:
            prev = platforms[pid]
            prev_sum = prev.get("summary") or summarize_platform(prev)
            inc_sum = incoming["summary"]
            if inc_sum["ok"] == 0 and inc_sum["error"] > 0 and prev_sum.get("ok", 0) > 0:
                print(
                    f"WARNING: skipping all-error input for {pid} ({path.name}: "
                    f"ok=0, error={inc_sum['error']}); preserving existing data (ok={prev_sum['ok']})"
                )
                continue
            incoming = preserve_broken_contenders(pid, prev, incoming)
        platforms[pid] = incoming

    if args.suite == "deep" and args.seed_pending and DEFAULT_OUT.exists():
        core_data = json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))
        for pid, core_plat in core_data.get("platforms", {}).items():
            if pid not in platforms:
                platforms[pid] = seed_pending_deep_platform(pid, core_plat)

    ordered_platforms = {
        pid: platforms[pid] for pid in PLATFORM_ORDER if pid in platforms
    }
    for pid, pdata in platforms.items():
        if pid not in ordered_platforms:
            ordered_platforms[pid] = pdata

    merged = {
        "schema_version": 1,
        "suite": args.suite,
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha(),
        "platform_order": list(ordered_platforms.keys()),
        "workloads": workloads,
        "platforms": ordered_platforms,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote merged {args.suite} cross-hardware JSON ({len(ordered_platforms)} platforms, "
        f"{len(workloads)} workloads) to {out_path}"
    )
    for pid, pdata in ordered_platforms.items():
        s = pdata["summary"]
        print(
            f"  {pid:<8}: ok={s['ok']}, unsupported={s['unsupported']}, "
            f"unavailable={s['unavailable']}, error={s['error']} | {pdata['hardware']['gpu']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

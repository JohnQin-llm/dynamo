#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Compare benchmark results across KVBM tiers (gpu_only vs gpu_cpu vs gpu_cpu_disk).

Parses aiperf JSON output from multiple artifact directories and produces
a side-by-side comparison table.

Usage:
  python3 compare_kvbm_tiers.py artifacts_gpu_only artifacts_gpu_cpu [artifacts_gpu_cpu_disk]
"""

import argparse
import json
import sys
from pathlib import Path


def find_result_files(artifact_dir: Path) -> list[Path]:
    """Find aiperf result JSON files in artifact directory tree."""
    results = []
    for p in sorted(artifact_dir.rglob("*.json")):
        if p.name == "bench_config.json" or p.name == "deployment_config.json":
            continue
        try:
            data = json.loads(p.read_text())
            if "request_metrics" in data or "summary" in data or "statistics" in data:
                results.append(p)
        except (json.JSONDecodeError, KeyError):
            continue
    return results


def extract_metrics(result_file: Path) -> dict | None:
    """Extract key metrics from an aiperf result file."""
    try:
        data = json.loads(result_file.read_text())
    except json.JSONDecodeError:
        return None

    metrics = {"file": str(result_file)}

    # Try different aiperf output formats
    for key in ["summary", "statistics", "request_metrics"]:
        if key in data:
            stats = data[key]
            if isinstance(stats, dict):
                for metric_name in [
                    "time_to_first_token",
                    "inter_token_latency",
                    "request_latency",
                    "output_token_throughput_per_request",
                    "output_throughput",
                    "request_throughput",
                ]:
                    if metric_name in stats:
                        val = stats[metric_name]
                        if isinstance(val, dict):
                            metrics[metric_name] = {
                                "avg": val.get("avg", val.get("mean")),
                                "p50": val.get("p50", val.get("median")),
                                "p99": val.get("p99"),
                            }
                        else:
                            metrics[metric_name] = {"avg": val}
    return metrics if len(metrics) > 1 else None


def format_metric(val: dict | None, unit: str = "ms") -> str:
    """Format a metric value for display."""
    if val is None:
        return "N/A"
    avg = val.get("avg")
    p99 = val.get("p99")
    if avg is None:
        return "N/A"
    if p99 is not None:
        return f"{avg:.1f} (p99: {p99:.1f}) {unit}"
    return f"{avg:.1f} {unit}"


def main():
    parser = argparse.ArgumentParser(description="Compare KVBM tier benchmark results")
    parser.add_argument("dirs", nargs="+", help="Artifact directories to compare")
    parser.add_argument("--labels", nargs="*", help="Labels for each directory")
    args = parser.parse_args()

    dirs = [Path(d) for d in args.dirs]
    labels = args.labels or [d.name for d in dirs]

    if len(labels) != len(dirs):
        print("ERROR: Number of labels must match number of directories", file=sys.stderr)
        sys.exit(1)

    print("=" * 80)
    print(" KVBM Tier Comparison")
    print("=" * 80)

    for label, d in zip(labels, dirs):
        print(f"\n--- {label} ({d}) ---")
        results = find_result_files(d)
        if not results:
            print("  No result files found.")
            continue

        for rf in results:
            metrics = extract_metrics(rf)
            if metrics is None:
                continue
            rel_path = rf.relative_to(d)
            print(f"\n  [{rel_path}]")
            for key in ["time_to_first_token", "inter_token_latency", "request_latency"]:
                if key in metrics:
                    print(f"    {key:40s} {format_metric(metrics[key])}")
            for key in ["output_throughput", "request_throughput"]:
                if key in metrics:
                    print(f"    {key:40s} {format_metric(metrics[key], 'tok/s')}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()

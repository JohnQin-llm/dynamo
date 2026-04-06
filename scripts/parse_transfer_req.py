#!/usr/bin/env python3
"""Parse decode logs and compare #transfer-req between SGLang native and Dynamo.

Usage:
    python3 parse_transfer_req.py /tmp/transfer_req_compare
    python3 parse_transfer_req.py /path/to/sglang_decode.log /path/to/dynamo_decode.log

Reads decode batch log lines like:
  [2026-04-05 12:00:00 DP0 TP0] Decode batch, #running-req: 7, #token: 7040,
  token usage: 0.00, pre-allocated usage: 0.00, #prealloc-req: 0, #transfer-req: 3,
  #retracted-req: 0, cuda graph: True, gen throughput (token/s): 6.73, #queue-req: 0,

Extracts time series of #transfer-req and prints comparison statistics.
"""

import os
import re
import sys
from collections import defaultdict
from pathlib import Path


DECODE_BATCH_RE = re.compile(
    r"\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})"
)
TRANSFER_REQ_RE = re.compile(r"#transfer-req:\s*(\d+)")
PREALLOC_REQ_RE = re.compile(r"#prealloc-req:\s*(\d+)")
RUNNING_REQ_RE = re.compile(r"#running-req:\s*(\d+)")
QUEUE_REQ_RE = re.compile(r"#queue-req:\s*(\d+)")
GEN_TPUT_RE = re.compile(r"gen throughput \(token/s\):\s*([\d.]+)")
TOKEN_USAGE_RE = re.compile(r"token usage:\s*([\d.]+)")
PREALLOC_USAGE_RE = re.compile(r"pre-allocated usage:\s*([\d.]+)")


def parse_decode_log(filepath: str) -> list[dict]:
    """Parse a decode log file and return list of per-batch metrics."""
    records = []
    with open(filepath) as f:
        for line in f:
            if "Decode batch" not in line:
                continue

            rec = {}
            m = DECODE_BATCH_RE.search(line)
            if m:
                rec["timestamp"] = m.group(1)

            for name, pat in [
                ("transfer_req", TRANSFER_REQ_RE),
                ("prealloc_req", PREALLOC_REQ_RE),
                ("running_req", RUNNING_REQ_RE),
                ("queue_req", QUEUE_REQ_RE),
                ("gen_throughput", GEN_TPUT_RE),
                ("token_usage", TOKEN_USAGE_RE),
                ("prealloc_usage", PREALLOC_USAGE_RE),
            ]:
                m = pat.search(line)
                if m:
                    val = m.group(1)
                    rec[name] = float(val) if "." in val else int(val)

            if "transfer_req" in rec:
                records.append(rec)
    return records


def summarize(records: list[dict], label: str) -> dict:
    """Compute summary statistics for transfer_req time series."""
    if not records:
        return {"label": label, "count": 0}

    vals = [r["transfer_req"] for r in records]
    running = [r.get("running_req", 0) for r in records]
    queue = [r.get("queue_req", 0) for r in records]
    tput = [r.get("gen_throughput", 0) for r in records]
    prealloc = [r.get("prealloc_req", 0) for r in records]

    nonzero = [v for v in vals if v > 0]
    sorted_vals = sorted(vals)
    n = len(sorted_vals)

    return {
        "label": label,
        "count": n,
        "transfer_req_mean": sum(vals) / n,
        "transfer_req_max": max(vals),
        "transfer_req_p50": sorted_vals[n // 2],
        "transfer_req_p90": sorted_vals[int(n * 0.9)],
        "transfer_req_p99": sorted_vals[int(n * 0.99)],
        "transfer_req_nonzero_pct": 100.0 * len(nonzero) / n if n else 0,
        "transfer_req_nonzero_mean": sum(nonzero) / len(nonzero) if nonzero else 0,
        "running_req_mean": sum(running) / n,
        "queue_req_mean": sum(queue) / n,
        "prealloc_req_mean": sum(prealloc) / n,
        "gen_throughput_mean": sum(tput) / n,
    }


def print_comparison(summaries: list[dict]):
    """Print side-by-side comparison table."""
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  Decode-side #transfer-req Comparison                          ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()

    header = f"{'Metric':<35}"
    for s in summaries:
        header += f" {s['label']:>14}"
    print(header)
    print("─" * (35 + 15 * len(summaries)))

    metrics = [
        ("Decode batch samples", "count", "d"),
        ("#transfer-req mean", "transfer_req_mean", ".2f"),
        ("#transfer-req max", "transfer_req_max", "d"),
        ("#transfer-req p50", "transfer_req_p50", "d"),
        ("#transfer-req p90", "transfer_req_p90", "d"),
        ("#transfer-req p99", "transfer_req_p99", "d"),
        ("#transfer-req nonzero %", "transfer_req_nonzero_pct", ".1f"),
        ("#transfer-req nonzero mean", "transfer_req_nonzero_mean", ".2f"),
        ("#running-req mean", "running_req_mean", ".1f"),
        ("#queue-req mean", "queue_req_mean", ".1f"),
        ("#prealloc-req mean", "prealloc_req_mean", ".1f"),
        ("gen throughput (tok/s) mean", "gen_throughput_mean", ".1f"),
    ]

    for label, key, fmt in metrics:
        row = f"{label:<35}"
        for s in summaries:
            if s["count"] == 0:
                row += f" {'N/A':>14}"
            else:
                val = s.get(key, 0)
                row += f" {val:>14{fmt}}"
        print(row)

    print()

    if len(summaries) >= 2 and all(s["count"] > 0 for s in summaries):
        s0, s1 = summaries[0], summaries[1]
        delta_mean = s1["transfer_req_mean"] - s0["transfer_req_mean"]
        delta_max = s1["transfer_req_max"] - s0["transfer_req_max"]
        delta_tput = s1["gen_throughput_mean"] - s0["gen_throughput_mean"]

        print("Delta (Dynamo − SGLang):")
        print(f"  #transfer-req mean:    {delta_mean:+.2f}")
        print(f"  #transfer-req max:     {delta_max:+d}")
        print(f"  gen throughput (tok/s): {delta_tput:+.1f}")
        print()

        if delta_mean > 0.5:
            print("⚠ Dynamo shows HIGHER transfer-req queue depth.")
            print("  This suggests Dynamo's routing or bootstrap adds latency that causes")
            print("  KV transfers to pile up in the decode scheduler's transfer queue.")
            print("  Likely causes: decode-first routing, extra HTTP hop via dynamo.frontend,")
            print("  or etcd/NATS discovery overhead per request.")
        elif delta_mean < -0.5:
            print("✓ Dynamo shows LOWER transfer-req queue depth.")
            print("  Dynamo's routing may be more efficient at spreading load.")
        else:
            print("≈ Transfer-req queue depth is similar between both frameworks.")
            print("  The issue is likely NOT in Dynamo's routing layer.")


def print_time_series(records: list[dict], label: str, max_rows: int = 30):
    """Print first N and last N rows of transfer-req time series."""
    if not records:
        return
    print(f"\n── {label}: #transfer-req time series (first/last {max_rows//2}) ──")
    print(f"  {'Timestamp':<22} {'xfer':>5} {'prealloc':>8} {'running':>8} {'queue':>6} {'tput':>8}")
    half = max_rows // 2
    show = records[:half] + ([{"_gap": True}] if len(records) > max_rows else []) + records[-half:]
    for r in show:
        if r.get("_gap"):
            print(f"  {'...':<22} {'...':>5} {'...':>8} {'...':>8} {'...':>6} {'...':>8}")
            continue
        ts = r.get("timestamp", "?")
        print(f"  {ts:<22} {r.get('transfer_req', 0):>5} {r.get('prealloc_req', 0):>8} "
              f"{r.get('running_req', 0):>8} {r.get('queue_req', 0):>6} {r.get('gen_throughput', 0):>8.1f}")


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    # Case 1: directory with collected logs
    if len(args) == 1 and os.path.isdir(args[0]):
        logdir = args[0]
        groups = defaultdict(list)
        for f in sorted(Path(logdir).glob("*.log")):
            fw = f.stem.split("_")[0]  # "sglang" or "dynamo"
            groups[fw].append(str(f))

        summaries = []
        for fw in ["sglang", "dynamo"]:
            all_records = []
            for logpath in groups.get(fw, []):
                recs = parse_decode_log(logpath)
                print(f"  {os.path.basename(logpath)}: {len(recs)} decode batch lines")
                all_records.extend(recs)
            summaries.append(summarize(all_records, fw))
            print_time_series(all_records, fw)

        print_comparison(summaries)

    # Case 2: explicit log files
    elif len(args) >= 2:
        summaries = []
        labels = ["sglang", "dynamo"] + [f"file{i}" for i in range(2, len(args))]
        for i, logpath in enumerate(args):
            label = labels[i] if i < len(labels) else f"file{i}"
            recs = parse_decode_log(logpath)
            print(f"  {logpath}: {len(recs)} decode batch lines")
            summaries.append(summarize(recs, label))
            print_time_series(recs, label)
        print_comparison(summaries)

    # Case 3: single log file
    else:
        recs = parse_decode_log(args[0])
        print(f"  {args[0]}: {len(recs)} decode batch lines")
        s = summarize(recs, os.path.basename(args[0]))
        print_time_series(recs, s["label"])
        print_comparison([s])


if __name__ == "__main__":
    main()

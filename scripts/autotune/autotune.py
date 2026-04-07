#!/usr/bin/env python3
"""Auto-tune disaggregated serving and export Pareto-optimal profiles.

Supports runner modes:
- dynamo
- sglang
- both (default): run same candidates on both and output two Pareto fronts

Objectives:
- X axis: total_tflops_est
- Y axis: interactivity_tok_per_s = 1000 / median_tpot_ms

Notes:
- total_tflops_est = total_token_throughput * flops_per_token / 1e12
- Provide a model-appropriate --flops-per-token for accurate absolute TFLOPS.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


RESULT_BEGIN = "__AUTOTUNE_RESULT_BEGIN__"
RESULT_END = "__AUTOTUNE_RESULT_END__"
DECODE_STATS_BEGIN = "__AUTOTUNE_DECODE_STATS_BEGIN__"
DECODE_STATS_END = "__AUTOTUNE_DECODE_STATS_END__"


@dataclass
class Candidate:
    idx: int
    tag: str
    prefill_max_running_requests: int
    decode_cuda_graph_bs_range_start: int
    decode_cuda_graph_bs_range_end: int
    decode_max_running_requests: int
    decode_mem_fraction_static: float
    prefill_flags: str
    decode_flags: str
    stage: str = "stage1"
    parent_tag: str | None = None
    worker_split: str = "1:1"
    decode_stream_interval: int | None = None
    prefill_chunked_prefill_size: int | None = None


@dataclass
class CandidateResult:
    runner: str
    run_tag: str
    candidate: Candidate
    success: bool
    error: str | None
    raw_result: dict[str, Any] | None
    total_tflops_est: float | None
    interactivity_tok_per_s: float | None
    total_token_throughput: float | None
    output_throughput: float | None
    median_tpot_ms: float | None
    p99_tpot_ms: float | None
    median_ttft_ms: float | None
    p99_ttft_ms: float | None
    rho_est: float | None
    capacity_margin: float | None
    arrival_cv2_est: float | None
    arrival_cv2_method: str | None
    decode_running_req_mean: float | None
    decode_transfer_req_mean: float | None
    decode_sample_count: int | None


def run_local_bash(script: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-lc", script],
        text=True,
        capture_output=True,
        check=check,
    )


def parse_number_list(raw: str, cast):
    vals = []
    for p in raw.split(","):
        s = p.strip()
        if not s:
            continue
        vals.append(cast(s))
    if not vals:
        raise ValueError(f"Invalid empty list: {raw!r}")
    return vals


def parse_worker_split_list(raw: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for item in raw.split(","):
        s = item.strip()
        if not s:
            continue
        if ":" not in s:
            raise ValueError(f"Invalid worker split entry {s!r}, expected A:B")
        a_raw, b_raw = s.split(":", 1)
        a = int(a_raw)
        b = int(b_raw)
        if a <= 0 or b <= 0:
            raise ValueError(f"Worker split must be positive, got {s!r}")
        out.append((a, b, f"{a}:{b}"))
    if not out:
        raise ValueError(f"Invalid empty worker split list: {raw!r}")
    return out


def extract_flag_values(flags: str, flag: str) -> list[str]:
    toks = shlex.split(flags)
    i = 0
    while i < len(toks):
        if toks[i] == flag:
            vals: list[str] = []
            i += 1
            while i < len(toks) and not toks[i].startswith("--"):
                vals.append(toks[i])
                i += 1
            return vals
        i += 1
    return []


def extract_flag_int(flags: str, flag: str, default: int) -> int:
    vals = extract_flag_values(flags, flag)
    if not vals:
        return default
    try:
        return int(vals[0])
    except (TypeError, ValueError):
        return default


def infer_default_flops_per_token(model_name: str) -> float:
    # Approximate active FLOPs/token for ranking. Override via --flops-per-token.
    # DeepSeek-R1 active params are commonly approximated around ~37B -> ~74B FLOPs/token.
    # Keep it explicit and overridable rather than hiding this assumption.
    m = model_name.lower()
    if "deepseek-r1" in m:
        return 7.4e10
    return 1.0e10


def parse_shell_assignments(raw: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("echo "):
            continue
        m = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if not m:
            continue
        key, val_raw = m.group(1), m.group(2).strip()
        if len(val_raw) >= 2 and val_raw[0] == '"' and val_raw[-1] == '"':
            val = val_raw[1:-1]
        else:
            val = val_raw
        env[key] = val
    return env


def load_base_config_vars(args: argparse.Namespace, script_dir: Path) -> dict[str, str]:
    infx = script_dir / "infx_config.py"
    cmd = [
        "python3",
        str(infx),
        "--model",
        args.model,
        "--prefill-tp",
        str(args.prefill_tp),
        "--decode-tp",
        str(args.decode_tp),
    ]
    if args.ep:
        cmd.append("--ep")
    if args.dp:
        cmd.append("--dp")
    if args.models_yaml:
        cmd.extend(["--models-yaml", args.models_yaml])
    if args.mtp > 0:
        cmd.extend(["--mtp", str(args.mtp)])
    if args.ibdevices:
        cmd.extend(["--ibdevices", args.ibdevices])

    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "infx_config.py failed.\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    env = parse_shell_assignments(proc.stdout)
    required = ["BL_PREFILL_FLAGS", "BL_DECODE_FLAGS", "BL_MODEL"]
    missing = [k for k in required if k not in env]
    if missing:
        raise RuntimeError(f"infx_config.py output missing keys: {missing}")
    return env


def upsert_flag(
    flags: str,
    flag: str,
    values: list[str],
    consume_until_next_flag: bool = False,
) -> str:
    toks = shlex.split(flags)
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == flag:
            i += 1
            if consume_until_next_flag:
                while i < len(toks) and not toks[i].startswith("--"):
                    i += 1
            else:
                if i < len(toks):
                    i += 1
            continue
        out.append(t)
        i += 1
    out.append(flag)
    out.extend(values)
    return shlex.join(out)


def build_decode_cg_bs(start: int, end: int) -> list[str]:
    if end < start:
        raise ValueError(f"decode cuda graph range invalid: {start}-{end}")
    return [str(x) for x in range(start, end + 1)]


def make_tag(prefix: str, idx: int, pmr: int, dce: int, dmem: float) -> str:
    mem = str(dmem).replace(".", "p")
    return f"{prefix}_{idx:03d}_pmr{pmr}_dcg{dce}_dmem{mem}"


def generate_candidates(
    args: argparse.Namespace,
    base_prefill_flags: str,
    base_decode_flags: str,
) -> list[Candidate]:
    prefill_mrrs = parse_number_list(args.prefill_max_running_list, int)
    decode_cg_ends = parse_number_list(args.decode_cg_end_list, int)
    decode_mems = parse_number_list(args.decode_mem_list, float)

    candidates: list[Candidate] = []
    idx = 0
    for pmr, dcg_end, dmem in itertools.product(prefill_mrrs, decode_cg_ends, decode_mems):
        idx += 1
        decode_max_running = dcg_end * args.decode_tp
        decode_cg = build_decode_cg_bs(args.decode_cg_start, dcg_end)

        pf = upsert_flag(
            base_prefill_flags,
            "--max-running-requests",
            [str(pmr)],
            consume_until_next_flag=False,
        )
        dec = base_decode_flags
        dec = upsert_flag(
            dec,
            "--mem-fraction-static",
            [f"{dmem:.4f}".rstrip("0").rstrip(".")],
            consume_until_next_flag=False,
        )
        dec = upsert_flag(
            dec,
            "--max-running-requests",
            [str(decode_max_running)],
            consume_until_next_flag=False,
        )
        dec = upsert_flag(
            dec,
            "--cuda-graph-bs",
            decode_cg,
            consume_until_next_flag=True,
        )

        tag = make_tag(args.tag_prefix, idx, pmr, dcg_end, dmem)
        pf_chunked = extract_flag_int(pf, "--chunked-prefill-size", 0)
        dc_stream = extract_flag_int(dec, "--stream-interval", 0)
        candidates.append(
            Candidate(
                idx=idx,
                tag=tag,
                prefill_max_running_requests=pmr,
                decode_cuda_graph_bs_range_start=args.decode_cg_start,
                decode_cuda_graph_bs_range_end=dcg_end,
                decode_max_running_requests=decode_max_running,
                decode_mem_fraction_static=dmem,
                prefill_flags=pf,
                decode_flags=dec,
                worker_split="1:1",
                decode_stream_interval=dc_stream if dc_stream > 0 else None,
                prefill_chunked_prefill_size=pf_chunked if pf_chunked > 0 else None,
            )
        )

    if args.max_candidates and len(candidates) > args.max_candidates:
        # Keep deterministic truncation to avoid surprise random behavior.
        candidates = candidates[: args.max_candidates]
    return candidates


def _sanitize_tag_piece(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-")


def pick_stage2_seeds(front: list[CandidateResult], max_seeds: int) -> list[CandidateResult]:
    if max_seeds <= 0 or not front:
        return []
    if len(front) <= max_seeds:
        return list(front)

    selected: list[CandidateResult] = []
    selected_tags: set[str] = set()

    rec = choose_recommended(front)
    for k in ("balanced", "max_tflops", "max_interactivity"):
        if k in rec:
            r = rec[k]
            if r.run_tag not in selected_tags:
                selected.append(r)
                selected_tags.add(r.run_tag)
                if len(selected) >= max_seeds:
                    return selected

    xs = [x.total_tflops_est or 0.0 for x in front]
    ys = [x.interactivity_tok_per_s or 0.0 for x in front]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    def norm(v: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 1.0
        return (v - lo) / (hi - lo)

    ranked = sorted(
        front,
        key=lambda r: (
            norm(r.total_tflops_est or 0.0, xmin, xmax)
            + norm(r.interactivity_tok_per_s or 0.0, ymin, ymax)
        ),
        reverse=True,
    )
    for r in ranked:
        if r.run_tag in selected_tags:
            continue
        selected.append(r)
        selected_tags.add(r.run_tag)
        if len(selected) >= max_seeds:
            break
    return selected


def generate_stage2_candidates(
    args: argparse.Namespace,
    seeds: list[CandidateResult],
    start_idx: int,
) -> list[Candidate]:
    if not seeds:
        return []

    stream_intervals = parse_number_list(args.stage2_stream_interval_list, int)
    chunked_mults = parse_number_list(args.stage2_chunked_prefill_mult_list, float)
    worker_splits = parse_worker_split_list(args.stage2_worker_split_list)

    dedupe: set[tuple[str, str]] = set()
    out: list[Candidate] = []
    next_idx = start_idx

    for seed in seeds:
        sc = seed.candidate
        base_chunked = sc.prefill_chunked_prefill_size
        if base_chunked is None or base_chunked <= 0:
            base_chunked = extract_flag_int(sc.prefill_flags, "--chunked-prefill-size", 262144)

        for stream_interval, chunked_mult, (pf_workers, dc_workers, split_str) in itertools.product(
            stream_intervals,
            chunked_mults,
            worker_splits,
        ):
            pf_flags = sc.prefill_flags
            dec_flags = sc.decode_flags

            local_chunked = max(512, int(round(base_chunked * chunked_mult)))
            pf_flags = upsert_flag(pf_flags, "--chunked-prefill-size", [str(local_chunked)])
            dec_flags = upsert_flag(dec_flags, "--stream-interval", [str(stream_interval)])

            # Approximate worker split by scaling stage-1 capacities.
            # This keeps runtime complexity low while exploring P:D balance locally.
            new_prefill_mrr = max(1, int(round(sc.prefill_max_running_requests * pf_workers)))
            dec_end = max(1, int(round(sc.decode_cuda_graph_bs_range_end * dc_workers)))
            dec_end = min(dec_end, int(args.stage2_decode_cg_end_cap))
            dec_cg = build_decode_cg_bs(sc.decode_cuda_graph_bs_range_start, dec_end)
            new_decode_mrr = dec_end * int(args.decode_tp)

            pf_flags = upsert_flag(
                pf_flags,
                "--max-running-requests",
                [str(new_prefill_mrr)],
                consume_until_next_flag=False,
            )
            dec_flags = upsert_flag(
                dec_flags,
                "--max-running-requests",
                [str(new_decode_mrr)],
                consume_until_next_flag=False,
            )
            dec_flags = upsert_flag(
                dec_flags,
                "--cuda-graph-bs",
                dec_cg,
                consume_until_next_flag=True,
            )

            key = (pf_flags, dec_flags)
            if key in dedupe:
                continue
            dedupe.add(key)

            next_idx += 1
            split_tag = _sanitize_tag_piece(split_str.replace(":", "p"))
            tag = (
                f"{args.tag_prefix}_s2_{next_idx:03d}"
                f"_seed{_sanitize_tag_piece(sc.tag)}"
                f"_ws{split_tag}_si{stream_interval}_cp{local_chunked}"
            )
            out.append(
                Candidate(
                    idx=next_idx,
                    tag=tag,
                    prefill_max_running_requests=new_prefill_mrr,
                    decode_cuda_graph_bs_range_start=sc.decode_cuda_graph_bs_range_start,
                    decode_cuda_graph_bs_range_end=dec_end,
                    decode_max_running_requests=new_decode_mrr,
                    decode_mem_fraction_static=sc.decode_mem_fraction_static,
                    prefill_flags=pf_flags,
                    decode_flags=dec_flags,
                    stage="stage2",
                    parent_tag=sc.tag,
                    worker_split=split_str,
                    decode_stream_interval=stream_interval,
                    prefill_chunked_prefill_size=local_chunked,
                )
            )

    if args.stage2_max_candidates and len(out) > args.stage2_max_candidates:
        out = out[: args.stage2_max_candidates]
    return out


def extract_marked_json(text: str, begin_marker: str, end_marker: str) -> dict[str, Any] | None:
    s = text.find(begin_marker)
    if s < 0:
        return None
    s += len(begin_marker)
    e = text.find(end_marker, s)
    if e < 0:
        return None
    payload = text[s:e].strip()
    if not payload:
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def extract_result_json(text: str) -> dict[str, Any] | None:
    return extract_marked_json(text, RESULT_BEGIN, RESULT_END)


def extract_decode_stats_json(text: str) -> dict[str, Any] | None:
    return extract_marked_json(text, DECODE_STATS_BEGIN, DECODE_STATS_END)


def estimate_arrival_cv2(raw: dict[str, Any]) -> tuple[float | None, str | None]:
    request_rate = raw.get("request_rate")
    burstiness = raw.get("burstiness")
    max_concurrency = raw.get("max_concurrency")

    # Open-loop gamma arrivals in benchmark_serving: CV^2 = 1 / shape = 1 / burstiness.
    try:
        if request_rate != "inf" and request_rate is not None:
            b = float(burstiness) if burstiness is not None else 1.0
            if b > 0:
                return 1.0 / b, "open_loop_gamma(1/burstiness)"
    except (TypeError, ValueError):
        pass

    # Closed-loop (request_rate=inf): approximate replacement-arrival variability
    # from service-time variability smoothed by concurrency.
    try:
        c = int(max_concurrency)
        if c <= 0:
            return None, None

        mean_ttft = float(raw.get("mean_ttft_ms", 0.0))
        std_ttft = float(raw.get("std_ttft_ms", 0.0))
        mean_tpot = float(raw.get("mean_tpot_ms", 0.0))
        std_tpot = float(raw.get("std_tpot_ms", 0.0))
        completed = float(raw.get("completed", 0.0))
        total_output_tokens = float(raw.get("total_output_tokens", 0.0))
        avg_output_len = (total_output_tokens / completed) if completed > 0 else 1.0
        tail_tokens = max(avg_output_len - 1.0, 0.0)

        mean_service = mean_ttft + tail_tokens * mean_tpot
        if mean_service <= 0:
            return None, None

        # Independence approximation between TTFT and TPOT components.
        std_service = math.sqrt(max(0.0, std_ttft**2 + (tail_tokens * std_tpot) ** 2))
        cs2 = (std_service / mean_service) ** 2
        ca2 = max(0.0, cs2 / c)
        return ca2, "closed_loop_cs2_over_c"
    except (TypeError, ValueError, ZeroDivisionError):
        return None, None


def estimate_capacity_diagnostics(
    args: argparse.Namespace,
    candidate: Candidate,
    raw: dict[str, Any],
    decode_stats: dict[str, Any] | None,
) -> tuple[float | None, float | None, float | None, float | None, int | None]:
    try:
        median_tpot_ms = float(raw.get("median_tpot_ms", 0.0))
        output_tput = float(raw.get("output_throughput", 0.0))
    except (TypeError, ValueError):
        return None, None, None, None, None

    if median_tpot_ms <= 0:
        return None, None, None, None, None

    step_s = median_tpot_ms / 1000.0
    decode_graph_cap = candidate.decode_cuda_graph_bs_range_end * int(args.decode_tp)
    step_capacity = float(min(candidate.decode_max_running_requests, decode_graph_cap))

    needed_running = output_tput * step_s
    rho = None
    if step_capacity > 0:
        rho = needed_running / step_capacity

    running_mean = None
    transfer_mean = None
    sample_count = None
    if decode_stats:
        try:
            if decode_stats.get("running_req_mean") is not None:
                running_mean = float(decode_stats["running_req_mean"])
            if decode_stats.get("transfer_req_mean") is not None:
                transfer_mean = float(decode_stats["transfer_req_mean"])
            if decode_stats.get("decode_samples") is not None:
                sample_count = int(decode_stats["decode_samples"])
        except (TypeError, ValueError):
            running_mean, transfer_mean, sample_count = None, None, None

    # Prefer observed running-req margin when available; fall back to needed-running.
    if running_mean is not None:
        margin = step_capacity - running_mean
    else:
        margin = step_capacity - needed_running

    return rho, margin, running_mean, transfer_mean, sample_count


def build_benchmark_script(
    args: argparse.Namespace,
    script_dir: Path,
    runner: str,
    candidate: Candidate,
) -> tuple[str, str]:
    lib = script_dir / "benchmark_lib.sh"
    p = shlex.quote(args.prefill_node)
    d = shlex.quote(args.decode_node)
    result_dir = shlex.quote(args.result_dir)
    model = shlex.quote(args.model_path)
    pf_flags = shlex.quote(candidate.prefill_flags)
    dc_flags = shlex.quote(candidate.decode_flags)
    run_tag = f"{runner}_{candidate.tag}"
    tag = shlex.quote(run_tag)

    common_header = f"""
set -euo pipefail
source {shlex.quote(str(lib))}
BL_RESULTS_DIR={result_dir}
BL_MODEL={model}
BL_PREFILL_FLAGS={pf_flags}
BL_DECODE_FLAGS={dc_flags}
trap 'bl_cleanup "$BL_CONTAINER" {p} {d} >/dev/null 2>&1 || true' EXIT

bl_start_container {p}
bl_start_container {d}
$BL_SSH {p} "docker exec $BL_CONTAINER mkdir -p {args.result_dir}" >/dev/null 2>&1 || true
"""

    if runner == "dynamo-sglang":
        body = f"""
PRIMARY_IP=$(bl_get_ip {p})
bl_launch_dynamo_prefill {p} "$PRIMARY_IP" "true"
bl_launch_dynamo_decode {d} "$PRIMARY_IP"
bl_wait_server {p} 9000 {int(args.ready_timeout)} "/health" "healthy"
sleep {int(args.warmup_sleep)}
bl_sanity_test {p} 9000 {int(args.sanity_retries)}
bl_run_bench {p} {tag} {int(args.concurrency)} 9000 {int(args.isl)} {int(args.osl)}
"""
    elif runner == "sglang-native":
        body = f"""
bl_launch_sglang_prefill {p}
bl_launch_sglang_decode {d}
bl_wait_server {p} 8000 {int(args.ready_timeout)}
bl_wait_server {d} 8000 {int(args.ready_timeout)}
PIP=$(bl_get_ip {p})
DIP=$(bl_get_ip {d})
bl_launch_sglang_router {p} "$PIP" "--decode" "$DIP"
sleep {int(args.warmup_sleep)}
bl_sanity_test {p} 30000 {int(args.sanity_retries)}
bl_run_bench {p} {tag} {int(args.concurrency)} 30000 {int(args.isl)} {int(args.osl)}
"""
    elif runner == "dynamo-vllm":
        vllm_kv_config = shlex.quote(args.vllm_kv_transfer_config)
        body = f"""
PRIMARY_IP=$(bl_get_ip {p})

# Launch etcd + nats + frontend on prefill node
$BL_SSH {p} "docker exec -d $BL_CONTAINER bash -c '
export GLOO_SOCKET_IFNAME=\\$(ip route | grep \"^default\" | awk \"{{print \\\\\\$5}}\" | head -1)
export NCCL_SOCKET_IFNAME=\\$GLOO_SOCKET_IFNAME
MY_IP=\\$(ip route get 1.1.1.1 | awk \"/src/ {{print \\\\\\$7}}\")
export ETCD_ENDPOINTS=http://\\${{MY_IP}}:2379 NATS_SERVER=nats://\\${{MY_IP}}:4222
rm -rf /tmp/default.etcd
etcd --listen-client-urls http://0.0.0.0:2379 --advertise-client-urls http://\\${{MY_IP}}:2379 > /tmp/etcd.log 2>&1 &
nats-server -p 4222 -js --client_advertise \\${{MY_IP}}:4222 > /tmp/nats.log 2>&1 &
sleep 3
python3 -m dynamo.frontend --http-port 9000 --router-mode round-robin --request-plane tcp > /tmp/frontend.log 2>&1 &
sleep 2
python3 -m dynamo.vllm \\
    --model-path {args.model_path} --host 0.0.0.0 --port 8000 \\
    --disaggregation-mode prefill \\
    --kv-transfer-config {vllm_kv_config} \\
    $BL_PREFILL_FLAGS \\
    > /tmp/prefill.log 2>&1
'" 2>/dev/null

# Launch decode on decode node
$BL_SSH {d} "docker exec -d $BL_CONTAINER bash -c '
export GLOO_SOCKET_IFNAME=\\$(ip route | grep \"^default\" | awk \"{{print \\\\\\$5}}\" | head -1)
export NCCL_SOCKET_IFNAME=\\$GLOO_SOCKET_IFNAME
export ETCD_ENDPOINTS=http://${{PRIMARY_IP}}:2379 NATS_SERVER=nats://${{PRIMARY_IP}}:4222
python3 -m dynamo.vllm \\
    --model-path {args.model_path} --host 0.0.0.0 --port 8000 \\
    --disaggregation-mode decode \\
    --kv-transfer-config {vllm_kv_config} \\
    $BL_DECODE_FLAGS \\
    > /tmp/decode.log 2>&1
'" 2>/dev/null

bl_wait_server {p} 9000 {int(args.ready_timeout)} "/health" "healthy"
sleep {int(args.warmup_sleep)}
bl_sanity_test {p} 9000 {int(args.sanity_retries)}
bl_run_bench {p} {tag} {int(args.concurrency)} 9000 {int(args.isl)} {int(args.osl)}
"""
    else:
        raise ValueError(f"Unsupported runner: {runner}")

    decode_stats_script = f"""
echo "{DECODE_STATS_BEGIN}"
$BL_SSH {d} "docker exec $BL_CONTAINER python3 -c '
import re, json, statistics
lines = open(\"/tmp/decode.log\").readlines()
r=[int(m.group(1)) for l in lines if \"Decode batch\" in l for m in [re.search(r\"#running-req:\\\\s*(\\\\d+)\",l)] if m]
x=[int(m.group(1)) for l in lines if \"Decode batch\" in l for m in [re.search(r\"#transfer-req:\\\\s*(\\\\d+)\",l)] if m]
n=len(r)
if n>5:
    skip=n//5; r2=r[skip:]; x2=x[skip:] if x else []
    d={{\"running_req_mean\":round(statistics.mean(r2),2),\"transfer_req_mean\":round(statistics.mean(x2),2) if x2 else None,\"decode_samples\":len(r2),\"running_req_p95\":round(sorted(r2)[int(len(r2)*0.95)],2) if r2 else None}}
else:
    d={{\"running_req_mean\":None,\"transfer_req_mean\":None,\"decode_samples\":0,\"running_req_p95\":None}}
print(json.dumps(d))
'" 2>/dev/null || echo '{{}}'
echo "{DECODE_STATS_END}"
"""

    footer = f"""
echo "{RESULT_BEGIN}"
$BL_SSH {p} "docker exec $BL_CONTAINER cat {args.result_dir}/{run_tag} 2>/dev/null || docker exec $BL_CONTAINER cat {args.result_dir}/{run_tag}.json" || true
echo "{RESULT_END}"
{decode_stats_script}
"""

    return common_header + body + footer, run_tag


def benchmark_one_candidate(
    args: argparse.Namespace,
    script_dir: Path,
    runner: str,
    candidate: Candidate,
    flops_per_token: float,
) -> CandidateResult:
    script, run_tag = build_benchmark_script(args, script_dir, runner, candidate)

    _diag_defaults: dict[str, Any] = dict(
        rho_est=None,
        capacity_margin=None,
        arrival_cv2_est=None,
        arrival_cv2_method=None,
        decode_running_req_mean=None,
        decode_transfer_req_mean=None,
        decode_sample_count=None,
    )

    proc = run_local_bash(script, check=False)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    raw = extract_result_json(combined)
    decode_stats = extract_decode_stats_json(combined)

    if proc.returncode != 0 and raw is None:
        return CandidateResult(
            runner=runner,
            run_tag=run_tag,
            candidate=candidate,
            success=False,
            error=f"benchmark command failed (rc={proc.returncode})",
            raw_result=None,
            total_tflops_est=None,
            interactivity_tok_per_s=None,
            total_token_throughput=None,
            output_throughput=None,
            median_tpot_ms=None,
            p99_tpot_ms=None,
            median_ttft_ms=None,
            p99_ttft_ms=None,
            **_diag_defaults,
        )
    if raw is None:
        return CandidateResult(
            runner=runner,
            run_tag=run_tag,
            candidate=candidate,
            success=False,
            error="result JSON not found in benchmark output",
            raw_result=None,
            total_tflops_est=None,
            interactivity_tok_per_s=None,
            total_token_throughput=None,
            output_throughput=None,
            median_tpot_ms=None,
            p99_tpot_ms=None,
            median_ttft_ms=None,
            p99_ttft_ms=None,
            **_diag_defaults,
        )

    try:
        total_token_tput = float(raw["total_token_throughput"])
        output_tput = float(raw["output_throughput"])
        median_tpot_ms = float(raw["median_tpot_ms"])
        p99_tpot_ms = float(raw.get("p99_tpot_ms", math.nan))
        median_ttft_ms = float(raw.get("median_ttft_ms", math.nan))
        p99_ttft_ms = float(raw.get("p99_ttft_ms", math.nan))
    except (KeyError, TypeError, ValueError) as exc:
        return CandidateResult(
            runner=runner,
            run_tag=run_tag,
            candidate=candidate,
            success=False,
            error=f"result parse error: {exc}",
            raw_result=raw,
            total_tflops_est=None,
            interactivity_tok_per_s=None,
            total_token_throughput=None,
            output_throughput=None,
            median_tpot_ms=None,
            p99_tpot_ms=None,
            median_ttft_ms=None,
            p99_ttft_ms=None,
            **_diag_defaults,
        )

    interactivity = 0.0
    if median_tpot_ms > 0:
        interactivity = 1000.0 / median_tpot_ms
    total_tflops = total_token_tput * flops_per_token / 1e12

    rho, margin, running_mean, transfer_mean, sample_count = estimate_capacity_diagnostics(
        args, candidate, raw, decode_stats,
    )
    ca2, ca2_method = estimate_arrival_cv2(raw)

    return CandidateResult(
        runner=runner,
        run_tag=run_tag,
        candidate=candidate,
        success=True,
        error=None,
        raw_result=raw,
        total_tflops_est=total_tflops,
        interactivity_tok_per_s=interactivity,
        total_token_throughput=total_token_tput,
        output_throughput=output_tput,
        median_tpot_ms=median_tpot_ms,
        p99_tpot_ms=p99_tpot_ms,
        median_ttft_ms=median_ttft_ms,
        p99_ttft_ms=p99_ttft_ms,
        rho_est=rho,
        capacity_margin=margin,
        arrival_cv2_est=ca2,
        arrival_cv2_method=ca2_method,
        decode_running_req_mean=running_mean,
        decode_transfer_req_mean=transfer_mean,
        decode_sample_count=sample_count,
    )


def dominates(a: CandidateResult, b: CandidateResult) -> bool:
    ax = a.total_tflops_est or -math.inf
    ay = a.interactivity_tok_per_s or -math.inf
    bx = b.total_tflops_est or -math.inf
    by = b.interactivity_tok_per_s or -math.inf
    return (ax >= bx and ay >= by) and (ax > bx or ay > by)


def pareto_front(results: list[CandidateResult]) -> list[CandidateResult]:
    ok = [r for r in results if r.success]
    front: list[CandidateResult] = []
    for r in ok:
        is_dominated = False
        for other in ok:
            if other is r:
                continue
            if dominates(other, r):
                is_dominated = True
                break
        if not is_dominated:
            front.append(r)
    front.sort(key=lambda x: (x.total_tflops_est or 0.0, x.interactivity_tok_per_s or 0.0))
    return front


def choose_recommended(front: list[CandidateResult]) -> dict[str, CandidateResult]:
    if not front:
        return {}
    by_tflops = max(front, key=lambda x: x.total_tflops_est or -math.inf)
    by_interactivity = max(front, key=lambda x: x.interactivity_tok_per_s or -math.inf)

    xs = [x.total_tflops_est or 0.0 for x in front]
    ys = [x.interactivity_tok_per_s or 0.0 for x in front]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    def norm(v: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 1.0
        return (v - lo) / (hi - lo)

    def score(r: CandidateResult) -> float:
        nx = norm(r.total_tflops_est or 0.0, xmin, xmax)
        ny = norm(r.interactivity_tok_per_s or 0.0, ymin, ymax)
        return 0.5 * nx + 0.5 * ny

    balanced = max(front, key=score)
    return {
        "balanced": balanced,
        "max_tflops": by_tflops,
        "max_interactivity": by_interactivity,
    }


def to_yaml_record(r: CandidateResult) -> dict[str, Any]:
    c = r.candidate
    return {
        "runner": r.runner,
        "tag": r.run_tag,
        "candidate_tag": c.tag,
        "stage": c.stage,
        "parent_tag": c.parent_tag,
        "knobs": {
            "prefill_max_running_requests": c.prefill_max_running_requests,
            "decode_cuda_graph_bs_range": f"{c.decode_cuda_graph_bs_range_start}-{c.decode_cuda_graph_bs_range_end}",
            "decode_max_running_requests": c.decode_max_running_requests,
            "decode_mem_fraction_static": c.decode_mem_fraction_static,
            "decode_stream_interval": c.decode_stream_interval,
            "prefill_chunked_prefill_size": c.prefill_chunked_prefill_size,
            "worker_split": c.worker_split,
        },
        "metrics": {
            "total_tflops_est": r.total_tflops_est,
            "interactivity_tok_per_s": r.interactivity_tok_per_s,
            "total_token_throughput": r.total_token_throughput,
            "output_throughput": r.output_throughput,
            "median_tpot_ms": r.median_tpot_ms,
            "p99_tpot_ms": r.p99_tpot_ms,
            "median_ttft_ms": r.median_ttft_ms,
            "p99_ttft_ms": r.p99_ttft_ms,
        },
        "diagnostics": {
            "rho_est": r.rho_est,
            "capacity_margin": r.capacity_margin,
            "arrival_cv2_est": r.arrival_cv2_est,
            "arrival_cv2_method": r.arrival_cv2_method,
            "decode_running_req_mean": r.decode_running_req_mean,
            "decode_transfer_req_mean": r.decode_transfer_req_mean,
            "decode_sample_count": r.decode_sample_count,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-tune Dynamo/SGLang and export Pareto fronts (two-stage search)."
    )
    parser.add_argument("--prefill-node", required=True, help="Prefill node hostname, e.g. chi2863")
    parser.add_argument("--decode-node", required=True, help="Decode node hostname, e.g. chi2870")
    parser.add_argument(
        "--runner",
        choices=["dynamo-sglang", "dynamo-vllm", "sglang-native", "both", "all"],
        default="both",
        help=(
            "Backend runner(s). "
            "'dynamo-sglang'=dynamo.frontend+dynamo.sglang, "
            "'dynamo-vllm'=dynamo.frontend+dynamo.vllm, "
            "'sglang-native'=sglang_router (no Dynamo). "
            "'both'=dynamo-sglang+dynamo-vllm, "
            "'all'=dynamo-sglang+dynamo-vllm+sglang-native."
        ),
    )

    parser.add_argument("--model", default="DeepSeek-R1-0528")
    parser.add_argument("--model-path", default="/models/DeepSeek-R1-0528")
    parser.add_argument("--models-yaml", default="")
    parser.add_argument("--prefill-tp", type=int, default=8)
    parser.add_argument("--decode-tp", type=int, default=8)
    parser.add_argument("--ep", action="store_true", default=True)
    parser.add_argument("--dp", action="store_true", default=True)
    parser.add_argument("--no-ep", dest="ep", action="store_false")
    parser.add_argument("--no-dp", dest="dp", action="store_false")
    parser.add_argument("--mtp", type=int, default=0)
    parser.add_argument("--ibdevices", default="ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7")

    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--isl", type=int, default=1024)
    parser.add_argument("--osl", type=int, default=256)
    parser.add_argument("--result-dir", default="/workspace/dynamo/docs/infx_bench_results")
    parser.add_argument("--tag-prefix", default="autotune_c128")

    parser.add_argument("--prefill-max-running-list", default="16,24,32,48")
    parser.add_argument("--decode-cg-start", type=int, default=1)
    parser.add_argument("--decode-cg-end-list", default="128,160,192,256")
    parser.add_argument("--decode-mem-list", default="0.82,0.85,0.88,0.90")
    parser.add_argument("--max-candidates", type=int, default=0, help="0 means no cap")
    parser.add_argument(
        "--disable-stage2",
        action="store_true",
        help="Disable stage-2 local search around stage-1 Pareto points.",
    )
    parser.add_argument(
        "--stage2-max-seeds",
        type=int,
        default=3,
        help="Max Pareto seeds per runner used for local stage-2 search.",
    )
    parser.add_argument(
        "--stage2-stream-interval-list",
        default="1,5,10,20",
        help="Stage-2 local search list for decode --stream-interval.",
    )
    parser.add_argument(
        "--stage2-chunked-prefill-mult-list",
        default="0.5,1.0,2.0",
        help="Stage-2 multipliers applied to seed chunked-prefill-size.",
    )
    parser.add_argument(
        "--stage2-worker-split-list",
        default="1:1,1:2,2:1",
        help="Stage-2 local worker split ratios (prefill:decode), e.g. 1:2.",
    )
    parser.add_argument(
        "--stage2-decode-cg-end-cap",
        type=int,
        default=512,
        help="Upper cap for stage-2 decode cuda-graph-bs range end.",
    )
    parser.add_argument(
        "--stage2-max-candidates",
        type=int,
        default=0,
        help="Optional cap for stage-2 candidates per runner (0 means no cap).",
    )

    parser.add_argument("--ready-timeout", type=int, default=900)
    parser.add_argument("--warmup-sleep", type=int, default=120)
    parser.add_argument("--sanity-retries", type=int, default=30)

    parser.add_argument(
        "--flops-per-token",
        type=float,
        default=-1.0,
        help="Used to estimate total TFLOPS from total_token_throughput.",
    )

    parser.add_argument(
        "--vllm-kv-transfer-config",
        default='{"kv_connector":"NixlConnector","kv_role":"kv_both"}',
        help="vLLM --kv-transfer-config JSON (for vllm runner).",
    )

    parser.add_argument("--output-yaml", default="")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    autotune_dir = Path(__file__).resolve().parent
    script_dir = autotune_dir.parent  # scripts/ (where benchmark_lib.sh and infx_config.py live)
    if not args.output_yaml:
        args.output_yaml = str(autotune_dir / "best.yaml")
    if not args.output_json:
        args.output_json = str(autotune_dir / "autotune_results.json")

    flops_per_token = args.flops_per_token
    if flops_per_token <= 0:
        flops_per_token = infer_default_flops_per_token(args.model)

    print("== Autotune setup ==")
    print(f"  model={args.model} model_path={args.model_path}")
    print(f"  nodes: prefill={args.prefill_node} decode={args.decode_node}")
    print(f"  runner={args.runner}")
    print(f"  workload: c={args.concurrency} isl={args.isl} osl={args.osl}")
    print(f"  flops_per_token={flops_per_token:.3e}")

    base = load_base_config_vars(args, script_dir)
    candidates = generate_candidates(args, base["BL_PREFILL_FLAGS"], base["BL_DECODE_FLAGS"])
    if not candidates:
        print("No candidates generated.", file=sys.stderr)
        return 2

    if args.runner == "both":
        runners = ["dynamo-sglang", "dynamo-vllm"]
    elif args.runner == "all":
        runners = ["dynamo-sglang", "dynamo-vllm", "sglang-native"]
    else:
        runners = [args.runner]
    print(f"== Stage1 generated {len(candidates)} candidates ==")
    all_results: list[CandidateResult] = []
    fronts_by_runner: dict[str, list[CandidateResult]] = {}
    rec_by_runner: dict[str, dict[str, CandidateResult]] = {}
    per_runner_results: dict[str, list[CandidateResult]] = {runner: [] for runner in runners}
    stage_counts_by_runner: dict[str, dict[str, int]] = {
        runner: {"stage1_candidates": len(candidates), "stage2_candidates": 0}
        for runner in runners
    }

    for runner in runners:
        print(f"\n== Runner: {runner} / Stage1 ==")
        stage1_results: list[CandidateResult] = []
        for c in candidates:
            print(
                f"[S1 {c.idx}/{len(candidates)}] {c.tag} "
                f"pmr={c.prefill_max_running_requests} "
                f"dcg={c.decode_cuda_graph_bs_range_start}-{c.decode_cuda_graph_bs_range_end} "
                f"dmax={c.decode_max_running_requests} dmem={c.decode_mem_fraction_static}"
            )
            r = benchmark_one_candidate(args, script_dir, runner, c, flops_per_token)
            stage1_results.append(r)
            all_results.append(r)
            if r.success:
                print(
                    f"  OK: total_tflops_est={r.total_tflops_est:.2f} "
                    f"interactivity={r.interactivity_tok_per_s:.2f} "
                    f"(median_tpot_ms={r.median_tpot_ms:.2f})"
                )
            else:
                print(f"  FAIL: {r.error}")

        runner_results = list(stage1_results)
        stage1_front = pareto_front(stage1_results)
        print(f"  Stage1 Pareto count ({runner}): {len(stage1_front)}")

        if not args.disable_stage2:
            seeds = pick_stage2_seeds(stage1_front, int(args.stage2_max_seeds))
            stage2_candidates = generate_stage2_candidates(
                args=args,
                seeds=seeds,
                start_idx=max(c.idx for c in candidates),
            )
            stage_counts_by_runner[runner]["stage2_candidates"] = len(stage2_candidates)
            if stage2_candidates:
                print(
                    f"\n== Runner: {runner} / Stage2 == "
                    f"(seeds={len(seeds)}, local_candidates={len(stage2_candidates)})"
                )
            for i, c2 in enumerate(stage2_candidates, start=1):
                print(
                    f"[S2 {i}/{len(stage2_candidates)}] {c2.tag} "
                    f"parent={c2.parent_tag} split={c2.worker_split} "
                    f"stream={c2.decode_stream_interval} "
                    f"chunked={c2.prefill_chunked_prefill_size}"
                )
                r2 = benchmark_one_candidate(args, script_dir, runner, c2, flops_per_token)
                runner_results.append(r2)
                all_results.append(r2)
                if r2.success:
                    print(
                        f"  OK: total_tflops_est={r2.total_tflops_est:.2f} "
                        f"interactivity={r2.interactivity_tok_per_s:.2f} "
                        f"(median_tpot_ms={r2.median_tpot_ms:.2f})"
                    )
                else:
                    print(f"  FAIL: {r2.error}")

        per_runner_results[runner] = runner_results
        final_front = pareto_front(runner_results)
        fronts_by_runner[runner] = final_front
        rec_by_runner[runner] = choose_recommended(final_front)
        print(f"  Final Pareto count ({runner}): {len(final_front)}")
        for fr in final_front:
            print(
                f"    - {fr.run_tag}: "
                f"tflops={fr.total_tflops_est:.2f}, intvty={fr.interactivity_tok_per_s:.2f} "
                f"[{fr.candidate.stage}]"
            )

    out_json = {
        "generated_at": dt.datetime.now().isoformat(),
        "model": args.model,
        "model_path": args.model_path,
        "nodes": {"prefill": args.prefill_node, "decode": args.decode_node},
        "workload": {"concurrency": args.concurrency, "isl": args.isl, "osl": args.osl},
        "flops_per_token": flops_per_token,
        "search_space": {
            "prefill_max_running_list": args.prefill_max_running_list,
            "decode_cg_start": args.decode_cg_start,
            "decode_cg_end_list": args.decode_cg_end_list,
            "decode_mem_list": args.decode_mem_list,
            "stage2_enabled": not args.disable_stage2,
            "stage2_max_seeds": args.stage2_max_seeds,
            "stage2_stream_interval_list": args.stage2_stream_interval_list,
            "stage2_chunked_prefill_mult_list": args.stage2_chunked_prefill_mult_list,
            "stage2_worker_split_list": args.stage2_worker_split_list,
            "stage2_decode_cg_end_cap": args.stage2_decode_cg_end_cap,
            "stage2_max_candidates": args.stage2_max_candidates,
        },
        "runner_mode": args.runner,
        "summary": {
            "total_candidates": len(candidates),
            "runner_count": len(runners),
            "total_runs": len(all_results),
            "success": sum(1 for r in all_results if r.success),
            "failed": sum(1 for r in all_results if not r.success),
            "stage_counts_by_runner": stage_counts_by_runner,
            "pareto_count_by_runner": {
                runner: len(front) for runner, front in fronts_by_runner.items()
            },
        },
        "results": [asdict(r) for r in all_results],
        "pareto_tags_by_runner": {
            runner: [r.run_tag for r in front] for runner, front in fronts_by_runner.items()
        },
    }

    out_yaml = {
        "metadata": {
            "generated_at": dt.datetime.now().isoformat(),
            "model": args.model,
            "model_path": args.model_path,
            "prefill_node": args.prefill_node,
            "decode_node": args.decode_node,
            "runner_mode": args.runner,
            "workload": {"concurrency": args.concurrency, "isl": args.isl, "osl": args.osl},
            "two_stage": {
                "enabled": not args.disable_stage2,
                "stage2_max_seeds": args.stage2_max_seeds,
                "stage2_stream_interval_list": args.stage2_stream_interval_list,
                "stage2_chunked_prefill_mult_list": args.stage2_chunked_prefill_mult_list,
                "stage2_worker_split_list": args.stage2_worker_split_list,
            },
            "objective_axes": {
                "x": "total_tflops_est",
                "y": "interactivity_tok_per_s",
            },
            "flops_per_token": flops_per_token,
            "note": "total_tflops_est is derived from total_token_throughput.",
        },
        "summary": {
            "stage_counts_by_runner": stage_counts_by_runner,
            "pareto_count_by_runner": {
                runner: len(front) for runner, front in fronts_by_runner.items()
            },
        },
        "pareto_fronts": {
            runner: [to_yaml_record(r) for r in front]
            for runner, front in fronts_by_runner.items()
        },
        "recommended_profiles": {
            runner: {k: to_yaml_record(v) for k, v in rec.items()}
            for runner, rec in rec_by_runner.items()
        },
    }

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_yaml).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    Path(args.output_yaml).write_text(yaml.safe_dump(out_yaml, sort_keys=False), encoding="utf-8")

    print("== Done ==")
    print(f"  results json: {args.output_json}")
    print(f"  best yaml:    {args.output_yaml}")
    for runner, front in fronts_by_runner.items():
        print(f"  Pareto front ({runner}):")
        for r in front:
            print(f"    - {r.run_tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

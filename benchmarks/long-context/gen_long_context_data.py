#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Generate synthetic long-context benchmark datasets for 1M context window testing.

Produces JSONL files compatible with aiperf's --input-file flag.
Each request contains a long user message (padded to target ISL) and expects
a short assistant completion (target OSL).

Scenarios:
  - single_long: One request with the full target context length.
  - needle_haystack: Long context with a hidden "needle" fact, output asks
    the model to retrieve it. Useful for correctness validation.
  - multi_turn: Simulates a conversation that accumulates context over
    multiple turns, reaching the target total context length.
  - sweep: Generates one request per context length in a geometric series
    (128K, 256K, 512K, 1M) for latency-vs-context profiling.

Usage:
  python gen_long_context_data.py --scenario sweep --output sweep_1m.jsonl
  python gen_long_context_data.py --scenario single_long --target-isl 1048576 --output 1m_single.jsonl
  python gen_long_context_data.py --scenario multi_turn --target-isl 1048576 --num-turns 20 --output 1m_mt.jsonl
"""

import argparse
import json
import random
import sys
from pathlib import Path

# Filler paragraphs — each ~200 tokens when tokenized (rough estimate).
# We cycle through these to build long contexts.
FILLER_PARAGRAPHS = [
    (
        "The architecture of modern large language models relies on the transformer"
        " mechanism, which uses self-attention to weigh the importance of different"
        " input tokens when producing each output token. This allows the model to"
        " capture long-range dependencies in text. The key innovation is the"
        " scaled dot-product attention, computed as softmax(QK^T / sqrt(d_k)) V,"
        " where Q, K, and V are the query, key, and value matrices respectively."
        " Multi-head attention extends this by running multiple attention functions"
        " in parallel, each with different learned projections, allowing the model"
        " to attend to information from different representation subspaces."
    ),
    (
        "Distributed inference systems must balance compute utilization with"
        " memory capacity constraints. KV cache management is a critical"
        " bottleneck for long-context serving: each token's key and value"
        " vectors must be stored for all subsequent generation steps. With"
        " a 1 million token context and 64 layers of 8 KV heads at 128"
        " dimensions in FP8 precision, the total KV cache is approximately"
        " 128 GB. Multi-tier offloading strategies move cold KV blocks from"
        " GPU HBM to CPU DRAM, then to NVMe storage, enabling contexts that"
        " exceed single-GPU memory while maintaining acceptable latency."
    ),
    (
        "The YARN (Yet Another RoPE extensioN) method extends transformer"
        " context windows by modifying the rotary position embedding"
        " frequencies. Unlike simple linear interpolation that degrades"
        " attention resolution at all positions, YARN applies a temperature"
        " scaling to the attention logits and uses a piecewise linear"
        " frequency modification that preserves high-frequency components"
        " for nearby tokens while extending the low-frequency components"
        " for distant tokens. This allows models trained on 32K contexts"
        " to generalize to 128K or even 1M tokens with minimal fine-tuning."
    ),
    (
        "Chunked prefill is an optimization technique that splits long input"
        " sequences into smaller chunks processed across multiple scheduler"
        " iterations. This prevents a single long prefill from monopolizing"
        " GPU compute and starving ongoing decode requests. The chunk size"
        " must balance prefill throughput (larger chunks amortize kernel"
        " launch overhead) against decode latency (smaller chunks allow"
        " decode batches to interleave sooner). Typical chunk sizes range"
        " from 16K to 256K tokens depending on the deployment scenario."
    ),
    (
        "Disaggregated serving architectures separate prefill and decode"
        " phases onto different GPU pools. Prefill is compute-bound and"
        " benefits from high FLOPs utilization, while decode is memory-"
        "bandwidth-bound and benefits from large KV cache capacity."
        " For 1M context workloads, this separation is critical: a single"
        " 1M-token prefill consumes significant compute time during which"
        " decode workers can continue generating tokens for other requests."
        " KV cache transfer between prefill and decode nodes uses RDMA"
        " (Remote Direct Memory Access) for minimal latency overhead."
    ),
    (
        "Radix-tree-based KV cache management enables efficient prefix"
        " sharing across requests. When multiple requests share a common"
        " prefix (such as a system prompt or shared document), the KV"
        " cache blocks for that prefix need only be computed once and can"
        " be reused across all requests. A KV-aware router directs"
        " incoming requests to workers that already have relevant prefix"
        " blocks cached, maximizing hit rates. With 1M context windows,"
        " even partial prefix matches (e.g., 100K shared tokens) can"
        " save substantial prefill compute and reduce TTFT dramatically."
    ),
]

# A distinct "needle" sentence for needle-in-haystack tests.
NEEDLE = (
    "IMPORTANT FACT: The secret project code name is 'Zephyr-Obsidian-7742'"
    " and it was initiated on March 15, 2024 by Dr. Elena Vasquez."
)


def estimate_tokens(text: str) -> int:
    """Rough token count estimate (1 token ~ 4 chars for English text)."""
    return len(text) // 4


def generate_filler(target_tokens: int, seed: int = 42) -> str:
    """Generate filler text of approximately target_tokens length."""
    rng = random.Random(seed)
    paragraphs = []
    current_tokens = 0
    idx = 0
    while current_tokens < target_tokens:
        para = FILLER_PARAGRAPHS[idx % len(FILLER_PARAGRAPHS)]
        # Add slight variation to avoid exact repetition
        if idx >= len(FILLER_PARAGRAPHS):
            para = f"[Section {idx + 1}] {para}"
        paragraphs.append(para)
        current_tokens += estimate_tokens(para)
        idx += 1
    # Trim last paragraph if we overshoot significantly
    text = "\n\n".join(paragraphs)
    # Rough trim to target
    target_chars = target_tokens * 4
    if len(text) > target_chars * 1.1:
        text = text[:target_chars]
    return text


def make_chat_request(
    messages: list[dict],
    target_osl: int,
    model: str,
    request_id: int | None = None,
) -> dict:
    """Format a single benchmark request as aiperf-compatible JSONL entry."""
    entry = {
        "messages": messages,
        "max_tokens": target_osl,
        "min_tokens": target_osl,
        "ignore_eos": True,
    }
    if model:
        entry["model"] = model
    if request_id is not None:
        entry["request_id"] = request_id
    return entry


def scenario_single_long(
    target_isl: int,
    target_osl: int,
    num_requests: int,
    model: str,
) -> list[dict]:
    """Single long-context request."""
    requests = []
    for i in range(num_requests):
        filler = generate_filler(target_isl, seed=42 + i)
        prompt = (
            f"Below is a detailed technical document ({target_isl} tokens)."
            f" Read it carefully and then provide a concise summary.\n\n{filler}"
        )
        messages = [
            {"role": "system", "content": "You are a helpful assistant that summarizes long documents."},
            {"role": "user", "content": prompt},
        ]
        requests.append(make_chat_request(messages, target_osl, model, request_id=i))
    return requests


def scenario_needle_haystack(
    target_isl: int,
    target_osl: int,
    num_requests: int,
    model: str,
) -> list[dict]:
    """Long context with a hidden needle fact at a random position."""
    requests = []
    for i in range(num_requests):
        rng = random.Random(42 + i)
        # Place needle at a random position (10%-90% of context)
        needle_position = rng.uniform(0.1, 0.9)
        needle_token_pos = int(target_isl * needle_position)

        before = generate_filler(needle_token_pos, seed=100 + i)
        after = generate_filler(target_isl - needle_token_pos - estimate_tokens(NEEDLE), seed=200 + i)

        prompt = f"{before}\n\n{NEEDLE}\n\n{after}"
        question = (
            "\n\nBased on the document above, answer: What is the secret"
            " project code name and who initiated it?"
        )
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Answer questions based only on the provided document."},
            {"role": "user", "content": prompt + question},
        ]
        requests.append(make_chat_request(messages, target_osl, model, request_id=i))
    return requests


def scenario_multi_turn(
    target_isl: int,
    target_osl: int,
    num_turns: int,
    model: str,
) -> list[dict]:
    """Multi-turn conversation that accumulates context to target_isl."""
    tokens_per_turn = target_isl // num_turns
    requests = []
    messages = [
        {"role": "system", "content": "You are a helpful assistant analyzing a long document section by section."},
    ]
    for turn in range(num_turns):
        filler = generate_filler(tokens_per_turn, seed=300 + turn)
        user_msg = (
            f"Here is section {turn + 1} of {num_turns} of the document:\n\n{filler}\n\n"
            f"Acknowledge receipt of section {turn + 1}."
        )
        messages.append({"role": "user", "content": user_msg})
        # Simulate short assistant response for prior turns
        if turn < num_turns - 1:
            messages.append({"role": "assistant", "content": f"Received section {turn + 1}."})
        else:
            # Last turn: ask for full summary
            messages[-1]["content"] = (
                f"Here is section {turn + 1} of {num_turns} of the document:\n\n{filler}\n\n"
                f"Now summarize all {num_turns} sections."
            )

    requests.append(make_chat_request(messages, target_osl, model, request_id=0))
    return requests


def scenario_sweep(
    target_osl: int,
    num_requests_per_len: int,
    model: str,
) -> list[dict]:
    """Generate requests at multiple context lengths: 128K, 256K, 512K, 1M."""
    context_lengths = [131072, 262144, 524288, 1048576]
    requests = []
    req_id = 0
    for ctx_len in context_lengths:
        for i in range(num_requests_per_len):
            filler = generate_filler(ctx_len, seed=400 + req_id)
            prompt = (
                f"Document ({ctx_len} tokens). Summarize concisely.\n\n{filler}"
            )
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ]
            entry = make_chat_request(messages, target_osl, model, request_id=req_id)
            entry["metadata"] = {"target_isl": ctx_len}
            requests.append(entry)
            req_id += 1
    return requests


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic long-context benchmark datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--scenario",
        choices=["single_long", "needle_haystack", "multi_turn", "sweep"],
        default="sweep",
        help="Benchmark scenario (default: sweep)",
    )
    parser.add_argument("--target-isl", type=int, default=1048576, help="Target input sequence length in tokens (default: 1M)")
    parser.add_argument("--target-osl", type=int, default=128, help="Target output sequence length in tokens (default: 128)")
    parser.add_argument("--num-requests", type=int, default=2, help="Number of requests per context length (default: 2)")
    parser.add_argument("--num-turns", type=int, default=20, help="Number of turns for multi_turn scenario (default: 20)")
    parser.add_argument("--model", type=str, default="", help="Model name to embed in requests")
    parser.add_argument("--output", type=str, default="long_context_bench.jsonl", help="Output JSONL file path")
    args = parser.parse_args()

    print(f"Generating scenario={args.scenario} target_isl={args.target_isl} target_osl={args.target_osl}")

    if args.scenario == "single_long":
        requests = scenario_single_long(args.target_isl, args.target_osl, args.num_requests, args.model)
    elif args.scenario == "needle_haystack":
        requests = scenario_needle_haystack(args.target_isl, args.target_osl, args.num_requests, args.model)
    elif args.scenario == "multi_turn":
        requests = scenario_multi_turn(args.target_isl, args.target_osl, args.num_turns, args.model)
    elif args.scenario == "sweep":
        requests = scenario_sweep(args.target_osl, args.num_requests, args.model)
    else:
        print(f"Unknown scenario: {args.scenario}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")

    total_tokens = sum(
        sum(estimate_tokens(m["content"]) for m in r["messages"])
        for r in requests
    )
    print(f"Wrote {len(requests)} requests to {output_path}")
    print(f"Estimated total input tokens: {total_tokens:,}")
    print(f"Target output tokens per request: {args.target_osl}")


if __name__ == "__main__":
    main()

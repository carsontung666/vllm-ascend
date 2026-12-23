#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Report the prefetch-depth comparison from archived artifacts.

Prints, per depth, the cold and warm round aggregates, the peak device HBM
sampled during the run, and the pool resource counters, then the depth-1 minus
depth-2 deltas. The verdict flags a material regression (more than 5 percent
warm-round throughput loss at the default depth of 1) rather than asserting a
fixed threshold on absolute numbers.
"""

import json
import statistics
import sys
from pathlib import Path

REGRESSION_LIMIT = 0.05


def aggregate(record: dict, label: str) -> dict:
    rounds = [r for r in record.get("rounds", []) if r["label"] == label]
    if not rounds:
        return {}
    return {
        "rounds": len(rounds),
        "throughput_tokens_per_s": round(statistics.fmean(r["throughput_tokens_per_s"] for r in rounds), 2),
        "mean_latency_s": round(statistics.fmean(r["mean_latency_s"] for r in rounds), 4),
        "elapsed_s": round(statistics.fmean(r["elapsed_s"] for r in rounds), 4),
        "external_hits": round(
            statistics.fmean(
                r["vllm_after"]["vllm:external_prefix_cache_hits_total"]
                - r["vllm_before"]["vllm:external_prefix_cache_hits_total"]
                for r in rounds
            ),
            1,
        ),
        "local_prefix_hits_total": max(r["vllm_after"]["vllm:prefix_cache_hits_total"] for r in rounds),
    }


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: judge_prefetch_ab.py <run-dir>")
        return 2
    run_dir = Path(sys.argv[1])
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    depths = result.get("depths", {})
    if not depths:
        print("NO_DATA: no depth records")
        return 1

    print(f"case: {result.get('case')}  model: {result.get('model')}")
    print(f"run : {run_dir}")
    print(
        f"shape: {result.get('requests_per_round')} requests/round, "
        f"{result.get('attempts')} attempts, max_tokens={result.get('max_tokens')}"
    )
    summary = {}
    for depth, record in sorted(depths.items(), key=lambda item: int(item[0])):
        cold = aggregate(record, "cold")
        warm = aggregate(record, "warm")
        end = record.get("master_at_end", {})
        summary[int(depth)] = {"cold": cold, "warm": warm, "end": end, "record": record}
        print("-" * 78)
        print(f"layerwise_prefetch_layers = {depth}")
        print(f"  cold rounds : {cold}")
        print(f"  warm rounds : {warm}")
        print(f"  hbm idle/peak MB: {record.get('hbm_idle_mb')} / {record.get('hbm_peak_mb')}"
              f"  (samples={record.get('hbm_samples')})")
        print(
            "  pool at end : "
            f"key_count={end.get('master_key_count')} "
            f"allocated_bytes={end.get('master_allocated_bytes')} "
            f"soft_pin={end.get('master_soft_pin_key_count')} "
            f"evicted={end.get('master_evicted_key_count')} "
            f"put_items={end.get('master_batch_put_end_items_total')} "
            f"pool_reads={end.get('mem_cache_hit_nums_')}"
        )

    print("-" * 78)
    if 1 in summary and 2 in summary:
        one, two = summary[1], summary[2]
        warm_one = one["warm"].get("throughput_tokens_per_s", 0)
        warm_two = two["warm"].get("throughput_tokens_per_s", 0)
        hbm_one = one["record"].get("hbm_peak_mb", 0)
        hbm_two = two["record"].get("hbm_peak_mb", 0)
        bytes_one = one["end"].get("master_allocated_bytes", 0)
        bytes_two = two["end"].get("master_allocated_bytes", 0)
        rel = (warm_two - warm_one) / warm_two if warm_two else 0.0
        print(f"warm throughput  depth1={warm_one}  depth2={warm_two}  depth1 relative change={-rel:+.1%}")
        print(f"peak HBM (MB)    depth1={hbm_one}  depth2={hbm_two}  delta={hbm_one - hbm_two:+d}")
        print(f"pool bytes held  depth1={bytes_one}  depth2={bytes_two}  delta={bytes_one - bytes_two:+.0f}")
        verdict = "PASS" if rel <= REGRESSION_LIMIT else "REGRESSION"
        print(f"OVERALL: {verdict} (limit: default depth 1 must stay within {REGRESSION_LIMIT:.0%} of pinned 2)")
        return 0 if verdict == "PASS" else 1
    print("OVERALL: NO_DATA (need both depth 1 and depth 2)")
    return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the KV-role verdicts from archived artifacts."""

import json
import sys
from pathlib import Path


def hook_totals(leg: dict) -> dict:
    totals: dict[str, int] = {}
    for trace in leg.get("traces", []):
        for name, entry in trace.get("calls", {}).items():
            totals[name] = totals.get(name, 0) + entry.get("count", 0)
    return totals


def texts(entries) -> list:
    return [entry["text"] for entry in entries]


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: judge_roles.py <run-dir>")
        return 2
    run_dir = Path(sys.argv[1])
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    baseline = texts(result.get("baseline", []))
    legs = result.get("legs", {})
    rows = []

    def check(name, verdict, detail):
        rows.append((name, verdict, detail))

    for name, leg_record in sorted(legs.items()):
        if leg_record.get("error"):
            rows.append((f"{name}-leg", "BLOCKED", leg_record["error"][:200]))

    producer = legs.get("producer", {})
    if producer.get("error"):
        producer = {}
    if not producer:
        check("producer-store", "NO_DATA", "leg missing")
    else:
        before = producer.get("master_before", {}).get("master_key_count", -1)
        after = producer.get("master_after", {}).get("master_key_count", -1)
        hooks = hook_totals(producer)
        saves = hooks.get("LayerwiseKVPoolWorker.save_kv_layer", 0)
        ok = before == 0 and after > 0 and saves > 0
        check(
            "producer-store",
            "PASS" if ok else "FAIL",
            f"master_key_count {before}->{after} save_kv_layer={saves}",
        )
        check(
            "producer-output",
            "PASS" if texts(producer.get("responses", [])) == baseline else "FAIL",
            "greedy text matches the uncached baseline",
        )

    consumer = legs.get("consumer", {})
    if consumer.get("error"):
        consumer = {}
    if not consumer:
        check("consumer-load", "NO_DATA", "leg missing")
    else:
        hits = consumer.get("vllm_after", {}).get("vllm:external_prefix_cache_hits_total", 0) - consumer.get(
            "vllm_before", {}
        ).get("vllm:external_prefix_cache_hits_total", 0)
        local = consumer.get("vllm_after", {}).get("vllm:prefix_cache_hits_total", 0)
        hooks = hook_totals(consumer)
        loads = hooks.get("LayerwiseKVPoolWorker.wait_for_layer_load", 0)
        before = consumer.get("master_before", {}).get("master_key_count", -1)
        after = consumer.get("master_after", {}).get("master_key_count", -1)
        ok = hits > 0 and local == 0 and loads > 0
        check(
            "consumer-load",
            "PASS" if ok else "FAIL",
            f"external_hits=+{hits} local_hits={local} wait_for_layer_load={loads}",
        )
        check(
            "consumer-load-only",
            "PASS" if before == after else "FAIL",
            f"master_key_count stays {before}->{after} without save_decode_cache",
        )
        check(
            "consumer-output",
            "PASS" if texts(consumer.get("responses", [])) == baseline else "FAIL",
            "greedy text matches the uncached baseline",
        )

    writeback = legs.get("consumer_writeback", {})
    if writeback.get("error"):
        writeback = {}
    if not writeback:
        check("consumer-writeback", "NO_DATA", "leg missing")
    else:
        hooks = hook_totals(writeback)
        saves = hooks.get("LayerwiseKVPoolWorker.save_kv_layer", 0)
        before = writeback.get("master_before", {}).get("master_key_count", -1)
        after = writeback.get("master_after", {}).get("master_key_count", -1)
        puts_before = writeback.get("master_before", {}).get("master_batch_put_end_items_total", -1)
        puts_after = writeback.get("master_after", {}).get("master_batch_put_end_items_total", -1)
        ok = saves > 0 and (after > before or puts_after > puts_before)
        check(
            "consumer-writeback",
            "PASS" if ok else "FAIL",
            f"save_kv_layer={saves} master_key_count {before}->{after} put_items {puts_before}->{puts_after}",
        )
        check(
            "consumer-writeback-output",
            "PASS" if texts(writeback.get("responses", [])) == baseline else "FAIL",
            "greedy text matches the uncached baseline",
        )

    width = max((len(name) for name, _, _ in rows), default=10)
    print(f"case: {result.get('case')}  model: {result.get('model')}  backend: {result.get('backend')}")
    print(f"run : {run_dir}")
    print("-" * (width + 60))
    for name, verdict, detail in rows:
        print(f"{name:<{width}}  {verdict:<8} {detail}")
    print("-" * (width + 60))
    failed = [name for name, verdict, _ in rows if verdict == "FAIL"]
    blocked = [name for name, verdict, _ in rows if verdict in ("BLOCKED", "NO_DATA")]
    if failed:
        print(f"OVERALL: FAIL ({', '.join(failed)})")
    elif blocked:
        print(f"OVERALL: PARTIAL (blocked: {', '.join(blocked)})")
    else:
        print("OVERALL: PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the PASS/FAIL verdicts for case A-GQA-01 from archived artifacts.

Every check prints the values it compared, so a reviewer can re-derive the
verdict from ``result.json`` alone. Missing data is reported as NO_DATA, never
as a pass.
"""

import json
import sys
from pathlib import Path

EXPECTED_LAYERS = 28  # Qwen3-0.6B num_hidden_layers
WRAPPER_FILE = "kv_transfer_utils.py"
WRAPPED_FUNC = "unified_attention_with_output"
# attention_v1's metadata class; its presence identifies the attention backend
# whose hooks actually fired.
EXPECTED_ATTN_METADATA = "AscendMetadata"

CONNECTOR_LOAD = "AscendStoreConnector.wait_for_layer_load"
CONNECTOR_SAVE = "AscendStoreConnector.save_kv_layer"
WORKER_LOAD = "LayerwiseKVPoolWorker.wait_for_layer_load"
WORKER_SAVE = "LayerwiseKVPoolWorker.save_kv_layer"


def hook_totals(leg: dict) -> dict:
    totals: dict[str, dict] = {}
    for trace in leg.get("traces", []):
        for key, entry in trace.get("calls", {}).items():
            slot = totals.setdefault(key, {"count": 0, "layers": set()})
            slot["count"] += entry.get("count", 0)
            slot["layers"].update(entry.get("layers", {}).keys())
    return totals


def wrapper_evidence(leg: dict, key: str) -> dict:
    for trace in leg.get("traces", []):
        found = trace.get("wrapper_evidence", {}).get(key)
        if found:
            return found
    return {}


def master_values(snapshot: dict) -> dict:
    values: dict[str, float] = {}
    for line in snapshot.get("body", "").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            values[parts[0]] = float(parts[-1])
        except ValueError:
            continue
    return values


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: judge_gqa.py <run-dir>")
        return 2
    run_dir = Path(sys.argv[1])
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    layerwise = result.get("layerwise", {})
    control = result.get("control", {})
    baseline = result.get("baseline", {})
    lw = hook_totals(layerwise)
    ctl = hook_totals(control)
    results: list = []

    def check(name, verdict, detail):
        results.append((name, verdict, detail))

    # The interface vLLM core calls, for this GQA model.
    for key, label in ((CONNECTOR_LOAD, "connector-load"), (CONNECTOR_SAVE, "connector-save")):
        entry = lw.get(key)
        if entry is None:
            check(f"J-{label}-fired", "NO_DATA", f"{key} absent from every trace file")
        else:
            check(f"J-{label}-fired", "PASS" if entry["count"] > 0 else "FAIL", f"calls={entry['count']}")

    # The layerwise machinery behind that interface.
    for key, label in ((WORKER_LOAD, "worker-load"), (WORKER_SAVE, "worker-save")):
        entry = lw.get(key)
        if entry is None:
            check(f"J-{label}-fired", "NO_DATA", f"{key} absent from every trace file")
        else:
            check(f"J-{label}-fired", "PASS" if entry["count"] > 0 else "FAIL", f"calls={entry['count']}")

    # Every attention layer, not just the first one.
    entry = lw.get(CONNECTOR_SAVE)
    if entry is None:
        check("J-layer-coverage", "NO_DATA", "no save hook trace")
    else:
        count = len(entry["layers"])
        check(
            "J-layer-coverage",
            "PASS" if count == EXPECTED_LAYERS else "FAIL",
            f"distinct layer_name={count} expected={EXPECTED_LAYERS}",
        )

    # The caller is vLLM core's maybe_transfer_kv_layer wrapper around
    # unified_attention_with_output, and the live metadata identifies the
    # attention backend. The wrapped function is not on the stack when the load
    # hook runs, so the wrapper's own ``func`` local is the evidence.
    for key, label in ((CONNECTOR_LOAD, "connector-load"), (CONNECTOR_SAVE, "connector-save")):
        found = wrapper_evidence(layerwise, key)
        if not found:
            check(f"J-{label}-wrapper", "NO_DATA", "no wrapper frame recorded")
            continue
        in_wrapper = str(found.get("wrapper_file", "")).endswith(WRAPPER_FILE)
        wraps = found.get("wraps_name")
        attn = found.get("attn_metadata_class")
        ok = in_wrapper and wraps == WRAPPED_FUNC and attn == EXPECTED_ATTN_METADATA
        check(
            f"J-{label}-wrapper",
            "PASS" if ok else "FAIL",
            f"file={Path(str(found.get('wrapper_file'))).name}:{found.get('wrapper_line')} "
            f"wraps={wraps} attn_metadata={attn} layer={found.get('layer_name')}",
        )

    # The pool, not the local prefix cache, served the repeat.
    m1 = layerwise.get("metrics_after_r1", {})
    m2 = layerwise.get("metrics_after_r2", {})
    if not m1 or not m2:
        check("J-external-hit", "NO_DATA", "metric snapshots missing")
    else:
        hits_delta = m2.get("vllm:external_prefix_cache_hits_total", 0) - m1.get(
            "vllm:external_prefix_cache_hits_total", 0
        )
        local_hits = m2.get("vllm:prefix_cache_hits_total", 0)
        check(
            "J-external-hit",
            "PASS" if hits_delta > 0 and local_hits == 0 else "FAIL",
            f"delta_external_hits={hits_delta} local_prefix_hits_total={local_hits}",
        )

    # Store, read and dedup, read from the pool master by metric name.
    m_before = master_values(layerwise.get("master_before", {}))
    m_r1 = master_values(layerwise.get("master_after_r1", {}))
    m_r2 = master_values(layerwise.get("master_after_r2", {}))
    if not m_before or not m_r1 or not m_r2:
        for name in ("J-store", "J-pool-read", "J-dedup"):
            check(name, "NO_DATA", "master metrics endpoint served nothing")
    else:
        keys_before = m_before.get("master_key_count", -1)
        keys_r1 = m_r1.get("master_key_count", -1)
        bytes_r1 = m_r1.get("master_allocated_bytes", -1)
        check(
            "J-store",
            "PASS" if keys_before == 0 and keys_r1 > 0 and bytes_r1 > 0 else "FAIL",
            f"master_key_count {keys_before}->{keys_r1} master_allocated_bytes->{bytes_r1}",
        )
        read_delta = m_r2.get("mem_cache_hit_nums_", 0) - m_r1.get("mem_cache_hit_nums_", 0)
        read_bytes = m_r2.get("mem_cache_hit_bytes_total", 0) - m_r1.get("mem_cache_hit_bytes_total", 0)
        check(
            "J-pool-read",
            "PASS" if read_delta > 0 and read_bytes > 0 else "FAIL",
            f"delta mem_cache_hit_nums_={read_delta} bytes={read_bytes}",
        )
        keys_r2 = m_r2.get("master_key_count", -1)
        puts_r1 = m_r1.get("master_batch_put_end_items_total", -1)
        puts_r2 = m_r2.get("master_batch_put_end_items_total", -1)
        check(
            "J-dedup",
            "PASS" if keys_r1 == keys_r2 and puts_r1 == puts_r2 else "FAIL",
            f"master_key_count {keys_r1}->{keys_r2} put_items {puts_r1}->{puts_r2}",
        )

    # Negative control. vLLM core calls the connector hook for any
    # configuration, so the discriminating signal is the layerwise worker: it
    # must do nothing at all when use_layerwise is false.
    if not control.get("traces"):
        check("J-control", "NO_DATA", "control leg produced no trace files")
    else:
        ctl_worker = sum(ctl.get(key, {"count": 0})["count"] for key in (WORKER_LOAD, WORKER_SAVE))
        ctl_connector = sum(ctl.get(key, {"count": 0})["count"] for key in (CONNECTOR_LOAD, CONNECTOR_SAVE))
        patched = any(trace.get("patched_modules") for trace in control.get("traces", []))
        check(
            "J-control",
            "PASS" if ctl_worker == 0 and patched else "FAIL",
            f"layerwise worker calls={ctl_worker} (connector-level calls={ctl_connector}, "
            f"instrumentation present={patched})",
        )

    # Greedy output must match the uncached reference.
    expected = baseline.get("text")
    first = layerwise.get("request_1", {}).get("text")
    second = layerwise.get("request_2", {}).get("text")
    if expected is None or first is None:
        check("J-output-equality", "NO_DATA", "missing completion text")
    else:
        check(
            "J-output-equality",
            "PASS" if first == expected and second == expected else "FAIL",
            f"r1==baseline:{first == expected} r2==baseline:{second == expected}",
        )

    width = max(len(name) for name, _, _ in results)
    print(f"case: {result.get('case')}  model: {result.get('model')}")
    print(f"run : {run_dir}")
    print("-" * (width + 60))
    for name, verdict, detail in results:
        print(f"{name:<{width}}  {verdict:<8} {detail}")
    print("-" * (width + 60))
    failed = [name for name, verdict, _ in results if verdict not in ("PASS", "REVIEW")]
    print("OVERALL:", "PASS" if not failed else f"FAIL ({', '.join(failed)})")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

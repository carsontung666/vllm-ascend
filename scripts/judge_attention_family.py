#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the attention-family verdict from archived artifacts.

Criteria for the layerwise leg, all recomputed from ``result.json``:
  hooks   - the per-layer worker hooks both fired
  store   - master_key_count went from 0 to >0
  fetch   - external prefix cache hits went up on the warm round and the local
            prefix cache contributed nothing
  output  - the warm round reproduces the cold round's text. Skipped when the
            run used --load-format dummy, because random weights make the text
            meaningless; result.json records which applied in
            ``output_equality_checked``.

The nonlayerwise leg is the same-code control. It has to store and hit too,
otherwise it cannot clear the environment for the layerwise leg.
"""

import json
import sys
from pathlib import Path

HITS = "vllm:external_prefix_cache_hits_total"
LOCAL = "vllm:prefix_cache_hits_total"


def hook_totals(leg: dict) -> dict:
    totals: dict[str, int] = {}
    for trace in leg.get("traces", []):
        for name, entry in trace.get("calls", {}).items():
            totals[name] = totals.get(name, 0) + entry.get("count", 0)
    return totals


def warm_hits(leg: dict) -> float:
    return leg.get("vllm_after_warm", {}).get(HITS, 0) - leg.get("vllm_after_cold", {}).get(HITS, 0)


def settled_keys(leg: dict) -> tuple[float, float, int]:
    settled = leg.get("master_after_settle") or leg.get("master_after_cold", {})
    keys = settled.get("master_key_count", -1)
    allocated = settled.get("master_allocated_bytes", 0)
    before = leg.get("master_before", {}).get("master_key_count", -1)
    per_key = int(allocated / keys) if keys else 0
    return before, keys, per_key


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: judge_attention_family.py <run-dir>")
        return 2
    run_dir = Path(sys.argv[1])
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    check_output = bool(result.get("output_equality_checked"))
    rows = []

    for name, leg in sorted(result.get("legs", {}).items()):
        is_control = not leg.get("use_layerwise", True)
        if leg.get("error"):
            rows.append((name, "CONTROL-FAIL" if is_control else "BLOCKED", leg["error"][:200]))
            continue
        before, keys, per_key = settled_keys(leg)
        hits = warm_hits(leg)
        local = leg.get("vllm_after_warm", {}).get(LOCAL, 0)
        hooks = hook_totals(leg)
        loads = hooks.get("LayerwiseKVPoolWorker.wait_for_layer_load", 0)
        saves = hooks.get("LayerwiseKVPoolWorker.save_kv_layer", 0)
        cold_text = [entry["text"] for entry in leg.get("cold", [])]
        warm_text = [entry["text"] for entry in leg.get("warm", [])]

        if is_control:
            verdict = "CONTROL-OK"
            if keys is None or keys <= 0:
                verdict = "CONTROL-EMPTY"
            elif not hits:
                verdict = "CONTROL-NO-HIT"
            rows.append(
                (
                    name,
                    verdict,
                    f"use_layerwise=false; keys={keys} bytes_per_key={per_key} "
                    f"warm external hits=+{hits} local={local}",
                )
            )
            continue

        reasons = []
        if not (loads > 0 and saves > 0):
            reasons.append(f"hooks worker load={loads} save={saves}")
        if not (before == 0 and keys > 0):
            reasons.append(f"store master_key_count {before}->{keys}")
        if not (hits > 0 and local == 0):
            reasons.append(f"fetch external=+{hits} local={local}")
        if check_output and (not cold_text or cold_text != warm_text):
            reasons.append("warm output differs from the cold reference")
        verdict = "PASS" if not reasons else "FAIL"
        detail = (
            f"load={loads} save={saves} keys={before}->{keys} bytes_per_key={per_key} "
            f"external=+{hits} local={local} "
            f"output_checked={check_output}"
        )
        if reasons:
            detail += "  | " + "; ".join(reasons)
        rows.append((name, verdict, detail))

    width = max((len(name) for name, _, _ in rows), default=12)
    print(
        f"case: {result.get('case')}  family: {result.get('family_label')}  "
        f"model: {result.get('model')}  load_format: {result.get('load_format')}"
    )
    print(f"flags: {' '.join(result.get('extra_flags', [])) or '(none)'}")
    print(f"run : {run_dir}")
    print("-" * (width + 78))
    for name, verdict, detail in rows:
        print(f"{name:<{width}}  {verdict:<13} {detail}")
    print("-" * (width + 78))
    failed = [n for n, v, _ in rows if v in ("FAIL", "CONTROL-EMPTY", "CONTROL-NO-HIT", "CONTROL-FAIL")]
    blocked = [n for n, v, _ in rows if v == "BLOCKED"]
    if failed:
        print(f"OVERALL: FAIL ({', '.join(failed)})")
    elif blocked:
        print(f"OVERALL: PARTIAL (blocked: {', '.join(blocked)})")
    else:
        print("OVERALL: PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

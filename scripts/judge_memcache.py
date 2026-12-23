#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the Memcache (GVA plane) verdicts from archived artifacts.

Memcache exposes no MetaService counter equivalent to mooncake's
``master_key_count``, so the store dimension is judged indirectly, the same way
the repo's own memcache tests judge it:

  hooks  - the per-layer worker hooks fired, so writes took the layerwise path
  fetch  - external prefix cache hits rose on the warm round
  local  - the local prefix cache contributed nothing, so no hit came from HBM
  output - the warm round reproduces the cold round's text

A warm external hit is only reachable if the cold round stored, so fetch plus
local=0 stands in for the store counter. This is stated rather than hidden: a
row backed by this case is weaker on the store dimension than a mooncake row.
"""

import json
import sys
from pathlib import Path

HITS = "vllm:external_prefix_cache_hits_total"
QUERIES = "vllm:external_prefix_cache_queries_total"
LOCAL = "vllm:prefix_cache_hits_total"


def hook_totals(leg: dict) -> dict:
    totals: dict[str, int] = {}
    for trace in leg.get("traces", []):
        for name, entry in trace.get("calls", {}).items():
            totals[name] = totals.get(name, 0) + entry.get("count", 0)
    return totals


def delta(leg: dict, name: str) -> float:
    return leg.get("vllm_after_warm", {}).get(name, 0) - leg.get("vllm_after_cold", {}).get(name, 0)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: judge_memcache.py <run-dir>")
        return 2
    run_dir = Path(sys.argv[1])
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    rows = []

    for name, leg in sorted(result.get("legs", {}).items()):
        is_control = not leg.get("use_layerwise", True)
        if leg.get("error"):
            rows.append((name, "CONTROL-FAIL" if is_control else "BLOCKED", leg["error"][:200]))
            continue
        hooks = hook_totals(leg)
        loads = hooks.get("LayerwiseKVPoolWorker.wait_for_layer_load", 0)
        saves = hooks.get("LayerwiseKVPoolWorker.save_kv_layer", 0)
        hits = delta(leg, HITS)
        queries = delta(leg, QUERIES)
        local = leg.get("vllm_after_warm", {}).get(LOCAL, 0)
        cold_text = [entry["text"] for entry in leg.get("cold", [])]
        warm_text = [entry["text"] for entry in leg.get("warm", [])]

        if is_control:
            verdict = "CONTROL-OK" if hits > 0 else "CONTROL-NO-HIT"
            rows.append(
                (
                    name,
                    verdict,
                    f"use_layerwise=false; warm external hits=+{hits} queries=+{queries} local={local}",
                )
            )
            continue

        reasons = []
        if not (loads > 0 and saves > 0):
            reasons.append(f"hooks worker load={loads} save={saves}")
        if not (hits > 0 and local == 0):
            reasons.append(f"fetch external=+{hits} local={local}")
        if not cold_text or cold_text != warm_text:
            reasons.append("warm output differs from the cold reference")
        verdict = "PASS" if not reasons else "FAIL"
        detail = (
            f"prefetch={leg.get('prefetch_layers') or 'default'} load={loads} save={saves} "
            f"external=+{hits} queries=+{queries} local={local} warm==cold:{cold_text == warm_text}"
        )
        if reasons:
            detail += "  | " + "; ".join(reasons)
        rows.append((name, verdict, detail))

    width = max((len(name) for name, _, _ in rows), default=12)
    print(
        f"case: {result.get('case')}  backend: {result.get('backend')}  "
        f"protocol: {result.get('protocol')}  model: {result.get('model')}"
    )
    print(f"run : {run_dir}")
    print("-" * (width + 78))
    for name, verdict, detail in rows:
        print(f"{name:<{width}}  {verdict:<13} {detail}")
    print("-" * (width + 78))
    failed = [n for n, v, _ in rows if v in ("FAIL", "CONTROL-NO-HIT", "CONTROL-FAIL")]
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

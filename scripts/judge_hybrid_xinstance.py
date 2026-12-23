#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the hybrid cross-instance verdict from archived artifacts.

The control here is not a warm round. It is a second, fresh server process on
the pool the first one filled, so an external prefix cache hit it reports
cannot come from its own history.

Criteria:
  groups  - the run really built more than one KV cache group. Without this a
            PASS could be a plain-attention run wearing a hybrid config, which
            is how the MTP probe in this archive produced a false positive.
  writer  - per-layer save hooks fired and master_key_count went 0 -> >0
  reader  - per-layer load hooks fired in a process that computed none of the
            prompts, and external prefix cache hits went up
"""

import json
import re
import sys
from pathlib import Path

HITS = "vllm:external_prefix_cache_hits_total"
LOCAL = "vllm:prefix_cache_hits_total"
GROUPS_RE = re.compile(r"num_kv_cache_groups[\"']?\s*[:=]\s*(\d+)")


def hook_totals(leg: dict) -> dict:
    totals: dict[str, int] = {}
    for trace in leg.get("traces", []):
        for name, entry in trace.get("calls", {}).items():
            totals[name] = totals.get(name, 0) + entry.get("count", 0)
    return totals


def delta(leg: dict, key: str) -> float:
    return leg.get("vllm_after", {}).get(key, 0) - leg.get("vllm_before", {}).get(key, 0)


def cache_groups(run_dir: Path) -> list[int]:
    log = run_dir / "run.log"
    if not log.exists():
        return []
    return sorted({int(m) for m in GROUPS_RE.findall(log.read_text(encoding="utf-8", errors="replace"))})


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: judge_hybrid_xinstance.py <run-dir>")
        return 2
    run_dir = Path(sys.argv[1])
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    groups = cache_groups(run_dir)
    multi = bool(groups) and max(groups) > 1

    print(f"case: {result.get('case')}  model: {result.get('model')}  block_size: {result.get('block_size')}")
    print(f"run : {run_dir}")
    print(f"control: {result.get('control')}")
    print(f"cache groups seen in run.log: {groups or 'none recorded'}  multi-group: {multi}")
    print("-" * 96)

    rows = []
    worst = 0
    for name in ("writer_layerwise", "reader_layerwise", "writer_nonlayerwise", "reader_nonlayerwise"):
        leg = result.get("legs", {}).get(name)
        if leg is None:
            rows.append((name, "NO_DATA", "leg missing"))
            worst = max(worst, 2)
            continue
        is_control = not leg.get("use_layerwise", True)
        if leg.get("error"):
            rows.append((name, "CONTROL-FAIL" if is_control else "BLOCKED", leg["error"][:160]))
            worst = max(worst, 2)
            continue
        hooks = hook_totals(leg)
        loads = hooks.get("LayerwiseKVPoolWorker.wait_for_layer_load", 0)
        saves = hooks.get("LayerwiseKVPoolWorker.save_kv_layer", 0)
        before = leg.get("master_before", {}).get("master_key_count", -1)
        after = leg.get("master_after", {}).get("master_key_count", -1)
        hits = delta(leg, HITS)
        local = delta(leg, LOCAL)
        detail = f"keys {before}->{after} external +{hits} local +{local} load={loads} save={saves}"

        if is_control:
            # The control proves the environment, not the feature. It must not
            # run the layerwise worker at all.
            ok = (loads == 0 and saves == 0) and (after > before if name.startswith("writer") else hits > 0)
            rows.append((name, "CONTROL-OK" if ok else "CONTROL-WEAK", detail))
            if not ok:
                worst = max(worst, 1)
            continue

        if name.startswith("writer"):
            ok = saves > 0 and before == 0 and after > 0 and multi
        else:
            ok = loads > 0 and hits > 0 and multi
        rows.append((name, "PASS" if ok else "FAIL", detail))
        if not ok:
            worst = max(worst, 2)

    width = max(len(n) for n, _, _ in rows)
    for name, verdict, detail in rows:
        print(f"{name:<{width}}  {verdict:<12} {detail}")
    print("-" * 96)
    if not multi:
        print("OVERALL: FAIL (no multi-group cache was built, so this does not back the hybrid row)")
        return 2
    print("OVERALL: " + ("PASS" if worst == 0 else "PARTIAL" if worst == 1 else "FAIL"))
    return worst


if __name__ == "__main__":
    sys.exit(main())

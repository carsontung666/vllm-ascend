#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the parallelism verdicts from archived artifacts."""

import json
import sys
from pathlib import Path


def hook_totals(leg: dict) -> dict:
    totals: dict[str, int] = {}
    for trace in leg.get("traces", []):
        for name, entry in trace.get("calls", {}).items():
            totals[name] = totals.get(name, 0) + entry.get("count", 0)
    return totals


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: judge_parallel.py <run-dir>")
        return 2
    run_dir = Path(sys.argv[1])
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    rows = []
    for name, leg in sorted(result.get("legs", {}).items()):
        if not leg.get("use_layerwise", True):
            # Same-code control. Surviving is not enough: a control that stores
            # nothing or hits nothing cannot clear the host for the leg it
            # controls for, so say so instead of printing OK.
            verdict = "CONTROL-FAIL" if leg.get("error") else "CONTROL-OK"
            if leg.get("error"):
                detail = leg["error"][:160]
            else:
                hits = leg.get("vllm_after_warm", {}).get("vllm:external_prefix_cache_hits_total", 0) - leg.get(
                    "vllm_after_cold", {}
                ).get("vllm:external_prefix_cache_hits_total", 0)
                settled = leg.get("master_after_settle") or leg.get("master_after_cold", {})
                keys = settled.get("master_key_count", -1)
                allocated = settled.get("master_allocated_bytes", 0)
                per_key = int(allocated / keys) if keys else 0
                if not keys or keys < 0:
                    verdict = "CONTROL-EMPTY"
                elif not hits:
                    verdict = "CONTROL-NO-HIT"
                detail = (
                    f"keys={keys} bytes_per_key={per_key} warm external hits=+{hits} "
                    f"local={leg.get('vllm_after_warm', {}).get('vllm:prefix_cache_hits_total', 0)}"
                )
            rows.append((name, verdict, f"use_layerwise=false; {detail}"))
            continue
        if leg.get("error"):
            control = result.get("legs", {}).get(f"{name}_nonlayerwise", {})
            suffix = ""
            if control:
                control_hits = control.get("vllm_after_warm", {}).get(
                    "vllm:external_prefix_cache_hits_total", 0
                ) - control.get("vllm_after_cold", {}).get("vllm:external_prefix_cache_hits_total", 0)
                if control.get("error"):
                    suffix = " | the use_layerwise=false control fails the same way, so this is the host"
                elif not control_hits:
                    suffix = " | the use_layerwise=false control survives but also hits 0, so this is not isolated"
                else:
                    suffix = (
                        f" | the use_layerwise=false control hits +{control_hits}; compare its key count "
                        "before reading this as layerwise-specific"
                    )
            rows.append((name, "BLOCKED", leg["error"][:160] + suffix))
            continue
        hooks = hook_totals(leg)
        loads = hooks.get("LayerwiseKVPoolWorker.wait_for_layer_load", 0)
        saves = hooks.get("LayerwiseKVPoolWorker.save_kv_layer", 0)
        connector_loads = hooks.get("AscendStoreConnector.wait_for_layer_load", 0)
        hits = leg.get("vllm_after_warm", {}).get("vllm:external_prefix_cache_hits_total", 0) - leg.get(
            "vllm_after_cold", {}
        ).get("vllm:external_prefix_cache_hits_total", 0)
        local = leg.get("vllm_after_warm", {}).get("vllm:prefix_cache_hits_total", 0)
        # Prefer the settled count: the cold round's last writes land slightly after
        # its last response.
        settled = leg.get("master_after_settle") or leg.get("master_after_cold", {})
        keys_cold = settled.get("master_key_count", -1)
        keys_before = leg.get("master_before", {}).get("master_key_count", -1)
        cold_text = [entry["text"] for entry in leg.get("cold", [])]
        warm_text = [entry["text"] for entry in leg.get("warm", [])]
        reasons = []
        if not (loads > 0 and saves > 0):
            reasons.append(f"hooks worker load={loads} save={saves} connector load={connector_loads}")
        if not (keys_before == 0 and keys_cold > 0):
            reasons.append(f"store master_key_count {keys_before}->{keys_cold}")
        if not (hits > 0 and local == 0):
            reasons.append(f"fetch external=+{hits} local={local}")
        if not cold_text or cold_text != warm_text:
            reasons.append("warm output differs from the cold reference")
        verdict = "PASS" if not reasons else "FAIL"
        rows.append(
            (
                name,
                verdict,
                f"flags={' '.join(leg.get('flags', []))} load={loads} save={saves} "
                f"keys={keys_before}->{keys_cold} external=+{hits} local={local} "
                f"warm==cold:{cold_text == warm_text}" + ("" if not reasons else "  | " + "; ".join(reasons)),
            )
        )

    width = max((len(name) for name, _, _ in rows), default=8)
    print(f"case: {result.get('case')}  model: {result.get('model')}  backend: {result.get('backend')}")
    print(f"run : {run_dir}")
    print("-" * (width + 70))
    for name, verdict, detail in rows:
        print(f"{name:<{width}}  {verdict:<8} {detail}")
    print("-" * (width + 70))
    failed = [name for name, verdict, _ in rows if verdict == "FAIL"]
    blocked = [name for name, verdict, _ in rows if verdict == "BLOCKED"]
    if failed:
        print(f"OVERALL: FAIL ({', '.join(failed)})")
    elif blocked:
        print(f"OVERALL: PARTIAL (blocked: {', '.join(blocked)})")
    else:
        print("OVERALL: PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

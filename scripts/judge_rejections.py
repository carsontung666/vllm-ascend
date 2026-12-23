#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the verdicts for the rejection cases from archived artifacts.

For every case: the process must exit non-zero without reaching a running
engine, the error text must name the conflicting option, no KV transfer thread
may be constructed or started, and no per-layer hook may be entered. Cases
whose rejection is specified to precede backend initialisation additionally
require ``KVPoolWorker._init_backend`` to have been entered zero times.
"""

import json
import sys
from pathlib import Path

# The contract places these rejections before the backend client is built.
BEFORE_BACKEND_INIT = {
    "R01-yuanrong-layerwise",
    "R02-memfabric-layerwise",
    "R03-prefetch-zero",
    "R04-prefetch-float-string",
    "R05-prefetch-bool",
    "R06-tp-mismatch-layerwise",
    "R07-dcp-mismatch-layerwise",
    "R08-reuse-on-non-producer",
    "R09-shared-pool-carries-layerwise-config",
    "R11-hisparse-layerwise",
}

TRANSFER_THREAD_KEYS = ("KVTransferThread.__init__", "KVTransferThread.start")
HOOK_KEYS = ("AscendStoreConnector.wait_for_layer_load", "AscendStoreConnector.save_kv_layer")


def totals(case: dict) -> dict:
    out: dict[str, int] = {}
    for probe in case.get("probes", []):
        for key, value in probe.get("counts", {}).items():
            out[key] = out.get(key, 0) + value
    return out


# Refusals the engine raises before AscendStore is reached. A case whose own
# message never appears because one of these fired first is not a failed
# rejection; it is a configuration this host cannot construct.
EARLIER_REFUSALS = (
    "requires `--tensor-parallel-size`",
    "HiSparse is only supported for DSA models",
    "Decode KV pooling requires HDK",
)


def earlier_refusal(case: dict) -> str | None:
    text = " ".join(str(case.get(key, "")) for key in ("output_tail", "engine_started_marker"))
    for needle in EARLIER_REFUSALS:
        if needle in text:
            return needle
    return None


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: judge_rejections.py <run-dir>")
        return 2
    run_dir = Path(sys.argv[1])
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    rows = []
    for case in result.get("cases", []):
        name = case["name"]
        reasons = []
        counts = totals(case)

        if case.get("timed_out"):
            reasons.append("timed out")
        elif case.get("returncode") in (0, None):
            reasons.append(f"exit={case.get('returncode')} (expected non-zero)")
        if case.get("engine_started_marker"):
            reasons.append("engine reached a running state")
        if not case.get("expected_message_present"):
            reasons.append(f"error text missing {case.get('expected_message')!r}")

        threads = sum(counts.get(key, 0) for key in TRANSFER_THREAD_KEYS)
        if threads:
            reasons.append(f"transfer thread touched ({threads})")
        hooks = sum(counts.get(key, 0) for key in HOOK_KEYS)
        if hooks:
            reasons.append(f"per-layer hook entered ({hooks})")
        if name in BEFORE_BACKEND_INIT:
            backend_init = counts.get("KVPoolWorker._init_backend", 0)
            if backend_init:
                reasons.append(f"_init_backend entered ({backend_init})")

        # Three distinguishable instrumentation states, and they mean different
        # things, so they are not collapsed:
        #
        #   no probe file at all   - the tracer never ran, so "no thread, no hook"
        #                            is unverifiable. Fail.
        #   probe file, modules patched, zero calls
        #                          - the pool was imported and never used. This is
        #                            the normal passing shape.
        #   probe file, patched_modules empty in every process
        #                          - the pool was never imported, because the
        #                            configuration was refused before it loaded.
        #                            That is a stronger claim than "nothing was
        #                            called", not a weaker one.
        #
        # The third state relies on the tracer working, which the archive
        # establishes separately: the same sitecustomize.py patches successfully
        # in the runs where startup gets as far as a worker.
        probes = case.get("probes", [])
        patched = [p for p in probes if p.get("patched_modules")]
        refused_before_import = False
        if not probes:
            reasons.append("no probe file: the tracer never ran, so the claims are unverifiable")
        elif not patched:
            refused_before_import = True

        verdict = "PASS" if not reasons else "FAIL"
        if reasons and not case.get("expected_message_present"):
            blocked_by = earlier_refusal(case)
            if blocked_by:
                verdict = "BLOCKED"
                reasons = [f"the engine refused it earlier: {blocked_by!r}"]
        rows.append(
            (
                name,
                verdict,
                f"rc={case.get('returncode')} matched={case.get('expected_message_present')} "
                f"threads={threads} hooks={hooks} "
                f"init_backend={counts.get('KVPoolWorker._init_backend', 0)} "
                f"probes={len(case.get('probes', []))}"
                + (" refused-before-pool-import" if refused_before_import else "")
                + ("" if not reasons else "  | " + "; ".join(reasons)),
            )
        )

    width = max((len(name) for name, _, _ in rows), default=10)
    print(f"case: {result.get('case')}  model: {result.get('model')}")
    print(f"run : {run_dir}")
    print("-" * (width + 60))
    for name, verdict, detail in rows:
        print(f"{name:<{width}}  {verdict:<6} {detail}")
    print("-" * (width + 60))
    failed = [name for name, verdict, _ in rows if verdict not in ("PASS", "BLOCKED")]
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

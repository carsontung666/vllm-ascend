#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure the per-layer KV hook path for a GQA model on Mooncake layerwise.

Collects raw measurements only. ``judge_gqa.py`` turns them into PASS/FAIL, so
the verdict can be recomputed from the archived artifacts without re-running.

Legs, in order:
  baseline  - no KV transfer at all, greedy reference output
  layerwise - backend=mooncake, use_layerwise=true, hook tracer on
  control   - same server, use_layerwise=false, hook tracer on (negative control)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import RemoteOpenAIServer

MODEL = "Qwen/Qwen3-0.6B"
SERVED_NAME = "gqa-layerwise"
MAX_TOKENS = 32

# Long enough to cover several KV blocks, so a repeat can hit the pool.
PROMPT = (
    "You are reviewing a storage system for machine learning inference. "
    "The system keeps attention key and value tensors in an external pool so "
    "that a later request with the same beginning does not recompute them. "
    "Describe, step by step, what happens when a request arrives whose first "
    "half matches an earlier request. Mention the lookup, the transfer, and "
    "the point at which computation resumes. Then explain why the per layer "
    "variant of that transfer can start sooner than the variant that moves "
    "the whole cache at once, and what has to be true about the ordering of "
    "the layers for that to be correct. Finally, note one failure mode that "
    "the per layer variant introduces and how an implementation can detect it. "
) * 3


def server_args(port: int, kv_transfer_config: dict | None) -> list[str]:
    args = [
        "--trust-remote-code",
        "--served-model-name",
        SERVED_NAME,
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "2",
        "--gpu-memory-utilization",
        "0.4",
        "--seed",
        "42",
        "--enforce-eager",
        "--port",
        str(port),
    ]
    if kv_transfer_config is not None:
        # The pool owns prefix reuse in this leg; local prefix caching is off so
        # a hit can only come from the external pool.
        args.extend(["--no-enable-prefix-caching"])
        args.extend(["--kv-transfer-config", json.dumps(kv_transfer_config)])
    return args


def transfer_config(use_layerwise: bool) -> dict:
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "lookup_rpc_port": "0",
            "backend": "mooncake",
            "use_layerwise": use_layerwise,
        },
    }


def completion(url_root: str) -> dict:
    response = requests.post(
        url_root + "/v1/completions",
        json={
            "model": SERVED_NAME,
            "prompt": PROMPT,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
        },
        timeout=300,
    )
    response.raise_for_status()
    payload = response.json()
    return {
        "text": payload["choices"][0]["text"],
        "prompt_tokens": payload["usage"]["prompt_tokens"],
        "completion_tokens": payload["usage"]["completion_tokens"],
    }


def vllm_metrics(server) -> dict:
    """Pull the counters the project uses for pool store/fetch evidence."""
    response = requests.get(server.url_for("metrics"), timeout=30)
    response.raise_for_status()
    wanted = (
        "vllm:external_prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:ascend_store_load_get_keys_total",
        "vllm:prompt_tokens_total",
    )
    out = {name: 0.0 for name in wanted}
    for line in response.text.splitlines():
        for name in wanted:
            if line.startswith(name + "{") or line.startswith(name + " "):
                out[name] += float(line.split()[-1])
    return {"parsed": out, "raw": response.text}


def master_metrics(port: int) -> dict:
    """Mooncake master counters; the endpoint shape is recorded verbatim."""
    for path in ("/metrics", "/metrics/"):
        try:
            response = requests.get(f"http://127.0.0.1:{port}{path}", timeout=10)
            if response.status_code == 200:
                return {"path": path, "status": 200, "body": response.text}
        except requests.RequestException as error:
            last = str(error)
    return {"path": "/metrics", "status": None, "body": "", "error": locals().get("last", "unreachable")}


def run_leg(out_dir: Path, name: str, use_layerwise: bool, scripts_dir: str) -> dict:
    """One pooled server leg with the hook tracer armed."""
    leg_dir = out_dir / name
    leg_dir.mkdir(parents=True, exist_ok=True)
    trace_prefix = leg_dir / "hook_trace"

    pool_config = MooncakeKVPoolConfig(
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": "1GB",
            "local_buffer_size": "512MB",
        },
    )

    record: dict = {"leg": name, "use_layerwise": use_layerwise}
    with SingleNodeMooncakeManager(pool_config, f"lw14144-{name}") as pool:
        # Counter snapshot taken before any request reaches the pool.
        record["master_before"] = master_metrics(pool_config.metrics_port)
        env = {
            **pool.server_envs,
            "LW_TRACE_FILE": str(trace_prefix),
            "PYTHONPATH": os.pathsep.join(
                [scripts_dir, *(p for p in (os.environ.get("PYTHONPATH"),) if p)]
            ),
        }
        record["server_env"] = {k: v for k, v in env.items() if k != "raw"}
        port = get_open_port()
        with RemoteOpenAIServer(
            maybe_model_redirect(MODEL),
            server_args(port, transfer_config(use_layerwise)),
            server_port=port,
            auto_port=False,
            env_dict=env,
        ) as server:
            record["metrics_start"] = vllm_metrics(server)["parsed"]
            record["request_1"] = completion(server.url_root)
            record["metrics_after_r1"] = vllm_metrics(server)["parsed"]
            record["master_after_r1"] = master_metrics(pool_config.metrics_port)
            # Identical content again: exercises lookup and dedup.
            record["request_2"] = completion(server.url_root)
            after_r2 = vllm_metrics(server)
            record["metrics_after_r2"] = after_r2["parsed"]
            record["master_after_r2"] = master_metrics(pool_config.metrics_port)
            (leg_dir / "vllm_metrics_after_r2.txt").write_text(after_r2["raw"], encoding="utf-8")
        # Workers flush their trace files at exit; give them a moment.
        time.sleep(5)

    traces = []
    for path in sorted(leg_dir.glob("hook_trace.*.json")):
        traces.append(json.loads(path.read_text(encoding="utf-8")))
    record["traces"] = traces
    (leg_dir / "leg.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scripts-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "case": "A-GQA-01",
        "model": MODEL,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prompt_chars": len(PROMPT),
        "max_tokens": MAX_TOKENS,
    }

    baseline_port = get_open_port()
    with RemoteOpenAIServer(
        maybe_model_redirect(MODEL),
        server_args(baseline_port, None),
        server_port=baseline_port,
        auto_port=False,
    ) as server:
        result["baseline"] = completion(server.url_root)
    print("[baseline] ok", flush=True)

    result["layerwise"] = run_leg(out_dir, "layerwise", True, args.scripts_dir)
    print("[layerwise] ok", flush=True)
    result["control"] = run_leg(out_dir, "control", False, args.scripts_dir)
    print("[control] ok", flush=True)

    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] raw measurements in {out_dir}/result.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

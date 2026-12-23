#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Backend x KV role coverage for Mooncake layerwise on one node.

One pool is shared by three legs run in sequence, so a later leg can only hit
what an earlier leg stored:

  producer - kv_producer writes the prefixes into the pool
  consumer - kv_consumer (enable_lookup=true) loads them back, store stays flat
  consumer_writeback - kv_consumer with save_decode_cache=true writes again

Raw measurements only; ``judge_roles.py`` produces the verdicts.
"""

import argparse
import glob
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
SERVED_NAME = "roles-probe"
MAX_TOKENS = 32

_BODY = (
    "An external key value pool lets a second inference instance reuse the "
    "attention state that a first instance already computed. Walk through the "
    "write path, the lookup, and the per layer load, and say what each side "
    "must agree on for the reuse to be correct. "
)
PROMPTS = [f"Role case {i}. " + _BODY * 3 for i in range(4)]


def server_args(port: int, kv_role: str, extra: dict) -> list[str]:
    return [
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
        "--no-enable-prefix-caching",
        "--port",
        str(port),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": kv_role,
                "kv_connector_extra_config": {
                    "lookup_rpc_port": "0",
                    "backend": "mooncake",
                    "use_layerwise": True,
                    **extra,
                },
            }
        ),
    ]


def completion(url_root: str, text: str) -> dict:
    response = requests.post(
        url_root + "/v1/completions",
        json={"model": SERVED_NAME, "prompt": text, "temperature": 0, "max_tokens": MAX_TOKENS},
        timeout=300,
    )
    response.raise_for_status()
    payload = response.json()
    return {"text": payload["choices"][0]["text"], "prompt_tokens": payload["usage"]["prompt_tokens"]}


def vllm_counters(server) -> dict:
    response = requests.get(server.url_for("metrics"), timeout=30)
    response.raise_for_status()
    wanted = (
        "vllm:external_prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
    )
    out = {name: 0.0 for name in wanted}
    for line in response.text.splitlines():
        for name in wanted:
            if line.startswith(name + "{") or line.startswith(name + " "):
                out[name] += float(line.split()[-1])
    return out


def master_counters(port: int) -> dict:
    wanted = (
        "master_key_count",
        "master_allocated_bytes",
        "master_batch_put_end_items_total",
        "master_batch_exist_key_items_total",
        "mem_cache_hit_nums_",
        "mem_cache_hit_bytes_total",
    )
    try:
        response = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=10)
        response.raise_for_status()
    except requests.RequestException as error:
        return {"error": str(error)}
    out: dict[str, float] = {}
    for line in response.text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in wanted:
            try:
                out[parts[0]] = float(parts[-1])
            except ValueError:
                continue
    return out


def leg(out_dir: Path, pool, metrics_port: int, name: str, kv_role: str, extra: dict, scripts_dir: str) -> dict:
    leg_dir = out_dir / name
    leg_dir.mkdir(parents=True, exist_ok=True)
    trace_prefix = leg_dir / "hook_trace"
    env = {
        **pool.server_envs,
        "LW_TRACE_FILE": str(trace_prefix),
        "PYTHONPATH": os.pathsep.join([scripts_dir, *(p for p in (os.environ.get("PYTHONPATH"),) if p)]),
    }
    record: dict = {"leg": name, "kv_role": kv_role, "extra": extra}
    record["master_before"] = master_counters(metrics_port)
    port = get_open_port()
    try:
        with RemoteOpenAIServer(
            maybe_model_redirect(MODEL),
            server_args(port, kv_role, extra),
            server_port=port,
            auto_port=False,
            env_dict=env,
        ) as server:
            record["vllm_before"] = vllm_counters(server)
            record["responses"] = [completion(server.url_root, text) for text in PROMPTS]
            record["vllm_after"] = vllm_counters(server)
        record["master_after"] = master_counters(metrics_port)
    except Exception as error:  # noqa: BLE001 - a refused configuration is a recorded outcome
        record["error"] = f"{type(error).__name__}: {error}"
        record["master_after"] = master_counters(metrics_port)
    time.sleep(3)
    record["traces"] = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted(glob.glob(f"{trace_prefix}.*.json"))]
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
        "case": "B5-ROLES",
        "model": MODEL,
        "backend": "mooncake",
        "prompts": len(PROMPTS),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "legs": {},
    }

    # Reference output with no pool at all.
    baseline_port = get_open_port()
    with RemoteOpenAIServer(
        maybe_model_redirect(MODEL),
        [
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
            str(baseline_port),
        ],
        server_port=baseline_port,
        auto_port=False,
    ) as server:
        result["baseline"] = [completion(server.url_root, text) for text in PROMPTS]
    print("[baseline] ok", flush=True)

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
    with SingleNodeMooncakeManager(pool_config, "lw14144-roles") as pool:
        port = pool_config.metrics_port
        result["legs"]["producer"] = leg(out_dir, pool, port, "producer", "kv_producer", {}, args.scripts_dir)
        print("[producer] ok", flush=True)
        result["legs"]["consumer"] = leg(
            out_dir, pool, port, "consumer", "kv_consumer", {"enable_lookup": True}, args.scripts_dir
        )
        print("[consumer] ok", flush=True)
        result["legs"]["consumer_writeback"] = leg(
            out_dir,
            pool,
            port,
            "consumer_writeback",
            "kv_consumer",
            {"enable_lookup": True, "save_decode_cache": True},
            args.scripts_dir,
        )
        print("[consumer_writeback] ok", flush=True)

    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] raw measurements in {out_dir}/result.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

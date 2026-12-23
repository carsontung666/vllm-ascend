#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hybrid layerwise pooling, proven across two instances instead of two rounds.

Hybrid models need ``mamba_cache_mode="align"``, and that mode is only on when
``enable_prefix_caching`` is true (``vllm_ascend/utils.py``
``get_mamba_cache_mode``). With prefix caching off, ``mamba_block_size`` is not
aligned to ``block_size`` and the pool refuses the configuration with
``block_size must be divisible by hash_block_size``. vLLM also refuses
``--mamba-block-size`` unless prefix caching is on. So the other cases' control
(local prefix caching disabled, therefore a warm hit can only come from the
pool) cannot be used here.

This case replaces that control with a stronger one. One pool is shared by two
instances run in sequence:

  writer - boots, answers every prompt, shuts down
  reader - a fresh process, boots on the same pool, answers the same prompts

The reader never computed those tokens, so any
``vllm:external_prefix_cache_hits_total`` it reports comes from the pool. Local
prefix hits are recorded too, and they cannot explain an external hit because
vLLM counts the two separately.

Raw measurements only; ``judge_hybrid_xinstance.py`` produces the verdicts.
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import requests
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import RemoteOpenAIServer

SERVED_NAME = "hybrid-xinstance-probe"
MAX_TOKENS = 16

_BODY = (
    "An external key value pool lets a second inference instance reuse the "
    "attention state that a first instance already computed. Walk through the "
    "write path, the lookup, and the per layer load, and say what each side "
    "must agree on for the reuse to be correct. "
)
# A hybrid model's pool hashes at a coarser granularity than block_size: this
# probe sees hash_block_size 640. A prompt shorter than one hash block has
# nothing cacheable, so these are sized past it rather than at the 175 tokens
# the other cases use.
PROMPTS = [f"Hybrid case {i}. " + _BODY * 14 for i in range(4)]


def server_args(
    port: int,
    model: str,
    load_format: str,
    use_layerwise: bool,
    block_size: int,
    mamba: bool = True,
    prefix_caching: bool = True,
) -> list[str]:
    mamba_args = ["--mamba-block-size", str(block_size)] if mamba else []
    prefix_args = ["--enable-prefix-caching"] if prefix_caching else ["--no-enable-prefix-caching"]
    return [
        "--trust-remote-code",
        "--load-format",
        load_format,
        "--served-model-name",
        SERVED_NAME,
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
        # Required for mamba_cache_mode=align, which hybrid layerwise needs.
        *prefix_args,
        "--block-size",
        str(block_size),
        *mamba_args,
        "--port",
        str(port),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "lookup_rpc_port": "0",
                    "backend": "mooncake",
                    "use_layerwise": use_layerwise,
                },
            }
        ),
    ]


def completion(url_root: str, prompt: str) -> dict:
    response = requests.post(
        f"{url_root}/v1/completions",
        json={"model": SERVED_NAME, "prompt": prompt, "max_tokens": MAX_TOKENS, "temperature": 0.0},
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
    wanted = ("master_key_count", "master_allocated_bytes", "master_batch_put_end_items_total")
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


def leg(out_dir, pool, metrics_port, name, model, load_format, use_layerwise, block_size, scripts_dir, mamba=True, prefix_caching=True) -> dict:
    leg_dir = out_dir / name
    leg_dir.mkdir(parents=True, exist_ok=True)
    trace_prefix = leg_dir / "hook_trace"
    env = {
        **pool.server_envs,
        "LW_TRACE_FILE": str(trace_prefix),
        "PYTHONPATH": os.pathsep.join([scripts_dir, *(p for p in (os.environ.get("PYTHONPATH"),) if p)]),
    }
    record: dict = {"leg": name, "use_layerwise": use_layerwise, "block_size": block_size}
    record["master_before"] = master_counters(metrics_port)
    port = get_open_port()
    args = server_args(port, model, load_format, use_layerwise, block_size, mamba, prefix_caching)
    record["argv"] = args
    try:
        with RemoteOpenAIServer(model, args, server_port=port, auto_port=False, env_dict=env) as server:
            record["vllm_before"] = vllm_counters(server)
            record["responses"] = [completion(server.url_root, text) for text in PROMPTS]
            record["vllm_after"] = vllm_counters(server)
        record["master_after"] = master_counters(metrics_port)
    except Exception as error:  # noqa: BLE001 - a refused configuration is a recorded outcome
        record["error"] = f"{type(error).__name__}: {error}"
        record["master_after"] = master_counters(metrics_port)
    time.sleep(3)
    record["traces"] = [
        json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted(glob.glob(f"{trace_prefix}.*.json"))
    ]
    (leg_dir / "leg.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scripts-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--model", required=True)
    parser.add_argument("--load-format", default="dummy")
    parser.add_argument("--block-size", type=int, default=128)
    # A non-hybrid model has no Mamba layers, so the flag would be rejected.
    parser.add_argument("--no-mamba-block-size", action="store_true")
    # Only to isolate whether prefix caching is what breaks a cross-instance read.
    parser.add_argument("--no-prefix-caching", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {
        "case": "A-HYBRID-XINSTANCE",
        "model": args.model,
        "backend": "mooncake",
        "load_format": args.load_format,
        "block_size": args.block_size,
        "prompts": len(PROMPTS),
        "output_equality_checked": args.load_format != "dummy",
        "control": "fresh reader process on a shared pool, not a warm round",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "legs": {},
    }

    for use_layerwise in (True, False):
        suffix = "layerwise" if use_layerwise else "nonlayerwise"
        pool_config = MooncakeKVPoolConfig(
            master_port=get_open_port(),
            metrics_port=get_open_port(),
            config={
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "device_name": "",
                "global_segment_size": "2GB",
                "local_buffer_size": "512MB",
            },
        )
        # One pool, two server lifetimes: the reader has to come up on the pool
        # the writer filled, so the manager wraps both legs.
        with SingleNodeMooncakeManager(pool_config, f"lw14144-hybx-{suffix}") as pool:
            for role in ("writer", "reader"):
                name = f"{role}_{suffix}"
                print(f"[{name}] starting", flush=True)
                result["legs"][name] = leg(
                    out_dir,
                    pool,
                    pool_config.metrics_port,
                    name,
                    args.model,
                    args.load_format,
                    use_layerwise,
                    args.block_size,
                    args.scripts_dir,
                    not args.no_mamba_block_size,
                    not args.no_prefix_caching,
                )
                print(f"[{name}] done error={result['legs'][name].get('error')}", flush=True)

    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] raw measurements in {out_dir}/result.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

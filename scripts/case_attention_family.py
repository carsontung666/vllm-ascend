#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layerwise KV-pool coverage for one attention family.

The attention-family rows of the matrix (MLA, SFA, DSA, hybrid, MTP) need a
model whose config selects that family. They do not need trained weights: the
AscendStore path moves KV bytes and never reads a weight value, so this case
boots with ``--load-format dummy`` against a config-only model directory.

What that costs: generated text is meaningless, so this case drops the
output-equality criterion that ``case_gqa_layerwise.py`` applies to a real
checkpoint. Every other criterion is unchanged and weight-independent - the
per-layer hook counts, the pool byte and key counters, and the external prefix
cache hit counters.

usage:
  case_attention_family.py --out-dir DIR --model PATH --family-label mla_v1
"""

from __future__ import annotations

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

SERVED_NAME = "attention-family-probe"
MAX_TOKENS = 16

_BODY = (
    "The external key value pool stores attention tensors per layer so a later "
    "request sharing a prefix can fetch them instead of recomputing. "
)
# Three prompts, each several blocks long, so a warm round can hit whole blocks.
PROMPTS = [f"Attention family case {i}. " + _BODY * 7 for i in range(3)]

# Same device-RoCE pin as case_parallel.py; see the comment there for why.
STORE_ROCE_RESOURCE_CONFIG = json.dumps(
    {
        "comm_resource_config": {"protocol_desc": ["roce:device"]},
        "store": {"comm_resource_config": {"protocol_desc": ["roce:device"]}},
    },
    separators=(",", ":"),
)
TRANSPORT_ENV = {
    "ASCEND_GLOBAL_RESOURCE_CONFIG": STORE_ROCE_RESOURCE_CONFIG,
    "HCCL_INTRA_PCIE_ENABLE": "0",
    "HCCL_INTRA_ROCE_ENABLE": "1",
}


def server_args(
    port: int,
    model: str,
    load_format: str,
    extra_flags: list[str],
    use_layerwise: bool | None,
    kv_role: str = "kv_both",
    connector_extra: dict | None = None,
) -> list[str]:
    args = [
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
        "--no-enable-prefix-caching",
        "--port",
        str(port),
        *extra_flags,
    ]
    if use_layerwise is not None:
        args.extend(
            [
                "--kv-transfer-config",
                json.dumps(
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": kv_role,
                        "kv_connector_extra_config": {
                            "lookup_rpc_port": "0",
                            "backend": "mooncake",
                            "use_layerwise": use_layerwise,
                            **(connector_extra or {}),
                        },
                    }
                ),
            ]
        )
    return args


def completion(url_root: str, prompt: str) -> dict:
    response = requests.post(
        url_root + "/v1/completions",
        json={
            "model": SERVED_NAME,
            "prompt": prompt,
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


_VLLM_COUNTERS = (
    "vllm:external_prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
)


def vllm_counters(server) -> dict:
    text = requests.get(server.url_root + "/metrics", timeout=30).text
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for name in _VLLM_COUNTERS:
            if line.startswith(name):
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


_MASTER_COUNTERS = (
    "master_key_count",
    "master_allocated_bytes",
    "master_batch_put_end_items_total",
)


def master_counters(port: int) -> dict:
    out: dict[str, float] = {}
    try:
        text = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=10).text
    except requests.RequestException as error:
        return {"error": str(error)}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for name in _MASTER_COUNTERS:
            if line.startswith(name):
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def settle_pool(metrics_port: int, timeout: float = 60.0) -> dict:
    """Wait until master_key_count stops moving, so a warm round sees the writes."""
    deadline = time.time() + timeout
    last = None
    stable = 0
    while time.time() < deadline:
        counters = master_counters(metrics_port)
        current = counters.get("master_key_count")
        if current is not None and current == last:
            stable += 1
            if stable >= 2:
                time.sleep(5)
                return {"master_key_count": current, "stable_polls": stable, "waited": True}
        else:
            stable = 0
        last = current
        time.sleep(2)
    return {"master_key_count": last, "stable_polls": stable, "waited": False}


def run_leg(
    out_dir: Path,
    name: str,
    model: str,
    load_format: str,
    extra_flags: list[str],
    use_layerwise: bool,
    scripts_dir: str,
    kv_role: str = "kv_both",
    connector_extra: dict | None = None,
) -> dict:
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
            "global_segment_size": "2GB",
            "local_buffer_size": "512MB",
        },
    )
    record: dict = {
        "leg": name,
        "model": model,
        "load_format": load_format,
        "flags": extra_flags,
        "kv_role": kv_role,
        "connector_extra": connector_extra or {},
        "use_layerwise": use_layerwise,
    }
    try:
        with SingleNodeMooncakeManager(pool_config, f"lw14144-af-{name}") as pool:
            record["master_before"] = master_counters(pool_config.metrics_port)
            env = {
                **pool.server_envs,
                **TRANSPORT_ENV,
                "LW_TRACE_FILE": str(trace_prefix),
                "PYTHONPATH": os.pathsep.join(
                    [scripts_dir, *(p for p in (os.environ.get("PYTHONPATH"),) if p)]
                ),
            }
            port = get_open_port()
            with RemoteOpenAIServer(
                model,
                server_args(port, model, load_format, extra_flags, use_layerwise, kv_role, connector_extra),
                server_port=port,
                auto_port=False,
                env_dict=env,
            ) as server:
                record["vllm_start"] = vllm_counters(server)
                record["cold"] = [completion(server.url_root, text) for text in PROMPTS]
                record["vllm_after_cold"] = vllm_counters(server)
                record["master_after_cold"] = master_counters(pool_config.metrics_port)
                record["settle"] = settle_pool(pool_config.metrics_port)
                record["master_after_settle"] = master_counters(pool_config.metrics_port)
                record["warm"] = [completion(server.url_root, text) for text in PROMPTS]
                record["vllm_after_warm"] = vllm_counters(server)
                record["master_after_warm"] = master_counters(pool_config.metrics_port)
            time.sleep(3)
    except Exception as error:  # noqa: BLE001 - a failed leg is a recorded outcome
        record["error"] = f"{type(error).__name__}: {error}"
    record["traces"] = [
        json.loads(Path(p).read_text(encoding="utf-8"))
        for p in sorted(glob.glob(f"{trace_prefix}.*.json"))
    ]
    (leg_dir / "leg.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scripts-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--model", required=True, help="model id or config-only directory")
    parser.add_argument("--family-label", required=True, help="matrix row this run backs, e.g. mla_v1")
    parser.add_argument("--load-format", default="dummy")
    parser.add_argument("--extra-flags", default="", help="space separated extra server flags")
    parser.add_argument("--kv-role", default="kv_both", help="kv_producer / kv_consumer / kv_both")
    parser.add_argument(
        "--connector-extra",
        default="",
        help="JSON merged into kv_connector_extra_config, e.g. {\"layerwise_num_shared_buffers\":4}",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_flags = args.extra_flags.split() if args.extra_flags.strip() else []
    connector_extra = json.loads(args.connector_extra) if args.connector_extra.strip() else {}

    result: dict = {
        "case": "A-ATTENTION-FAMILY",
        "family_label": args.family_label,
        "model": args.model,
        "load_format": args.load_format,
        "extra_flags": extra_flags,
        "kv_role": args.kv_role,
        "connector_extra": connector_extra,
        "backend": "mooncake",
        "prompts": len(PROMPTS),
        "transport_pin": True,
        "output_equality_checked": args.load_format != "dummy",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "legs": {},
    }
    for name, use_layerwise in (("layerwise", True), ("nonlayerwise", False)):
        print(f"[{name}] starting", flush=True)
        result["legs"][name] = run_leg(
            out_dir,
            name,
            args.model,
            args.load_format,
            extra_flags,
            use_layerwise,
            args.scripts_dir,
            args.kv_role,
            connector_extra,
        )
        print(f"[{name}] done error={result['legs'][name].get('error')}", flush=True)

    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] raw measurements in {out_dir}/result.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

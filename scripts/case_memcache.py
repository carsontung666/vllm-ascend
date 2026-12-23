#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layerwise KV-pool coverage on the Memcache backend (the GVA data plane).

Protocol note. ``ock.mmc.local_service.protocol`` is hardware specific. The
repo's troubleshooting guide gives A2 (Ascend 910B) ``device_rdma``, ``host_rdma``
or ``host_tcp``, and says explicitly not to use ``device_sdma``, which is the A3
value. On this A2 host ``device_sdma`` fails inside the SDK with
"dram segment does not support sdma in current environment", so this case
defaults to ``host_tcp`` and takes the protocol as an argument.

Evidence note. Memcache has no MetaService counter equivalent to mooncake's
``master_key_count``, and the repo's own memcache tests judge on the vLLM-side
counters instead. So the store dimension here is indirect but still sound: the
warm round can only hit the external pool if the cold round wrote it, local
prefix caching is off so no hit can come from HBM, and the per-layer
``save_kv_layer`` hook counts prove the writes went through the layerwise path.

usage:
  case_memcache.py --out-dir DIR [--protocol host_tcp] [--model ID]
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
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import RemoteOpenAIServer

MODEL = "Qwen/Qwen3-0.6B"
SERVED_NAME = "memcache-probe"
MAX_TOKENS = 16

_BODY = (
    "The external key value pool stores attention tensors per layer so a later "
    "request sharing a prefix can fetch them instead of recomputing. "
)
PROMPTS = [f"Memcache case {i}. " + _BODY * 7 for i in range(3)]

_VLLM_COUNTERS = (
    "vllm:external_prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
)


def memcache_config(protocol: str, dram_size: str) -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        standalone_dram_size=dram_size,
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": protocol,
                "ock.mmc.local_service.dram.size": dram_size,
            },
        },
    )


def server_args(port: int, use_layerwise: bool, prefetch_layers: str | None) -> list[str]:
    extra: dict[str, object] = {
        "lookup_rpc_port": "1",
        "backend": "memcache",
        "use_layerwise": use_layerwise,
    }
    if prefetch_layers is not None:
        extra["layerwise_prefetch_layers"] = prefetch_layers
    return [
        "--trust-remote-code",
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
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": extra,
            }
        ),
    ]


def completion(url_root: str, prompt: str) -> dict:
    response = requests.post(
        url_root + "/v1/completions",
        json={"model": SERVED_NAME, "prompt": prompt, "temperature": 0, "max_tokens": MAX_TOKENS},
        timeout=300,
    )
    response.raise_for_status()
    payload = response.json()
    return {
        "text": payload["choices"][0]["text"],
        "prompt_tokens": payload["usage"]["prompt_tokens"],
        "completion_tokens": payload["usage"]["completion_tokens"],
    }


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


def run_leg(
    out_dir: Path,
    name: str,
    use_layerwise: bool,
    protocol: str,
    dram_size: str,
    model: str,
    scripts_dir: str,
    prefetch_layers: str | None = None,
) -> dict:
    leg_dir = out_dir / name
    leg_dir.mkdir(parents=True, exist_ok=True)
    trace_prefix = leg_dir / "hook_trace"
    record: dict = {
        "leg": name,
        "use_layerwise": use_layerwise,
        "protocol": protocol,
        "dram_size": dram_size,
        "prefetch_layers": prefetch_layers,
    }
    try:
        pool_config = memcache_config(protocol, dram_size)
        with SingleNodeMemcacheManager(pool_config, f"lw14144-mc-{name}") as pool:
            env = {
                **pool.server_envs,
                "LW_TRACE_FILE": str(trace_prefix),
                "PYTHONPATH": os.pathsep.join(
                    [scripts_dir, *(p for p in (os.environ.get("PYTHONPATH"),) if p)]
                ),
            }
            record["server_env"] = dict(env)
            port = get_open_port()
            with RemoteOpenAIServer(
                maybe_model_redirect(model),
                server_args(port, use_layerwise, prefetch_layers),
                server_port=port,
                auto_port=False,
                env_dict=env,
            ) as server:
                record["vllm_start"] = vllm_counters(server)
                record["cold"] = [completion(server.url_root, text) for text in PROMPTS]
                record["vllm_after_cold"] = vllm_counters(server)
                # Memcache writes are synchronous on the save path; still give
                # the store a moment before the warm round reads it back.
                time.sleep(8)
                record["warm"] = [completion(server.url_root, text) for text in PROMPTS]
                record["vllm_after_warm"] = vllm_counters(server)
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
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--protocol",
        default="host_tcp",
        help="ock.mmc.local_service.protocol; A2 takes host_tcp/device_rdma/host_rdma, not device_sdma",
    )
    parser.add_argument("--dram-size", default="8GB")
    parser.add_argument("--legs", default="layerwise,nonlayerwise,prefetch_override")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "case": "D-MEMCACHE",
        "model": args.model,
        "backend": "memcache",
        "protocol": args.protocol,
        "dram_size": args.dram_size,
        "prompts": len(PROMPTS),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "legs": {},
    }
    # name -> (use_layerwise, explicit layerwise_prefetch_layers)
    specs: dict[str, tuple[bool, str | None]] = {
        "layerwise": (True, None),
        "nonlayerwise": (False, None),
        # The GVA default is derived from the stage layer count; this leg pins an
        # explicit override so the defaults row has both halves.
        "prefetch_override": (True, "3"),
    }
    for name in args.legs.split(","):
        name = name.strip()
        if not name:
            continue
        use_layerwise, prefetch = specs[name]
        print(f"[{name}] starting", flush=True)
        result["legs"][name] = run_leg(
            out_dir,
            name,
            use_layerwise,
            args.protocol,
            args.dram_size,
            args.model,
            args.scripts_dir,
            prefetch,
        )
        print(f"[{name}] done error={result['legs'][name].get('error')}", flush=True)

    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] raw measurements in {out_dir}/result.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

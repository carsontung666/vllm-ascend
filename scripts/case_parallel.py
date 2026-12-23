#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parallelism coverage for Mooncake layerwise: matching TP, DCP and PP.

Each leg gets its own pool and server. A cold round computes and stores the
prefixes; a warm round re-sends the same prompts so they come back from the
pool. The cold round is the uncached reference for that exact parallel
configuration, so the warm round's output equality proves the layerwise load
path reproduced the computation under that configuration.

Raw measurements only; ``judge_parallel.py`` produces the verdicts.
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
MODEL_OVERRIDE: str | None = None
LOAD_FORMAT_OVERRIDE: str | None = None
SERVED_NAME = "parallel-probe"
MAX_TOKENS = 32

_BODY = (
    "When attention state is sharded across ranks, an external pool must agree "
    "with the engine about which rank owns which slice of each layer. Explain "
    "what the pool key has to encode for that agreement to hold, and what goes "
    "wrong when a reader assumes a different shard layout than the writer used. "
)
PROMPTS = [f"Parallel case {i}. " + _BODY * 7 for i in range(3)]

# name -> (extra CLI flags, use_layerwise)
# The ``_nonlayerwise`` legs are same-code controls: if a layerwise leg fails on
# this host, the control says whether the failure is specific to layerwise or
# comes from the environment.
LEGS: dict[str, tuple[list[str], bool]] = {
    # tp1 is the single-rank reference for this harness: it answers whether a
    # missed warm round under TP>1 is about rank sharding or about the harness.
    "tp1": (["--tensor-parallel-size", "1"], True),
    "tp2": (["--tensor-parallel-size", "2"], True),
    "dcp2": (["--tensor-parallel-size", "2", "--decode-context-parallel-size", "2"], True),
    "pcp2": (["--tensor-parallel-size", "2", "--prefill-context-parallel-size", "2"], True),
    # Whole-block controls for the TP rows: same code, same prompts, layerwise off.
    "tp1_nonlayerwise": (["--tensor-parallel-size", "1"], False),
    "tp2_nonlayerwise": (["--tensor-parallel-size", "2"], False),
    "pp2_nonlayerwise": (["--pipeline-parallel-size", "2"], False),
    "pcp2_nonlayerwise": (["--tensor-parallel-size", "2", "--prefill-context-parallel-size", "2"], False),
    "pp2": (["--pipeline-parallel-size", "2"], True),
    # Stacked context parallel: PCP and DCP together on one TP group. The
    # design docs scope stacking to Ascend 950, so a refusal here is a result
    # too, not a harness failure.
    "stacked_pcp_dcp": (
        [
            "--tensor-parallel-size",
            "4",
            "--prefill-context-parallel-size",
            "2",
            "--decode-context-parallel-size",
            "2",
        ],
        True,
    ),
    "stacked_pcp_dcp_nonlayerwise": (
        [
            "--tensor-parallel-size",
            "4",
            "--prefill-context-parallel-size",
            "2",
            "--decode-context-parallel-size",
            "2",
        ],
        False,
    ),
    # Uneven layer partition: Qwen3-0.6B has 28 layers and PP=2 splits 14/14
    # by default, so the partition is forced to 13/15 through
    # VLLM_PP_LAYER_PARTITION (honoured by vllm/distributed/utils.py).
    "pp2_uneven": (["--pipeline-parallel-size", "2"], True),
}

# Extra per-leg server environment, merged last.
LEG_ENV: dict[str, dict[str, str]] = {
    "pp2_uneven": {"VLLM_PP_LAYER_PARTITION": "13,15"},
}

# Device-RoCE pin for the Store transfer engine.
#
# Left unset, HIXL derives its own endpoint list and, on this A2 host, settles
# on device HCCS. The Store path has no working HCCS endpoint here, so the
# endpoint carries no IPC key: HCCL then calls aclrtIpcMemImportByKey with an
# empty key, the driver answers 107000 ("invalid value"), every cross-rank put
# fails with -800, and only the rank-local shard of each block reaches the pool.
# A multi-rank leg then stores rank_count-1 shards short of the keys that its
# blocks need and the warm round reports hit_blocks=0.
#
# vllm-ascend already carries this workaround for the same boxes:
# tests/e2e/pull_request/one_card/kv_pool/kv_pool_helpers.py defines
# STORE_ROCE_RESOURCE_CONFIG with the same descriptor and the same two HCCL
# switches, opt-in through QWEN38_POOL_DEVICE_ROCE=1, and its comment names this
# exact signature ("IPC import 107000 (put error -800)").
#
# Pass --no-transport-pin to reproduce the unpinned failure as a negative
# control from this same script.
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


def server_args(port: int, extra_flags: list[str], use_layerwise: bool) -> list[str]:
    return [
        "--trust-remote-code",
        *(["--load-format", LOAD_FORMAT_OVERRIDE] if LOAD_FORMAT_OVERRIDE else []),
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


def settle_pool(metrics_port: int, timeout: float = 60.0) -> dict:
    """Wait until the pool stops growing, then give the fence a moment.

    The cold round's writes are not all visible the instant the last response
    comes back, so a warm round sent immediately can legitimately miss.
    """
    last = None
    stable = 0
    deadline = time.time() + timeout
    while time.time() < deadline:
        counters = master_counters(metrics_port)
        current = counters.get("master_key_count")
        stable = stable + 1 if current == last and current else 0
        last = current
        if stable >= 2:
            break
        time.sleep(2.0)
    time.sleep(5.0)
    return {"master_key_count": last, "stable_polls": stable, "waited": True}


def run_leg(
    out_dir: Path,
    name: str,
    extra_flags: list[str],
    use_layerwise: bool,
    scripts_dir: str,
    transport_pin: bool,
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
        "flags": extra_flags,
        "use_layerwise": use_layerwise,
        "transport_pin": transport_pin,
        "leg_env": LEG_ENV.get(name, {}),
    }
    try:
        with SingleNodeMooncakeManager(pool_config, f"lw14144-{name}") as pool:
            record["master_before"] = master_counters(pool_config.metrics_port)
            env = {
                **pool.server_envs,
                **(TRANSPORT_ENV if transport_pin else {}),
                **LEG_ENV.get(name, {}),
                "LW_TRACE_FILE": str(trace_prefix),
                "PYTHONPATH": os.pathsep.join(
                    [scripts_dir, *(p for p in (os.environ.get("PYTHONPATH"),) if p)]
                ),
            }
            port = get_open_port()
            with RemoteOpenAIServer(
                maybe_model_redirect(MODEL_OVERRIDE or MODEL),
                server_args(port, extra_flags, use_layerwise),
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
        json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted(glob.glob(f"{trace_prefix}.*.json"))
    ]
    (leg_dir / "leg.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scripts-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--legs", default=",".join(LEGS))
    # DCP is refused on GQA and MQA models, so those legs need an MLA config.
    parser.add_argument("--model", default=None)
    parser.add_argument("--load-format", default=None)
    parser.add_argument(
        "--no-transport-pin",
        action="store_true",
        help="do not pin the Store engine to device RoCE (negative control)",
    )
    args = parser.parse_args()
    global MODEL_OVERRIDE, LOAD_FORMAT_OVERRIDE
    MODEL_OVERRIDE = args.model
    LOAD_FORMAT_OVERRIDE = args.load_format
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {
        "case": "B7-PARALLEL",
        "model": MODEL_OVERRIDE or MODEL,
        "load_format": LOAD_FORMAT_OVERRIDE,
        "backend": "mooncake",
        "prompts": len(PROMPTS),
        "transport_pin": not args.no_transport_pin,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "legs": {},
    }
    for name in args.legs.split(","):
        name = name.strip()
        if not name:
            continue
        print(f"[{name}] starting", flush=True)
        flags, use_layerwise = LEGS[name]
        result["legs"][name] = run_leg(
            out_dir,
            name,
            flags,
            use_layerwise,
            args.scripts_dir,
            not args.no_transport_pin,
        )
        print(f"[{name}] done error={result['legs'][name].get('error')}", flush=True)

    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] raw measurements in {out_dir}/result.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

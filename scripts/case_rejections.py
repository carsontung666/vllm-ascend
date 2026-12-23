#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Startup rejection probes for the layerwise contract.

Each case starts a real vLLM engine on the NPU with one conflicting option and
captures: the exit status, the complete stderr/stdout (so the stack trace is
archived verbatim), and the probe counters that show whether the KV-pool
backend was initialised, whether a KV transfer thread was built or started, and
whether a per-layer hook was reached.

Raw measurements only; ``judge_rejections.py`` produces the verdicts.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager

MODEL = "Qwen/Qwen3-0.6B"

BASE_ENGINE = {
    "model": MODEL,
    "max_model_len": 512,
    "max_num_batched_tokens": 512,
    "gpu_memory_utilization": 0.4,
    "enforce_eager": True,
    "trust_remote_code": True,
    "enable_prefix_caching": False,
}

# name, kv_role, extra_config, engine overrides, expected message fragment
CASES: list[tuple[str, str, dict, dict, str]] = [
    (
        "R01-yuanrong-layerwise",
        "kv_both",
        {"backend": "yuanrong", "use_layerwise": True, "lookup_rpc_port": "0"},
        {},
        "does not support layerwise KV pooling",
    ),
    (
        "R02-memfabric-layerwise",
        "kv_both",
        {"backend": "mooncake_memfabric", "use_layerwise": True, "lookup_rpc_port": "0"},
        {},
        "does not support layerwise KV pooling",
    ),
    (
        "R03-prefetch-zero",
        "kv_both",
        {"backend": "mooncake", "use_layerwise": True, "lookup_rpc_port": "0", "layerwise_prefetch_layers": 0},
        {},
        "layerwise_prefetch_layers must be at least 1",
    ),
    (
        "R04-prefetch-float-string",
        "kv_both",
        {"backend": "mooncake", "use_layerwise": True, "lookup_rpc_port": "0", "layerwise_prefetch_layers": "1.5"},
        {},
        "layerwise_prefetch_layers must be a positive integer",
    ),
    (
        "R05-prefetch-bool",
        "kv_both",
        {"backend": "mooncake", "use_layerwise": True, "lookup_rpc_port": "0", "layerwise_prefetch_layers": True},
        {},
        "layerwise_prefetch_layers must be a positive integer, got bool",
    ),
    (
        "R06-tp-mismatch-layerwise",
        "kv_consumer",
        {"backend": "mooncake", "use_layerwise": True, "lookup_rpc_port": "0", "prefill_tp_size": 2},
        {},
        "is not supported with layerwise KV transfer",
    ),
    (
        "R07-dcp-mismatch-layerwise",
        "kv_consumer",
        {"backend": "mooncake", "use_layerwise": True, "lookup_rpc_port": "0", "prefill_dcp_size": 2},
        {},
        "Decode-context-parallel mismatch in PD-disaggregation",
    ),
    (
        "R08-reuse-on-non-producer",
        "kv_consumer",
        {
            "backend": "mooncake",
            "use_layerwise": True,
            "lookup_rpc_port": "0",
            "layerwise_num_shared_buffers": 4,
        },
        {},
        "requires kv_role=kv_producer",
    ),
    (
        "R09-shared-pool-carries-layerwise-config",
        "kv_producer",
        {
            "backend": "memcache",
            "lookup_rpc_port": "0",
            "store_tp_size": 1,
            "cache_prefix": "lw14144-probe",
            "layerwise_prefetch_layers": 2,
        },
        {},
        "Shared pool buffer reuse requires separate lifetime validation",
    ),
    (
        "R10-kvpp-mooncake-dcp",
        "kv_both",
        {"backend": "mooncake", "use_layerwise": True, "lookup_rpc_port": "0"},
        {
            # DCP needs an MLA model. On a GQA model vLLM refuses first, because
            # decode context parallelism for GQA/MQA wants tensor-parallel-size
            # above the model's KV head count, so the AscendStore check is never
            # reached. That is a property of the model, not of the host. A
            # config-only MLA directory with dummy weights skips that branch
            # (model.py checks ``and not self.use_mla``) and reaches the
            # AscendStore rejection on two cards.
            "model": "/evidence/models/mla-tiny4",
            "load_format": "dummy",
            "tensor_parallel_size": 2,
            "decode_context_parallel_size": 2,
            "additional_config": {"enable_kvpp": True},
        },
        # vllm_ascend/ascend_config.py refuses KVPP together with DCP for every
        # backend, before AscendStore is consulted, so the Mooncake-specific
        # message cannot be produced from a user configuration at all. The row
        # is still a genuine initialization-time rejection that names both
        # conflicting options, which is what the matrix claims; the
        # Mooncake-specific branch is pinned by the unit test instead.
        "KVPP and DCP cannot be enabled at the same time.",
    ),
    (
        "R11-hisparse-layerwise",
        "kv_both",
        {
            "backend": "mooncake",
            "use_layerwise": True,
            "lookup_rpc_port": "0",
            "load_async": True,
            # The upstream gate refuses HiSparse unless it sits beside a
            # HiSparseConnector with host_pool_gib, and its error names
            # MultiConnector as the way to combine the two. Without this the
            # run stops at "HiSparse requires a KV transfer config with
            # HiSparseConnector and host_pool_gib" and never reaches the
            # AscendStore-level check this case is about.
            "_kv_transfer": {
                "kv_connector": "MultiConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "connectors": [
                        {
                            "kv_connector": "HiSparseConnector",
                            "kv_role": "kv_both",
                            "kv_connector_extra_config": {"host_pool_gib": 1},
                        },
                        {
                            "kv_connector": "AscendStoreConnector",
                            "kv_role": "kv_both",
                            "kv_connector_extra_config": {
                                "backend": "mooncake",
                                "use_layerwise": True,
                                "lookup_rpc_port": "0",
                                "load_async": True,
                            },
                        },
                    ]
                },
            },
        },
        {
            # HiSparse is gated upstream on the config declaring index_topk
            # (or indexer_budget). A plain GQA model has neither, so vLLM
            # refuses before AscendStore is consulted. This deepseek_v32
            # directory declares index_topk 128, which Ascend HiSparse SFA
            # requires ("top-k to be divisible by 128"); at 64 the run stops
            # there instead. The first attempt used a hand-written deepseek_v41
            # directory, which is not a registered model type.
            "model": "/evidence/models/sfa-topk128",
            "load_format": "dummy",
            "attention_config": {"hisparse_config": {"eager_host_mirror": True}},
        },
        "HiSparse with AscendStore has incompatible configuration",
    ),
]

CHILD = """
import json, sys
from vllm import LLM
from vllm.config import KVTransferConfig

spec = json.loads(sys.argv[1])
engine = dict(spec["engine"])
override = spec.get("kv_transfer")
if override:
    engine["kv_transfer_config"] = KVTransferConfig(**override)
else:
    engine["kv_transfer_config"] = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_role=spec["kv_role"],
        kv_connector_extra_config=spec["extra"],
    )
LLM(**engine)
print("ENGINE-STARTED-UNEXPECTEDLY")
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scripts-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument(
        "--cases",
        default="",
        help="comma separated case-name prefixes; empty runs the whole set",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool_config = MooncakeKVPoolConfig(
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": "512MB",
            "local_buffer_size": "256MB",
        },
    )

    result: dict = {
        "case": "C-REJECT",
        "model": MODEL,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cases": [],
    }

    with SingleNodeMooncakeManager(pool_config, "lw14144-reject") as pool:
        selected = [c.strip() for c in args.cases.split(",") if c.strip()]
        for name, kv_role, extra, engine_overrides, expected in CASES:
            if selected and not any(name.startswith(prefix) for prefix in selected):
                continue
            case_dir = out_dir / name
            case_dir.mkdir(parents=True, exist_ok=True)
            probe_prefix = case_dir / "probe"
            spec = {
                "engine": {**BASE_ENGINE, **engine_overrides},
                "kv_role": kv_role,
                "extra": {k: v for k, v in extra.items() if k != "_kv_transfer"},
                "kv_transfer": extra.get("_kv_transfer"),
            }
            env = {
                **os.environ,
                **pool.server_envs,
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "LW_PROBE_FILE": str(probe_prefix),
                "PYTHONPATH": os.pathsep.join(
                    [args.scripts_dir, *(p for p in (os.environ.get("PYTHONPATH"),) if p)]
                ),
            }
            started = time.time()
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", CHILD, json.dumps(spec)],
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                    env=env,
                )
                returncode, output = proc.returncode, proc.stdout + proc.stderr
                timed_out = False
            except subprocess.TimeoutExpired as error:
                returncode, timed_out = None, True
                output = (error.stdout or "") + (error.stderr or "")
            (case_dir / "child.log").write_text(output, encoding="utf-8")

            probes = []
            for path in sorted(glob.glob(f"{probe_prefix}.*.json")):
                probes.append(json.loads(Path(path).read_text(encoding="utf-8")))

            record = {
                "name": name,
                "kv_role": kv_role,
                "extra": {k: v for k, v in extra.items()},
                "engine_overrides": engine_overrides,
                "expected_message": expected,
                "returncode": returncode,
                "timed_out": timed_out,
                "elapsed_seconds": round(time.time() - started, 1),
                "engine_started_marker": "ENGINE-STARTED-UNEXPECTEDLY" in output,
                "expected_message_present": expected in output,
                "output_tail": output[-4000:],
                "probes": probes,
            }
            result["cases"].append(record)
            print(
                f"[{name}] rc={returncode} matched={record['expected_message_present']} "
                f"started={record['engine_started_marker']} {record['elapsed_seconds']}s",
                flush=True,
            )

    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] raw measurements in {out_dir}/result.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

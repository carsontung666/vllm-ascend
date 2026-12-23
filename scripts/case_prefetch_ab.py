#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare layerwise_prefetch_layers=1 (the contract default) against a pinned 2.

Per depth: one server, two attempts, each attempt a cold round (prompts unseen
by the pool) followed by a warm round (the same prompts, served from the pool).
Collects wall time, token counts, peak device HBM sampled during the run, and
the pool counters that stand in for in-flight metadata and backend resources.

Raw measurements only; ``judge_prefetch_ab.py`` reports the comparison.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import RemoteOpenAIServer

MODEL = "Qwen/Qwen3-0.6B"
SERVED_NAME = "prefetch-ab"
MAX_TOKENS = 32
REQUESTS_PER_ROUND = 8
ATTEMPTS = 2
DEPTHS = (1, 2)

_BODY = (
    "A key value cache pool stores attention tensors outside the accelerator so "
    "that a later request sharing a prefix can load them instead of recomputing. "
    "Explain the ordering constraints that make a per layer transfer safe, the "
    "point at which a layer becomes readable, and how an implementation bounds "
    "the number of transfers that may be in flight at one time. Describe the "
    "trade off between a deeper prefetch window and the memory it pins. "
)


def prompt(attempt: int, index: int) -> str:
    # The leading marker keeps each attempt's prefixes distinct in the pool.
    return f"Case {attempt}-{index}. " + _BODY * 3


def server_args(port: int, depth: int) -> list[str]:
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
        "4",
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
                "kv_connector_extra_config": {
                    "lookup_rpc_port": "0",
                    "backend": "mooncake",
                    "use_layerwise": True,
                    "layerwise_prefetch_layers": depth,
                },
            }
        ),
    ]


class HbmSampler:
    """Sample per-device HBM use from npu-smi; report the peak seen.

    Not a Thread subclass on purpose: ``Thread._stop`` is an internal method,
    and shadowing it with an Event breaks thread teardown.
    """

    PATTERN = re.compile(r"(\d+)\s*/\s*(\d+)\s*\|")

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mb = 0
        self.samples = 0

    def sample_once(self) -> int:
        try:
            output = subprocess.run(
                ["npu-smi", "info"], capture_output=True, text=True, timeout=20
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return self.peak_mb
        for used, total in self.PATTERN.findall(output):
            if int(total) > 1024:  # the HBM column, not the zero-sized ones
                self.peak_mb = max(self.peak_mb, int(used))
        self.samples += 1
        return self.peak_mb

    def _loop(self) -> None:
        while not self._done.is_set():
            self.sample_once()
            self._done.wait(self.interval)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="hbm-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=10)


def completion(url_root: str, text: str) -> dict:
    started = time.time()
    response = requests.post(
        url_root + "/v1/completions",
        json={"model": SERVED_NAME, "prompt": text, "temperature": 0, "max_tokens": MAX_TOKENS},
        timeout=300,
    )
    response.raise_for_status()
    payload = response.json()
    return {
        "latency_s": round(time.time() - started, 4),
        "prompt_tokens": payload["usage"]["prompt_tokens"],
        "completion_tokens": payload["usage"]["completion_tokens"],
    }


def vllm_counters(server) -> dict:
    response = requests.get(server.url_for("metrics"), timeout=30)
    response.raise_for_status()
    wanted = (
        "vllm:external_prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:ascend_store_load_get_keys_total",
        "vllm:ascend_store_delayed_release_blocks",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
    )
    out = {name: 0.0 for name in wanted}
    for line in response.text.splitlines():
        for name in wanted:
            if line.startswith(name + "{") or line.startswith(name + " "):
                out[name] += float(line.split()[-1])
    return out


def master_counters(port: int) -> dict:
    try:
        response = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=10)
        response.raise_for_status()
    except requests.RequestException as error:
        return {"error": str(error)}
    wanted_prefixes = (
        "master_key_count",
        "master_allocated_bytes",
        "master_total_capacity_bytes",
        "master_soft_pin_key_count",
        "master_evicted_key_count",
        "master_batch_put_end_items_total",
        "master_batch_exist_key_items_total",
        "master_batch_get_replica_list_items_total",
        "mem_cache_hit_nums_",
        "mem_cache_hit_bytes_total",
        "total_get_nums_",
        "valid_get_nums_",
    )
    out: dict[str, float] = {}
    for line in response.text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 2 or parts[0] not in wanted_prefixes:
            continue
        try:
            out[parts[0]] = float(parts[-1])
        except ValueError:
            continue
    return out


def run_round(server, pool_port: int, attempt: int, label: str) -> dict:
    before_vllm = vllm_counters(server)
    before_master = master_counters(pool_port)
    started = time.time()
    requests_log = [completion(server.url_root, prompt(attempt, i)) for i in range(REQUESTS_PER_ROUND)]
    elapsed = time.time() - started
    after_vllm = vllm_counters(server)
    after_master = master_counters(pool_port)
    completion_tokens = sum(r["completion_tokens"] for r in requests_log)
    prompt_tokens = sum(r["prompt_tokens"] for r in requests_log)
    return {
        "label": label,
        "attempt": attempt,
        "elapsed_s": round(elapsed, 4),
        "requests": requests_log,
        "mean_latency_s": round(sum(r["latency_s"] for r in requests_log) / len(requests_log), 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "throughput_tokens_per_s": round((prompt_tokens + completion_tokens) / elapsed, 2),
        "vllm_before": before_vllm,
        "vllm_after": after_vllm,
        "master_before": before_master,
        "master_after": after_master,
    }


def run_depth(out_dir: Path, depth: int) -> dict:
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
    record: dict = {"prefetch_layers": depth, "rounds": []}
    sampler = HbmSampler()
    with SingleNodeMooncakeManager(pool_config, f"lw14144-prefetch{depth}") as pool:
        record["master_at_start"] = master_counters(pool_config.metrics_port)
        port = get_open_port()
        with RemoteOpenAIServer(
            maybe_model_redirect(MODEL),
            server_args(port, depth),
            server_port=port,
            auto_port=False,
            env_dict=dict(pool.server_envs),
        ) as server:
            record["hbm_idle_mb"] = _one_hbm_sample()
            sampler.start()
            for attempt in range(1, ATTEMPTS + 1):
                record["rounds"].append(run_round(server, pool_config.metrics_port, attempt, "cold"))
                record["rounds"].append(run_round(server, pool_config.metrics_port, attempt, "warm"))
            sampler.stop()
            record["hbm_peak_mb"] = sampler.peak_mb
            record["hbm_samples"] = sampler.samples
        record["master_at_end"] = master_counters(pool_config.metrics_port)
    (out_dir / f"depth{depth}.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return record


def _one_hbm_sample() -> int:
    return HbmSampler().sample_once()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scripts-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {
        "case": "A4-PREFETCH-AB",
        "model": MODEL,
        "requests_per_round": REQUESTS_PER_ROUND,
        "attempts": ATTEMPTS,
        "max_tokens": MAX_TOKENS,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "depths": {},
    }
    for depth in DEPTHS:
        print(f"[depth {depth}] starting", flush=True)
        result["depths"][str(depth)] = run_depth(out_dir, depth)
        print(f"[depth {depth}] done", flush=True)

    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] raw measurements in {out_dir}/result.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

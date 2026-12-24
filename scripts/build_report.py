#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble the verification report from the archived runs.

Verdicts are read out of each run's ``verdict.txt`` rather than retyped, so the
report cannot drift from the artifacts. The matrix rows below name which case
carries the evidence for each combination; rows with no local case are marked
BLOCKED with the reason.
"""

import argparse
import re
import sys
from pathlib import Path

# combination, local evidence case (or None), note
MATRIX: list[tuple[str, str, str | None, str]] = [
    # group, combination, case, note
    ("Backend", "`mooncake` (block-key plane), `use_layerwise=true`", "A-GQA-01-RB2", ""),
    ("Backend", "`memcache` (GVA plane), `use_layerwise=true`", "D-MEMCACHE-RB2",
     "`ock.mmc.local_service.protocol` is hardware specific. An earlier attempt here "
     "used `device_sdma`, which is the A3 value: on this A2 host the SDK answers "
     "\"dram segment does not support sdma in current environment\". The repo's own "
     "troubleshooting guide gives A2 `device_rdma`, `host_rdma` or `host_tcp` and says "
     "explicitly not to use `device_sdma`. This case runs `host_tcp`. Memcache has no "
     "counter equivalent to mooncake's `master_key_count`, so the store dimension is "
     "judged the way the repo's own memcache tests judge it: a warm external hit with "
     "local prefix caching off is only reachable if the cold round wrote"),
    ("Backend", "`yuanrong` + `use_layerwise=true` rejected", "C-REJECT-ALL-RB2", "case R01"),
    ("Backend", "`mooncake_memfabric` + `use_layerwise=true` rejected", "C-REJECT-ALL-RB2", "case R02"),
    ("KV role", "`kv_producer` stores layerwise", "B5-ROLES-RB2",
     "legs `producer-store` and `producer-output`, both PASS: `master_key_count` goes "
     "0 -> 4 with `save_kv_layer` firing 3403 times, and the greedy text matches the "
     "uncached baseline. The run-level `PARTIAL` in the status column is inherited from "
     "the two consumer legs in the same run, which the HDK guard blocks; it is not a "
     "qualification on this row"),
    ("KV role", "`kv_consumer` loads layerwise, writes nothing", "B5-ROLES-RB2",
     "leg `consumer`: BLOCKED on this host. vLLM-Ascend's own guard refuses it with "
     "\"Decode KV pooling requires HDK 26.1.0 or later on non-A5 devices\"; `npu-smi` "
     "reports 25.5.1 here. This is a hard environment limit, not a patch defect"),
    ("KV role", "`kv_consumer` + `save_decode_cache=true` writes back", "B5-ROLES-RB2",
     "leg `consumer_writeback`: BLOCKED by the same HDK guard"),
    ("KV role", "`kv_both`", "A-GQA-01-RB2", ""),
    ("KV role", "roles on `memcache`", "D-MEMCACHE-RB2",
     "the `kv_both` role is covered by this case; the consumer roles stay blocked by the "
     "same HDK 25.5.1 guard as the mooncake consumer rows"),
    ("Attention", "`attention_v1` plain GQA", "A-GQA-01-RB2",
     "hook path proven at runtime, not inferred"),
    ("Attention", "`mla_v1` representative model", "A-MLA-RB2",
     "config-only DeepSeek-V2-Lite directory (4 layers) with `--load-format dummy`. The "
     "AscendStore path moves KV bytes and never reads a weight value, so random weights "
     "do not weaken the store, fetch or hook evidence. The one criterion dropped is "
     "output equality, which is meaningless without trained weights; `result.json` "
     "records that with `output_equality_checked`"),
    ("Attention", "`sfa_v1` representative model", "A-SFA-V32-RB2",
     "Layerwise save and load on an SFA model, with the backend named in the log: "
     "`ASCEND_SFA` on 4 attention layers and `ASCEND_SFA_INDEXER` on 8, so this is not an "
     "MLA fallback wearing a sparse config. load=307 save=306, pool keys 0 -> 3 at 720896 "
     "bytes each, external hits +384, local 0. The control at `use_layerwise=false` reaches "
     "the same key count and byte size. The indexer `k_cache` entries also cover the "
     "sparse non-AttentionSpec cache row. `deepseek_v41` is not a registered model type; "
     "the registered sparse types are `deepseek_v32` and `deepseek_v4`, and this probe "
     "uses `deepseek_v32`."),
    ("Attention", "GLM MoE DSA representative model", "A-GLMDSA-RB2",
     "Layerwise save and load on `AscendGlmMoeDsaForCausalLM`: load=235 save=234, keys "
     "0 -> 3 at 720896 bytes, external +384, local 0, control CONTROL-OK. Counted as a "
     "second model for the SFA row, not as DSA evidence: the log shows this build selects "
     "`ASCEND_SFA` and `ASCEND_SFA_INDEXER` for it, not a separate DSA backend."),
    ("Attention", "DSA (`dsa_v1`, `dsa_v41`)", "A-DSA-V4-RB2",
     "NOT RUN HERE, and the config-only route cannot reach it. Three probes narrowed the "
     "cause, each constraint stated by the kernel: `quant_lightning_indexer` wants "
     "`num_heads_q` of 32 or 64 (got 4), the `Compressor_0` tiling function wants "
     "`hiddenSize` within [1k, 10k] and 512-aligned (got 256), and at 32 heads with "
     "`hidden_size` 1024 it reaches `aclnnTransposeBatchMatMul` and fails to launch with "
     "507018. The repo's own coverage explains it: `tests/e2e/pull_request/four_card/"
     "test_deepseek_v4.py` runs this architecture only as the real w4a8 checkpoint "
     "`gdydems/DeepSeek-V4-Flash-w4a8-mtp` at TP=4, so unquantized bfloat16 at TP=1 is not "
     "a combination these kernels were written for. Fetching that checkpoint is not "
     "possible here either: it is not cached, the root filesystem is at 99 percent, and the "
     "HF API answers 401 for it without credentials. The three probe runs are archived. "
     "The combination itself is not unevidenced: that same `test_deepseek_v4.py` sets "
     "`\"use_layerwise\": True` on the Mooncake plane, so DSA with layerwise pooling is "
     "covered by the four-card suite on hardware that can fetch the checkpoint."),
    ("Attention", "DSA (`dsa_v41_flashmla`)", "X-FLASHMLA-CAP",
     "HARD BLOCK, and probed rather than asserted. The flashmla KV layout is selected only "
     "when the detected hardware profile grants `DSV41_PACKED_CACHE` "
     "(`models/deepseek_v41/cache_config.py:108,115,117` via `uses_a5_packed_cache()` at "
     "`:60`), and that capability is listed in exactly one profile, "
     "`AscendDeviceType.A5` (`device/hardware_profile.py:588`, inside the profile opened "
     "at `:553`). `scripts/probe_flashmla_capability.py` asks this host and gets "
     "`device_type: AscendDeviceType.A2`, `dsv41_packed_cache: false`, so no launch "
     "configuration reaches the row. The backend does call both hooks directly, same as "
     "the other DSA variants, so the gap is the hardware, not the code path. An earlier "
     "version of this note also claimed Ascend 950 and TP=PP=PCP=DCP=1 were required; the "
     "capability gate is the part that is verified here, and the rest is dropped"),
    ("Attention", "GDN / QSA / KDA hybrid hooks", "A-HYBRID-XINST2-RB2",
     "GDN only, and from the writer leg, which passed; the run-level FAIL in the status "
     "column belongs to that run's reader leg, covered on the hybrid row. The Qwen3-Next "
     "probe runs 6 `GDN_ATTN` layers "
     "(`model.layers.[0-2, 4-6].linear_attn`) beside 2 `CUSTOM` attention layers, and the "
     "layerwise worker's save hook fired 386 times with 16 keys landing in the pool, so "
     "GDN layers take part in the pooled layerwise path. The trace aggregates per "
     "connector method rather than per layer, so a GDN-only count cannot be separated out. "
     "QSA and KDA have no run here: QSA needs a `qwen4_exp` checkpoint and KDA a Kimi or "
     "GLM one, and neither is reachable as a config-only directory. KDA with layerwise is "
     "covered in the repo by `tests/e2e/pull_request/four_card/test_glm5_3_flash.py`, "
     "which sets `\"use_layerwise\": True` on the Memcache plane."),
    ("Cache layout", "single KV cache group", "A-GQA-01-RB2", ""),
    ("Cache layout", "hybrid / multiple cache groups", "A-HYBRID-XINST2-RB2",
     "The write path is proven and the run is genuinely hybrid: `run.log` records "
     "4 KV cache groups, and the writer stores 16 keys, which is 4 prompts times 4 groups. "
     "The read side is not proven. Hybrid needs `mamba_cache_mode=align`, which "
     "`get_mamba_cache_mode` ties to `enable_prefix_caching`, and vLLM refuses "
     "`--mamba-block-size` unless prefix caching is on, so the other cases' control "
     "(prefix caching off, therefore a warm hit can only be a pool read) is unavailable "
     "here. The substitute control was a second fresh instance on the same pool. It "
     "credits 0 external hits although its keys are identical to the stored ones: it "
     "re-puts 16 items, matching its 16 keys, and `master_key_count` does not move. The same result appears on a "
     "non-hybrid MLA model with prefix caching on and off (runs `X-XINST-MLA-RB2`, "
     "`X-XINST-MLA-NOPC-RB2`, 20 keys each, both re-measured on the rebased commit), so this is not a hybrid "
     "property and not a layerwise one, since the `use_layerwise=false` legs behave the same. The judge marks "
     "that non-layerwise reader `CONTROL-WEAK` in all three runs, so this row is reported as inconclusive "
     "rather than as a layerwise defect. Cross-instance reuse proper goes "
     "through the producer and consumer role pair, which the HDK 25.5.1 `kv_consumer` "
     "guard blocks on this host, recorded on the roles row. An earlier attempt, "
     "`A-HYBRID-XINST`, stored nothing at all: its 175-token prompts were shorter than the "
     "640-token `hash_block_size` this model gets, so no whole block was cacheable. Older "
     "runs `A-HYBRID`, `A-HYBRID-BS64` and `A-HYBRID-BS256` hit "
     "`block_size must be divisible by hash_block_size`, which `--mamba-block-size` "
     "equal to `--block-size` resolves."),
    ("Cache layout", "MTP draft caches", "A-MTP-SFA-RB2",
     "A `deepseek_v32` probe with `num_nextn_predict_layers: 1` and "
     "`--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":1}`. The draft "
     "block is in the graph and the log names it: `ASCEND_SFA` on "
     "`model.layers.[4].mtp_block.self_attn.mla_attn` and `ASCEND_SFA_INDEXER` on that "
     "block's two indexer caches, alongside the 4 main layers. Its KV reaches the pool: "
     "`bytes_per_key` is 901120 against 720896 for the same model without the draft layer, "
     "a ratio of exactly 5/4. load=371 save=371, external +384, local 0, control "
     "CONTROL-OK. The earlier `A-MTP` run in this archive also passed but is not cited, "
     "because its config carried no draft layer and the speculative flag changed nothing."),
    ("Cache layout", "HiSparse + layerwise rejected", "C-REJECT-ALL-RB2",
     "case R11. The rejection names the expected reason, `requires whole-block transfers "
     "with kv_role=kv_both`, which is the `use_layerwise=true` branch. Reaching it took "
     "three corrections, each constraint stated by the code that refused: the first probe "
     "used a hand-written `deepseek_v41` directory, which is not a registered model type; "
     "a `deepseek_v32` directory then stopped at the upstream gate, "
     "`HiSparse requires a KV transfer config with HiSparseConnector and host_pool_gib`, "
     "whose own message names MultiConnector as the way to combine the two; nesting both "
     "connectors then stopped at `Ascend HiSparse SFA requires top-k to be divisible by "
     "128`, so the probe config declares `index_topk` 128."),
    ("Cache layout", "buffer reuse on a non-producer rejected", "C-REJECT-ALL-RB2", "case R08"),
    ("Cache layout", "buffer reuse accepted on `kv_producer`", "A-REUSE-GLM-RB2",
     "`kv_producer` with `layerwise_num_shared_buffers: 2` on a `glm_moe_dsa` probe, one "
     "of the model types the reuse registry carries. The layout engaged rather than being "
     "skipped, and the worker says so: `Layerwise reuse uses one 25721929728-byte device "
     "backing; independent layers=[0]`. The key scheme differs from the same model without "
     "reuse, 51 keys against 3, and the hook count drops from 272 to 236 because the "
     "buffers are shared. External hits +384, local 0, control CONTROL-OK. The count must "
     "stay strictly below the eligible layer count or `plan_layerwise_cache_reuse` returns "
     "None and the layout is skipped silently."),
    ("Cache layout", "shared pool carrying layerwise config rejected", "C-REJECT-ALL-RB2", "case R09"),
    ("Parallelism", "single rank reference (TP=1)", "B7-PARALLEL-GQA-RB2",
     "leg `tp1`: 9 keys, 14680064 bytes per key, 1152 external hit tokens, 0 local"),
    ("Parallelism", "matching TP between pool peers (TP=2)", "B7-PARALLEL-GQA-RB2",
     "leg `tp2`: 18 keys, 7340032 bytes per key, 1152 external hit tokens, 0 local. Keys "
     "are per (block, rank), and the totals agree exactly: 18 x 7340032 = 9 x 14680064. "
     "An earlier round recorded this row as FAIL; that was a harness defect, not a "
     "finding. Without an explicit transport descriptor HIXL derives its own endpoint "
     "list and settles on device HCCS, which this A2 host does not support for the Store "
     "path, so the endpoint carried no IPC key and every cross-rank put failed with "
     "`aclrtIpcMemImportByKey ... 107000` and `-800`. The repo already carries the same "
     "workaround for the same boxes in "
     "`tests/e2e/pull_request/one_card/kv_pool/kv_pool_helpers.py`. `case_parallel.py` "
     "now pins `roce:device` itself, and `--no-transport-pin` reproduces the old failure "
     "as a control"),
    ("Parallelism", "TP mismatch rejected", "C-REJECT-ALL-RB2", "case R06"),
    ("Controls", "whole-block transfer at TP=1, TP=2, PP=2 and PCP=2", "B7-PARALLEL-GQA-RB2",
     "the four `_nonlayerwise` legs, same code and same prompts with layerwise off. Each "
     "stores its full key count and hits +1152 external tokens, so the controls clear the "
     "host for every layerwise leg they control for. In the earlier round these controls "
     "were themselves degraded at +384, which is what made that round unreadable"),
    ("Parallelism", "DCP with matching sizes", "B7-DCP-MLA2-RB2",
     "leg `dcp2` at TP=2 with DCP=2 on an MLA config: load=1445 save=1444, 6 keys, 768 "
     "external hit tokens, 0 local, and the warm answers match the cold ones. The earlier "
     "attempt in `B7-PARALLEL-ROCE` was BLOCKED for a reason that belongs to the probe "
     "model, not to this patch: vLLM refuses DCP on GQA and MQA models with this attention "
     "backend, and that run used Qwen3-0.6B."),
    ("Parallelism", "PCP with matching sizes (PCP=2)", "B7-PARALLEL-GQA-RB2",
     "leg `pcp2`: 18 keys, 1152 external hit tokens, 0 local"),
    ("Parallelism", "PCP / DCP mismatch rejected", "C-REJECT-ALL-RB2", "case R07"),
    ("Parallelism", "PP (even partitions, PP=2)", "B7-PARALLEL-GQA-RB2",
     "leg `pp2`: 18 keys, 1152 external hit tokens, 0 local"),
    ("Parallelism", "PP with uneven partitions", "B7-PP-UNEVEN-RB2",
     "leg `pp2_uneven`: `VLLM_PP_LAYER_PARTITION=13,15` against Qwen3-0.6B's 28 layers, "
     "which otherwise splits 14/14. The partition is not assumed: the run log records "
     "`num_layers=13` and `num_layers=15`, one per stage, and `leg.json` records the "
     "environment variable. 18 keys, 1152 external hit tokens, 0 local"),
    ("Parallelism", "PCP and DCP enabled together", "B7-STACKED-MLA2-RB2",
     "This row changed the PR. First, what the code actually does: stacked CP is not "
     "unimplemented. `backend/mooncake_backend.py:336-342` validates it and rejects two "
     "geometries by name, when `decode_context_parallel_size` is neither "
     "`prefill_context_parallel_size` nor that times `tensor_parallel_size`, and when the "
     "model is not `use_mla=true`; there is also a dedicated stacked key namespace, "
     "`stacked_cp_layout_namespace`. So the earlier wording `Not supported` was itself "
     "wrong, in the opposite direction from the wording it replaced. "
     "TP=4 with PCP=2 and DCP=2 on an MLA config clears both of those checks. The "
     "layerwise hooks then fire hard, load=4839 save=4837, 6 keys are written, and the "
     "warm round credits 0 external hits. The `use_layerwise=false` control on the same "
     "geometry reads its 6 keys back at +768, so the host and the geometry are fine and "
     "only the layerwise read is missing. Nothing is raised and nothing is logged: pooling "
     "just stops, which is the worst shape for an operator. This has now reproduced in "
     "seven runs across three bases, always exactly 6 keys written and always 0 external "
     "hits; only the hook counts move (4839 to 5864). "
     "The PR originally carried one row reading `PCP / DCP with matching sizes across "
     "P/D: Supported`, which this run makes an over-claim. The matrix now splits it into "
     "PCP or DCP alone (Supported, evidenced by `pcp2` at +1152 in `B7-PARALLEL-GQA-RB2` "
     "and by `B7-DCP-MLA2-RB2` at +768) and the two together, which the row states as "
     "rejected unless MLA and DCP spans PCP or PCP x TP, with an accepted geometry then "
     "pooling nothing. An earlier reading of this called it a documentation conflict "
     "against `feature_matrix.md:45`. That was wrong twice over: the bullet is scoped to "
     "Decode Context Parallel and the `pcp2` leg ran with DCP=1, so it is out of scope, "
     "and the bullet independently restricts block-key layerwise DCP to "
     "`prefill_context_parallel_size=1`, which agrees with the new row. The pages that did "
     "assert plain stacked support on the pool side are all inside this diff and are "
     "corrected in it. An earlier attempt on the default Qwen3-0.6B never started, because "
     "vLLM refuses DCP on GQA and MQA models; that run is `B7-STACKED`. "
     "The cause is located and measured, with `scripts/lw_ns_probe.py` in run "
     "`B7-STACKED-NSPARTS-RB2`: the scheduler and "
     "the eight workers derive two different layerwise key namespaces, so every key differs "
     "by its `@layout:` suffix and the all-present hit check matches nothing. Per-component "
     "hashing isolates the field: `cache_hash`, `group_block_sizes`, `resolved_cache_block` "
     "and the group counts agree across all nine processes (`cache_hash=86594445...`, "
     "`interleave=128` for all nine), while `model_hash` splits one against eight: "
     "`5cdf7374...` in the scheduler, `7536b7bd...` in every worker, giving namespaces "
     "`mooncake-cp-v1:1355c520...` and `mooncake-cp-v1:e9053aae...`. Those digests came "
     "out byte-identical on the rebased commit and on the previous base. "
     "`layerwise_cp_layout_digest` (`backend/layerwise_keys.py:20`) feeds "
     "`hash_config(model_config)` into its identity tuple at `:46`, and that hash is not "
     "process-stable. The pin that exists to compensate, `_ascend_cp_pool_model_hash`, is "
     "read at that line and written in exactly one place in the tree, "
     "`vllm_ascend/models/deepseek_v41/cache_config.py:96`. DeepSeek V4.1 therefore derives "
     "a stable namespace and no other model does. That is a code fact; this archive does "
     "not contain a positive DeepSeek V4.1 stacked run, and the claim is not that V4.1 is "
     "verified working here. It does explain why "
     "`tests/e2e/pull_request/four_card/test_deepseek_v4.py`, the one test covering this "
     "path, cannot catch it. Upstream did not touch `backend/layerwise_keys.py` across the "
     "rebase and the pin still has one writer, so the finding carries over unchanged."),
    ("Parallelism", "KVPP with `load_async=false`", "A-KVPP-MLA-RB2",
     "`--additional-config {\"enable_kvpp\":true}` on an MLA config: layerwise load=341 "
     "save=340, 3 keys at 589824 bytes, external +384, local 0, control CONTROL-OK. Scope "
     "this to what it shows. vLLM's resolved arguments carry `enable_kvpp: True`, so the "
     "flag is accepted and kept, and case R10 in `C-REJECT-ALL` shows the same flag "
     "reaching the validator, because KVPP together with DCP is refused and the error "
     "names both. The product logs nothing when KVPP is active, so this run does not by "
     "itself prove a KVPP-specific data path ran. `load_async=false` is the default and is "
     "hardcoded in layerwise mode in `layerwise/pool_scheduler.py`, so every layerwise run "
     "in this archive already ran with it."),
    ("Parallelism", "KVPP x Mooncake layerwise DCP rejected", "C-REJECT-ALL-RB2",
     "case R10, against a config-only MLA directory so that vLLM's GQA/DCP card rule does "
     "not refuse first. The rejection is real and names both conflicting options, but it "
     "does not come from the Mooncake-specific branch: `vllm_ascend/ascend_config.py` "
     "refuses KVPP together with DCP for every backend with \"KVPP and DCP cannot be "
     "enabled at the same time.\", before AscendStore is consulted. The probe shows "
     "`patched_modules` empty in every process, so the pool was never even imported - a "
     "stronger result than \"no thread was created\". The consequence for the matrix is "
     "that the Mooncake-specific message is unreachable from a user configuration; that "
     "branch is pinned by `test_mooncake_dcp.py::TestMooncakeLayerwiseKvppDcp`, which also "
     "checks that neither DCP nor KVPP alone produces it"),
    ("Deployment", "cross-node 1P1D pool write and read", None,
     "HARD BLOCK: one host, no second node. Note that the decode side would also be "
     "refused here by the HDK 26.1.0 guard already archived in B5-ROLES"),
    ("Config contract", "`layerwise_prefetch_layers` invalid value set", "C-REJECT-ALL-RB2",
     "cases R03 to R05 at runtime; the full value matrix with per-value exception types is in "
     "`tests/ut/distributed/ascend_store/test_layerwise_cache_layout.py`"),
    ("Config contract", "block-key default = 1, explicit override honoured", "A4-PREFETCH-AB-RB2",
     "both depths run; unit coverage in `test_pool_worker.py::TestLayerwiseConfigContract`"),
    ("Config contract", "GVA defaults and explicit override", "D-MEMCACHE-RB2",
     "leg `prefetch_override` pins `layerwise_prefetch_layers=3` against the GVA default, "
     "which is derived from the stage layer count"),
    ("Config contract", "`discard_partial_chunks` default true in both modes",
     "ut:`test_pool_scheduler.py:511`",
     "`TestKVPoolScheduler::test_discard_partial_chunks_resolves_default_true` loops "
     "`use_layerwise` over False and True, and for each asserts the scheduler resolves "
     "`True` from an empty extra config and `False` from an explicit one. Re-run it with "
     "`pytest tests/ut/distributed/ascend_store/test_pool_scheduler.py -k "
     "discard_partial_chunks_resolves_default_true`. Both modes share one scheduler and one "
     "resolution site, `pool_scheduler.py:125`. The `True` literal itself is written in "
     "seven places (`metadata.py:353`, `request_state.py:177`, `shared_transfer.py:158`, "
     "`pool_worker.py:574`, `ascend_store_connector.py:221`, `pool_scheduler.py:125` and "
     "`models/minimax_m3/minimax_m3.py:282`), so the default is consistent today but not "
     "structurally pinned to a single constant. No case script in this archive sets the key, so every "
     "archived run, layerwise and control alike, also ran on that default. Adjacent unit "
     "coverage: `test_metadata.py` parametrizes it True and False against expected token "
     "counts, and `test_hisparse_memcache_registration.py` asserts the HiSparse rejection "
     "when it is false."),
]


def latest_run(runs_dir: Path, case: str) -> Path | None:
    matches = sorted(runs_dir.glob(f"*-{case}"), reverse=True)
    return matches[0] if matches else None


def verdict_lines(run_dir: Path) -> list[str]:
    path = run_dir / "verdict.txt"
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def overall(run_dir: Path) -> str:
    for line in verdict_lines(run_dir):
        if line.startswith("OVERALL:"):
            return line.split(":", 1)[1].strip()
    return "NO VERDICT"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    runs_dir = Path(args.runs)
    cases = sorted({case for _, _, case, _ in MATRIX if case and not case.startswith("ut:")})
    found = {case: latest_run(runs_dir, case) for case in cases}

    table = [
        "| Combination | Verdict of the whole run | Evidence | Notes |",
        "| :--- | :--- | :--- | :--- |",
    ]
    group_seen = set()
    for group, combination, case, note in MATRIX:
        label = combination if group in group_seen else f"**{group}** - {combination}"
        group_seen.add(group)
        if case is None:
            status = "Not verified here"
            evidence = "none"
        elif case.startswith("ut:"):
            # The requirements file lists this item under "unit tests + startup
            # probes" and makes the evidence column "logs + unit tests", so a
            # named passing test is the evidence link for this row.
            status = "PASS (unit test)"
            evidence = case[len("ut:"):]
        else:
            run_dir = found.get(case)
            if run_dir is None:
                status = "Not verified here"
                evidence = f"`{case}` (no run archived)"
            else:
                # Run-level, so a row whose own leg passed can sit under a run
                # verdict of FAIL. The note names the leg; read that for the row.
                status = overall(run_dir)
                evidence = f"`runs/{run_dir.name}/verdict.txt`"
        table.append(f"| {label} | {status} | {evidence} | {note} |")

    per_case = []
    for case in cases:
        run_dir = found.get(case)
        per_case.append(f"### {case}")
        if run_dir is None:
            per_case.append("No run archived.\n")
            continue
        meta = (run_dir / "run_meta.txt")
        per_case.append(f"Archive: `runs/{run_dir.name}/`")
        if meta.exists():
            per_case.append("```")
            per_case.append(meta.read_text(encoding="utf-8").strip())
            per_case.append("```")
        per_case.append("Re-derive the verdict from the archive:")
        per_case.append("```")
        judge = ""
        if meta.exists():
            match = re.search(r"judge_script=(\S+)", meta.read_text(encoding="utf-8"))
            judge = match.group(1) if match else ""
        per_case.append(f"python3 scripts/{judge} runs/{run_dir.name}")
        per_case.append("```")
        per_case.append("```")
        per_case.extend(verdict_lines(run_dir))
        per_case.append("```")
        per_case.append("")

    template = Path(args.template).read_text(encoding="utf-8")
    report = template.replace("<!-- MATRIX -->", "\n".join(table)).replace(
        "<!-- CASES -->", "\n".join(per_case)
    )
    Path(args.out).write_text(report, encoding="utf-8")
    print(f"wrote {args.out} ({len(report.splitlines())} lines)")
    for case, run_dir in found.items():
        print(f"  {case}: {run_dir.name if run_dir else 'MISSING'} -> {overall(run_dir) if run_dir else '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Layerwise contract (issue #14144): local verification report

This report backs the support matrix added by PR #26704. Every row that claims
support points at a run archive; every row that claims rejection points at a
startup probe. Rows this host cannot exercise are marked as not verified here,
with the reason, instead of being claimed either way.

## 1. Code under test

The runs check out a commit of this PR itself. There is no base-plus-patch
step, because an earlier round did it that way and the result had to be thrown
out.

- vLLM-Ascend: `7f7c9d501d7cc0c38d8da4e6a0cf091d9d68ad79`, with
  `git status --porcelain -- vllm_ascend` empty at the start of every run. Each
  run's `env_snapshot.txt` carries that commit line.
- The PR head is `bb67daf242688a9ba4b838c64cdd55b04692beef`. It differs from
  the measured commit only in documentation and the release-note fragment:
  `git diff 7f7c9d50 bb67daf2 -- vllm_ascend/ tests/` is empty, so the runs
  describe the head's runtime behaviour exactly.
- Base: `origin/main` at `9ecf6dadebb553c73905a9c9cf133f2a444e7909`.
- vLLM: `4cc0dd4c` (the commit inside the run container, as every
  `env_snapshot.txt` records; the host checkout is a different commit and was
  not what ran).
- `scripts/pr26704-source.patch` is the readable product diff,
  `git diff 9ecf6dad 7f7c9d50 -- vllm_ascend/`, with both commit ids in its
  header. It is not how the runs were built.

This is the third measurement round, and the first two are superseded for
reasons worth stating plainly.

Round one measured `bb0a34b9b` with the change applied as a patch, while the PR
then sat on `bfb72e00`. Six upstream commits touched the three files this PR
edits in that span, including `96e218c8` (#27136, which batches Mooncake
layerwise GETs and prefetches the first layer, the same machinery this PR
changes). An earlier version of this section claimed those files were
byte-identical across the rebase; that was true only of the last hop, not of
the gap that mattered.

Round two measured `25b6d155`, a commit of this PR on `bfb72e00`. It is
superseded because the PR was rebased onto current `main`, and upstream had
moved roughly +460/-628 lines across 21 files under
`vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/` in between,
including three "native KVCacheGroup" refactors (`97ad71f3`, `0a17db77`,
`c6128413`). Those figures describe code that no longer exists.

Every verdict has now reproduced in all three rounds. The counts move between
rounds, which is the reason re-running was necessary rather than cosmetic:
`dcp2` went 1263 -> 1384, SFA went 260 -> 192 -> 307, the stacked PCP+DCP run
went 5382 -> 4839, and the prefetch A/B changed sign twice. Superseded runs are
kept under `runs/superseded/` with the reason recorded.

Each run's `env_snapshot.txt` records the commit, the tree-state check, the
inventory of shipped `.so` files and whether the CANN custom ops are
registered. The last three exist because replacing the source tree once deleted
roughly 1100 build artifacts the image ships and git does not track, which
breaks the SFA-family models in a way no verdict line would reveal. Four runs
made in that state are under `runs/superseded/`, two of which had passed.

## 2. Instrumentation

Two things are measured that the code does not report by itself: which hook is
entered, and what called it. Both come from `scripts/lw_hook_trace.py` and
`scripts/lw_reject_probe.py`, which are loaded through `sitecustomize.py` on
`PYTHONPATH` and wrap methods on the way in, then delegate to the original
implementation unchanged. No argument, return value or branch is altered, and
the repository is not modified.

The tracer records two levels on purpose:

- `AscendStoreConnector` is the interface vLLM core calls. These calls happen in
  any configuration, layerwise or not. That is what shows the hook path reaches
  a given attention backend at all.
- `LayerwiseKVPoolWorker` is the layerwise machinery behind that interface. It
  only runs when layerwise pooling is really running, so it is the signal that
  separates a layerwise run from the non-layerwise control.

For the `attention_v1` claim specifically, the stack alone is not evidence: when
the load hook runs, `unified_attention_with_output` has not been entered yet,
and when the save hook runs it has already returned. The tracer therefore reads
the `maybe_transfer_kv_layer` wrapper's own frame and records which function it
wraps and the class of the live `attn_metadata`. `AscendMetadata` is
`attention_v1`'s metadata type, so a hook call whose wrapper frame reports
`wraps=unified_attention_with_output` and `attn_metadata=AscendMetadata` was
driven by that decorator around that function, for that backend.

## 3. Measurement and judgment are separate

Each case writes raw measurements to `result.json` and nothing else. A separate
judge script turns the archive into verdicts, so any conclusion in this report
can be recomputed from the archive without re-running anything:

```
python3 scripts/judge_gqa.py runs/<run>
```

Run directories are named with a UTC timestamp and are never reused; the driver
refuses to write into an existing one.

## 4. Matrix result table

| Combination | Verdict of the whole run | Evidence | Notes |
| :--- | :--- | :--- | :--- |
| **Backend** - `mooncake` (block-key plane), `use_layerwise=true` | PASS | `runs/20261224T095429Z-A-GQA-01-RB2/verdict.txt` |  |
| `memcache` (GVA plane), `use_layerwise=true` | PASS | `runs/20261224T105313Z-D-MEMCACHE-RB2/verdict.txt` | `ock.mmc.local_service.protocol` is hardware specific. An earlier attempt here used `device_sdma`, which is the A3 value: on this A2 host the SDK answers "dram segment does not support sdma in current environment". The repo's own troubleshooting guide gives A2 `device_rdma`, `host_rdma` or `host_tcp` and says explicitly not to use `device_sdma`. This case runs `host_tcp`. Memcache has no counter equivalent to mooncake's `master_key_count`, so the store dimension is judged the way the repo's own memcache tests judge it: a warm external hit with local prefix caching off is only reachable if the cold round wrote |
| `yuanrong` + `use_layerwise=true` rejected | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | case R01 |
| `mooncake_memfabric` + `use_layerwise=true` rejected | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | case R02 |
| **KV role** - `kv_producer` stores layerwise | PARTIAL (blocked: consumer-leg, consumer_writeback-leg, consumer-load, consumer-writeback) | `runs/20261224T104538Z-B5-ROLES-RB2/verdict.txt` | legs `producer-store` and `producer-output`, both PASS: `master_key_count` goes 0 -> 4 with `save_kv_layer` firing 3403 times, and the greedy text matches the uncached baseline. The run-level `PARTIAL` in the status column is inherited from the two consumer legs in the same run, which the HDK guard blocks; it is not a qualification on this row |
| `kv_consumer` loads layerwise, writes nothing | PARTIAL (blocked: consumer-leg, consumer_writeback-leg, consumer-load, consumer-writeback) | `runs/20261224T104538Z-B5-ROLES-RB2/verdict.txt` | leg `consumer`: BLOCKED on this host. vLLM-Ascend's own guard refuses it with "Decode KV pooling requires HDK 26.1.0 or later on non-A5 devices"; `npu-smi` reports 25.5.1 here. This is a hard environment limit, not a patch defect |
| `kv_consumer` + `save_decode_cache=true` writes back | PARTIAL (blocked: consumer-leg, consumer_writeback-leg, consumer-load, consumer-writeback) | `runs/20261224T104538Z-B5-ROLES-RB2/verdict.txt` | leg `consumer_writeback`: BLOCKED by the same HDK guard |
| `kv_both` | PASS | `runs/20261224T095429Z-A-GQA-01-RB2/verdict.txt` |  |
| roles on `memcache` | PASS | `runs/20261224T105313Z-D-MEMCACHE-RB2/verdict.txt` | the `kv_both` role is covered by this case; the consumer roles stay blocked by the same HDK 25.5.1 guard as the mooncake consumer rows |
| **Attention** - `attention_v1` plain GQA | PASS | `runs/20261224T095429Z-A-GQA-01-RB2/verdict.txt` | hook path proven at runtime, not inferred |
| `mla_v1` representative model | PASS | `runs/20261224T100033Z-A-MLA-RB2/verdict.txt` | config-only DeepSeek-V2-Lite directory (4 layers) with `--load-format dummy`. The AscendStore path moves KV bytes and never reads a weight value, so random weights do not weaken the store, fetch or hook evidence. The one criterion dropped is output equality, which is meaningless without trained weights; `result.json` records that with `output_equality_checked` |
| `sfa_v1` representative model | PASS | `runs/20261224T100435Z-A-SFA-V32-RB2/verdict.txt` | Layerwise save and load on an SFA model, with the backend named in the log: `ASCEND_SFA` on 4 attention layers and `ASCEND_SFA_INDEXER` on 8, so this is not an MLA fallback wearing a sparse config. load=307 save=306, pool keys 0 -> 3 at 720896 bytes each, external hits +384, local 0. The control at `use_layerwise=false` reaches the same key count and byte size. The indexer `k_cache` entries also cover the sparse non-AttentionSpec cache row. `deepseek_v41` is not a registered model type; the registered sparse types are `deepseek_v32` and `deepseek_v4`, and this probe uses `deepseek_v32`. |
| GLM MoE DSA representative model | PASS | `runs/20261224T110824Z-A-GLMDSA-RB2/verdict.txt` | Layerwise save and load on `AscendGlmMoeDsaForCausalLM`: load=235 save=234, keys 0 -> 3 at 720896 bytes, external +384, local 0, control CONTROL-OK. Counted as a second model for the SFA row, not as DSA evidence: the log shows this build selects `ASCEND_SFA` and `ASCEND_SFA_INDEXER` for it, not a separate DSA backend. |
| DSA (`dsa_v1`, `dsa_v41`) | FAIL (nonlayerwise) | `runs/20261224T113928Z-A-DSA-V4-RB2/verdict.txt` | NOT RUN HERE, and the config-only route cannot reach it. Three probes narrowed the cause, each constraint stated by the kernel: `quant_lightning_indexer` wants `num_heads_q` of 32 or 64 (got 4), the `Compressor_0` tiling function wants `hiddenSize` within [1k, 10k] and 512-aligned (got 256), and at 32 heads with `hidden_size` 1024 it reaches `aclnnTransposeBatchMatMul` and fails to launch with 507018. The repo's own coverage explains it: `tests/e2e/pull_request/four_card/test_deepseek_v4.py` runs this architecture only as the real w4a8 checkpoint `gdydems/DeepSeek-V4-Flash-w4a8-mtp` at TP=4, so unquantized bfloat16 at TP=1 is not a combination these kernels were written for. Fetching that checkpoint is not possible here either: it is not cached, the root filesystem is at 99 percent, and the HF API answers 401 for it without credentials. The three probe runs are archived. The combination itself is not unevidenced: that same `test_deepseek_v4.py` sets `"use_layerwise": True` on the Mooncake plane, so DSA with layerwise pooling is covered by the four-card suite on hardware that can fetch the checkpoint. |
| DSA (`dsa_v41_flashmla`) | NOT REACHABLE ON THIS HARDWARE | `runs/20261224T102819Z-X-FLASHMLA-CAP/verdict.txt` | HARD BLOCK, and probed rather than asserted. The flashmla KV layout is selected only when the detected hardware profile grants `DSV41_PACKED_CACHE` (`models/deepseek_v41/cache_config.py:108,115,117` via `uses_a5_packed_cache()` at `:60`), and that capability is listed in exactly one profile, `AscendDeviceType.A5` (`device/hardware_profile.py:588`, inside the profile opened at `:553`). `scripts/probe_flashmla_capability.py` asks this host and gets `device_type: AscendDeviceType.A2`, `dsv41_packed_cache: false`, so no launch configuration reaches the row. The backend does call both hooks directly, same as the other DSA variants, so the gap is the hardware, not the code path. An earlier version of this note also claimed Ascend 950 and TP=PP=PCP=DCP=1 were required; the capability gate is the part that is verified here, and the rest is dropped |
| GDN / QSA / KDA hybrid hooks | FAIL | `runs/20261224T113243Z-A-HYBRID-XINST2-RB2/verdict.txt` | GDN only, and from the writer leg, which passed; the run-level FAIL in the status column belongs to that run's reader leg, covered on the hybrid row. The Qwen3-Next probe runs 6 `GDN_ATTN` layers (`model.layers.[0-2, 4-6].linear_attn`) beside 2 `CUSTOM` attention layers, and the layerwise worker's save hook fired 386 times with 16 keys landing in the pool, so GDN layers take part in the pooled layerwise path. The trace aggregates per connector method rather than per layer, so a GDN-only count cannot be separated out. QSA and KDA have no run here: QSA needs a `qwen4_exp` checkpoint and KDA a Kimi or GLM one, and neither is reachable as a config-only directory. KDA with layerwise is covered in the repo by `tests/e2e/pull_request/four_card/test_glm5_3_flash.py`, which sets `"use_layerwise": True` on the Memcache plane. |
| **Cache layout** - single KV cache group | PASS | `runs/20261224T095429Z-A-GQA-01-RB2/verdict.txt` |  |
| hybrid / multiple cache groups | FAIL | `runs/20261224T113243Z-A-HYBRID-XINST2-RB2/verdict.txt` | The write path is proven and the run is genuinely hybrid: `run.log` records 4 KV cache groups, and the writer stores 16 keys, which is 4 prompts times 4 groups. The read side is not proven. Hybrid needs `mamba_cache_mode=align`, which `get_mamba_cache_mode` ties to `enable_prefix_caching`, and vLLM refuses `--mamba-block-size` unless prefix caching is on, so the other cases' control (prefix caching off, therefore a warm hit can only be a pool read) is unavailable here. The substitute control was a second fresh instance on the same pool. It credits 0 external hits although its keys are identical to the stored ones: it re-puts 16 items, matching its 16 keys, and `master_key_count` does not move. The same result appears on a non-hybrid MLA model with prefix caching on and off (runs `X-XINST-MLA-RB2`, `X-XINST-MLA-NOPC-RB2`, 20 keys each, both re-measured on the rebased commit), so this is not a hybrid property and not a layerwise one, since the `use_layerwise=false` legs behave the same. The judge marks that non-layerwise reader `CONTROL-WEAK` in all three runs, so this row is reported as inconclusive rather than as a layerwise defect. Cross-instance reuse proper goes through the producer and consumer role pair, which the HDK 25.5.1 `kv_consumer` guard blocks on this host, recorded on the roles row. An earlier attempt, `A-HYBRID-XINST`, stored nothing at all: its 175-token prompts were shorter than the 640-token `hash_block_size` this model gets, so no whole block was cacheable. Older runs `A-HYBRID`, `A-HYBRID-BS64` and `A-HYBRID-BS256` hit `block_size must be divisible by hash_block_size`, which `--mamba-block-size` equal to `--block-size` resolves. |
| MTP draft caches | PASS | `runs/20261224T110017Z-A-MTP-SFA-RB2/verdict.txt` | A `deepseek_v32` probe with `num_nextn_predict_layers: 1` and `--speculative-config {"method":"mtp","num_speculative_tokens":1}`. The draft block is in the graph and the log names it: `ASCEND_SFA` on `model.layers.[4].mtp_block.self_attn.mla_attn` and `ASCEND_SFA_INDEXER` on that block's two indexer caches, alongside the 4 main layers. Its KV reaches the pool: `bytes_per_key` is 901120 against 720896 for the same model without the draft layer, a ratio of exactly 5/4. load=371 save=371, external +384, local 0, control CONTROL-OK. The earlier `A-MTP` run in this archive also passed but is not cited, because its config carried no draft layer and the speculative flag changed nothing. |
| HiSparse + layerwise rejected | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | case R11. The rejection names the expected reason, `requires whole-block transfers with kv_role=kv_both`, which is the `use_layerwise=true` branch. Reaching it took three corrections, each constraint stated by the code that refused: the first probe used a hand-written `deepseek_v41` directory, which is not a registered model type; a `deepseek_v32` directory then stopped at the upstream gate, `HiSparse requires a KV transfer config with HiSparseConnector and host_pool_gib`, whose own message names MultiConnector as the way to combine the two; nesting both connectors then stopped at `Ascend HiSparse SFA requires top-k to be divisible by 128`, so the probe config declares `index_topk` 128. |
| buffer reuse on a non-producer rejected | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | case R08 |
| buffer reuse accepted on `kv_producer` | PASS | `runs/20261224T110422Z-A-REUSE-GLM-RB2/verdict.txt` | `kv_producer` with `layerwise_num_shared_buffers: 2` on a `glm_moe_dsa` probe, one of the model types the reuse registry carries. The layout engaged rather than being skipped, and the worker says so: `Layerwise reuse uses one 25721929728-byte device backing; independent layers=[0]`. The key scheme differs from the same model without reuse, 51 keys against 3, and the hook count drops from 272 to 236 because the buffers are shared. External hits +384, local 0, control CONTROL-OK. The count must stay strictly below the eligible layer count or `plan_layerwise_cache_reuse` returns None and the layout is skipped silently. |
| shared pool carrying layerwise config rejected | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | case R09 |
| **Parallelism** - single rank reference (TP=1) | PASS | `runs/20261224T102345Z-B7-PARALLEL-GQA-RB2/verdict.txt` | leg `tp1`: 9 keys, 14680064 bytes per key, 1152 external hit tokens, 0 local |
| matching TP between pool peers (TP=2) | PASS | `runs/20261224T102345Z-B7-PARALLEL-GQA-RB2/verdict.txt` | leg `tp2`: 18 keys, 7340032 bytes per key, 1152 external hit tokens, 0 local. Keys are per (block, rank), and the totals agree exactly: 18 x 7340032 = 9 x 14680064. An earlier round recorded this row as FAIL; that was a harness defect, not a finding. Without an explicit transport descriptor HIXL derives its own endpoint list and settles on device HCCS, which this A2 host does not support for the Store path, so the endpoint carried no IPC key and every cross-rank put failed with `aclrtIpcMemImportByKey ... 107000` and `-800`. The repo already carries the same workaround for the same boxes in `tests/e2e/pull_request/one_card/kv_pool/kv_pool_helpers.py`. `case_parallel.py` now pins `roce:device` itself, and `--no-transport-pin` reproduces the old failure as a control |
| TP mismatch rejected | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | case R06 |
| **Controls** - whole-block transfer at TP=1, TP=2, PP=2 and PCP=2 | PASS | `runs/20261224T102345Z-B7-PARALLEL-GQA-RB2/verdict.txt` | the four `_nonlayerwise` legs, same code and same prompts with layerwise off. Each stores its full key count and hits +1152 external tokens, so the controls clear the host for every layerwise leg they control for. In the earlier round these controls were themselves degraded at +384, which is what made that round unreadable |
| DCP with matching sizes | PASS | `runs/20261224T115844Z-B7-DCP-MLA2-RB2/verdict.txt` | leg `dcp2` at TP=2 with DCP=2 on an MLA config: load=1445 save=1444, 6 keys, 768 external hit tokens, 0 local, and the warm answers match the cold ones. The earlier attempt in `B7-PARALLEL-ROCE` was BLOCKED for a reason that belongs to the probe model, not to this patch: vLLM refuses DCP on GQA and MQA models with this attention backend, and that run used Qwen3-0.6B. |
| PCP with matching sizes (PCP=2) | PASS | `runs/20261224T102345Z-B7-PARALLEL-GQA-RB2/verdict.txt` | leg `pcp2`: 18 keys, 1152 external hit tokens, 0 local |
| PCP / DCP mismatch rejected | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | case R07 |
| PP (even partitions, PP=2) | PASS | `runs/20261224T102345Z-B7-PARALLEL-GQA-RB2/verdict.txt` | leg `pp2`: 18 keys, 1152 external hit tokens, 0 local |
| PP with uneven partitions | PASS | `runs/20261224T111629Z-B7-PP-UNEVEN-RB2/verdict.txt` | leg `pp2_uneven`: `VLLM_PP_LAYER_PARTITION=13,15` against Qwen3-0.6B's 28 layers, which otherwise splits 14/14. The partition is not assumed: the run log records `num_layers=13` and `num_layers=15`, one per stage, and `leg.json` records the environment variable. 18 keys, 1152 external hit tokens, 0 local |
| PCP and DCP enabled together | FAIL (stacked_pcp_dcp) | `runs/20261224T111957Z-B7-STACKED-MLA2-RB2/verdict.txt` | This row changed the PR. First, what the code actually does: stacked CP is not unimplemented. `backend/mooncake_backend.py:336-342` validates it and rejects two geometries by name, when `decode_context_parallel_size` is neither `prefill_context_parallel_size` nor that times `tensor_parallel_size`, and when the model is not `use_mla=true`; there is also a dedicated stacked key namespace, `stacked_cp_layout_namespace`. So the earlier wording `Not supported` was itself wrong, in the opposite direction from the wording it replaced. TP=4 with PCP=2 and DCP=2 on an MLA config clears both of those checks. The layerwise hooks then fire hard, load=4839 save=4837, 6 keys are written, and the warm round credits 0 external hits. The `use_layerwise=false` control on the same geometry reads its 6 keys back at +768, so the host and the geometry are fine and only the layerwise read is missing. Nothing is raised and nothing is logged: pooling just stops, which is the worst shape for an operator. This has now reproduced in seven runs across three bases, always exactly 6 keys written and always 0 external hits; only the hook counts move (4839 to 5864). The PR originally carried one row reading `PCP / DCP with matching sizes across P/D: Supported`, which this run makes an over-claim. The matrix now splits it into PCP or DCP alone (Supported, evidenced by `pcp2` at +1152 in `B7-PARALLEL-GQA-RB2` and by `B7-DCP-MLA2-RB2` at +768) and the two together, which the row states as rejected unless MLA and DCP spans PCP or PCP x TP, with an accepted geometry then pooling nothing. An earlier reading of this called it a documentation conflict against `feature_matrix.md:45`. That was wrong twice over: the bullet is scoped to Decode Context Parallel and the `pcp2` leg ran with DCP=1, so it is out of scope, and the bullet independently restricts block-key layerwise DCP to `prefill_context_parallel_size=1`, which agrees with the new row. The pages that did assert plain stacked support on the pool side are all inside this diff and are corrected in it. An earlier attempt on the default Qwen3-0.6B never started, because vLLM refuses DCP on GQA and MQA models; that run is `B7-STACKED`. The cause is located and measured, with `scripts/lw_ns_probe.py` in run `B7-STACKED-NSPARTS-RB2`: the scheduler and the eight workers derive two different layerwise key namespaces, so every key differs by its `@layout:` suffix and the all-present hit check matches nothing. Per-component hashing isolates the field: `cache_hash`, `group_block_sizes`, `resolved_cache_block` and the group counts agree across all nine processes (`cache_hash=86594445...`, `interleave=128` for all nine), while `model_hash` splits one against eight: `5cdf7374...` in the scheduler, `7536b7bd...` in every worker, giving namespaces `mooncake-cp-v1:1355c520...` and `mooncake-cp-v1:e9053aae...`. Those digests came out byte-identical on the rebased commit and on the previous base. `layerwise_cp_layout_digest` (`backend/layerwise_keys.py:20`) feeds `hash_config(model_config)` into its identity tuple at `:46`, and that hash is not process-stable. The pin that exists to compensate, `_ascend_cp_pool_model_hash`, is read at that line and written in exactly one place in the tree, `vllm_ascend/models/deepseek_v41/cache_config.py:96`. DeepSeek V4.1 therefore derives a stable namespace and no other model does. That is a code fact; this archive does not contain a positive DeepSeek V4.1 stacked run, and the claim is not that V4.1 is verified working here. It does explain why `tests/e2e/pull_request/four_card/test_deepseek_v4.py`, the one test covering this path, cannot catch it. Upstream did not touch `backend/layerwise_keys.py` across the rebase and the pin still has one writer, so the finding carries over unchanged. |
| KVPP with `load_async=false` | PASS | `runs/20261224T111227Z-A-KVPP-MLA-RB2/verdict.txt` | `--additional-config {"enable_kvpp":true}` on an MLA config: layerwise load=341 save=340, 3 keys at 589824 bytes, external +384, local 0, control CONTROL-OK. Scope this to what it shows. vLLM's resolved arguments carry `enable_kvpp: True`, so the flag is accepted and kept, and case R10 in `C-REJECT-ALL` shows the same flag reaching the validator, because KVPP together with DCP is refused and the error names both. The product logs nothing when KVPP is active, so this run does not by itself prove a KVPP-specific data path ran. `load_async=false` is the default and is hardcoded in layerwise mode in `layerwise/pool_scheduler.py`, so every layerwise run in this archive already ran with it. |
| KVPP x Mooncake layerwise DCP rejected | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | case R10, against a config-only MLA directory so that vLLM's GQA/DCP card rule does not refuse first. The rejection is real and names both conflicting options, but it does not come from the Mooncake-specific branch: `vllm_ascend/ascend_config.py` refuses KVPP together with DCP for every backend with "KVPP and DCP cannot be enabled at the same time.", before AscendStore is consulted. The probe shows `patched_modules` empty in every process, so the pool was never even imported - a stronger result than "no thread was created". The consequence for the matrix is that the Mooncake-specific message is unreachable from a user configuration; that branch is pinned by `test_mooncake_dcp.py::TestMooncakeLayerwiseKvppDcp`, which also checks that neither DCP nor KVPP alone produces it |
| **Deployment** - cross-node 1P1D pool write and read | Not verified here | none | HARD BLOCK: one host, no second node. Note that the decode side would also be refused here by the HDK 26.1.0 guard already archived in B5-ROLES |
| **Config contract** - `layerwise_prefetch_layers` invalid value set | PASS | `runs/20261224T100837Z-C-REJECT-ALL-RB2/verdict.txt` | cases R03 to R05 at runtime; the full value matrix with per-value exception types is in `tests/ut/distributed/ascend_store/test_layerwise_cache_layout.py` |
| block-key default = 1, explicit override honoured | PASS (limit: default depth 1 must stay within 5% of pinned 2) | `runs/20261224T112546Z-A4-PREFETCH-AB-RB2/verdict.txt` | both depths run; unit coverage in `test_pool_worker.py::TestLayerwiseConfigContract` |
| GVA defaults and explicit override | PASS | `runs/20261224T105313Z-D-MEMCACHE-RB2/verdict.txt` | leg `prefetch_override` pins `layerwise_prefetch_layers=3` against the GVA default, which is derived from the stage layer count |
| `discard_partial_chunks` default true in both modes | PASS (unit test) | `test_pool_scheduler.py:511` | `TestKVPoolScheduler::test_discard_partial_chunks_resolves_default_true` loops `use_layerwise` over False and True, and for each asserts the scheduler resolves `True` from an empty extra config and `False` from an explicit one. Re-run it with `pytest tests/ut/distributed/ascend_store/test_pool_scheduler.py -k discard_partial_chunks_resolves_default_true`. Both modes share one scheduler and one resolution site, `pool_scheduler.py:125`. The `True` literal itself is written in seven places (`metadata.py:353`, `request_state.py:177`, `shared_transfer.py:158`, `pool_worker.py:574`, `ascend_store_connector.py:221`, `pool_scheduler.py:125` and `models/minimax_m3/minimax_m3.py:282`), so the default is consistent today but not structurally pinned to a single constant. No case script in this archive sets the key, so every archived run, layerwise and control alike, also ran on that default. Adjacent unit coverage: `test_metadata.py` parametrizes it True and False against expected token counts, and `test_hisparse_memcache_registration.py` asserts the HiSparse rejection when it is false. |

## 5. Case verdicts

### A-DSA-V4-RB2
Archive: `runs/20261224T113928Z-A-DSA-V4-RB2/`
```
case_name=A-DSA-V4-RB2
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=1
finished_utc=2026-12-24T11:43:02Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261224T113928Z-A-DSA-V4-RB2
```
```
case: A-ATTENTION-FAMILY  family: dsa_v1  model: /evidence/models/dsa4-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261224T113928Z-A-DSA-V4-RB2
------------------------------------------------------------------------------------------
layerwise     BLOCKED       HTTPError: 500 Server Error: Internal Server Error for url: http://0.0.0.0:57791/v1/completions
nonlayerwise  CONTROL-FAIL  HTTPError: 500 Server Error: Internal Server Error for url: http://0.0.0.0:36119/v1/completions
------------------------------------------------------------------------------------------
OVERALL: FAIL (nonlayerwise)
```

### A-GLMDSA-RB2
Archive: `runs/20261224T110824Z-A-GLMDSA-RB2/`
```
case_name=A-GLMDSA-RB2
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-24T11:12:27Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261224T110824Z-A-GLMDSA-RB2
```
```
case: A-ATTENTION-FAMILY  family: dsa_glm  model: /evidence/models/glmdsa-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261224T110824Z-A-GLMDSA-RB2
------------------------------------------------------------------------------------------
layerwise     PASS          load=235 save=234 keys=0.0->3.0 bytes_per_key=720896 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=720896 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-GQA-01-RB2
Archive: `runs/20261224T095429Z-A-GQA-01-RB2/`
```
case_name=A-GQA-01-RB2
case_script=case_gqa_layerwise.py
case_exit=0
judge_script=judge_gqa.py
judge_exit=0
finished_utc=2026-12-24T10:00:33Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_gqa.py runs/20261224T095429Z-A-GQA-01-RB2
```
```
case: A-GQA-01  model: Qwen/Qwen3-0.6B
run : /evidence/runs/20261224T095429Z-A-GQA-01-RB2
------------------------------------------------------------------------------------
J-connector-load-fired    PASS     calls=1603
J-connector-save-fired    PASS     calls=1603
J-worker-load-fired       PASS     calls=1603
J-worker-save-fired       PASS     calls=1603
J-layer-coverage          PASS     distinct layer_name=28 expected=28
J-connector-load-wrapper  PASS     file=kv_transfer_utils.py:51 wraps=unified_attention_with_output attn_metadata=AscendMetadata layer=model.layers.0.self_attn.attn
J-connector-save-wrapper  PASS     file=kv_transfer_utils.py:57 wraps=unified_attention_with_output attn_metadata=AscendMetadata layer=model.layers.0.self_attn.attn
J-external-hit            PASS     delta_external_hits=384.0 local_prefix_hits_total=0.0
J-store                   PASS     master_key_count 0.0->3.0 master_allocated_bytes->44040192.0
J-pool-read               PASS     delta mem_cache_hit_nums_=3.0 bytes=44040192.0
J-dedup                   PASS     master_key_count 3.0->3.0 put_items 3.0->3.0
J-control                 PASS     layerwise worker calls=0 (connector-level calls=3085, instrumentation present=True)
J-output-equality         PASS     r1==baseline:True r2==baseline:True
------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-HYBRID-XINST2-RB2
Archive: `runs/20261224T113243Z-A-HYBRID-XINST2-RB2/`
```
case_name=A-HYBRID-XINST2-RB2
case_script=case_hybrid_xinstance.py
case_exit=0
judge_script=judge_hybrid_xinstance.py
judge_exit=2
finished_utc=2026-12-24T11:39:28Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_hybrid_xinstance.py runs/20261224T113243Z-A-HYBRID-XINST2-RB2
```
```
case: A-HYBRID-XINSTANCE  model: /evidence/models/hyb-tiny8  block_size: 128
run : /evidence/runs/20261224T113243Z-A-HYBRID-XINST2-RB2
control: fresh reader process on a shared pool, not a warm round
cache groups seen in run.log: [4]  multi-group: True
------------------------------------------------------------------------------------------------
writer_layerwise     PASS         keys 0.0->16.0 external +0.0 local +0.0 load=386 save=386
reader_layerwise     FAIL         keys 16.0->16.0 external +0.0 local +0.0 load=298 save=297
writer_nonlayerwise  CONTROL-OK   keys 0.0->16.0 external +0.0 local +0.0 load=0 save=0
reader_nonlayerwise  CONTROL-WEAK keys 16.0->16.0 external +0.0 local +0.0 load=0 save=0
------------------------------------------------------------------------------------------------
OVERALL: FAIL
```

### A-KVPP-MLA-RB2
Archive: `runs/20261224T111227Z-A-KVPP-MLA-RB2/`
```
case_name=A-KVPP-MLA-RB2
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-24T11:16:29Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261224T111227Z-A-KVPP-MLA-RB2
```
```
case: A-ATTENTION-FAMILY  family: kvpp  model: /evidence/models/mla-tiny4  load_format: dummy
flags: --additional-config {"enable_kvpp":true}
run : /evidence/runs/20261224T111227Z-A-KVPP-MLA-RB2
------------------------------------------------------------------------------------------
layerwise     PASS          load=341 save=340 keys=0.0->3.0 bytes_per_key=589824 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=589824 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-MLA-RB2
Archive: `runs/20261224T100033Z-A-MLA-RB2/`
```
case_name=A-MLA-RB2
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-24T10:04:35Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261224T100033Z-A-MLA-RB2
```
```
case: A-ATTENTION-FAMILY  family: mla_v1  model: /evidence/models/mla-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261224T100033Z-A-MLA-RB2
------------------------------------------------------------------------------------------
layerwise     PASS          load=322 save=322 keys=0.0->3.0 bytes_per_key=589824 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=589824 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-MTP-SFA-RB2
Archive: `runs/20261224T110017Z-A-MTP-SFA-RB2/`
```
case_name=A-MTP-SFA-RB2
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-24T11:04:22Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261224T110017Z-A-MTP-SFA-RB2
```
```
case: A-ATTENTION-FAMILY  family: mtp  model: /evidence/models/sfa-mtp4  load_format: dummy
flags: --speculative-config {"method":"mtp","num_speculative_tokens":1}
run : /evidence/runs/20261224T110017Z-A-MTP-SFA-RB2
------------------------------------------------------------------------------------------
layerwise     PASS          load=371 save=371 keys=0.0->3.0 bytes_per_key=901120 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=901120 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-REUSE-GLM-RB2
Archive: `runs/20261224T110422Z-A-REUSE-GLM-RB2/`
```
case_name=A-REUSE-GLM-RB2
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-24T11:08:24Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261224T110422Z-A-REUSE-GLM-RB2
```
```
case: A-ATTENTION-FAMILY  family: buffer_reuse  model: /evidence/models/glmdsa-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261224T110422Z-A-REUSE-GLM-RB2
------------------------------------------------------------------------------------------
layerwise     PASS          load=192 save=192 keys=0.0->51.0 bytes_per_key=720896 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=720896 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-SFA-V32-RB2
Archive: `runs/20261224T100435Z-A-SFA-V32-RB2/`
```
case_name=A-SFA-V32-RB2
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-24T10:08:37Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261224T100435Z-A-SFA-V32-RB2
```
```
case: A-ATTENTION-FAMILY  family: sfa_v1  model: /evidence/models/sfa-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261224T100435Z-A-SFA-V32-RB2
------------------------------------------------------------------------------------------
layerwise     PASS          load=307 save=306 keys=0.0->3.0 bytes_per_key=720896 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=720896 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A4-PREFETCH-AB-RB2
Archive: `runs/20261224T112546Z-A4-PREFETCH-AB-RB2/`
```
case_name=A4-PREFETCH-AB-RB2
case_script=case_prefetch_ab.py
case_exit=0
judge_script=judge_prefetch_ab.py
judge_exit=0
finished_utc=2026-12-24T11:32:43Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_prefetch_ab.py runs/20261224T112546Z-A4-PREFETCH-AB-RB2
```
```
case: A4-PREFETCH-AB  model: Qwen/Qwen3-0.6B
run : /evidence/runs/20261224T112546Z-A4-PREFETCH-AB-RB2
shape: 8 requests/round, 2 attempts, max_tokens=32
------------------------------------------------------------------------------
layerwise_prefetch_layers = 1
  cold rounds : {'rounds': 2, 'throughput_tokens_per_s': 113.84, 'mean_latency_s': 2.5035, 'elapsed_s': 20.0291, 'external_hits': 0.0, 'local_prefix_hits_total': 0.0}
  warm rounds : {'rounds': 2, 'throughput_tokens_per_s': 115.97, 'mean_latency_s': 2.4579, 'elapsed_s': 19.6641, 'external_hits': 1024.0, 'local_prefix_hits_total': 0.0}
  hbm idle/peak MB: 28684 / 28795  (samples=39)
  pool at end : key_count=16.0 allocated_bytes=234881024.0 soft_pin=0.0 evicted=0.0 put_items=16.0 pool_reads=16.0
------------------------------------------------------------------------------
layerwise_prefetch_layers = 2
  cold rounds : {'rounds': 2, 'throughput_tokens_per_s': 107.3, 'mean_latency_s': 2.6564, 'elapsed_s': 21.2524, 'external_hits': 0.0, 'local_prefix_hits_total': 0.0}
  warm rounds : {'rounds': 2, 'throughput_tokens_per_s': 108.34, 'mean_latency_s': 2.6307, 'elapsed_s': 21.0468, 'external_hits': 1024.0, 'local_prefix_hits_total': 0.0}
  hbm idle/peak MB: 28685 / 28795  (samples=41)
  pool at end : key_count=16.0 allocated_bytes=234881024.0 soft_pin=0.0 evicted=0.0 put_items=16.0 pool_reads=16.0
------------------------------------------------------------------------------
warm throughput  depth1=115.97  depth2=108.34  depth1 relative change=+7.0%
peak HBM (MB)    depth1=28795  depth2=28795  delta=+0
pool bytes held  depth1=234881024.0  depth2=234881024.0  delta=+0
OVERALL: PASS (limit: default depth 1 must stay within 5% of pinned 2)
```

### B5-ROLES-RB2
Archive: `runs/20261224T104538Z-B5-ROLES-RB2/`
```
case_name=B5-ROLES-RB2
case_script=case_roles.py
case_exit=0
judge_script=judge_roles.py
judge_exit=0
finished_utc=2026-12-24T10:53:13Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_roles.py runs/20261224T104538Z-B5-ROLES-RB2
```
```
case: B5-ROLES  model: Qwen/Qwen3-0.6B  backend: mooncake
run : /evidence/runs/20261224T104538Z-B5-ROLES-RB2
----------------------------------------------------------------------------------
consumer-leg            BLOCKED  RuntimeError: Server at 0.0.0.0 exited unexpectedly.
consumer_writeback-leg  BLOCKED  RuntimeError: Server at 0.0.0.0 exited unexpectedly.
producer-store          PASS     master_key_count 0.0->4.0 save_kv_layer=3403
producer-output         PASS     greedy text matches the uncached baseline
consumer-load           NO_DATA  leg missing
consumer-writeback      NO_DATA  leg missing
----------------------------------------------------------------------------------
OVERALL: PARTIAL (blocked: consumer-leg, consumer_writeback-leg, consumer-load, consumer-writeback)
```

### B7-DCP-MLA2-RB2
Archive: `runs/20261224T115844Z-B7-DCP-MLA2-RB2/`
```
case_name=B7-DCP-MLA2-RB2
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=0
finished_utc=2026-12-24T12:01:54Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261224T115844Z-B7-DCP-MLA2-RB2
```
```
case: B7-PARALLEL  model: /evidence/models/mla-tiny4  backend: mooncake
run : /evidence/runs/20261224T115844Z-B7-DCP-MLA2-RB2
--------------------------------------------------------------------------
dcp2  PASS     flags=--tensor-parallel-size 2 --decode-context-parallel-size 2 load=1445 save=1444 keys=0.0->6.0 external=+768.0 local=0.0 warm==cold:True
--------------------------------------------------------------------------
OVERALL: PASS
```

### B7-PARALLEL-GQA-RB2
Archive: `runs/20261224T102345Z-B7-PARALLEL-GQA-RB2/`
```
case_name=B7-PARALLEL-GQA-RB2
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=0
finished_utc=2026-12-24T10:45:38Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261224T102345Z-B7-PARALLEL-GQA-RB2
```
```
case: B7-PARALLEL  model: Qwen/Qwen3-0.6B  backend: mooncake
run : /evidence/runs/20261224T102345Z-B7-PARALLEL-GQA-RB2
---------------------------------------------------------------------------------------
pcp2               PASS     flags=--tensor-parallel-size 2 --prefill-context-parallel-size 2 load=21077 save=21075 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
pcp2_nonlayerwise  CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
pp2                PASS     flags=--pipeline-parallel-size 2 load=4781 save=4780 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
pp2_nonlayerwise   CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
tp1                PASS     flags=--tensor-parallel-size 1 load=5321 save=5321 keys=0.0->9.0 external=+1152.0 local=0.0 warm==cold:True
tp1_nonlayerwise   CONTROL-OK use_layerwise=false; keys=9.0 bytes_per_key=14680064 warm external hits=+1152.0 local=0.0
tp2                PASS     flags=--tensor-parallel-size 2 load=10166 save=10166 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
tp2_nonlayerwise   CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
---------------------------------------------------------------------------------------
OVERALL: PASS
```

### B7-PP-UNEVEN-RB2
Archive: `runs/20261224T111629Z-B7-PP-UNEVEN-RB2/`
```
case_name=B7-PP-UNEVEN-RB2
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=0
finished_utc=2026-12-24T11:19:57Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261224T111629Z-B7-PP-UNEVEN-RB2
```
```
case: B7-PARALLEL  model: Qwen/Qwen3-0.6B  backend: mooncake
run : /evidence/runs/20261224T111629Z-B7-PP-UNEVEN-RB2
--------------------------------------------------------------------------------
pp2_uneven  PASS     flags=--pipeline-parallel-size 2 load=5081 save=5081 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
--------------------------------------------------------------------------------
OVERALL: PASS
```

### B7-STACKED-MLA2-RB2
Archive: `runs/20261224T111957Z-B7-STACKED-MLA2-RB2/`
```
case_name=B7-STACKED-MLA2-RB2
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=1
finished_utc=2026-12-24T11:25:46Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261224T111957Z-B7-STACKED-MLA2-RB2
```
```
case: B7-PARALLEL  model: /evidence/models/mla-tiny4  backend: mooncake
run : /evidence/runs/20261224T111957Z-B7-STACKED-MLA2-RB2
--------------------------------------------------------------------------------------------------
stacked_pcp_dcp               FAIL     flags=--tensor-parallel-size 4 --prefill-context-parallel-size 2 --decode-context-parallel-size 2 load=4839 save=4837 keys=0.0->6.0 external=+0.0 local=0.0 warm==cold:True  | fetch external=+0.0 local=0.0
stacked_pcp_dcp_nonlayerwise  CONTROL-OK use_layerwise=false; keys=6.0 bytes_per_key=589824 warm external hits=+768.0 local=0.0
--------------------------------------------------------------------------------------------------
OVERALL: FAIL (stacked_pcp_dcp)
```

### C-REJECT-ALL-RB2
Archive: `runs/20261224T100837Z-C-REJECT-ALL-RB2/`
```
case_name=C-REJECT-ALL-RB2
case_script=case_rejections.py
case_exit=0
judge_script=judge_rejections.py
judge_exit=0
finished_utc=2026-12-24T10:23:45Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_rejections.py runs/20261224T100837Z-C-REJECT-ALL-RB2
```
```
case: C-REJECT  model: Qwen/Qwen3-0.6B
run : /evidence/runs/20261224T100837Z-C-REJECT-ALL-RB2
----------------------------------------------------------------------------------------------------
R01-yuanrong-layerwise                    PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R02-memfabric-layerwise                   PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R03-prefetch-zero                         PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R04-prefetch-float-string                 PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R05-prefetch-bool                         PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R06-tp-mismatch-layerwise                 PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R07-dcp-mismatch-layerwise                PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R08-reuse-on-non-producer                 PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R09-shared-pool-carries-layerwise-config  PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
R10-kvpp-mooncake-dcp                     PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=1 refused-before-pool-import
R11-hisparse-layerwise                    PASS   rc=1 matched=True threads=0 hooks=0 init_backend=0 probes=4
----------------------------------------------------------------------------------------------------
OVERALL: PASS
```

### D-MEMCACHE-RB2
Archive: `runs/20261224T105313Z-D-MEMCACHE-RB2/`
```
case_name=D-MEMCACHE-RB2
case_script=case_memcache.py
case_exit=0
judge_script=judge_memcache.py
judge_exit=0
finished_utc=2026-12-24T11:00:17Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_memcache.py runs/20261224T105313Z-D-MEMCACHE-RB2
```
```
case: D-MEMCACHE  backend: memcache  protocol: host_tcp  model: Qwen/Qwen3-0.6B
run : /evidence/runs/20261224T105313Z-D-MEMCACHE-RB2
-----------------------------------------------------------------------------------------------
layerwise          PASS          prefetch=default load=2600 save=2600 external=+384.0 queries=+567.0 local=0.0 warm==cold:True
nonlayerwise       CONTROL-OK    use_layerwise=false; warm external hits=+384.0 queries=+567.0 local=0.0
prefetch_override  PASS          prefetch=3 load=2559 save=2558 external=+384.0 queries=+567.0 local=0.0 warm==cold:True
-----------------------------------------------------------------------------------------------
OVERALL: PASS
```

### X-FLASHMLA-CAP
Archive: `runs/20261224T102819Z-X-FLASHMLA-CAP/`
```
case: X-FLASHMLA-CAP
commit: 7f7c9d501d7cc0c38d8da4e6a0cf091d9d68ad79
tree_clean: yes
kind: static capability probe, no NPU device opened
```
Re-derive the verdict from the archive:
```
python3 scripts/ runs/20261224T102819Z-X-FLASHMLA-CAP
```
```
OVERALL: NOT REACHABLE ON THIS HARDWARE
dsa_v41_flashmla needs HardwareCapability.DSV41_PACKED_CACHE, granted only by the A5 profile.
This host reports AscendDeviceType.A2, so no launch configuration reaches the row.
```


## 6. The default change from 2 to 1

For Qwen3-0.6B (28 layers, 8 KV heads, head_dim 128, bfloat16, block size 128)
one layer of one block holds

```
2 (K and V) * 128 tokens * 8 heads * 128 dims * 2 bytes = 524288 bytes = 512 KiB
```

and all 28 layers of one block hold 14 MiB. The measured pool numbers match that
arithmetic exactly: three blocks stored gives `master_allocated_bytes` of
44040192 bytes (3 * 14 MiB), and the reload reports 384 external hit tokens
(3 * 128).

`layerwise_prefetch_layers` bounds how many layers of a request may be in flight
at once, so the depth is a direct multiplier on that per-layer figure. Depth 1
keeps at most 512 KiB per in-flight block per request; depth 2 keeps at most
1 MiB. The in-flight metadata, lease and backend resources scale the same way,
one set of per-layer keys per layer in the window. The A4 case measures both
depths end to end: throughput and mean latency on a cold round and on a warm
round that is served from the pool, peak device HBM sampled during the run, and
the pool counters at the end of the run.

## 7. What this host cannot verify, and what simply was not run

These are two different things and this report keeps them apart. Earlier
revisions did not, and several rows were recorded as hardware limits when the
real cause was this harness configuring the hardware wrongly. Those corrections
are kept visible rather than quietly dropped, because the corrected rows are the
ones a reviewer is most entitled to distrust.

**Hard limits of this host**

- **HDK version.** `npu-smi` reports 25.5.1. vLLM-Ascend's own guard refuses
  decode-side KV pooling below 26.1.0 on non-A5 devices, so the `kv_consumer`
  and `kv_consumer` + `save_decode_cache` rows cannot run here on any backend.
  The refusal text is archived in B5-ROLES.
- **Cross-node 1P1D.** One host, no second node. The decode side would also hit
  the HDK guard above.
- **`dsa_v41_flashmla`.** The layout is selected only when the detected hardware
  profile grants `DSV41_PACKED_CACHE`, and that capability is listed in one
  profile, A5. `scripts/probe_flashmla_capability.py` asks this host and gets
  `AscendDeviceType.A2` with `dsv41_packed_cache: false`, archived as
  `X-FLASHMLA-CAP`. An earlier revision also claimed Ascend 950 and
  TP=PP=PCP=DCP=1 were required; only the capability gate is verified, so the
  rest is dropped.

**Run since that list was written**

SFA, MTP, the positive buffer-reuse row and stacked PCP were all listed here as
not run. They have since been built with config-only model directories and
`--load-format dummy` and are in section 4 with their run directories. Two
qualifications on that:

- **QSA** still has no run, here or in the four-card suite, so the matrix row
  that covers it carries no evidence specific to QSA.
- **Stacked PCP with DCP** was run and it fails, which changed the PR. An
  earlier revision of this report said the design docs scope stacking to Ascend
  950. No document says that, and the claim was unfounded: the design doc at
  `context_parallel.md:63` says "MLA and SFA implement both stacked layouts"
  with no device qualifier, which is why the failing run is a finding rather
  than an out-of-scope configuration.

**Corrected since the previous revision**

- **Multi-rank TP, PP and PCP** were recorded as FAIL on the grounds that this
  host's cross-rank write path was broken. That was wrong. The harness had not
  pinned a transport descriptor, so HIXL fell back to device HCCS, which this A2
  host does not support for the Store path. With `roce:device` pinned, every one
  of those legs stores its full key count and hits every warm block. See the TP=2
  row for the full account.
- **Memcache / GVA** was recorded as blocked by a driver version and missing
  hugepages. Neither was true: the driver precheck passes and hugepages are not
  involved. The harness was using `device_sdma`, which is the A3 protocol value.
- **Disk headroom** was given as the reason several model-family rows could not
  run. `/data` has tens of gigabytes free and a config-only directory is a few
  megabytes, so that reason was simply wrong.

## 8. Observations

- `AscendStoreConnector` raises one combined error for HiSparse
  ("HiSparse with AscendStore has incompatible configuration") whose first bullet
  is "requires whole-block transfers with kv_role=kv_both". That bullet is added
  when either `use_layerwise` is true or `kv_role` is not `kv_both`, so the text
  does not say which of the two triggered it. The rejection itself is correct.

## Appendix: archive layout

```
scripts/      every launch, probe and judge script, plus pr26704-source.patch
runs/<UTC timestamp>-<case>/
  env_snapshot.txt   versions, driver, NPU inventory, live patch diff, script hashes
  run.log            full stdout and stderr of the case, servers included
  result.json        raw measurements only
  verdict.txt        the judge's output
  run_meta.txt       which scripts ran and their exit codes
  <leg>/             per-leg traces, probe dumps and metric snapshots
```

Private IPv4 addresses in the published copy are rewritten to `<host-ip>` by
`scripts/sanitize_artifacts.py`; nothing else is altered.

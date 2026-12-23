# Layerwise contract (issue #14144): local verification report

This report backs the support matrix added by PR #26704. Every row that claims
support points at a run archive; every row that claims rejection points at a
startup probe. Rows this host cannot exercise are marked as not verified here,
with the reason, instead of being claimed either way.

## 1. Code under test

The runs use the nightly image's vLLM-Ascend checkout with this PR's source
diff applied on top, so the code is pinned by a commit plus a patch:

- vLLM-Ascend base: `bb0a34b9b` ("[BugFix][EPLB] Match flattened DeepGEMM expert weights with ND receive buffers (#26300)")
- Patch: `scripts/pr26704-source.patch`, the `vllm_ascend/` part of
  `git diff origin/main..layerwise-contract-14144` (3 files, 52 insertions, 20
  deletions). Docs, tests and the recipe are excluded because they do not
  affect the running code.
- vLLM: `4cc0dd4c` (v0.35.0)

Each run archives the live `git diff` of the checkout and the patch's sha256 in
`env_snapshot.txt`, so the exact code can be reconstructed from the archive.

The branch moved on after these runs, in two ways, and both are stated here so
that nothing about the provenance has to be taken on trust.

First, a docstring. `parse_layerwise_prefetch_layers` had its docstring
tightened to state the accepted string form more precisely. The measured code
carries the older wording. No behaviour changed: diffing the archived patch
against the branch's `vllm_ascend/` diff shows only those comment lines.

Second, a rebase. The branch was rebased onto upstream `main` after the runs
finished, so the PR's base is newer than the base the runs measured. Two checks
establish that the evidence still describes the code in the PR:

- The three source files this PR touches are byte-identical before and after the
  rebase. `git show <pre>:<file> | sha256sum` matches `git show HEAD:<file> |
  sha256sum` for `layerwise_cache_layout.py`, `pool_worker.py` and
  `shared_transfer.py`.
- Across the commits `main` gained in that span, the only one touching
  `vllm_ascend/distributed/kv_transfer/` is `8dda02e4`, and it changes
  `kv_offload/native/cpu_npu.py` and `kv_offload/native/npu.py`. That is the
  `kv_offload` subtree, not `ascend_store`, so it is not on any path these runs
  exercise.

Re-running everything against the new base would be the only way to remove the
gap entirely. It was not done, and these two checks are offered in its place.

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
| **Backend** - `mooncake` (block-key plane), `use_layerwise=true` | PASS | `runs/20261222T113908Z-A-GQA-01/verdict.txt` |  |
| `memcache` (GVA plane), `use_layerwise=true` | PASS | `runs/20261223T125725Z-D-MEMCACHE/verdict.txt` | `ock.mmc.local_service.protocol` is hardware specific. An earlier attempt here used `device_sdma`, which is the A3 value: on this A2 host the SDK answers "dram segment does not support sdma in current environment". The repo's own troubleshooting guide gives A2 `device_rdma`, `host_rdma` or `host_tcp` and says explicitly not to use `device_sdma`. This case runs `host_tcp`. Memcache has no counter equivalent to mooncake's `master_key_count`, so the store dimension is judged the way the repo's own memcache tests judge it: a warm external hit with local prefix caching off is only reachable if the cold round wrote |
| `yuanrong` + `use_layerwise=true` rejected | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | case R01 |
| `mooncake_memfabric` + `use_layerwise=true` rejected | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | case R02 |
| **KV role** - `kv_producer` stores layerwise | PARTIAL (blocked: consumer-leg, consumer_writeback-leg, consumer-load, consumer-writeback) | `runs/20261222T124057Z-B5-ROLES/verdict.txt` | leg `producer` |
| `kv_consumer` loads layerwise, writes nothing | PARTIAL (blocked: consumer-leg, consumer_writeback-leg, consumer-load, consumer-writeback) | `runs/20261222T124057Z-B5-ROLES/verdict.txt` | leg `consumer`: BLOCKED on this host. vLLM-Ascend's own guard refuses it with "Decode KV pooling requires HDK 26.1.0 or later on non-A5 devices"; `npu-smi` reports 25.5.1 here. This is a hard environment limit, not a patch defect |
| `kv_consumer` + `save_decode_cache=true` writes back | PARTIAL (blocked: consumer-leg, consumer_writeback-leg, consumer-load, consumer-writeback) | `runs/20261222T124057Z-B5-ROLES/verdict.txt` | leg `consumer_writeback`: BLOCKED by the same HDK guard |
| `kv_both` | PASS | `runs/20261222T113908Z-A-GQA-01/verdict.txt` |  |
| roles on `memcache` | PASS | `runs/20261223T125725Z-D-MEMCACHE/verdict.txt` | the `kv_both` role is covered by this case; the consumer roles stay blocked by the same HDK 25.5.1 guard as the mooncake consumer rows |
| **Attention** - `attention_v1` plain GQA | PASS | `runs/20261222T113908Z-A-GQA-01/verdict.txt` | hook path proven at runtime, not inferred |
| `mla_v1` representative model | PASS | `runs/20261223T124929Z-A-MLA/verdict.txt` | config-only DeepSeek-V2-Lite directory (4 layers) with `--load-format dummy`. The AscendStore path moves KV bytes and never reads a weight value, so random weights do not weaken the store, fetch or hook evidence. The one criterion dropped is output equality, which is meaningless without trained weights; `result.json` records that with `output_equality_checked` |
| `sfa_v1` representative model | PASS | `runs/20261223T180415Z-A-SFA-V32/verdict.txt` | Layerwise save and load on an SFA model, with the backend named in the log: `ASCEND_SFA` on 4 attention layers and `ASCEND_SFA_INDEXER` on 8, so this is not an MLA fallback wearing a sparse config. load=260 save=260, pool keys 0 -> 3 at 720896 bytes each, external hits +384, local 0. The control at `use_layerwise=false` reaches the same key count and byte size. The indexer `k_cache` entries also cover the sparse non-AttentionSpec cache row. `deepseek_v41` is not a registered model type; the registered sparse types are `deepseek_v32` and `deepseek_v4`, and this probe uses `deepseek_v32`. |
| GLM MoE DSA representative model | PASS | `runs/20261223T182009Z-A-GLMDSA/verdict.txt` | Layerwise save and load on `AscendGlmMoeDsaForCausalLM`: load=364 save=364, keys 0 -> 3 at 720896 bytes, external +384, local 0, control CONTROL-OK. Counted as a second model for the SFA row, not as DSA evidence: the log shows this build selects `ASCEND_SFA` and `ASCEND_SFA_INDEXER` for it, not a separate DSA backend. |
| DSA (`dsa_v1`, `dsa_v41`) | FAIL (nonlayerwise) | `runs/20261223T183607Z-A-DSA-V4/verdict.txt` | NOT RUN HERE, and the config-only route cannot reach it. Three probes narrowed the cause, each constraint stated by the kernel: `quant_lightning_indexer` wants `num_heads_q` of 32 or 64 (got 4), the `Compressor_0` tiling function wants `hiddenSize` within [1k, 10k] and 512-aligned (got 256), and at 32 heads with `hidden_size` 1024 it reaches `aclnnTransposeBatchMatMul` and fails to launch with 507018. The repo's own coverage explains it: `tests/e2e/pull_request/four_card/test_deepseek_v4.py` runs this architecture only as the real w4a8 checkpoint `gdydems/DeepSeek-V4-Flash-w4a8-mtp` at TP=4, so unquantized bfloat16 at TP=1 is not a combination these kernels were written for. Fetching that checkpoint is not possible here either: it is not cached, the host has 2.7 GB free, and the HF API answers 401 for it. The three probe runs are archived. |
| DSA (`dsa_v41_flashmla`) | Not verified here | none | HARD BLOCK: requires `uses_a5_packed_cache()` (`DSV41_PACKED_CACHE`, declared only in the A5 hardware profile) plus Ascend 950 and TP=PP=PCP=DCP=1. This host is A2, so it cannot run at all |
| GDN / QSA / KDA hybrid hooks | FAIL | `runs/20261223T190706Z-A-HYBRID-XINST2/verdict.txt` | GDN only, and from the writer leg, which passed; the run-level FAIL in the status column belongs to that run's reader leg, covered on the hybrid row. The Qwen3-Next probe runs 6 `GDN_ATTN` layers (`model.layers.[0-2, 4-6].linear_attn`) beside 2 `CUSTOM` attention layers, and the layerwise worker's save hook fired 360 times with 16 keys landing in the pool, so GDN layers take part in the pooled layerwise path. The trace aggregates per connector method rather than per layer, so a GDN-only count cannot be separated out. QSA and KDA have no run: QSA needs a `qwen4_exp` checkpoint and KDA a Kimi one, and neither is reachable as a config-only directory here. |
| **Cache layout** - single KV cache group | PASS | `runs/20261222T113908Z-A-GQA-01/verdict.txt` |  |
| hybrid / multiple cache groups | FAIL | `runs/20261223T190706Z-A-HYBRID-XINST2/verdict.txt` | The write path is proven and the run is genuinely hybrid: `run.log` records 4 KV cache groups, and the writer stores 16 keys, which is 4 prompts times 4 groups. The read side is not proven. Hybrid needs `mamba_cache_mode=align`, which `get_mamba_cache_mode` ties to `enable_prefix_caching`, and vLLM refuses `--mamba-block-size` unless prefix caching is on, so the other cases' control (prefix caching off, therefore a warm hit can only be a pool read) is unavailable here. The substitute control was a second fresh instance on the same pool. It credits 0 external hits although its keys are identical to the stored ones: it re-puts 20 items and `master_key_count` does not move. The same result appears on a non-hybrid MLA model with prefix caching on and off (runs `X-XINST-MLA`, `X-XINST-MLA-NOPC`), so this is not a hybrid property and not a layerwise one, since the `use_layerwise=false` legs behave the same. Cross-instance reuse proper goes through the producer and consumer role pair, which the HDK 25.5.1 `kv_consumer` guard blocks on this host, recorded on the roles row. An earlier attempt, `A-HYBRID-XINST`, stored nothing at all: its 175-token prompts were shorter than the 640-token `hash_block_size` this model gets, so no whole block was cacheable. Older runs `A-HYBRID`, `A-HYBRID-BS64` and `A-HYBRID-BS256` hit `block_size must be divisible by hash_block_size`, which `--mamba-block-size` equal to `--block-size` resolves. |
| MTP draft caches | PASS | `runs/20261223T185348Z-A-MTP-SFA/verdict.txt` | A `deepseek_v32` probe with `num_nextn_predict_layers: 1` and `--speculative-config {"method":"mtp","num_speculative_tokens":1}`. The draft block is in the graph and the log names it: `ASCEND_SFA` on `model.layers.[4].mtp_block.self_attn.mla_attn` and `ASCEND_SFA_INDEXER` on that block's two indexer caches, alongside the 4 main layers. Its KV reaches the pool: `bytes_per_key` is 901120 against 720896 for the same model without the draft layer, a ratio of exactly 5/4. load=442 save=441, external +384, local 0, control CONTROL-OK. The earlier `A-MTP` run in this archive also passed but is not cited, because its config carried no draft layer and the speculative flag changed nothing. |
| HiSparse + layerwise rejected | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | case R11. The rejection names the expected reason, `requires whole-block transfers with kv_role=kv_both`, which is the `use_layerwise=true` branch. Reaching it took three corrections, each constraint stated by the code that refused: the first probe used a hand-written `deepseek_v41` directory, which is not a registered model type; a `deepseek_v32` directory then stopped at the upstream gate, `HiSparse requires a KV transfer config with HiSparseConnector and host_pool_gib`, whose own message names MultiConnector as the way to combine the two; nesting both connectors then stopped at `Ascend HiSparse SFA requires top-k to be divisible by 128`, so the probe config declares `index_topk` 128. |
| buffer reuse on a non-producer rejected | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | case R08 |
| buffer reuse accepted on `kv_producer` | PASS | `runs/20261223T184835Z-A-REUSE-GLM/verdict.txt` | `kv_producer` with `layerwise_num_shared_buffers: 2` on a `glm_moe_dsa` probe, one of the model types the reuse registry carries. The layout engaged rather than being skipped, and the worker says so: `Layerwise reuse uses one 25721929728-byte device backing; independent layers=[0]`. The key scheme differs from the same model without reuse, 51 keys against 3, and the hook count drops from 364 to 192 because the buffers are shared. External hits +384, local 0, control CONTROL-OK. The count must stay strictly below the eligible layer count or `plan_layerwise_cache_reuse` returns None and the layout is skipped silently. |
| shared pool carrying layerwise config rejected | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | case R09 |
| **Parallelism** - single rank reference (TP=1) | PASS | `runs/20261223T203323Z-B7-PARALLEL-GQA/verdict.txt` | leg `tp1`: 9 keys, 14680064 bytes per key, 1152 external hit tokens, 0 local |
| matching TP between pool peers (TP=2) | PASS | `runs/20261223T203323Z-B7-PARALLEL-GQA/verdict.txt` | leg `tp2`: 18 keys, 7340032 bytes per key, 1152 external hit tokens, 0 local. Keys are per (block, rank), and the totals agree exactly: 18 x 7340032 = 9 x 14680064. An earlier round recorded this row as FAIL; that was a harness defect, not a finding. Without an explicit transport descriptor HIXL derives its own endpoint list and settles on device HCCS, which this A2 host does not support for the Store path, so the endpoint carried no IPC key and every cross-rank put failed with `aclrtIpcMemImportByKey ... 107000` and `-800`. The repo already carries the same workaround for the same boxes in `tests/e2e/pull_request/one_card/kv_pool/kv_pool_helpers.py`. `case_parallel.py` now pins `roce:device` itself, and `--no-transport-pin` reproduces the old failure as a control |
| TP mismatch rejected | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | case R06 |
| **Controls** - whole-block transfer at TP=1, TP=2, PP=2 and PCP=2 | PARTIAL (blocked: dcp2) | `runs/20261223T043509Z-B7-PARALLEL-ROCE/verdict.txt` | the four `_nonlayerwise` legs, same code and same prompts with layerwise off. Each stores its full key count and hits +1152 external tokens, so the controls clear the host for every layerwise leg they control for. In the earlier round these controls were themselves degraded at +384, which is what made that round unreadable |
| DCP with matching sizes | PASS | `runs/20261223T202349Z-B7-DCP-MLA2/verdict.txt` | leg `dcp2` at TP=2 with DCP=2 on an MLA config: load=1263 save=1263, 6 keys, 768 external hit tokens, 0 local, and the warm answers match the cold ones. The earlier attempt in `B7-PARALLEL-ROCE` was BLOCKED for a reason that belongs to the probe model, not to this patch: vLLM refuses DCP on GQA and MQA models with this attention backend, and that run used Qwen3-0.6B. |
| PCP with matching sizes (PCP=2) | PASS | `runs/20261223T203323Z-B7-PARALLEL-GQA/verdict.txt` | leg `pcp2`: 18 keys, 1152 external hit tokens, 0 local |
| PCP / DCP mismatch rejected | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | case R07 |
| PP (even partitions, PP=2) | PASS | `runs/20261223T203323Z-B7-PARALLEL-GQA/verdict.txt` | leg `pp2`: 18 keys, 1152 external hit tokens, 0 local |
| PP with uneven partitions | PASS | `runs/20261223T124553Z-B7-PP-UNEVEN/verdict.txt` | leg `pp2_uneven`: `VLLM_PP_LAYER_PARTITION=13,15` against Qwen3-0.6B's 28 layers, which otherwise splits 14/14. The partition is not assumed: the run log records `num_layers=13` and `num_layers=15`, one per stage, and `leg.json` records the environment variable. 18 keys, 1152 external hit tokens, 0 local |
| stacked PCP | FAIL (stacked_pcp_dcp) | `runs/20261223T202658Z-B7-STACKED-MLA2/verdict.txt` | Run, and the result is split. TP=4 with PCP=2 and DCP=2 starts on an MLA config and the layerwise hooks fire hard, load=5519 save=5516, with 6 keys written. The warm round then credits 0 external hits. The `use_layerwise=false` control on the same geometry reads its 6 keys back at +768 external hits, so the host and the geometry are fine and only the layerwise read is missing. Scope this carefully: the support matrix row about PCP and DCP sizes is about matching sizes across a prefill and a decode instance, not about stacking both inside one instance, and the design docs scope stacking to Ascend 950. PCP on its own with layerwise does read back, at +1152 in `B7-PARALLEL-ROCE` leg `pcp2`. An earlier attempt on the default Qwen3-0.6B never started, because vLLM refuses DCP on GQA and MQA models; that run is `B7-STACKED`. |
| KVPP with `load_async=false` | PASS | `runs/20261223T205513Z-A-KVPP-MLA/verdict.txt` | `--additional-config {"enable_kvpp":true}` on an MLA config: layerwise load=241 save=241, 3 keys at 589824 bytes, external +384, local 0, control CONTROL-OK. Scope this to what it shows. vLLM's resolved arguments carry `enable_kvpp: True`, so the flag is accepted and kept, and case R10 in `C-REJECT-ALL` shows the same flag reaching the validator, because KVPP together with DCP is refused and the error names both. The product logs nothing when KVPP is active, so this run does not by itself prove a KVPP-specific data path ran. `load_async=false` is the default and is hardcoded in layerwise mode in `layerwise/pool_scheduler.py`, so every layerwise run in this archive already ran with it. |
| KVPP x Mooncake layerwise DCP rejected | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | case R10, against a config-only MLA directory so that vLLM's GQA/DCP card rule does not refuse first. The rejection is real and names both conflicting options, but it does not come from the Mooncake-specific branch: `vllm_ascend/ascend_config.py` refuses KVPP together with DCP for every backend with "KVPP and DCP cannot be enabled at the same time.", before AscendStore is consulted. The probe shows `patched_modules` empty in every process, so the pool was never even imported - a stronger result than "no thread was created". The consequence for the matrix is that the Mooncake-specific message is unreachable from a user configuration; that branch is pinned by `test_mooncake_dcp.py::TestMooncakeLayerwiseKvppDcp`, which also checks that neither DCP nor KVPP alone produces it |
| **Deployment** - cross-node 1P1D pool write and read | Not verified here | none | HARD BLOCK: one host, no second node. Note that the decode side would also be refused here by the HDK 26.1.0 guard already archived in B5-ROLES |
| **Config contract** - `layerwise_prefetch_layers` invalid value set | PASS | `runs/20261223T195443Z-C-REJECT-ALL/verdict.txt` | cases R03 to R05 at runtime; the full value matrix with per-value exception types is in `tests/ut/distributed/ascend_store/test_layerwise_cache_layout.py` |
| block-key default = 1, explicit override honoured | PASS (limit: default depth 1 must stay within 5% of pinned 2) | `runs/20261222T123401Z-A4-PREFETCH-AB/verdict.txt` | both depths run; unit coverage in `test_pool_worker.py::TestLayerwiseConfigContract` |
| GVA defaults and explicit override | PASS | `runs/20261223T125725Z-D-MEMCACHE/verdict.txt` | leg `prefetch_override` pins `layerwise_prefetch_layers=3` against the GVA default, which is derived from the stage layer count |
| `discard_partial_chunks` default true in both modes | PASS (unit test) | `test_pool_scheduler.py:493` | `TestKVPoolScheduler::test_discard_partial_chunks_resolves_default_true` loops `use_layerwise` over False and True, and for each asserts the scheduler resolves `True` from an empty extra config and `False` from an explicit one. Re-run it with `pytest tests/ut/distributed/ascend_store/test_pool_scheduler.py -k discard_partial_chunks_resolves_default_true`. There is one resolution site, `pool_scheduler.py:159`, and both modes share that scheduler, so there is no second default to drift from. No case script in this archive sets the key, so every archived run, layerwise and control alike, also ran on that default. Adjacent unit coverage: `test_metadata.py` parametrizes it True and False against expected token counts, and `test_hisparse_memcache_registration.py` asserts the HiSparse rejection when it is false. |

## 5. Case verdicts

### A-DSA-V4
Archive: `runs/20261223T183607Z-A-DSA-V4/`
```
case_name=A-DSA-V4
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=1
finished_utc=2026-12-23T18:39:35Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261223T183607Z-A-DSA-V4
```
```
case: A-ATTENTION-FAMILY  family: dsa_v1  model: /evidence/models/dsa4-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261223T183607Z-A-DSA-V4
------------------------------------------------------------------------------------------
layerwise     BLOCKED       HTTPError: 500 Server Error: Internal Server Error for url: http://0.0.0.0:33641/v1/completions
nonlayerwise  CONTROL-FAIL  HTTPError: 500 Server Error: Internal Server Error for url: http://0.0.0.0:42203/v1/completions
------------------------------------------------------------------------------------------
OVERALL: FAIL (nonlayerwise)
```

### A-GLMDSA
Archive: `runs/20261223T182009Z-A-GLMDSA/`
```
case_name=A-GLMDSA
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-23T18:24:32Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261223T182009Z-A-GLMDSA
```
```
case: A-ATTENTION-FAMILY  family: dsa_glm  model: /evidence/models/glmdsa-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261223T182009Z-A-GLMDSA
------------------------------------------------------------------------------------------
layerwise     PASS          load=364 save=364 keys=0.0->3.0 bytes_per_key=720896 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=720896 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-GQA-01
Archive: `runs/20261222T113908Z-A-GQA-01/`
```
case_name=A-GQA-01
case_script=case_gqa_layerwise.py
case_exit=0
judge_script=judge_gqa.py
judge_exit=0
finished_utc=2026-12-22T11:44:51Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_gqa.py runs/20261222T113908Z-A-GQA-01
```
```
case: A-GQA-01  model: Qwen/Qwen3-0.6B
run : /evidence/runs/20261222T113908Z-A-GQA-01
------------------------------------------------------------------------------------
J-connector-load-fired    PASS     calls=1515
J-connector-save-fired    PASS     calls=1514
J-worker-load-fired       PASS     calls=1514
J-worker-save-fired       PASS     calls=1514
J-layer-coverage          PASS     distinct layer_name=28 expected=28
J-connector-load-wrapper  PASS     file=kv_transfer_utils.py:51 wraps=unified_attention_with_output attn_metadata=AscendMetadata layer=model.layers.0.self_attn.attn
J-connector-save-wrapper  PASS     file=kv_transfer_utils.py:57 wraps=unified_attention_with_output attn_metadata=AscendMetadata layer=model.layers.0.self_attn.attn
J-external-hit            PASS     delta_external_hits=384.0 local_prefix_hits_total=0.0
J-store                   PASS     master_key_count 0.0->3.0 master_allocated_bytes->44040192.0
J-pool-read               PASS     delta mem_cache_hit_nums_=3.0 bytes=44040192.0
J-dedup                   PASS     master_key_count 3.0->3.0 put_items 3.0->3.0
J-control                 PASS     layerwise worker calls=0 (connector-level calls=1983, instrumentation present=True)
J-output-equality         PASS     r1==baseline:True r2==baseline:True
------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-HYBRID-XINST2
Archive: `runs/20261223T190706Z-A-HYBRID-XINST2/`
```
case_name=A-HYBRID-XINST2
case_script=case_hybrid_xinstance.py
case_exit=0
judge_script=judge_hybrid_xinstance.py
judge_exit=2
finished_utc=2026-12-23T19:13:43Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_hybrid_xinstance.py runs/20261223T190706Z-A-HYBRID-XINST2
```
```
case: A-HYBRID-XINSTANCE  model: /evidence/models/hyb-tiny8  block_size: 128
run : /evidence/runs/20261223T190706Z-A-HYBRID-XINST2
control: fresh reader process on a shared pool, not a warm round
cache groups seen in run.log: [4]  multi-group: True
------------------------------------------------------------------------------------------------
writer_layerwise     PASS         keys 0.0->16.0 external +0.0 local +0.0 load=360 save=360
reader_layerwise     FAIL         keys 16.0->16.0 external +0.0 local +0.0 load=485 save=485
writer_nonlayerwise  CONTROL-OK   keys 0.0->16.0 external +0.0 local +0.0 load=0 save=0
reader_nonlayerwise  CONTROL-WEAK keys 16.0->16.0 external +0.0 local +0.0 load=0 save=0
------------------------------------------------------------------------------------------------
OVERALL: FAIL
```

### A-KVPP-MLA
Archive: `runs/20261223T205513Z-A-KVPP-MLA/`
```
case_name=A-KVPP-MLA
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-23T20:58:58Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261223T205513Z-A-KVPP-MLA
```
```
case: A-ATTENTION-FAMILY  family: kvpp  model: /evidence/models/mla-tiny4  load_format: dummy
flags: --additional-config {"enable_kvpp":true}
run : /evidence/runs/20261223T205513Z-A-KVPP-MLA
------------------------------------------------------------------------------------------
layerwise     PASS          load=241 save=241 keys=0.0->3.0 bytes_per_key=589824 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=589824 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-MLA
Archive: `runs/20261223T124929Z-A-MLA/`
```
case_name=A-MLA
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-23T12:53:25Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261223T124929Z-A-MLA
```
```
case: A-ATTENTION-FAMILY  family: mla_v1  model: /evidence/models/mla-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261223T124929Z-A-MLA
------------------------------------------------------------------------------------------
layerwise     PASS          load=192 save=192 keys=0.0->3.0 bytes_per_key=589824 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=589824 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-MTP-SFA
Archive: `runs/20261223T185348Z-A-MTP-SFA/`
```
case_name=A-MTP-SFA
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-23T18:58:52Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261223T185348Z-A-MTP-SFA
```
```
case: A-ATTENTION-FAMILY  family: mtp  model: /evidence/models/sfa-mtp4  load_format: dummy
flags: --speculative-config {"method":"mtp","num_speculative_tokens":1}
run : /evidence/runs/20261223T185348Z-A-MTP-SFA
------------------------------------------------------------------------------------------
layerwise     PASS          load=442 save=441 keys=0.0->3.0 bytes_per_key=901120 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=901120 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-REUSE-GLM
Archive: `runs/20261223T184835Z-A-REUSE-GLM/`
```
case_name=A-REUSE-GLM
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-23T18:52:30Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261223T184835Z-A-REUSE-GLM
```
```
case: A-ATTENTION-FAMILY  family: buffer_reuse  model: /evidence/models/glmdsa-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261223T184835Z-A-REUSE-GLM
------------------------------------------------------------------------------------------
layerwise     PASS          load=192 save=192 keys=0.0->51.0 bytes_per_key=720896 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=720896 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A-SFA-V32
Archive: `runs/20261223T180415Z-A-SFA-V32/`
```
case_name=A-SFA-V32
case_script=case_attention_family.py
case_exit=0
judge_script=judge_attention_family.py
judge_exit=0
finished_utc=2026-12-23T18:08:15Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_attention_family.py runs/20261223T180415Z-A-SFA-V32
```
```
case: A-ATTENTION-FAMILY  family: sfa_v1  model: /evidence/models/sfa-tiny4  load_format: dummy
flags: (none)
run : /evidence/runs/20261223T180415Z-A-SFA-V32
------------------------------------------------------------------------------------------
layerwise     PASS          load=260 save=260 keys=0.0->3.0 bytes_per_key=720896 external=+384.0 local=0.0 output_checked=False
nonlayerwise  CONTROL-OK    use_layerwise=false; keys=3.0 bytes_per_key=720896 warm external hits=+384.0 local=0.0
------------------------------------------------------------------------------------------
OVERALL: PASS
```

### A4-PREFETCH-AB
Archive: `runs/20261222T123401Z-A4-PREFETCH-AB/`
```
case_name=A4-PREFETCH-AB
case_script=case_prefetch_ab.py
case_exit=0
judge_script=judge_prefetch_ab.py
judge_exit=0
finished_utc=2026-12-22T12:40:32Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_prefetch_ab.py runs/20261222T123401Z-A4-PREFETCH-AB
```
```
case: A4-PREFETCH-AB  model: Qwen/Qwen3-0.6B
run : /evidence/runs/20261222T123401Z-A4-PREFETCH-AB
shape: 8 requests/round, 2 attempts, max_tokens=32
------------------------------------------------------------------------------
layerwise_prefetch_layers = 1
  cold rounds : {'rounds': 2, 'throughput_tokens_per_s': 116.32, 'mean_latency_s': 2.4518, 'elapsed_s': 19.6153, 'external_hits': 0.0, 'local_prefix_hits_total': 0.0}
  warm rounds : {'rounds': 2, 'throughput_tokens_per_s': 119.72, 'mean_latency_s': 2.3806, 'elapsed_s': 19.0459, 'external_hits': 1024.0, 'local_prefix_hits_total': 0.0}
  hbm idle/peak MB: 28684 / 28795  (samples=37)
  pool at end : key_count=16.0 allocated_bytes=234881024.0 soft_pin=0.0 evicted=0.0 put_items=16.0 pool_reads=16.0
------------------------------------------------------------------------------
layerwise_prefetch_layers = 2
  cold rounds : {'rounds': 2, 'throughput_tokens_per_s': 114.57, 'mean_latency_s': 2.4875, 'elapsed_s': 19.9009, 'external_hits': 0.0, 'local_prefix_hits_total': 0.0}
  warm rounds : {'rounds': 2, 'throughput_tokens_per_s': 116.72, 'mean_latency_s': 2.4418, 'elapsed_s': 19.535, 'external_hits': 1024.0, 'local_prefix_hits_total': 0.0}
  hbm idle/peak MB: 28684 / 28795  (samples=38)
  pool at end : key_count=16.0 allocated_bytes=234881024.0 soft_pin=0.0 evicted=0.0 put_items=16.0 pool_reads=16.0
------------------------------------------------------------------------------
warm throughput  depth1=119.72  depth2=116.72  depth1 relative change=+2.6%
peak HBM (MB)    depth1=28795  depth2=28795  delta=+0
pool bytes held  depth1=234881024.0  depth2=234881024.0  delta=+0
OVERALL: PASS (limit: default depth 1 must stay within 5% of pinned 2)
```

### B5-ROLES
Archive: `runs/20261222T124057Z-B5-ROLES/`
```
case_name=B5-ROLES
case_script=case_roles.py
case_exit=0
judge_script=judge_roles.py
judge_exit=1
finished_utc=2026-12-22T12:48:22Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_roles.py runs/20261222T124057Z-B5-ROLES
```
```
case: B5-ROLES  model: Qwen/Qwen3-0.6B  backend: mooncake
run : runs/20261222T124057Z-B5-ROLES
----------------------------------------------------------------------------------
consumer-leg            BLOCKED  RuntimeError: Server at 0.0.0.0 exited unexpectedly.
consumer_writeback-leg  BLOCKED  RuntimeError: Server at 0.0.0.0 exited unexpectedly.
producer-store          PASS     master_key_count 0.0->4.0 save_kv_layer=3297
producer-output         PASS     greedy text matches the uncached baseline
consumer-load           NO_DATA  leg missing
consumer-writeback      NO_DATA  leg missing
----------------------------------------------------------------------------------
OVERALL: PARTIAL (blocked: consumer-leg, consumer_writeback-leg, consumer-load, consumer-writeback)
```

### B7-DCP-MLA2
Archive: `runs/20261223T202349Z-B7-DCP-MLA2/`
```
case_name=B7-DCP-MLA2
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=0
finished_utc=2026-12-23T20:26:50Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261223T202349Z-B7-DCP-MLA2
```
```
case: B7-PARALLEL  model: /evidence/models/mla-tiny4  backend: mooncake
run : /evidence/runs/20261223T202349Z-B7-DCP-MLA2
--------------------------------------------------------------------------
dcp2  PASS     flags=--tensor-parallel-size 2 --decode-context-parallel-size 2 load=1263 save=1263 keys=0.0->6.0 external=+768.0 local=0.0 warm==cold:True
--------------------------------------------------------------------------
OVERALL: PASS
```

### B7-PARALLEL-GQA
Archive: `runs/20261223T203323Z-B7-PARALLEL-GQA/`
```
case_name=B7-PARALLEL-GQA
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=0
finished_utc=2026-12-23T20:54:39Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261223T203323Z-B7-PARALLEL-GQA
```
```
case: B7-PARALLEL  model: Qwen/Qwen3-0.6B  backend: mooncake
run : /evidence/runs/20261223T203323Z-B7-PARALLEL-GQA
---------------------------------------------------------------------------------------
pcp2               PASS     flags=--tensor-parallel-size 2 --prefill-context-parallel-size 2 load=21022 save=21022 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
pcp2_nonlayerwise  CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
pp2                PASS     flags=--pipeline-parallel-size 2 load=4172 save=4172 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
pp2_nonlayerwise   CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
tp1                PASS     flags=--tensor-parallel-size 1 load=5347 save=5347 keys=0.0->9.0 external=+1152.0 local=0.0 warm==cold:True
tp1_nonlayerwise   CONTROL-OK use_layerwise=false; keys=9.0 bytes_per_key=14680064 warm external hits=+1152.0 local=0.0
tp2                PASS     flags=--tensor-parallel-size 2 load=9867 save=9867 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
tp2_nonlayerwise   CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
---------------------------------------------------------------------------------------
OVERALL: PASS
```

### B7-PARALLEL-ROCE
Archive: `runs/20261223T043509Z-B7-PARALLEL-ROCE/`
```
case_name=B7-PARALLEL-ROCE
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=0
finished_utc=2026-12-23T04:56:52Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261223T043509Z-B7-PARALLEL-ROCE
```
```
case: B7-PARALLEL  model: Qwen/Qwen3-0.6B  backend: mooncake
run : /evidence/runs/20261223T043509Z-B7-PARALLEL-ROCE
---------------------------------------------------------------------------------------
dcp2               BLOCKED  RuntimeError: Server at 0.0.0.0 exited unexpectedly.
pcp2               PASS     flags=--tensor-parallel-size 2 --prefill-context-parallel-size 2 load=20576 save=20574 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
pcp2_nonlayerwise  CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
pp2                PASS     flags=--pipeline-parallel-size 2 load=4687 save=4687 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
pp2_nonlayerwise   CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
tp1                PASS     flags=--tensor-parallel-size 1 load=5308 save=5308 keys=0.0->9.0 external=+1152.0 local=0.0 warm==cold:True
tp1_nonlayerwise   CONTROL-OK use_layerwise=false; keys=9.0 bytes_per_key=14680064 warm external hits=+1152.0 local=0.0
tp2                PASS     flags=--tensor-parallel-size 2 load=10752 save=10752 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
tp2_nonlayerwise   CONTROL-OK use_layerwise=false; keys=18.0 bytes_per_key=7340032 warm external hits=+1152.0 local=0.0
---------------------------------------------------------------------------------------
OVERALL: PARTIAL (blocked: dcp2)
```

### B7-PP-UNEVEN
Archive: `runs/20261223T124553Z-B7-PP-UNEVEN/`
```
case_name=B7-PP-UNEVEN
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=0
finished_utc=2026-12-23T12:49:18Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261223T124553Z-B7-PP-UNEVEN
```
```
case: B7-PARALLEL  model: Qwen/Qwen3-0.6B  backend: mooncake
run : /evidence/runs/20261223T124553Z-B7-PP-UNEVEN
--------------------------------------------------------------------------------
pp2_uneven  PASS     flags=--pipeline-parallel-size 2 load=4828 save=4827 keys=0.0->18.0 external=+1152.0 local=0.0 warm==cold:True
--------------------------------------------------------------------------------
OVERALL: PASS
```

### B7-STACKED-MLA2
Archive: `runs/20261223T202658Z-B7-STACKED-MLA2/`
```
case_name=B7-STACKED-MLA2
case_script=case_parallel.py
case_exit=0
judge_script=judge_parallel.py
judge_exit=1
finished_utc=2026-12-23T20:32:35Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_parallel.py runs/20261223T202658Z-B7-STACKED-MLA2
```
```
case: B7-PARALLEL  model: /evidence/models/mla-tiny4  backend: mooncake
run : /evidence/runs/20261223T202658Z-B7-STACKED-MLA2
--------------------------------------------------------------------------------------------------
stacked_pcp_dcp               FAIL     flags=--tensor-parallel-size 4 --prefill-context-parallel-size 2 --decode-context-parallel-size 2 load=5519 save=5516 keys=0.0->6.0 external=+0.0 local=0.0 warm==cold:True  | fetch external=+0.0 local=0.0
stacked_pcp_dcp_nonlayerwise  CONTROL-OK use_layerwise=false; keys=6.0 bytes_per_key=589824 warm external hits=+768.0 local=0.0
--------------------------------------------------------------------------------------------------
OVERALL: FAIL (stacked_pcp_dcp)
```

### C-REJECT-ALL
Archive: `runs/20261223T195443Z-C-REJECT-ALL/`
```
case_name=C-REJECT-ALL
case_script=case_rejections.py
case_exit=0
judge_script=judge_rejections.py
judge_exit=0
finished_utc=2026-12-23T20:09:13Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_rejections.py runs/20261223T195443Z-C-REJECT-ALL
```
```
case: C-REJECT  model: Qwen/Qwen3-0.6B
run : /evidence/runs/20261223T195443Z-C-REJECT-ALL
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

### D-MEMCACHE
Archive: `runs/20261223T125725Z-D-MEMCACHE/`
```
case_name=D-MEMCACHE
case_script=case_memcache.py
case_exit=0
judge_script=judge_memcache.py
judge_exit=0
finished_utc=2026-12-23T13:04:20Z
```
Re-derive the verdict from the archive:
```
python3 scripts/judge_memcache.py runs/20261223T125725Z-D-MEMCACHE
```
```
case: D-MEMCACHE  backend: memcache  protocol: host_tcp  model: Qwen/Qwen3-0.6B
run : /evidence/runs/20261223T125725Z-D-MEMCACHE
-----------------------------------------------------------------------------------------------
layerwise          PASS          prefetch=default load=2019 save=2019 external=+384.0 queries=+567.0 local=0.0 warm==cold:True
nonlayerwise       CONTROL-OK    use_layerwise=false; warm external hits=+384.0 queries=+567.0 local=0.0
prefetch_override  PASS          prefetch=3 load=2671 save=2671 external=+384.0 queries=+567.0 local=0.0 warm==cold:True
-----------------------------------------------------------------------------------------------
OVERALL: PASS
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
- **`dsa_v41_flashmla`.** Needs the A5 packed-cache capability and Ascend 950.
  This host is A2.

**Not run in this round, but not blocked either**

- **SFA, DSA, MTP, QSA and the positive buffer-reuse row.** Each is reachable
  with a config-only model directory and `--load-format dummy`, the same
  technique the MLA and hybrid rows use, because the KV-pool path moves bytes and
  never reads a weight value. They were not built and run here, so no evidence is
  claimed for them.
- **Stacked PCP.** Accepted at configuration time on 4 of this host's 8 cards,
  so it is worth running; the design docs scope stacking to Ascend 950.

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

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

<!-- MATRIX -->

## 5. Case verdicts

<!-- CASES -->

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

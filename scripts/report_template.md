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

# Superseded runs

Run directories are never reused or overwritten, so every attempt is kept,
including the ones that failed for a reason in the harness rather than in the
code under test. The authoritative runs sit at the top level of `runs/`; the
attempts they replaced are under `runs/superseded/`.

| Case | Authoritative run | Superseded | Why |
| --- | --- | --- | --- |
| A-GQA-01 | `20261222T113908Z-A-GQA-01` | `20261222T111516Z`, `20261222T112355Z` | The tracer patched `builtins.__import__`, which misses `importlib.import_module`, so it never attached to the worker process. The store, fetch and dedup checks in those runs still passed. |
| A-GQA-01 | `20261222T113908Z-A-GQA-01` | `20261222T113026Z` | Hooks were captured, but two judge criteria were wrong: one looked for `unified_attention_with_output` on the stack, which cannot be there at hook time, and the negative control counted connector-level hooks, which vLLM core calls in any configuration. |
| A4-PREFETCH-AB | `20261222T123401Z-A4-PREFETCH-AB` | `20261222T115926Z` | The HBM sampler subclassed `threading.Thread` and assigned `self._stop`, which shadows an internal method, so thread teardown raised `TypeError: 'Event' object is not callable`. |
| B5-ROLES | `20261222T124057Z-B5-ROLES` | `20261222T120325Z` | A refused leg aborted the whole run instead of being recorded, so the producer leg's result was lost. |
| B7-PARALLEL | `20261222T125026Z-B7-PARALLEL` | `20261222T120932Z` | The judge read hook names without their class prefix, so it reported zero calls where the archive holds thousands. Re-judging that archive with the fixed judge gives the real counts. |
| B7-PARALLEL | `20261222T125026Z-B7-PARALLEL` | `20261222T122204Z` | Prompts were one block long, there was no single-rank reference leg, and the warm round started before the cold round's writes had settled. |
| B7-PARALLEL | `20261223T043509Z-B7-PARALLEL-ROCE` | `20261222T125026Z-B7-PARALLEL`, `20261222T130533Z-B7-TP-CONTROL`, `20261222T131122Z-B7-PP-CONTROL` | The harness never pinned a transport descriptor for the Store engine, so HIXL derived its own endpoint list and settled on device HCCS, which this A2 host does not support for that path. Every cross-rank put failed with `aclrtIpcMemImportByKey ... 107000` and `-800`, which those runs recorded as a hardware limit. It was not: with `roce:device` pinned, tp2, pp2 and pcp2 each store their full 18 keys and hit +1152 external tokens, and the whole-block controls go from +384 to +1152. The superseded archives are kept because they are the negative half of that A/B, and `case_parallel.py --no-transport-pin` reproduces them on demand. |
| C-REJECT | `20261223T130420Z-C-REJECT2` | `20261222T114516Z-C-REJECT` | Cases R01 to R09 pass in both. The re-run exists because R10 and R11 were probed against the wrong model: R10 needs an MLA config so that vLLM's GQA/DCP card rule does not refuse first, and R11 needs a config that declares `index_topk`. R10 then succeeded in `20261223T133148Z-C-REJECT3`; R11 still fails, for the reason recorded on its matrix row. |
| C-REJECT (R10, R11 only) | `20261223T133148Z-C-REJECT3` | - | Not a replacement for a failed run but a narrowed re-probe, using the `--cases` selector added to `case_rejections.py` so one case can be retried without re-running the whole set. Its `verdict_at_run_time.txt` predates the judge learning to tell "the pool was never imported" apart from "the tracer never ran"; `verdict.txt` is the re-judged result. |

Every superseded archive still holds its raw `result.json`, so re-running the
current judge over it reproduces the corrected verdict.

## Script revisions between runs

The runs were not all produced by the same revision of the case scripts; each
run's `env_snapshot.txt` records the sha256 of every script present when it
started. `case_parallel.py` changed twice during the parallelism work, to add
the `tp1` reference leg, the settle wait and the whole-block control legs, so
the three parallelism runs carry three different hashes and only the last
matches the shipped copy. The recorded `argv` of every leg is archived, which
is what pins the configuration each leg actually ran.

## Re-judged verdicts

Four archives hold a `verdict_at_run_time.txt` next to `verdict.txt`. Their
`verdict.txt` was recomputed with the fixed judge after the run, from the same
untouched `result.json`; the original is kept so the correction is visible.

- `20261222T124057Z-B5-ROLES`, `20261222T120932Z-B7-PARALLEL` and
  `20261222T122204Z-B7-PARALLEL`: the judge read hook names without their class
  prefix, so it reported zero hook calls where the archive holds thousands.
- `20261222T114516Z-C-REJECT`: the judge now classifies a case whose own message
  never appears because the engine refused the configuration earlier as BLOCKED
  rather than FAIL, and quotes the earlier refusal. R10 and R11 moved from FAIL
  to BLOCKED on that rule; the other nine cases are unchanged.

## Config-only model probes: two failed attempts before the working one

The SFA and DSA rows needed a shrunk but schema-valid config. Three attempts are
archived, each failing for a different reason in my harness, none of them a
property of the feature under test.

- `20261223T174954Z-A-SFA-V32`: both legs died in `AutoTokenizer.from_pretrained`.
  A config-only directory has no tokenizer and vLLM loads one before the engine
  starts. Fixed by copying the tokenizer already archived under
  `models/mla-tiny4/` into each probe directory.
- `20261223T175838Z-A-SFA-V32`: both legs served HTTP but answered 404 on
  `/v1/completions`. The config classes do not default `architectures`, so vLLM
  resolved `--runner auto` to `pooling` and `--convert auto` to `embed`; the
  server registered `/pooling` and no completions route. Fixed by an
  `ARCHITECTURES` map in `scripts/make_model_config.py`.
- `20261223T175405Z-A-SFA-V32`: both legs reached the model and died in
  `aclnnMoeGatingTopK` with error 561103. I had shrunk `n_routed_experts` to 4
  while the class default keeps `num_experts_per_tok=8`, `n_group=8` and
  `topk_group=4`, so the grouped top-k had fewer experts than it selects. Fixed
  by setting `first_k_dense_replace` equal to `num_hidden_layers`, which makes
  every layer dense. The KV path under test does not involve MoE.

Earlier hand-written configs are superseded by `scripts/make_model_config.py`,
which instantiates the registered config class and overrides only size fields,
so the class validates every field it requires. The previous `models/dsv41-tiny`
directory used `model_type: deepseek_v41`, which is not a registered model type
at all; the registered sparse types here are `deepseek_v32` and `deepseek_v4`.

# Verification archive for vllm-project/vllm-ascend#14144 (PR #26704)

This branch carries only evidence. It holds no source change. The PR itself is
on `layerwise-contract-14144`.

## Layout

| Path | What it is |
| --- | --- |
| `REPORT.md` | The support matrix, one row per claim, with the run directory that backs it or the reason it has none |
| `runs/<timestamp>-<case>/` | One run. Never reused, never overwritten |
| `runs/superseded/` | Runs replaced by a later one, with `SUPERSEDED.md` saying what was wrong with each |
| `scripts/` | Every case and judge script, plus the config generator |
| `models/` | Config-only probe models. Tokenizers are not redistributed here; see below |

## What a run directory holds

- `run.log` is the raw stdout and stderr of the case script, unedited.
- `result.json` is measurement only. No verdict is computed while a server runs.
- `verdict.txt` is recomputed from `result.json` by the matching
  `scripts/judge_*.py`, so every verdict can be re-derived without hardware:

  ```bash
  python3 scripts/judge_attention_family.py runs/<dir>
  ```

- `env_snapshot.txt` records the host, driver, vLLM commit, repo base commit,
  the patch sha256 and the sha256 of every script present when the run started.
- `run_meta.txt` records the case and judge exit codes.
- `verdict_at_run_time.txt`, where present, is the original verdict kept beside
  a recomputed one so a judge fix stays visible.

## Reproducing a run

The runs were produced inside a container that can open `/dev/davinci*`, with
the repo at the base commit plus `scripts/pr26704-source.patch`. The env
snapshot of each run names both. From there:

```bash
bash scripts/run_case.sh <CASE-NAME> case_<x>.py judge_<x>.py [case args...]
```

The case args used are in each run's `result.json` and in each leg's
`leg.json` under `argv`.

## Probe models

`models/*/` are config-only directories built by
`scripts/make_model_config.py`, which instantiates the registered config class
and overrides size fields only, so the class validates every field it
requires. Hand-written config files do not survive the stricter config
classes. Weights are never loaded: every probe run passes
`--load-format dummy`, because this path moves KV bytes and never reads a
weight value. The consequence is that output equality cannot be checked on
those runs, and `result.json` records that in `output_equality_checked`.

Tokenizer files are not included here. Each probe directory needs
`tokenizer.json` and `tokenizer_config.json` copied in from any model with a
compatible vocabulary size before it will start.

## Sanitising

Paths and host names were replaced before publishing. `scripts/sanitize_artifacts.py`
performs the substitution and is in this branch.

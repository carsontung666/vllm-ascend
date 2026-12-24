#!/usr/bin/env python3
"""Generate runs/SUPERSEDED.md with coverage asserted, not hand-maintained.

Every directory under runs/superseded/ must match exactly one rule. If one does
not, this script fails instead of quietly shipping an index that omits it. The
earlier hand-written index covered 16 of 32 directories and nobody noticed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# (regex over the directory name, authoritative run, reason). Order matters:
# the first match wins, so put specific rules before general ones.
RULES: list[tuple[str, str, str]] = [
    (r"^20261224T033632Z-B7-STACKED-NSPROBE$", "`20261224T033729Z-B7-STACKED-NSPROBE`",
     "Harness error, not a product result. The namespace probe was launched with "
     "`PYTHONPATH=/evidence/scripts`, which replaced the container's CANN paths instead of extending "
     "them, so the case died early with `ModuleNotFoundError: No module named 'tests'`. The case "
     "script already puts its own scripts directory on the subprocess path, so the override was "
     "unnecessary; the re-run sets only `LW_NS_PROBE=1`."),
    (r"^20261224T000741Z-B7-DCP-MLA2-REBASE$", "`20261224T000827Z-B7-DCP-MLA2-REBASE`",
     "The first run after the container was moved to the PR commit. It died before serving: "
     "`ImportError: cannot import name '_build_info' from 'vllm_ascend'`. `_build_info.py` and "
     "`_version.py` are generated at build time and gitignored, so replacing the source tree "
     "removed them. Restored from the image's own copy."),
    (r"^20261224T00(1341|1953|2348|2715)Z-.*-RB$", "the same case re-run after 02:33Z",
     "Made while the container's `vllm_ascend/` was missing the roughly 1100 build artifacts "
     "the image ships but git does not track, including `vllm_ascend_C` and the CANN custom-op "
     "vendor tree, because the source tree had been replaced with `git archive` plus "
     "`git checkout -f`. SFA-family models fail in inference with `'_OpNamespace' '_C_ascend' "
     "object has no attribute 'npu_sparse_flash_attention'` in that state. Two of these runs "
     "passed anyway; they are superseded all the same, because a pass from an environment "
     "missing a thousand files proves nothing. `scripts/rerun_on_pr_base.sh` now refuses to "
     "start unless `git status --porcelain -- vllm_ascend` is empty and the custom ops are "
     "registered."),
    (r"^20261224T(003313|003923|004326|004728|010236|012430|013211|013912|014321|014723|015125|015528|015856|020444|021130|021820|022331|023008)Z-.*-RB$", "the matching `-RB2` run",
     "Round two. Measured on `25b6d155`, a commit of this PR on base `bfb72e00`, in a repaired "
     "container, so these are sound measurements of the code as it stood. They are superseded "
     "because the PR was then rebased onto `main` at `9ecf6dad`, and upstream had moved roughly "
     "+460/-628 lines across 21 files under "
     "`vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/` in the interval, including "
     "three native-KVCacheGroup refactors (`97ad71f3`, `0a17db77`, `c6128413`). Every verdict "
     "reproduced on the rebased commit; the counts did not, which is why these are kept rather "
     "than cited."),
    (r"^20261224T000827Z-B7-DCP-MLA2-REBASE$", "`B7-DCP-MLA2-RB2`",
     "Round two, same reason as the `-RB` set: a sound measurement of `25b6d155`, superseded by "
     "the rebase onto `9ecf6dad`. It was the only measurement of the DCP-alone matrix row, so "
     "that row was re-run separately rather than in the main queue."),
    (r"^20261224T03(3729|4151|4543)Z-B7-STACKED-NS(PROBE|IDENT|PARTS)$", "`B7-STACKED-NSPARTS-RB2`",
     "The three namespace probes that located the stacked PCP+DCP root cause, run on `25b6d155`. "
     "`backend/layerwise_keys.py` is untouched by upstream across the rebase and "
     "`_ascend_cp_pool_model_hash` is still written in exactly one place, so the finding was "
     "expected to hold, but these were measured on code that has since moved. NSPROBE and "
     "NSIDENT were the narrower first and second passes; NSPARTS is the per-component hash dump "
     "that isolates `model_hash`, and it is the one re-run."),
    (r"-RB$", "re-run on a repaired container",
     "Made while the container's `vllm_ascend/` was missing the ~1100 build artifacts the image ships but git "
     "does not track, including `vllm_ascend_C` and the CANN custom-op vendor tree, because the source tree had "
     "been replaced with `git archive` plus `git checkout -f`. SFA-family models fail in inference with "
     "`'_OpNamespace' '_C_ascend' object has no attribute 'npu_sparse_flash_attention'` in that state. Two of "
     "these runs passed anyway; they are superseded all the same, because a pass from an environment that was "
     "missing a thousand files proves nothing. `scripts/rerun_on_pr_base.sh` now refuses to start unless "
     "`git status --porcelain -- vllm_ascend` is empty and the custom ops are registered."),
    (r"20261222T11(1516|2355)Z-A-GQA-01$", "`20261222T113908Z-A-GQA-01`",
     "The tracer patched `builtins.__import__`, which misses `importlib.import_module`, so it never attached to "
     "the worker process. The store, fetch and dedup checks in those runs still passed."),
    (r"20261222T113026Z-A-GQA-01$", "`20261222T113908Z-A-GQA-01`",
     "Hooks were captured, but two judge criteria were wrong: one looked for `unified_attention_with_output` on "
     "the stack, which cannot be there at hook time, and the negative control counted connector-level hooks, "
     "which vLLM core calls in any configuration."),
    (r"20261222T115926Z-A4-PREFETCH-AB$", "`20261222T123401Z-A4-PREFETCH-AB`",
     "The HBM sampler subclassed `threading.Thread` and assigned `self._stop`, which shadows an internal method, "
     "so thread teardown raised `TypeError: 'Event' object is not callable`."),
    (r"20261222T120325Z-B5-ROLES$", "`20261222T124057Z-B5-ROLES`",
     "A refused leg aborted the whole run instead of being recorded, so the producer leg's result was lost."),
    (r"20261222T120932Z-B7-PARALLEL$", "`20261222T125026Z-B7-PARALLEL`",
     "The judge read hook names without their class prefix, so it reported zero calls where the archive holds "
     "thousands. Re-judging that archive with the fixed judge gives the real counts."),
    (r"20261222T122204Z-B7-PARALLEL$", "`20261222T125026Z-B7-PARALLEL`",
     "Prompts were one block long, there was no single-rank reference leg, and the warm round started before the "
     "cold round's writes had settled."),
    (r"20261222T(125026Z-B7-PARALLEL|130533Z-B7-TP-CONTROL|131122Z-B7-PP-CONTROL)$", "`20261223T043509Z-B7-PARALLEL-ROCE`",
     "The harness never pinned a transport descriptor for the Store engine, so HIXL derived its own endpoint list "
     "and settled on device HCCS, which this A2 host does not support for that path. Every cross-rank put failed "
     "with `aclrtIpcMemImportByKey ... 107000` and `-800`, which those runs recorded as a hardware limit. It was "
     "not: with `roce:device` pinned, tp2, pp2 and pcp2 each store their full 18 keys and hit +1152 external "
     "tokens, and the whole-block controls go from +384 to +1152. These archives are kept because they are the "
     "negative half of that A/B, and `case_parallel.py --no-transport-pin` reproduces them on demand."),
    (r"20261222T114516Z-C-REJECT$", "`20261223T130420Z-C-REJECT2`",
     "Cases R01 to R09 pass in both. The re-run exists because R10 and R11 were probed against the wrong model: "
     "R10 needs an MLA config so that vLLM's GQA/DCP card rule does not refuse first, and R11 needs a config that "
     "declares `index_topk`."),
    (r"20261223T130420Z-C-REJECT2$", "`20261223T195443Z-C-REJECT-ALL`",
     "R10 was still unresolved here and R11 had not yet been routed through `MultiConnector`."),
    (r"20261223T133148Z-C-REJECT3$", "`20261223T195443Z-C-REJECT-ALL`",
     "A narrowed re-probe of R10 and R11 only, using the `--cases` selector, rather than a replacement for a "
     "failed run. Its `verdict_at_run_time.txt` predates the judge learning to tell \"the pool was never "
     "imported\" apart from \"the tracer never ran\"; `verdict.txt` is the re-judged result."),
    (r"20261223T(193320Z-C-REJECT4|195030Z-C-REJECT-R11|195251Z-C-REJECT-R11B)$", "`20261223T195443Z-C-REJECT-ALL`",
     "R11 probes taken before the configuration that actually reaches the HiSparse gate was found. The gate's own "
     "message asks for both connectors nested in `MultiConnector`, and Ascend HiSparse SFA additionally wants a "
     "top-k divisible by 128, so a model declaring `index_topk: 128` was needed. Each of these recorded "
     "`matched=False` with no threads and no backend client, which is the harness reporting that the refusal it "
     "expected never happened."),
    (r"20261223T174954Z-A-SFA-V32$", "`20261223T180415Z-A-SFA-V32`",
     "The server exited during startup: `Couldn't instantiate the backend tokenizer from one of:`. The generated "
     "config-only probe directory had no tokenizer files yet. Later probe directories copy a tokenizer in from "
     "`mla-tiny4`, which is why the archive ships configs without tokenizers and says so in `README.md`."),
    (r"20261223T175405Z-A-SFA-V32$", "`20261223T180415Z-A-SFA-V32`",
     "Engine core initialization failed in the MoE router: `MoeGatingTopKKernelNpuOpApi.cpp:104 NPU function "
     "error: call aclnnMoeGatingTopK failed, error code is 561103`. The shrunk config's expert and top-k counts "
     "were not a shape the kernel accepts."),
    (r"20261223T175838Z-A-SFA-V32$", "`20261223T180415Z-A-SFA-V32`",
     "The server came up but `/v1/completions` returned 404, with `pooling` among the available routes. The "
     "registered config classes do not default `architectures`, so vLLM resolved `--runner auto` to `--runner "
     "pooling` and served no completions endpoint. `make_model_config.py` now writes `architectures` explicitly."),
    (r"20261223T132611Z-A-SFA$", "`20261223T180415Z-A-SFA-V32`",
     "The server exited during startup. The hand-written `deepseek_v41` config directory could not be loaded: "
     "`DeepseekV41Config got \\`key=rope_scaling\\` in kwargs but hasn't set it as attribute`, after which "
     "`standardize_rope_params` dies on `self.rope_parameters`. The row was re-probed on a `deepseek_v32` config."),
    (r"20261223T18(0908|1300|1652)Z-A-(DSA|MTP|REUSE)-V4$", "`20261223T183607Z-A-DSA-V4` and the SFA-family rows",
     "First DSA probe shape, refused by the kernel: `num_heads_q should be 64 or 32, but got 4`. One model config "
     "backs the DSA, MTP and buffer-reuse rows, so all three iterate together."),
    (r"20261223T18(2509|2826|3153)Z-A-(DSA|MTP|REUSE)-V4$", "`20261223T183607Z-A-DSA-V4` and the SFA-family rows",
     "Second DSA probe shape, after raising the head count to 32. Refused by the `Compressor_0` tiling: "
     "`hiddenSize should be whthin [1k, 10k] and be 512-aligned, but got 256`, the product's own spelling. These "
     "runs also carry the `507018` launch failure that the third shape hits."),
    (r"20261223T18(3935|4304)Z-A-(MTP|REUSE)-V4$", "`20261223T185348Z-A-MTP-SFA` and `20261223T184835Z-A-REUSE-GLM`",
     "Third DSA probe shape, with hidden size raised to 1024. It gets past both earlier constraints and then dies "
     "in `aclnnTransposeBatchMatMul` with `507018`, which is where the DSA row stops. The MTP and buffer-reuse "
     "rows were moved onto SFA and GLM models, which do not carry that constraint."),
    (r"20261223T185916Z-A-HYBRID-XINST$", "`20261223T190706Z-A-HYBRID-XINST2`",
     "Nothing was stored on any leg, controls included: keys went 0 to 0 everywhere. The cause is in the "
     "configuration, not the code: `hash_block_size` was 640 while the prompts were 175 tokens, so no whole block "
     "was ever cacheable. The re-run lengthens the prompts to 802 tokens."),
    (r"20261223T201053Z-B7-STACKED$", "`20261223T202658Z-B7-STACKED-MLA2`",
     "The server exited at startup because the harness still served Qwen3-0.6B, and vLLM refuses Decode Context "
     "Parallelism for GQA/MQA models on this backend. The leg needs an MLA config, which is also the root cause "
     "of the long-standing `dcp2` BLOCKED result."),
    (r"20261223T201330Z-B7-STACKED-MLA$", "`20261223T202658Z-B7-STACKED-MLA2`",
     "The leg ran, but `case_parallel.py` wrote the `MODEL` constant into `result.json` instead of the `--model` "
     "override, so the archive named Qwen3-0.6B for a run served from an MLA config. A reviewer reproducing from "
     "this archive would have launched the wrong model."),
    (r"20261223T202025Z-B7-DCP-MLA$", "`20261223T202349Z-B7-DCP-MLA2`",
     "Same reporting defect as the stacked run above: `result.json` recorded the default model rather than the "
     "one actually served."),
    (r"^2026122[23]T.*", "the matching `-RB` run from 2026-12-24",
     "Measured on vllm-ascend `bb0a34b9b` with the change applied as a patch. The PR sits on "
     "`bfb72e00`, and six upstream commits touched the three files this PR edits in that span: "
     "`96e218c8` (#27136, which batches Mooncake layerwise GETs and prefetches the first layer, "
     "the same machinery this PR changes), `b876a9af`, `f97d7350`, `ba03c13f`, `957536a3` and "
     "`2c3618a0`. The file-level gap is `layerwise/pool_worker.py` +175/-51, "
     "`shared_transfer.py` +53/-31 and `layerwise_cache_layout.py` -36, so these runs do not "
     "describe the code under review. Every verdict reproduced on the PR commit, but the "
     "counts moved, which is why the re-run was necessary rather than cosmetic: `dcp2` went "
     "from load=1263 to load=1384, SFA from load=260 to load=192, and the prefetch A/B "
     "reversed direction from +2.6 percent to -1.8 percent. These archives are kept as the "
     "before half of that comparison."),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/SUPERSEDED.md")
    args = ap.parse_args()

    sup = Path(args.runs) / "superseded"
    dirs = sorted(d.name for d in sup.iterdir() if d.is_dir())

    grouped: dict[tuple[str, str], list[str]] = {}
    unmatched: list[str] = []
    for name in dirs:
        for pattern, authoritative, reason in RULES:
            if re.search(pattern, name):
                grouped.setdefault((authoritative, reason), []).append(name)
                break
        else:
            unmatched.append(name)

    if unmatched:
        print("ERROR: no rule covers these superseded run directories:", file=sys.stderr)
        for name in unmatched:
            print(f"  {name}", file=sys.stderr)
        print("Add a rule to RULES in this script rather than editing the output.", file=sys.stderr)
        return 1

    lines = [
        "# Superseded runs",
        "",
        "Run directories are never reused or overwritten, so every attempt is kept,",
        "including the ones that failed for a reason in the harness or the environment",
        "rather than in the code under test. The authoritative runs sit at the top level",
        "of `runs/`; the attempts they replaced are under `runs/superseded/`.",
        "",
        "This file is generated by `scripts/build_superseded.py`, which fails if any",
        "directory under `runs/superseded/` has no recorded reason. Do not edit it by",
        "hand.",
        "",
        "| Superseded | Authoritative run | Why |",
        "| --- | --- | --- |",
    ]
    for (authoritative, reason), names in sorted(grouped.items(), key=lambda kv: min(kv[1])):
        cell = ", ".join(f"`{n}`" for n in sorted(names))
        lines.append(f"| {cell} | {authoritative} | {reason} |")
    # Count it rather than assert it: this sentence was wrong once already,
    # because directories were added after the number was typed.
    without_result = sorted(d for d in dirs if not (sup / d / "result.json").is_file())
    missing = ", ".join(f"`{d}`" for d in without_result)
    lines += [
        "",
        f"{len(dirs)} superseded run directories, all accounted for above.",
        "",
        "Every superseded archive that got far enough to measure something still holds",
        "its raw `result.json`, so re-running the judge script against it reproduces the",
        f"verdict recorded at the time. {len(without_result)} do not, because the run died",
        "before writing one; one of those has a judge traceback as its `verdict.txt`, which",
        "is what that failure looks like. They are kept so the count of attempts stays",
        f"honest. Without a `result.json`: {missing}.",
        "",
    ]
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}: {len(dirs)} directories in {len(grouped)} groups")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

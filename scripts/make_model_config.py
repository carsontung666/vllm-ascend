#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a shrunk but schema-valid config-only model directory.

The config class is instantiated from the transformers registry, so every
field the class requires is present with its real default. Only the size
fields are overridden. Hand-written config.json files do not survive the
stricter config classes (a deepseek_v2 body relabelled deepseek_v41 is not
schema-valid, and deepseek_v41 is not even a registered model type).

usage: make_model_config.py --model-type deepseek_v32 --out-dir DIR [--layers 4] [--set k=v ...]
"""

import argparse
import json
import pathlib
import sys

# Layer-type vocabularies keep layer_types consistent with num_hidden_layers.
# A truncated list of the wrong length is rejected downstream.
REPEATING = ("indexed_attention", "linear_attention", "full_attention", "heavily_compressed_attention", "compressed_sparse_attention")

# The config classes do not default ``architectures``, and without it vLLM
# resolves ``--runner auto`` to ``pooling``/``embed``: the server comes up but
# serves no /v1/completions route, so every leg 404s.
ARCHITECTURES = {
    "deepseek_v2": ["DeepseekV2ForCausalLM"],
    "deepseek_v32": ["DeepseekV32ForCausalLM"],
    "deepseek_v4": ["DeepseekV4ForCausalLM"],
    "glm_moe_dsa": ["GlmMoeDsaForCausalLM"],
    "qwen3_next": ["Qwen3NextForCausalLM"],
}


def shrink_layer_types(values, layers):
    """Repeat the class default's own pattern up to ``layers`` entries."""
    if not values:
        return None
    period = len(values)
    for size in range(1, period + 1):
        if all(values[i] == values[i % size] for i in range(period)):
            period = size
            break
    return [values[i % period] for i in range(layers)]


def coerce(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if text in ("true", "false"):
        return text == "true"
    if text == "null":
        return None
    if text.startswith(("[", "{")):
        return json.loads(text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    from transformers import CONFIG_MAPPING
    import vllm_ascend  # noqa: F401  registers the Ascend config classes

    try:
        cls = CONFIG_MAPPING[args.model_type]
    except KeyError:
        print(f"model_type {args.model_type!r} is not registered", file=sys.stderr)
        print("registered:", sorted(CONFIG_MAPPING.keys()), file=sys.stderr)
        return 2

    cfg = cls().to_dict()
    base_layers = cfg.get("num_hidden_layers")
    cfg["num_hidden_layers"] = args.layers
    # Every per-layer list has to stay the same length as the stack. The class
    # validates each one, so missing a field here fails loudly, not silently.
    for key, value in list(cfg.items()):
        if isinstance(value, list) and base_layers and len(value) == base_layers:
            cfg[key] = shrink_layer_types(value, args.layers)
    # Keep the dense prefix inside the shrunk stack.
    if isinstance(cfg.get("first_k_dense_replace"), int):
        cfg["first_k_dense_replace"] = min(cfg["first_k_dense_replace"], max(0, args.layers - 1))
    if not cfg.get("architectures") and args.model_type in ARCHITECTURES:
        cfg["architectures"] = ARCHITECTURES[args.model_type]
    for item in args.set:
        key, _, value = item.partition("=")
        cfg[key] = coerce(value)

    # Re-validate through the class so an override cannot produce a config
    # the loader will reject later.
    checked = cls(**{k: v for k, v in cfg.items() if not k.startswith("_")}).to_dict()
    checked.pop("_name_or_path", None)

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(checked, indent=2, sort_keys=True, default=str) + "\n")
    gen = {"_from_model_config": True, "transformers_version": checked.get("transformers_version", "")}
    (out / "generation_config.json").write_text(json.dumps(gen, indent=2) + "\n")
    print(f"wrote {out}/config.json  model_type={checked.get('model_type')} layers={checked.get('num_hidden_layers')}")
    for k in ("architectures", "layer_types", "index_topk", "num_nextn_predict_layers", "kv_lora_rank", "num_key_value_heads"):
        if k in checked:
            v = checked[k]
            print(f"   {k} = {v if not isinstance(v, list) else v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

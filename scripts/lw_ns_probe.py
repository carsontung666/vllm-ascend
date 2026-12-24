# SPDX-License-Identifier: Apache-2.0
"""Log the layerwise key namespace from whichever process derives it.

The stacked-CP path builds the namespace from a digest over block sizes and
derives it independently in the scheduler and in every worker. The source
docstring states the invariant ("the scheduler and every stage must derive the
same namespace") but nothing asserts it. If the two disagree, every key differs
by that suffix, so the pool fills normally and the hit check matches nothing,
with no error raised anywhere. This probe prints both values so they can be
compared directly.

Patching happens after the target module is first imported, through a
post-import hook, so nothing is imported earlier than the run would import it.
"""

import importlib.util
import os
import sys

TARGET = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise"
FUNCTIONS = ("stacked_cp_layout_namespace", "layerwise_topology_namespace", "layerwise_cp_layout_digest")


def _patch(module) -> None:
    tag = f"pid={os.getpid()}"
    for name in FUNCTIONS:
        original = getattr(module, name, None)
        if original is None or getattr(original, "_ns_probed", False):
            continue

        def make(name, original):
            def probed(*args, **kwargs):
                value = original(*args, **kwargs)
                sizes = args[2] if len(args) > 2 else kwargs.get("block_sizes")
                print(f"[NS-PROBE] {tag} fn={name} block_sizes={sizes} value={value!r}", flush=True)
                if name == "layerwise_cp_layout_digest" and args:
                    # Dump the identity components so a divergence names its own field.
                    try:
                        cfg = args[0]
                        par = cfg.parallel_config
                        mod = cfg.model_config
                        cache = cfg.cache_config
                        print(
                            f"[NS-IDENT] {tag}"
                            f" tp={par.tensor_parallel_size}"
                            f" pcp={par.prefill_context_parallel_size}"
                            f" dcp={par.decode_context_parallel_size}"
                            f" interleave={getattr(par, 'cp_kv_cache_interleave_size', None)}"
                            f" pp={par.pipeline_parallel_size}"
                            f" cache_block={getattr(cache, 'block_size', None)}"
                            f" mamba_block={getattr(cache, 'mamba_block_size', None)}"
                            f" model={str(mod.model)!r}",
                            flush=True,
                        )
                    except Exception as error:
                        print(f"[NS-IDENT] {tag} dump failed: {error}", flush=True)
                    # Hash each identity component separately so the divergence
                    # names its own field instead of hiding in one digest.
                    try:
                        from copy import copy as _copy

                        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import (
                            infer_group_block_sizes,
                        )
                        from vllm.config import get_hash_factors  # noqa: F401
                    except Exception:
                        get_hash_factors = None
                    try:
                        cfg, kvcc = args[0], args[1]
                        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import layerwise_keys as lk

                        cache = _copy(cfg.cache_config)
                        groups = getattr(kvcc, "kv_cache_groups", None)
                        resolved = lk.infer_group_block_sizes(cache.block_size, groups)
                        cache.block_size = min(resolved)
                        gg = getattr(kvcc, "global_kv_cache_groups", ()) or ()
                        print(
                            f"[NS-PARTS] {tag}"
                            f" group_block_sizes={list(resolved)}"
                            f" resolved_cache_block={cache.block_size}"
                            f" cache_hash={lk.hash_config(cache)}"
                            f" model_hash={lk.hash_config(cfg.model_config)}"
                            f" n_groups={len(groups) if groups is not None else None}"
                            f" n_global_groups={len(gg)}",
                            flush=True,
                        )
                    except Exception as error:
                        print(f"[NS-PARTS] {tag} parts failed: {error}", flush=True)
                return value

            probed._ns_probed = True
            return probed

        setattr(module, name, make(name, original))


class _Hook:
    """Patch the target the first time it is imported, then step aside.

    Uses find_spec, not the legacy find_module/load_module pair, which Python
    3.12 ignores entirely.
    """

    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        # Step aside first so the real finders resolve the module below.
        try:
            sys.meta_path.remove(self)
        except ValueError:
            return None
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return None
        original_exec = spec.loader.exec_module

        def exec_module(module):
            original_exec(module)
            try:
                _patch(module)
            except Exception as error:  # pragma: no cover - never break the run
                print(f"[NS-PROBE] patch failed: {error}", flush=True)

        spec.loader.exec_module = exec_module
        return spec


if TARGET in sys.modules:
    _patch(sys.modules[TARGET])
else:
    sys.meta_path.insert(0, _Hook())

# SPDX-License-Identifier: Apache-2.0
"""Runtime tracer for the per-layer KV hooks.

Instrumentation only: every wrapper records the call and then delegates to the
original implementation unchanged, so a traced run and an untraced run produce
identical output.

Two levels are traced on purpose.

* ``AscendStoreConnector`` - the interface vLLM core calls. These calls happen
  for any configuration, layerwise or not, which is what shows that the hook
  path reaches a given attention backend at all.
* ``LayerwiseKVPoolWorker`` - the layerwise machinery behind that interface.
  These calls only happen when layerwise pooling is actually running, which is
  what distinguishes a layerwise run from the non-layerwise control.

On the first call of each method the tracer records the caller stack and, if
one of the callers is vLLM's ``maybe_transfer_kv_layer`` wrapper, the name of
the function that wrapper wraps. The wrapped function is not yet on the stack
when the load hook runs (the wrapper calls it afterwards) and is already off it
when the save hook runs, so the wrapper's own ``func`` local is the evidence
that the hook is driven by that decorator around that function.

Installed through a ``sys.meta_path`` loader proxy, so it fires however the
target modules are imported. Enabled by ``LW_TRACE_FILE``; the state is flushed
every two seconds and at exit to ``$LW_TRACE_FILE.<pid>.json``, because worker
processes are often killed with SIGKILL and never reach ``atexit``.
"""

import atexit
import importlib.abc
import json
import os
import sys
import threading
import time
import traceback

TRACE_FILE = os.environ.get("LW_TRACE_FILE")

_PREFIX = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"
CONNECTOR_MODULE = f"{_PREFIX}.ascend_store_connector"
WORKER_MODULE = f"{_PREFIX}.layerwise.pool_worker"
TARGETS: dict[str, dict[str, tuple[str, ...]]] = {
    CONNECTOR_MODULE: {
        "AscendStoreConnector": (
            "wait_for_layer_load",
            "wait_for_layer_load_ready",
            "save_kv_layer",
            "start_load_kv",
            "wait_for_save",
        ),
    },
    WORKER_MODULE: {
        "LayerwiseKVPoolWorker": (
            "wait_for_layer_load",
            "wait_for_layer_load_ready",
            "save_kv_layer",
            "start_load_kv",
        ),
    },
}

WRAPPER_FILE = "kv_transfer_utils.py"
WRAPPER_FUNC = "wrapper"

_LOCK = threading.Lock()
_CALLS: dict[str, dict] = {}
_STACKS: dict[str, list[str]] = {}
_WRAPPER: dict[str, dict] = {}
_PATCHED: list[str] = []


def _wrapper_evidence():
    """Find vLLM's maybe_transfer_kv_layer frame and read what it wraps."""
    frame = sys._getframe(2)
    depth = 0
    while frame is not None and depth < 16:
        code = frame.f_code
        if code.co_name == WRAPPER_FUNC and code.co_filename.endswith(WRAPPER_FILE):
            func = frame.f_locals.get("func")
            return {
                "wrapper_file": code.co_filename,
                "wrapper_line": frame.f_lineno,
                "wraps_name": getattr(func, "__name__", None),
                "wraps_module": getattr(func, "__module__", None),
                "wraps_qualname": getattr(func, "__qualname__", None),
                "layer_name": frame.f_locals.get("layer_name"),
                # Which attention backend is in play, read from the live metadata.
                "attn_metadata_class": type(frame.f_locals.get("attn_metadata")).__name__,
                "kv_cache_type": type(frame.f_locals.get("kv_cache")).__name__,
            }
        frame = frame.f_back
        depth += 1
    return None


def _record(key, layer_name, stack, wrapper):
    with _LOCK:
        entry = _CALLS.setdefault(key, {"count": 0, "layers": {}})
        entry["count"] += 1
        if layer_name is not None:
            entry["layers"][layer_name] = entry["layers"].get(layer_name, 0) + 1
        if stack is not None and key not in _STACKS:
            _STACKS[key] = stack
        if wrapper is not None and key not in _WRAPPER:
            _WRAPPER[key] = wrapper


def _wrap(cls, class_name, method):
    original = getattr(cls, method, None)
    if original is None or getattr(original, "_lw_traced", False):
        return False
    key = f"{class_name}.{method}"

    def traced(self, *args, **kwargs):
        layer_name = None
        if args and isinstance(args[0], str):
            layer_name = args[0]
        elif "layer_name" in kwargs:
            layer_name = kwargs["layer_name"]
        stack = None
        wrapper = None
        if key not in _STACKS:
            # Drop this frame; the callers above it are the evidence.
            stack = [f"{f.filename}:{f.lineno} in {f.name}" for f in traceback.extract_stack()[:-1]]
            wrapper = _wrapper_evidence()
        _record(key, layer_name, stack, wrapper)
        return original(self, *args, **kwargs)

    traced._lw_traced = True
    traced.__name__ = getattr(original, "__name__", method)
    traced.__doc__ = getattr(original, "__doc__", None)
    setattr(cls, method, traced)
    return True


def _patch_module(module_name, module):
    done = False
    for class_name, methods in TARGETS[module_name].items():
        cls = getattr(module, class_name, None)
        if cls is None:
            continue
        for method in methods:
            done = _wrap(cls, class_name, method) or done
    if done and module_name not in _PATCHED:
        _PATCHED.append(module_name)


class _LoaderProxy(importlib.abc.Loader):
    """Run the real loader, then wrap the hooks on the module it produced."""

    def __init__(self, loader, module_name):
        self._loader = loader
        self._module_name = module_name

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _patch_module(self._module_name, module)

    def __getattr__(self, item):
        return getattr(self._loader, item)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._resolving: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        # Another instrumentation finder may delegate back here while resolving
        # the same module; refuse to recurse.
        if fullname in self._resolving or fullname not in TARGETS:
            return None
        self._resolving.add(fullname)
        try:
            return self._delegate(fullname, path, target)
        finally:
            self._resolving.discard(fullname)

    def _delegate(self, fullname, path, target):
        for finder in sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _LoaderProxy(spec.loader, fullname)
                return spec
        return None


def _dump():
    if not TRACE_FILE:
        return
    with _LOCK:
        payload = {
            "pid": os.getpid(),
            "argv": sys.argv,
            "patched_modules": sorted(_PATCHED),
            "modules_imported": {name: name in sys.modules for name in TARGETS},
            "calls": {key: dict(entry) for key, entry in _CALLS.items()},
            "first_call_stacks": dict(_STACKS),
            "wrapper_evidence": dict(_WRAPPER),
        }
    try:
        path = f"{TRACE_FILE}.{os.getpid()}.json"
        with open(f"{path}.tmp", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(f"{path}.tmp", path)
    except OSError:
        pass


def _flusher():
    while True:
        time.sleep(2.0)
        _dump()


if TRACE_FILE:
    sys.meta_path.insert(0, _PatchFinder())
    for _name in TARGETS:
        if _name in sys.modules:
            _patch_module(_name, sys.modules[_name])
    threading.Thread(target=_flusher, name="lw-trace-flusher", daemon=True).start()
    atexit.register(_dump)

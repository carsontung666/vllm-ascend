# SPDX-License-Identifier: Apache-2.0
"""Instrumentation for the rejection cases.

Records, per process, whether the KV-pool backend was initialised, whether any
KV transfer thread was constructed or started, whether a per-layer hook was
reached, and which threads are still alive at exit. Wrappers delegate to the
original implementation unchanged, so an accepted configuration behaves exactly
as it would without the probe.

Installed through a ``sys.meta_path`` loader proxy so it fires however the
target modules are imported. Enabled by ``LW_PROBE_FILE``; each process writes
``$LW_PROBE_FILE.<pid>.json`` at exit.
"""

import atexit
import importlib.abc
import json
import os
import sys
import threading
import time

PROBE_FILE = os.environ.get("LW_PROBE_FILE")

_PREFIX = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"
# module -> class -> methods
TARGETS: dict[str, dict[str, tuple[str, ...]]] = {
    f"{_PREFIX}.ascend_store_connector": {
        "AscendStoreConnector": ("wait_for_layer_load", "save_kv_layer", "start_load_kv"),
    },
    f"{_PREFIX}.pool_worker": {
        "KVPoolWorker": ("_init_backend",),
    },
    f"{_PREFIX}.kv_transfer": {
        "KVTransferThread": ("__init__", "start"),
    },
}

_LOCK = threading.Lock()
_COUNTS: dict[str, int] = {}
_PATCHED: list[str] = []


def _bump(key):
    with _LOCK:
        _COUNTS[key] = _COUNTS.get(key, 0) + 1


def _wrap(cls, class_name, method):
    original = getattr(cls, method, None)
    if original is None or getattr(original, "_lw_probed", False):
        return False
    key = f"{class_name}.{method}"

    def probed(self, *args, **kwargs):
        _bump(key)
        return original(self, *args, **kwargs)

    probed._lw_probed = True
    probed.__name__ = getattr(original, "__name__", method)
    setattr(cls, method, probed)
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
        # Another instrumentation finder may delegate back here while
        # resolving the same module; refuse to recurse.
        if fullname in self._resolving:
            return None
        if fullname not in TARGETS:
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
    """Write the current state; also called periodically, because a worker that
    is killed with SIGKILL never reaches ``atexit``."""
    if not PROBE_FILE:
        return
    with _LOCK:
        payload = {
            "pid": os.getpid(),
            "argv": sys.argv,
            "patched_modules": sorted(_PATCHED),
            "counts": dict(_COUNTS),
            "threads_at_exit": sorted(t.name for t in threading.enumerate()),
        }
    try:
        path = f"{PROBE_FILE}.{os.getpid()}.json"
        with open(f"{path}.tmp", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(f"{path}.tmp", path)
    except OSError:
        pass


def _flusher():
    while True:
        time.sleep(2.0)
        _dump()


if PROBE_FILE:
    sys.meta_path.insert(0, _PatchFinder())
    threading.Thread(target=_flusher, name="lw-probe-flusher", daemon=True).start()
    for _name in TARGETS:
        if _name in sys.modules:
            _patch_module(_name, sys.modules[_name])
    atexit.register(_dump)

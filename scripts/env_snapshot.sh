#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Version snapshot for one verification run. Writes to stdout; archive it.
set -u
echo "=== captured_utc ==="; date -u +%Y-%m-%dT%H:%M:%SZ
echo "=== host ==="; uname -a
echo "=== driver ==="; cat /usr/local/Ascend/driver/version.info 2>/dev/null
echo "=== ascend_install ==="; cat /etc/ascend_install.info 2>/dev/null
echo "=== npu ==="; npu-smi info 2>&1 | head -40
echo "=== npu count (torch) ==="; python3 -c "import torch, torch_npu; print(torch.npu.device_count())" 2>&1 | tail -1
echo "=== pip (vllm / torch / mooncake) ==="; pip list 2>/dev/null | grep -iE "^vllm|^torch|mooncake"
echo "=== vllm commit ==="; git -C /vllm-workspace/vllm log --oneline -1 2>/dev/null
echo "=== vllm-ascend base commit ==="; git -C /vllm-workspace/vllm-ascend log --oneline -1 2>/dev/null
echo "=== vllm-ascend tree state (must be clean: the runs measure the commit itself) ==="
git -C /vllm-workspace/vllm-ascend status --short -- vllm_ascend 2>/dev/null | head -20
echo "=== shipped binaries inside the package (image artifacts, untracked by git) ==="
find /vllm-workspace/vllm-ascend/vllm_ascend \( -name "*.so" -o -type l -name "*.so" \) 2>/dev/null | sort
echo "=== custom op registration ==="
python3 - <<'PYEOF' 2>&1 | tail -5
import importlib
import torch
import vllm_ascend  # noqa: F401
importlib.import_module("vllm_ascend.vllm_ascend_C")
for op in ("npu_sparse_flash_attention",):
    print(f"_C_ascend.{op}: {hasattr(torch.ops._C_ascend, op)}")
PYEOF
echo "=== vllm-ascend working tree (patch under test) ==="; git -C /vllm-workspace/vllm-ascend status --porcelain 2>/dev/null
echo "=== applied patch sha256 ==="; sha256sum /evidence/scripts/pr26704-source.patch 2>/dev/null
echo "=== applied patch diff (live) ==="; git -C /vllm-workspace/vllm-ascend diff 2>/dev/null
echo "=== verification scripts sha256 ==="; sha256sum /evidence/scripts/*.py 2>/dev/null

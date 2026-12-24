#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Re-run every cited matrix row against the exact PR commit.
#
# Why: the first pass measured vllm-ascend bb0a34b9b plus an older rendering of
# this change. The PR sits on bfb72e00, and six upstream commits touched the
# three files this PR edits in that span, including #27136, which batches
# Mooncake layerwise GETs and prefetches the first layer. So the first pass does
# not describe the code under review. The container now checks out 25b6d155.
#
# Serial on purpose: two servers at once race for the same NPU slot and the
# loser fails in a way that reads like a real FAIL.
set -uo pipefail
R=/evidence/scripts/run_case.sh
rc=0

# Preflight. The package ships ~1100 build artifacts that git does not track,
# including vllm_ascend_C and the CANN custom-op vendor tree. Replacing the
# source tree without restoring them leaves SFA-family models failing in
# inference with "_OpNamespace '_C_ascend' object has no attribute
# npu_sparse_flash_attention", which reads like a model bug rather than a
# broken environment. Refuse to produce evidence in that state.
preflight() {
  # Any entry here is a file the PR commit does not carry. Build artifacts are
  # gitignored and so never appear. A stray source file means the tree is not
  # the commit: that is how obsolete modules from an older base crept back in.
  local stray
  stray=$(cd /vllm-workspace/vllm-ascend && git status --porcelain -- vllm_ascend | head -10)
  if [ -n "$stray" ]; then
    echo "PREFLIGHT FAIL: vllm_ascend does not match the commit under test." >&2
    echo "$stray" >&2
    exit 1
  fi
  python3 - <<'PYEOF' || exit 1
import importlib, sys
import torch
import vllm_ascend  # noqa: F401
try:
    importlib.import_module("vllm_ascend.vllm_ascend_C")
except Exception as exc:  # noqa: BLE001
    sys.exit(f"PREFLIGHT FAIL: vllm_ascend_C will not import: {exc}")
if not hasattr(torch.ops._C_ascend, "npu_sparse_flash_attention"):
    sys.exit("PREFLIGHT FAIL: _C_ascend.npu_sparse_flash_attention is not registered")
print("preflight OK: commit tree clean, custom ops registered")
PYEOF
}
preflight
step() {
  local name="$1"; shift
  echo "=============== $name ==============="
  date -u +"start %Y-%m-%dT%H:%M:%SZ"
  bash "$R" "$@" || rc=$?
  date -u +"end   %Y-%m-%dT%H:%M:%SZ"
  echo
}

AF="case_attention_family.py judge_attention_family.py"
PAR="case_parallel.py judge_parallel.py"

# The GQA hook path: the row the reviewer singled out as not inferable.
step A-GQA-01-RB          A-GQA-01-RB          case_gqa_layerwise.py judge_gqa.py
step A-MLA-RB             A-MLA-RB             $AF --model /evidence/models/mla-tiny4 --family-label mla_v1 --load-format dummy
step A-SFA-V32-RB         A-SFA-V32-RB         $AF --model /evidence/models/sfa-tiny4 --family-label sfa_v1 --load-format dummy
step C-REJECT-ALL-RB      C-REJECT-ALL-RB      case_rejections.py judge_rejections.py
step B7-PARALLEL-GQA-RB   B7-PARALLEL-GQA-RB   $PAR --legs tp1,tp1_nonlayerwise,tp2,tp2_nonlayerwise,pp2,pp2_nonlayerwise,pcp2,pcp2_nonlayerwise
step B5-ROLES-RB          B5-ROLES-RB          case_roles.py judge_roles.py
step D-MEMCACHE-RB        D-MEMCACHE-RB        case_memcache.py judge_memcache.py
step A-MTP-SFA-RB         A-MTP-SFA-RB         $AF --model /evidence/models/sfa-mtp4 --family-label mtp --load-format dummy \
  --extra-flags '--speculative-config {"method":"mtp","num_speculative_tokens":1}'
step A-REUSE-GLM-RB       A-REUSE-GLM-RB       $AF --model /evidence/models/glmdsa-tiny4 --family-label buffer_reuse --load-format dummy \
  --kv-role kv_producer --connector-extra '{"layerwise_num_shared_buffers": 2}'
step A-GLMDSA-RB          A-GLMDSA-RB          $AF --model /evidence/models/glmdsa-tiny4 --family-label dsa_glm --load-format dummy
step A-KVPP-MLA-RB        A-KVPP-MLA-RB        $AF --model /evidence/models/mla-tiny4 --family-label kvpp --load-format dummy \
  --extra-flags '--additional-config {"enable_kvpp":true}'
step B7-PP-UNEVEN-RB      B7-PP-UNEVEN-RB      $PAR --legs pp2_uneven
step B7-STACKED-MLA2-RB   B7-STACKED-MLA2-RB   $PAR --legs stacked_pcp_dcp,stacked_pcp_dcp_nonlayerwise \
  --model /evidence/models/mla-tiny4 --load-format dummy
step A4-PREFETCH-AB-RB    A4-PREFETCH-AB-RB    case_prefetch_ab.py judge_prefetch_ab.py
step A-HYBRID-XINST2-RB   A-HYBRID-XINST2-RB   case_hybrid_xinstance.py judge_hybrid_xinstance.py \
  --model /evidence/models/hyb-tiny8 --block-size 128
step A-DSA-V4-RB          A-DSA-V4-RB          $AF --model /evidence/models/dsa4-tiny4 --family-label dsa_v1 --load-format dummy

echo "all done rc=$rc"
exit $rc

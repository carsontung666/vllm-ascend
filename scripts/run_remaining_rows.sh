#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the matrix rows that were previously recorded as "not run", one at a
# time. Serial on purpose: two servers at once race for the same NPU slot and
# the loser fails in a way that looks like a real FAIL.
set -uo pipefail
R=/evidence/scripts/run_case.sh
rc=0

step() {
  local name="$1"; shift
  echo "=============== $name ==============="
  bash "$R" "$@" || rc=$?
  echo
}

# DSA: deepseek_v4 is the registered sparse type with an MTP stage and a
# registered cache reuse policy, so it backs three rows from one model.
step A-DSA-V4 A-DSA-V4 case_attention_family.py judge_attention_family.py \
  --model /evidence/models/dsa4-tiny4 --family-label dsa_v1 --load-format dummy

# MTP: the draft cache group only exists when a speculative config is passed.
# num_nextn_predict_layers alone leaves speculative_config=None.
step A-MTP-V4 A-MTP-V4 case_attention_family.py judge_attention_family.py \
  --model /evidence/models/dsa4-tiny4 --family-label mtp --load-format dummy \
  --extra-flags '--speculative-config {"method":"mtp","num_speculative_tokens":1}'

# Buffer reuse positive row: needs a model_type in CACHE_REUSE_POLICIES and
# kv_role=kv_producer, which is what the R08 rejection row asserts.
step A-REUSE-V4 A-REUSE-V4 case_attention_family.py judge_attention_family.py \
  --model /evidence/models/dsa4-tiny4 --family-label buffer_reuse --load-format dummy \
  --kv-role kv_producer --connector-extra '{"layerwise_num_shared_buffers":4}'

# GLM DSA: second registered reuse policy, different spec_reuse_rules.
step A-GLMDSA A-GLMDSA case_attention_family.py judge_attention_family.py \
  --model /evidence/models/glmdsa-tiny4 --family-label dsa_glm --load-format dummy

echo "all done rc=$rc"
exit $rc

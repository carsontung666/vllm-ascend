#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the whole local verification set, one case at a time.
set -u
CASES=(
  "A-GQA-01 case_gqa_layerwise.py judge_gqa.py"
  "C-REJECT case_rejections.py judge_rejections.py"
  "A4-PREFETCH-AB case_prefetch_ab.py judge_prefetch_ab.py"
  "B5-ROLES case_roles.py judge_roles.py"
  "B7-PARALLEL case_parallel.py judge_parallel.py"
)
for entry in "${CASES[@]}"; do
  # shellcheck disable=SC2086
  echo "=================== $entry ==================="
  bash /evidence/scripts/run_case.sh $entry
  echo "exit=$?"
  # Let the driver release device memory before the next case claims it.
  sleep 25
done
echo "ALL CASES DONE"

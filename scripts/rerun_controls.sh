#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The two cross-instance isolation controls, re-measured on the PR commit.
# They show the hybrid reader's 0 external hits is not a hybrid property: a
# plain MLA model on the same harness reads back nothing either, with prefix
# caching on and off. Without these the hybrid row's attribution to the HDK
# consumer guard rests on one configuration.
set -uo pipefail
R=/evidence/scripts/run_case.sh
rc=0
step() {
  echo "=============== $1 ==============="
  date -u +"start %Y-%m-%dT%H:%M:%SZ"
  shift
  bash "$R" "$@" || rc=$?
  echo
}
step X-XINST-MLA-RB      X-XINST-MLA-RB      case_hybrid_xinstance.py judge_hybrid_xinstance.py \
  --model /evidence/models/mla-tiny4 --no-mamba-block-size
step X-XINST-MLA-NOPC-RB X-XINST-MLA-NOPC-RB case_hybrid_xinstance.py judge_hybrid_xinstance.py \
  --model /evidence/models/mla-tiny4 --no-mamba-block-size --no-prefix-caching
echo "all done rc=$rc"
exit $rc

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The two rows that rerun_on_rebase.sh did not cover, measured on 7f7c9d50.
#
#   B7-DCP-MLA2-RB2       the DCP-alone matrix row. Its only measurement was
#                         B7-DCP-MLA2-REBASE on 25b6d155, which the rebase
#                         superseded like the rest of round two.
#   B7-STACKED-NSPARTS-RB2  the per-component hash probe behind the stacked
#                         PCP+DCP root cause. backend/layerwise_keys.py is
#                         untouched by upstream, so the finding should hold,
#                         but it was measured on code that has since moved.
set -uo pipefail
R=/evidence/scripts/run_case.sh
rc=0
PAR="case_parallel.py judge_parallel.py"
step() {
  echo "=============== $1 ==============="
  date -u +"start %Y-%m-%dT%H:%M:%SZ"
  shift
  bash "$R" "$@" || rc=$?
  date -u +"end   %Y-%m-%dT%H:%M:%SZ"
  echo
}
step B7-DCP-MLA2-RB2 B7-DCP-MLA2-RB2 $PAR --legs dcp2 \
  --model /evidence/models/mla-tiny4 --load-format dummy
# Export it: a VAR=value prefix on a shell function is not reliably exported to
# the function's children, and the probe lives in the server subprocess.
export LW_NS_PROBE=1
step B7-STACKED-NSPARTS-RB2 B7-STACKED-NSPARTS-RB2 $PAR --legs stacked_pcp_dcp \
  --model /evidence/models/mla-tiny4 --load-format dummy
unset LW_NS_PROBE
echo "all done rc=$rc"
exit $rc

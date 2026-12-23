#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run one verification case into a fresh archive directory.
# usage: run_case.sh <case-name> <case-script.py> <judge-script.py> [extra args...]
set -uo pipefail

CASE_NAME="$1"; CASE_SCRIPT="$2"; JUDGE_SCRIPT="$3"; shift 3

RUN_DIR="/evidence/runs/$(date -u +%Y%m%dT%H%M%SZ)-${CASE_NAME}"
if [ -e "$RUN_DIR" ]; then
  echo "refusing to reuse an existing run directory: $RUN_DIR" >&2
  exit 1
fi
mkdir -p "$RUN_DIR"
echo "run dir: $RUN_DIR"

bash /evidence/scripts/env_snapshot.sh > "$RUN_DIR/env_snapshot.txt" 2>&1
echo "wrote env snapshot"

cd /vllm-workspace/vllm-ascend || exit 1
set -o pipefail
python3 "/evidence/scripts/${CASE_SCRIPT}" --out-dir "$RUN_DIR" "$@" > "$RUN_DIR/run.log" 2>&1
CASE_RC=$?
echo "case exit: $CASE_RC"

python3 "/evidence/scripts/${JUDGE_SCRIPT}" "$RUN_DIR" > "$RUN_DIR/verdict.txt" 2>&1
JUDGE_RC=$?
cat "$RUN_DIR/verdict.txt"

{
  echo "case_name=$CASE_NAME"
  echo "case_script=$CASE_SCRIPT"
  echo "case_exit=$CASE_RC"
  echo "judge_script=$JUDGE_SCRIPT"
  echo "judge_exit=$JUDGE_RC"
  echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$RUN_DIR/run_meta.txt"

echo "RUN_DIR=$RUN_DIR"
exit $(( CASE_RC != 0 ? CASE_RC : JUDGE_RC ))

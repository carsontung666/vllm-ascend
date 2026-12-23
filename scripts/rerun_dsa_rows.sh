#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rebuild the DSA probe config and rerun the three rows that depend on it.
# Two CANN kernels constrain the shape, and both say so in the failure:
#   quant_lightning_indexer: num_heads_q should be 64 or 32, but got 4
#   Compressor_0 tiling:     hiddenSize should be within [1k, 10k] and be
#                            512-aligned, but got 256
# So the probe cannot be shrunk past 32 query heads and hidden_size 1024.
set -uo pipefail
M=/evidence/scripts/make_model_config.py
R=/evidence/scripts/run_case.sh
cd /vllm-workspace/vllm-ascend || exit 1
rc=0

for spec in "deepseek_v4 dsa4-tiny4"; do
  set -- $spec
  rm -rf "/evidence/models/$2"
  python3 $M --model-type "$1" --out-dir "/evidence/models/$2" --layers 4 \
    --set max_position_embeddings=4096 --set hidden_size=1024 \
    --set num_attention_heads=32 --set index_n_heads=32 --set index_topk=64 \
    --set first_k_dense_replace=4 2>&1 | grep -E "^wrote" || true
  cp /evidence/models/mla-tiny4/tokenizer.json /evidence/models/mla-tiny4/tokenizer_config.json "/evidence/models/$2/"
done

step() { echo "=============== $1 ==============="; shift; bash "$R" "$@" || rc=$?; echo; }

step A-DSA-V4 A-DSA-V4 case_attention_family.py judge_attention_family.py \
  --model /evidence/models/dsa4-tiny4 --family-label dsa_v1 --load-format dummy

step A-MTP-V4 A-MTP-V4 case_attention_family.py judge_attention_family.py \
  --model /evidence/models/dsa4-tiny4 --family-label mtp --load-format dummy \
  --extra-flags '--speculative-config {"method":"mtp","num_speculative_tokens":1}'

step A-REUSE-V4 A-REUSE-V4 case_attention_family.py judge_attention_family.py \
  --model /evidence/models/dsa4-tiny4 --family-label buffer_reuse --load-format dummy \
  --kv-role kv_producer --connector-extra '{"layerwise_num_shared_buffers":4}'


echo "all done rc=$rc"
exit $rc

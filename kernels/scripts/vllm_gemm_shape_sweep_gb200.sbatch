#!/bin/bash
# GEMM shape sweep for the vLLM MixFP4 RFC on one GB200 GPU (kernels/scripts/vllm_gemm_shape_sweep_sm100.py).
# Reuses the vLLM build of the flipquant-sm100-gemm branch and the reference library under $ROOT.
#   for s in 0 1 2 3; do SHARD=$s SHARDS=4 OUT=/work/$USER/vllm_fq/sweep sbatch kernels/scripts/vllm_gemm_shape_sweep_gb200.sbatch; done
#SBATCH -A gov113008
#SBATCH -p gb200-dev
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -t 01:45:00
#SBATCH -J fq-shape-sweep
#SBATCH -o /work/u4320956/vllm_fq/logs/%x-%j.log
set -euo pipefail
ROOT=${ROOT:-/work/$USER/vllm_fq}
VLLM_SRC=${VLLM_SRC:-/home/$USER/vllm/.claude/worktrees/flipquant-sm100-kernel}
SCRIPT=${SCRIPT:-$SLURM_SUBMIT_DIR/kernels/scripts/vllm_gemm_shape_sweep_sm100.py}
OUT=${OUT:-$ROOT/sweep-$SLURM_JOB_ID}
SHARD=${SHARD:-0}; SHARDS=${SHARDS:-1}
PY=$ROOT/venv-aarch64/bin/python
export PATH=$ROOT/venv-aarch64/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=$ROOT/gcc13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TMPDIR=$ROOT/tmp PYTHONUNBUFFERED=1
export FLIPQUANT_SM100_LINEAR_LIB=${FLIPQUANT_SM100_LINEAR_LIB:-$ROOT/fq-build-795245/libflipquant_sm100_linear.so}
echo "host=$(hostname) arch=$(uname -m) job=$SLURM_JOB_ID shard=$SHARD/$SHARDS"
echo "vllm=$(git -C "$VLLM_SRC" rev-parse --short HEAD) ($(git -C "$VLLM_SRC" status --porcelain -uno | wc -l) modified)"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
mkdir -p "$OUT"
cp "$SCRIPT" "$OUT/"
cd "$VLLM_SRC"   # the editable install resolves vllm from here
"$PY" "$OUT/$(basename "$SCRIPT")" --out "$OUT/shard${SHARD}_$SLURM_JOB_ID.jsonl" \
  --shard "$SHARD" --shards "$SHARDS" ${SWEEP_ARGS:-}

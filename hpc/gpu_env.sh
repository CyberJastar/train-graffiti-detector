# Sourced by the Slurm jobs (retrain_all.slurm, sweep.slurm, train.slurm) from the project root, never run on its own:
#   source hpc/gpu_env.sh
# Checks that PyTorch can use the GPU. If it can't with the locked build, it switches every later `uv run` to a fallback
# environment (built once, then reused) and stops the job if that can't use the GPU either. The job never trains on the CPU.
#
# uv.lock pins torch 2.15.0 built for CUDA 13.2. If the NVIDIA driver is older (this cluster's supports CUDA 12.8),
# build a separate environment .venv-$TORCH_FALLBACK: the same locked packages, but torch 2.14.1 + torchvision 0.29.1
# built for CUDA $TORCH_FALLBACK (the newest build that driver runs). The main .venv is never modified: swapping torch
# builds inside one environment breaks the CUDA libraries the two builds share.

echo "== $(date -Is) GPU check"
gpu_ok() {
  uv run python -c "
import sys, torch
ok = torch.cuda.is_available()
print('torch', torch.__version__, '| built for CUDA', torch.version.cuda, '| GPU', torch.cuda.get_device_name(0) if ok else 'NOT AVAILABLE')
sys.exit(0 if ok else 1)" 2>&1 | grep -v Warning
  return "${PIPESTATUS[0]}"
}
TORCH_FALLBACK=${TORCH_FALLBACK:-cu126}
if ! gpu_ok; then
  ENV_DIR=$PWD/.venv-$TORCH_FALLBACK
  echo "PyTorch can't use the GPU with the locked build (driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)); using $ENV_DIR"
  (  # one builder at a time: array tasks of train.slurm can start together
    flock 9
    if [ ! -x "$ENV_DIR/bin/python" ]; then
      uv venv -q --python 3.12 "$ENV_DIR"
      # locked versions of everything except torch, torchvision and the CUDA packages they bring (nvidia-ml-py stays)
      uv export --frozen --no-hashes --no-emit-project --format requirements-txt |
        grep -v -E '^(torch|torchvision|triton|cuda-[a-z]+)==|^nvidia-(cu|nccl|nvjitlink|nvshmem|nvtx)' > "$ENV_DIR/requirements-locked.txt"
      uv pip install --python "$ENV_DIR/bin/python" --index-strategy unsafe-best-match \
        --index "https://download.pytorch.org/whl/$TORCH_FALLBACK" -r "$ENV_DIR/requirements-locked.txt" \
        "torch==2.14.1+$TORCH_FALLBACK" "torchvision==0.29.1+$TORCH_FALLBACK"
      # the project itself asks for torch >= 2.15; its other dependencies are already installed from the lock
      uv pip install --python "$ENV_DIR/bin/python" --no-deps -e .
    fi
  ) 9>"$ENV_DIR.lock"
  export UV_PROJECT_ENVIRONMENT=$ENV_DIR  # every `uv run` after this (and the training processes) uses it
  gpu_ok || { echo "still no GPU: stopping instead of training on the CPU"; exit 1; }
fi

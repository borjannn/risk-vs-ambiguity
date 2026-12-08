# Shared settings for cluster scripts. Source it: `source scripts/slurm/env.sh`.
# Same layout as the mt-model project: everything under ~/vezilka on CephFS, which the login
# node and the GPU node both mount, and the same container and Hugging Face cache.

export VEZILKA_ROOT="${VEZILKA_ROOT:-$HOME/vezilka}"
export REPO="${REPO:-$VEZILKA_ROOT/risk-vs-ambiguity}"
export SIF="${SIF:-$VEZILKA_ROOT/containers/uv-python3.12.sif}"
export UV_CACHE_DIR="$VEZILKA_ROOT/cache/uv"
export HF_HOME="$VEZILKA_ROOT/cache/huggingface"

# Run a command inside the container (--nv: host GPU driver; --cleanenv: no host Python state).
run() {
    local envs
    envs="UV_CACHE_DIR=$UV_CACHE_DIR,HF_HOME=$HF_HOME,UV_PYTHON_DOWNLOADS=never"
    envs="$envs,UV_LINK_MODE=copy,PYTHONIOENCODING=utf-8,HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}"
    envs="$envs,PYTHONUNBUFFERED=1,SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-4}"
    # The image has no C compiler, so anything Triton compiles at runtime crashes (mt-model job
    # 2588). This keeps torch on its stock cuBLAS kernels. Qwen3.8's linear-attention layers use
    # transformers' pure-PyTorch fallback, since flash-linear-attention is not installed.
    envs="$envs,TORCH_DISABLE_NATIVE_JIT=1,USE_HUB_KERNELS=NO,PREREG_CHECKED=${PREREG_CHECKED:-0}"
    # SLURM keeps the job on its own GPU only through CUDA_VISIBLE_DEVICES.
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        envs="$envs,CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    fi
    singularity exec --nv --cleanenv --env "$envs" -B "$VEZILKA_ROOT" --pwd "$REPO" "$SIF" "$@"
}

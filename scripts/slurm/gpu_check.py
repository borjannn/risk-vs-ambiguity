"""GPU pre-flight for SLURM jobs: fail in seconds, not after an hour in the queue and a model load.

Run at the start of every job (inside the container, via `py` in the sbatch scripts). Besides
"is there a GPU", it runs the operations that have broken a job before, on tiny tensors:

- an outer-product `bmm` (inner dimension 1) and attention over a single key. That is the
  shape of the first decoding step, and torch 2.14 can route it to a Triton kernel, which
  needs a C compiler the container does not have (job 2588). env.sh switches those overrides
  off with TORCH_DISABLE_NATIVE_JIT=1; this check proves the switch reached the job.
"""

import os

import torch

assert torch.cuda.is_available(), "CUDA not available"
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(),
      "| TORCH_DISABLE_NATIVE_JIT =", os.environ.get("TORCH_DISABLE_NATIVE_JIT", "unset"))

dev = "cuda"
for dtype in (torch.float32, torch.bfloat16):
    a = torch.randn(4, 8, 1, device=dev, dtype=dtype)
    b = torch.randn(4, 1, 16, device=dev, dtype=dtype)
    torch.testing.assert_close(torch.bmm(a, b), a * b)  # an outer product is a broadcast multiply
    # (batch, heads, query length, head dim) with one key: the first decoder step. A float
    # mask stands in for T5's relative position bias.
    q, k, v = (torch.randn(2, 4, 1, 64, device=dev, dtype=dtype) for _ in range(3))
    torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=torch.zeros(2, 4, 1, 1, device=dev, dtype=dtype))
torch.cuda.synchronize()
print("gpu check passed (outer-product bmm, single-key attention; fp32 and bf16)")

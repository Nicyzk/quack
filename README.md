# Remora: Fast and Composable Multi-GPU Fused Kernels on Expert-Written GEMMs

**Remora** composes multi-GPU fused kernels from [QuACK](https://github.com/Dao-AILab/quack)'s expert-written
GEMMs. Each communication collective (all-gather, reduce-scatter, all-reduce, MoE dispatch and combine) is a
distributed operator that attaches to the persistent GEMM through four hooks and inherits its speed, data formats
(bf16, mxfp8, nvfp4) and epilogue fusion (SwiGLU, RMSNorm, ...), on Hopper and Blackwell GPUs. In bf16, kernels
built with Remora match and often exceed hand-tuned fused kernels: up to 1.14× over ParallelKittens on tensor
parallelism, and up to 1.16× and 1.43× over DeepGEMM MegaMoE and Mixture-of-Kittens megakernels on expert
parallelism.

See the [blogpost](https://dao-lab.ai/blog/2026/remora/) for the design.

This repository is a fork of [QuACK](https://github.com/Dao-AILab/quack) with Remora added in
`quack/distributed/`; the package is still `quack`.

## Requirements

- H100 or B200/B300 GPUs, one rank per GPU
- CUDA toolkit 12.9+
- Python 3.12

## Installation

Install into a fresh environment: this replaces an installed `quack-kernels`.

```bash
git clone --branch remora-v1 https://github.com/Nicyzk/remora && cd remora

# For CUDA 12.9:
pip install -e .

# For CUDA 13.x (use pip, not uv: https://github.com/NVIDIA/cutlass/issues/3259):
pip install -e '.[cu13]' --extra-index-url https://download.pytorch.org/whl/cu130
```

## Usage

A fused GEMM + reduce-scatter is the GEMM call plus the operator and its arguments:

```python
from quack.distributed import ReduceScatterRunner
from quack.gemm import gemm

rs = ReduceScatterRunner(M, N, torch.bfloat16, tile_M, tile_N)  # owns the symmetric buffers
gemm(A, B, rs.d, None, None, tile_M, tile_N, 1, 1,
     dist_op=rs.op, dist_op_args=rs.prepare())  # rs.d = this rank's slab of the reduced product
```

The data format and the epilogue are the GEMM's own arguments, unchanged by the operator: the examples below
run the same call on mxfp8 operands with a fused residual + RMSNorm, and an MoE dispatch on nvfp4 tokens with
a fused ReLU^2.

## Examples

One rank per GPU, from the repository root (Blackwell):

```bash
torchrun --nproc_per_node=8 examples/example_gemm_reduce_scatter.py  # TP: mxfp8 GEMM + reduce-scatter + RMSNorm
torchrun --nproc_per_node=8 examples/example_dispatch_fc1.py         # EP: nvfp4 MoE dispatch + FC1 + ReLU^2
```

## Operators, benchmarks and tests

The operators live in `quack/distributed/`. Each benchmark (`benchmarks/`) runs the base bf16 fused kernel next
to its NCCL baseline (the paper's tables); the tests (`tests/`) cover the supported formats and epilogues:

| Operator | Benchmark | Tests |
|---|---|---|
| all-gather + GEMM | `benchmark_all_gather_gemm.py`, `benchmark_blockscaled_all_gather_gemm.py` | `test_distributed_gemm.py`, `test_blockscaled_distributed_gemm.py` |
| GEMM + reduce-scatter | `benchmark_gemm_reduce_scatter.py` | `test_reduce_scatter_gemm.py` |
| GEMM + all-reduce | `benchmark_gemm_all_reduce.py` | `test_all_reduce_gemm.py`, `test_all_reduce_lamport_gemm.py` |
| MoE dispatch + combine | `benchmark_moe.py` | `test_gemm_dispatch.py`, `test_gemm_combine.py`, `test_moe_backward.py` |

Each benchmark runs under `torchrun`, for example:

```bash
torchrun --nproc_per_node=8 benchmarks/benchmark_gemm_reduce_scatter.py --m 16384
```

## Citation

```bibtex
@article{remora2026,
  title={Remora: Fast and Composable Multi-GPU Fused Kernels on Expert-Written GEMMs},
  author={Yap, Nicholas and Guo, Wentao and Nguyen, Phuong and Dao, Tri},
  year={2026}
}
```

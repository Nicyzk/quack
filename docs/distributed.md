# Remora: Fast and Composable Multi-GPU Fused Kernels on Expert-Written GEMMs

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)

**Remora** composes multi-GPU fused kernels from QuACK's expert-written GEMMs. Each communication collective
(all-gather, reduce-scatter, all-reduce, MoE dispatch and combine) is a distributed operator that attaches to the
persistent GEMM through four hooks and inherits its speed, data formats (bf16, mxfp8, nvfp4) and epilogue fusion
(SwiGLU, RMSNorm, ...), on Hopper and Blackwell GPUs. In bf16, kernels built with Remora match and often exceed
hand-tuned fused kernels: up to 1.14× over ParallelKittens on tensor parallelism, and up to 1.16× and 1.43× over
DeepGEMM MegaMoE and Mixture-of-Kittens megakernels on expert parallelism.

See the [blogpost](https://dao-lab.ai/blog/2026/remora/) for the design.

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

One rank per GPU, from the repository root:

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

## Citation

```bibtex
@article{remora2026,
  title={Remora: Fast and Composable Multi-GPU Fused Kernels on Expert-Written GEMMs},
  author={Yap, Nicholas and Guo, Wentao and Nguyen, Phuong and Dao, Tri},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```

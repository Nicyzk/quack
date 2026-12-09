# Copyright (c) 2025, Tri Dao.

from typing import Tuple
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Boolean, const_expr, Int32, Int64
from cutlass.cute.nvgpu.tcgen05 import SmemLayoutAtomKind
from cutlass.experimental.cuda.tensor_map import (
    TensorMap,
    TensorMapL2Promotion,
    TensorMapSwizzle,
    create_tensor_map_tiled_from_view,
)
from cutlass.tensor_utils import TensorMapUpdateMode, TensorMapManager

_K_MAJOR_SWIZZLE = {
    SmemLayoutAtomKind.K_INTER: TensorMapSwizzle.none,
    SmemLayoutAtomKind.K_SW32: TensorMapSwizzle.s32b,
    SmemLayoutAtomKind.K_SW64: TensorMapSwizzle.s64b,
    SmemLayoutAtomKind.K_SW128: TensorMapSwizzle.s128b,
}


def l2_promoted_tensormap(
    tensor_mkl: cute.Tensor, box_mk, atom_kind: SmemLayoutAtomKind
) -> TensorMap:
    """Host: the K-major (m, k, l) operand's tiled tensormap with L2 promotion 256B (the TMA atom builder
    encodes 128B), on its atom's box and swizzle: the tma_desc_ptr of that atom's copies."""
    return create_tensor_map_tiled_from_view(
        tensor_mkl,
        box_dims=(*box_mk, 1),
        stride_order=(1, 0, 2),
        swizzle=_K_MAJOR_SWIZZLE[atom_kind],
        l2_promotion=TensorMapL2Promotion.l2_256b,
    )


def tensormap_desc_ptr(tensor_map: TensorMap) -> cute.Pointer:
    """Kernel: a host-built tensormap (a GridConstant parameter) as a TMA copy's tma_desc_ptr."""
    ptr = cute.make_ptr(
        Int64, tensor_map.get_ptr().ir_value(), cutlass.AddressSpace.gmem, assumed_align=64
    )
    return TensorMapManager(TensorMapUpdateMode.GMEM, 64).get_tensormap_ptr(
        ptr, cutlass.AddressSpace.generic
    )


@dataclass(frozen=True)
class TensorMapManagerSm90(TensorMapManager):
    """
    We have to subclass cutlass.tensor_utils.TensorMapManager bc it takes in warp_id and only
    perform the operation if warp_id matches the current warp.
    But for Hopper pingpong gemm we want to call it with warp_id 0 and 4.
    So we take in a boolean `is_manager_warp` to determine whether to perform the operation or not.
    """

    @cute.jit
    def init_tensormap_from_atom(
        self, copy_atom: cute.CopyAtom, dst_ptr: cute.Pointer, is_manager_warp: Boolean
    ) -> None:
        if is_manager_warp:
            with cute.arch.elect_one():
                cute.nvgpu.cpasync.copy_tensormap(copy_atom, dst_ptr)
        cute.arch.sync_warp()
        return

    @cute.jit
    def update_tensormap(
        self,
        tensor_gmem: Tuple[cute.Tensor, ...],
        tma_copy_atom: Tuple[cute.CopyAtom, ...],
        tensormap_gmem_ptr: Tuple[cute.Pointer, ...],
        is_manager_warp: Boolean,
        tensormap_smem_ptr: Tuple[cute.Pointer, ...],
    ) -> None:
        # updates before touching tensormap in global memory
        if is_manager_warp:
            if const_expr(self.tensormap_update_mode == TensorMapUpdateMode.SMEM):
                for copy_atom, tensor, smem_ptr in zip(
                    tma_copy_atom, tensor_gmem, tensormap_smem_ptr
                ):
                    cute.nvgpu.cpasync.update_tma_descriptor(copy_atom, tensor, smem_ptr)
            # wait until it's safe to update tensormap in global memory
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            # updates to tensormap in global memory
            if const_expr(self.tensormap_update_mode == TensorMapUpdateMode.SMEM):
                for gmem_ptr, smem_ptr in zip(tensormap_gmem_ptr, tensormap_smem_ptr):
                    cute.nvgpu.cpasync.cp_fence_tma_desc_release(gmem_ptr, smem_ptr)
            else:
                for copy_atom, tensor, gmem_ptr in zip(
                    tma_copy_atom, tensor_gmem, tensormap_gmem_ptr
                ):
                    cute.nvgpu.cpasync.update_tma_descriptor(copy_atom, tensor, gmem_ptr)
                cute.arch.sync_warp()
                cute.nvgpu.cpasync.fence_tma_desc_release()

    @cute.jit
    def update_tensormap_shape(
        self,
        tensormap_gmem_ptr: Tuple[cute.Pointer, ...],
        is_manager_warp: Boolean,
        tensormap_smem_ptr: Tuple[cute.Pointer, ...],
        shapes: Tuple[Int32, ...],
        orders: cutlass.Constexpr[Tuple[int, ...]],
    ) -> None:
        # updates before touching tensormap in global memory
        if is_manager_warp:
            if const_expr(self.tensormap_update_mode == TensorMapUpdateMode.SMEM):
                for smem_ptr, shape, order in zip(tensormap_smem_ptr, shapes, orders):
                    smem_ptr_i32 = smem_ptr.toint()
                    cute.arch.inline_ptx(
                        "{\n\t"
                        ".reg .b64 smem_ptr_i64;\n\t"
                        "cvt.u64.u32 smem_ptr_i64, {$r0};\n\t"
                        f"tensormap.replace.tile.global_dim.shared::cta.b1024.b32 "
                        f"[smem_ptr_i64], {order}, {{$r1}};\n\t"
                        "}\n",
                        read_only_args=[smem_ptr_i32, Int32(shape)],
                    )
            # wait until it's safe to update tensormap in global memory
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            # updates to tensormap in global memory
            if const_expr(self.tensormap_update_mode == TensorMapUpdateMode.SMEM):
                for gmem_ptr, smem_ptr in zip(tensormap_gmem_ptr, tensormap_smem_ptr):
                    cute.nvgpu.cpasync.cp_fence_tma_desc_release(gmem_ptr, smem_ptr)
            else:
                assert len(shapes) == len(orders) == len(tensormap_gmem_ptr)
                for gmem_ptr, shape, order in zip(tensormap_gmem_ptr, shapes, orders):
                    gmem_ptr_i64 = gmem_ptr.toint()
                    cute.arch.inline_ptx(
                        f"tensormap.replace.tile.global_dim.global.b1024.b32 "
                        f"[{{$r0}}], {order}, {{$r1}};",
                        read_only_args=[gmem_ptr_i64, Int32(shape)],
                    )
                cute.arch.sync_warp()
                cute.nvgpu.cpasync.fence_tma_desc_release()

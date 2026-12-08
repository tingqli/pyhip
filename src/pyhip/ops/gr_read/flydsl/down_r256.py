# SPDX-License-Identifier: MIT
"""Qwen4 prefill Down with FP64 accumulation and the model's BF16 boundary.

Each lane loads contiguous K8 packets from the existing N16/K32 BF16
layout. Register exchange restores the original K4 FP64 MFMA input order.
Each four-wave CTA computes M16/N64; direct BF16 RNE and FP64 SiLU remain
unchanged. Qwen3.8 and decode keep their original accumulation paths.
"""
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl

from .precision import bf16_rne_f64, silu_quarter_bf16


def _mfma64(a, b, c):
    return fx.Vector(llvm.call_intrinsic(
        ir.VectorType.get([4], fx.Float64.ir_type), 'llvm.amdgcn.mfma.f64.16x16x4f64',
        [a.ir_value(), b.ir_value(), c.ir_value(), fx.Int32(0).ir_value(),
         fx.Int32(0).ir_value(), fx.Int32(0).ir_value()], [], []))


def _load128(resource, byte_address):
    return fx.Vector(rocdl.RawPtrBufferLoadOp(
        ir.VectorType.get([4], fx.Int32.ir_type), resource,
        byte_address.to(fx.Int32).ir_value(), fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, 0)).result)


def _mfma_input(packet, step, lane):
    # Lane group g loaded K[8*g:8*g+8]. MFMA step j needs K[4*j+g],
    # from group j//2 and element 4*(j%2)+g. Exchange two packed BF16
    # pairs, select the word, then the half. No weight repacking is needed.
    peer = lane % 16 + (step // 2) * 16
    lo = fx.Int32(rocdl.ds_bpermute(
        fx.Int32.ir_type, (peer * 4).ir_value(), packet[(step % 2) * 2].ir_value()))
    hi = fx.Int32(rocdl.ds_bpermute(
        fx.Int32.ir_type, (peer * 4).ir_value(), packet[(step % 2) * 2 + 1].ir_value()))
    word = (lane // 16 < 2).select(lo, hi).bitcast(fx.Uint32)
    return (word >> ((lane // 16 % 2) * 16)).to(fx.Uint16).bitcast(fx.BFloat16).to(fx.Float64)


@cache
def make_down_r256():
    K, R, BM, BN, BK = 8192, 256, 16, 64, 32

    @flyc.kernel(known_block_size=[256, 1, 1])
    def gr_read_down_r256_fp64(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, rows: fx.Int64):
        tid = fx.thread_idx.x
        lane, wave = tid % 64, tid // 64
        im, jn, _ = fx.block_idx
        row_begin = fx.Int64(im) * BM
        row = row_begin + (lane % 16).to(fx.Int64)
        column = jn * BN + wave * 16 + lane % 16
        w_base = (column // 16) * (K * 16) + (column % 16) * 8
        # Rebase X in 64-bit elements before forming local 32-bit byte offsets.
        # The descriptor returns zero for inactive M rows without a branch per
        # scalar load. Each aligned K8 packet ends within its 8192-wide row.
        remaining = rows - row_begin
        valid_rows = (remaining < BM).select(remaining, fx.Int64(BM))
        x_tile = fx.make_view(fx.get_iter(X) + row_begin * K, fx.make_layout((BM, K), (K, 1)))
        x_buffer = fx.rocdl.make_buffer_tensor(
            x_tile, max_size=False, num_records_bytes=valid_rows * K * 2)
        w_buffer = fx.rocdl.make_buffer_tensor(W, max_size=False)
        xr = fx.rocdl.get_buffer_rsrc(fx.get_iter(x_buffer))
        wr = fx.rocdl.get_buffer_rsrc(fx.get_iter(w_buffer))
        acc = fx.Vector.filled(4, 0., fx.Float64)
        for tile, state in range(fx.Index(0), fx.Index(K // BK), fx.Index(1), init=[acc]):
            acc = fx.Vector(state[0])
            tile32 = fx.Int32(tile)
            wp = _load128(wr, (w_base + tile32 * 512 + (lane // 16) * 128) * 2)
            xp = _load128(xr, ((lane % 16) * K + tile32 * BK + (lane // 16) * 8) * 2)
            for j in range_constexpr(BK // 4):
                acc = _mfma64(_mfma_input(wp, j, lane), _mfma_input(xp, j, lane), acc)
            result = yield [acc]
        acc = fx.Vector(result)
        if row < rows:
            for j in range_constexpr(4):
                col = jn * BN + wave * 16 + lane // 16 + j * 4
                value = silu_quarter_bf16(bf16_rne_f64(acc[j]))
                fx.memref_store(value, P, (row, col))

    @flyc.jit
    def launch_down(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
        gr_read_down_r256_fp64(X, W, P, rows).launch(
            grid=((rows + BM - 1) // BM, R // BN, 1), block=(256, 1, 1), stream=stream)

    return launch_down

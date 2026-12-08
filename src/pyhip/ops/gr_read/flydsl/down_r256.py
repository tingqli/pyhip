# SPDX-License-Identifier: MIT
"""Qwen4 prefill Down with FP64 accumulation and the model's BF16 boundary.

Reads the existing N16/K32 BF16 packed matrix directly. Each four-wave CTA
computes M16/N64; the FP64 MFMA result rounds directly to BF16 before SiLU.
Qwen3.8 and decode keep their original accumulation paths.
"""
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr

from .precision import bf16_rne_f64, silu_quarter_bf16


def _mfma64(a, b, c):
    return fx.Vector(llvm.call_intrinsic(
        ir.VectorType.get([4], fx.Float64.ir_type), 'llvm.amdgcn.mfma.f64.16x16x4f64',
        [a.ir_value(), b.ir_value(), c.ir_value(), fx.Int32(0).ir_value(),
         fx.Int32(0).ir_value(), fx.Int32(0).ir_value()], [], []))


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
        acc = fx.Vector.filled(4, 0., fx.Float64)
        for tile, state in range(fx.Index(0), fx.Index(K // BK), fx.Index(1), init=[acc]):
            acc = fx.Vector(state[0])
            av, bv = [], []
            for j in range_constexpr(BK // 4):
                k = fx.Int32(tile) * BK + lane // 16 + j * 4
                address = w_base + (k // 32) * 512 + (k % 32 // 8) * 128 + k % 8
                av.append(fx.memref_load(W, address).to(fx.Float64))
                value = fx.Float64(0.)
                if row < rows:
                    value = fx.memref_load(X, (row, k)).to(fx.Float64)
                bv.append(value)
            for j in range_constexpr(BK // 4):
                acc = _mfma64(av[j], bv[j], acc)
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

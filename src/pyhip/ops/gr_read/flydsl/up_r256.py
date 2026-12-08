# SPDX-License-Identifier: MIT
"""Qwen4 prefill Up: BF16 P, full R256 logits, and four-branch FP32 mixing.

One CTA computes M32/H64. It consumes the same packed weights as decode.
This is a correctness baseline; the R320 scheduled kernel remains separate.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl

from .helpers import _sigmoid


@cache
def make_up_r256(*, n_splits=32, block_m=32):
    if (block_m, n_splits) != (32, 32):
        raise ValueError('Qwen4 prefill Up currently requires M32/N32')
    C, H, R, K = 4, 2048, 256, 8192
    BM, HN, UN, BK, THREADS = 32, 64, 256, 64, 256

    @fx.struct
    class Shared:
        logits: fx.Array[fx.Float32, BM * UN, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gr_read_up_r256(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, Y: fx.Tensor, rows: fx.Int64):
        tid = fx.thread_idx.x
        im, jn, _ = fx.block_idx
        row_begin = fx.Int64(im) * BM
        remaining = rows - row_begin
        valid_rows = (remaining < BM).select(remaining, fx.Int64(BM))
        # Rebase before forming 32-bit buffer offsets. Only valid P rows are readable.
        p = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(P) + row_begin * R, fx.make_layout((BM, R), (R, 1))),
            max_size=False, num_records_bytes=valid_rows * R * 2)
        w_layout = fx.make_layout(
            ((16, HN // 16, C, H // HN), (8, 4, R // 32)),
            ((8, 16 * R, 64 * R, 64 * C * R), (1, 128, 512)))
        w = fx.rocdl.make_buffer_tensor(fx.make_view(fx.get_iter(W), w_layout), max_size=False)
        a_tiles = fx.flat_divide(p, fx.make_tile(BM, BK))[None, None, 0, None]
        b_tiles = fx.flat_divide(w, fx.make_tile(UN, BK))[None, None, jn, None]
        shared = fx.SharedAllocator().allocate(Shared).peek()
        logits = shared.logits.view(fx.make_layout((BM, UN), (UN, 1)))
        mma = fx.make_mma_atom(rocdl.MFMA(16, 16, 16, fx.BFloat16))
        tiled = fx.make_tiled_mma(mma, fx.make_layout((1, 4, 1), (0, 1, 0)),
                                  (None, None, fx.make_layout((4, 4, 2), (1, 8, 4))))
        thr = tiled.thr_slice(tid)
        copy_ab = fx.make_copy_atom(rocdl.BufferCopy128b(), fx.BFloat16)
        ca = fx.make_tiled_copy_A(copy_ab, tiled).get_slice(tid)
        cb = fx.make_tiled_copy_B(copy_ab, tiled).get_slice(tid)
        fa = thr.make_fragment_A(a_tiles[None, None, 0])
        fb = thr.make_fragment_B(b_tiles[None, None, 0])
        fc = thr.make_fragment_C(logits)
        fc.fill(0)
        ga, gb = ca.partition_S(a_tiles), cb.partition_S(b_tiles)
        ra, rb = ca.retile(fa), cb.retile(fb)
        for ki in range_constexpr(R // BK):
            fx.copy(copy_ab, ga[None, None, None, ki], ra)
            fx.copy(copy_ab, gb[None, None, None, ki], rb)
            fx.gemm(mma, fc, fa, fb, fc)
        copy_c = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        cc = fx.make_tiled_copy_C(copy_c, tiled).get_slice(tid)
        fx.copy(copy_c, cc.retile(fc), cc.partition_D(logits))
        fx.gpu.barrier()
        x = fx.make_view(fx.get_iter(X) + row_begin * K, fx.make_layout((BM, K), (K, 1)))
        y = fx.make_view(fx.get_iter(Y) + row_begin * H, fx.make_layout((BM, H), (H, 1)))
        for i in range_constexpr(BM * HN // THREADS):
            index = tid + i * THREADS
            row, local = index // HN, index % HN
            # Undo the inner H32 packing permutation, retaining the H64 group.
            col = jn * HN + local // 32 * 32 + local // 4 % 4 * 8 + local // 16 % 2 * 4 + local % 4
            if fx.Int64(row) < valid_rows:
                total = fx.Float32(0.0)
                for branch in range_constexpr(C):
                    gate = _sigmoid(fx.memref_load(logits, (row, local + branch * HN)))
                    value = fx.memref_load(x, (row, branch * H + col)).to(fx.Float32)
                    total = fx.Float32(llvm.call_intrinsic(fx.Float32.ir_type, 'llvm.fma.f32',
                        [gate.ir_value(), value.ir_value(), total.ir_value()], [], []))
                fx.memref_store((total * 0.25).to(fx.BFloat16), y, (row, col))

    @flyc.jit
    def launch_up(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, Y: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
        gr_read_up_r256(X, W, P, Y, rows).launch(
            grid=((rows + BM - 1) // BM, H // HN, 1), block=(THREADS, 1, 1), stream=stream)

    return launch_up

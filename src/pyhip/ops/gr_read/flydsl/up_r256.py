# SPDX-License-Identifier: MIT
"""Qwen4 prefill Up with register-resident four-branch mixing.

Keep P in registers across branches, accumulate the original FP32 FMA order,
and write BF16 Y directly. Packed H64-interleaved weights are unchanged.
"""
from functools import cache
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import rocdl, range_constexpr
from flydsl._mlir.dialects import llvm
from .helpers import _sigmoid


@cache
def make_up_r256(*, n_splits=32, block_m=64):
    if block_m == 256:
        from .up_scheduled_r256 import make_scheduled_up

        return make_scheduled_up(n_splits=n_splits, block_m=block_m)
    if n_splits != 32 or block_m not in (32, 64):
        raise ValueError("Qwen4 Up supports M32/M64 with 32 H64 groups")
    bm, bk = block_m, 256
    h, k, r, hn, threads = 2048, 8192, 256, 64, 256

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def up(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, Y: fx.Tensor, rows: fx.Int64):
        tid = fx.thread_idx.x
        im, jn, _ = fx.block_idx
        row = fx.Int64(im) * bm
        valid = (rows - row < bm).select(rows - row, fx.Int64(bm))
        p = rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(P) + row * r, fx.make_layout((bm, r), (r, 1))),
            max_size=False,
            num_records_bytes=valid * r * 2,
        )
        wl = fx.make_layout(
            ((16, 4, 4, h // 64), (8, 4, r // 32)),
            ((8, 16 * r, 64 * r, 256 * r), (1, 128, 512)),
        )
        w = rocdl.make_buffer_tensor(fx.make_view(fx.get_iter(W), wl), max_size=False)
        yl = fx.make_layout((bm, (4, 4, 2, 2)), (h, (1, 8, 4, 32)))
        y = rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(Y) + row * h + fx.Int64(jn) * 64, yl),
            max_size=False,
            num_records_bytes=((valid - 1) * h + 64) * 2,
        )
        at = fx.flat_divide(p, fx.make_tile(bm, bk))[None, None, 0, None]
        wt = fx.flat_divide(w, fx.make_tile(hn, bk))
        atom = fx.make_mma_atom(rocdl.MFMA(16, 16, 16, fx.BFloat16))
        tiled = fx.make_tiled_mma(
            atom,
            fx.make_layout((2, 2, 1), (1, 2, 0)),
            (None, None, fx.make_layout((4, 4, 2), (1, 8, 4))),
        )
        thr = tiled.thr_slice(tid)
        cp = fx.make_copy_atom(rocdl.BufferCopy128b(), fx.BFloat16)
        ca, cb = [
            fn(cp, tiled).get_slice(tid)
            for fn in (fx.make_tiled_copy_A, fx.make_tiled_copy_B)
        ]
        fa = thr.make_fragment_A(at[None, None, 0])
        fb = thr.make_fragment_B(wt[None, None, 0, 0])
        ra, rb = ca.retile(fa), cb.retile(fb)
        ga = ca.partition_S(at)
        fc = thr.make_fragment_C(y)
        total = fx.make_fragment_like(fc)
        total.fill(0)
        cp_x = fx.make_copy_atom(rocdl.BufferCopy16b(), fx.BFloat16)
        cx = fx.make_tiled_copy_C(cp_x, tiled).get_slice(tid)
        xv = fx.make_fragment_like(fc, dtype=fx.BFloat16)
        if fx.const_expr(bk == r):
            fx.copy(cp, ga[None, None, None, 0], ra)
        for branch in range_constexpr(4):
            bt = wt[None, None, jn * 4 + branch, None]
            gb = cb.partition_S(bt)
            fc.fill(0)
            for ki in range_constexpr(r // bk):
                if fx.const_expr(bk != r):
                    fx.copy(cp, ga[None, None, None, ki], ra)
                fx.copy(cp, gb[None, None, None, ki], rb)
                fx.gemm(atom, fc, fa, fb, fc)
            xl = fx.make_layout((bm, (4, 4, 2, 2)), (k, (1, 8, 4, 32)))
            x = rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.get_iter(X) + row * k + branch * h + fx.Int64(jn) * 64, xl
                ),
                max_size=False,
                num_records_bytes=((valid - 1) * k + 64) * 2,
            )
            fx.copy(cp_x, cx.partition_S(x), cx.retile(xv))
            logits, values, previous = (
                fx.Vector(fc.load()),
                fx.Vector(xv.load()).to(fx.Float32),
                fx.Vector(total.load()),
            )
            mixed = []
            for i in range_constexpr(logits.numel):
                gate = _sigmoid(logits[i])
                mixed.append(
                    fx.Float32(
                        llvm.call_intrinsic(
                            fx.Float32.ir_type,
                            "llvm.fma.f32",
                            [
                                gate.ir_value(),
                                values[i].ir_value(),
                                previous[i].ir_value(),
                            ],
                            [],
                            [],
                        )
                    )
                )
            total.store(fx.Vector.from_elements(mixed, fx.Float32))
        xv.store((fx.Vector(total.load()) * 0.25).to(fx.BFloat16))
        fx.copy(cp_x, cx.retile(xv), cx.partition_D(y))

    @flyc.jit
    def launch(
        X: fx.Tensor,
        W: fx.Tensor,
        P: fx.Tensor,
        Y: fx.Tensor,
        rows: fx.Int64,
        stream: fx.Stream,
    ):
        up(X, W, P, Y, rows).launch(
            grid=((rows + bm - 1) // bm, h // hn, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch

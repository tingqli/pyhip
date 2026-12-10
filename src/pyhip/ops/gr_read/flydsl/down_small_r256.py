# SPDX-License-Identifier: MIT
"""Qwen4 small-batch Down with workgroup-local FP64 split-K.

Each CTA computes M16/N16. Four or eight waves cover contiguous K segments,
then merge their FP64 partials through LDS before direct BF16 RNE and SiLU.
The external P remains BF16 [T,256], sharing the existing prefill Up and
N16/K32 packed weights. Qwen3.8 never selects this kernel.
"""
from functools import cache
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from .down_r256 import (
    _mfma64, _load128, _wait_lds, _load_lds_bf16_as_f32, _hold_converted_operands,
)
from .precision import bf16_rne_f64, silu_quarter_bf16


@cache
def make_down_small_r256(waves=4):
    if waves not in (4, 8):
        raise ValueError('supported FP64 K wave splits: 4, 8')
    K, R, BM, BN, BK = 8192, 256, 16, 16, 32
    SPAN = K // waves
    LDS_PITCH = BK + 4
    TILE_WORDS = BM * LDS_PITCH // 2
    TOTAL_WORDS = 2 * waves * TILE_WORDS

    @fx.struct
    class Shared:
        data: fx.Array[fx.Int32, TOTAL_WORDS, 16]
        sums: fx.Array[fx.Float64, waves * BM * BN, 16]

    @flyc.kernel(known_block_size=[waves * 64, 1, 1])
    def gr_read_down_small_r256_fp64(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, rows: fx.Int64):
        tid = fx.thread_idx.x
        lane, wave = tid % 64, tid // 64
        im, jn, _ = fx.block_idx
        row_begin = fx.Int64(im) * BM
        row = row_begin + (lane % 16).to(fx.Int64)
        column = jn * BN + lane % 16
        w_base = (column // 16) * (K * 16) + (column % 16) * 8
        k_begin = wave * SPAN
        remaining = rows - row_begin
        valid_rows = (remaining < BM).select(remaining, fx.Int64(BM))
        x_tile = fx.make_view(fx.get_iter(X) + row_begin * K, fx.make_layout((BM, K), (K, 1)))
        x_buffer = fx.rocdl.make_buffer_tensor(
            x_tile, max_size=False, num_records_bytes=valid_rows * K * 2)
        w_buffer = fx.rocdl.make_buffer_tensor(W, max_size=False)
        xr = fx.rocdl.get_buffer_rsrc(fx.get_iter(x_buffer))
        wr = fx.rocdl.get_buffer_rsrc(fx.get_iter(w_buffer))
        shared = fx.SharedAllocator().allocate(Shared).peek()
        words = shared.data.view(fx.make_layout(TOTAL_WORDS, 1))
        sums = shared.sums.view(fx.make_layout((waves, 64, 4), (256, 4, 1)))
        w_slot = wave * TILE_WORDS
        x_slot = (waves + wave) * TILE_WORDS
        store_offset = (lane % 16) * (LDS_PITCH // 2) + (lane // 16) * 4
        lds_base = fx.Int32(fx.ptrtoint(shared.data.ptr))
        read_offset = (lane % 16) * LDS_PITCH + lane // 16
        w_read = lds_base + (w_slot * 2 + read_offset) * 2
        x_read = lds_base + (x_slot * 2 + read_offset) * 2

        def stage(wp, xp):
            for word in range_constexpr(4):
                fx.memref_store(xp[word], words, x_slot + store_offset + word)
            for word in range_constexpr(4):
                fx.memref_store(wp[word], words, w_slot + store_offset + word)
            _wait_lds()

        def compute(acc, low_words):
            aligned = _load_lds_bf16_as_f32(w_read, x_read, low_words)
            next_low_words = []
            for begin in range_constexpr(0, BK // 4, 4):
                av, bv = [], []
                for j in range_constexpr(4):
                    av.append(aligned[(begin + j) * 2].to(fx.Float64))
                    bv.append(aligned[(begin + j) * 2 + 1].to(fx.Float64))
                _hold_converted_operands(*av, *bv)
                for j in range_constexpr(4):
                    acc = _mfma64(av[j], bv[j], acc)
                    next_low_words.append(av[j].bitcast(fx.Uint64).to(fx.Int32))
                    next_low_words.append(bv[j].bitcast(fx.Uint64).to(fx.Int32))
            rocdl.sched_barrier(0)
            return [acc, *next_low_words]

        acc = fx.Vector.filled(4, 0., fx.Float64)
        wp0 = _load128(wr, (w_base + (k_begin // BK) * 512 + (lane // 16) * 128) * 2)
        xp0 = _load128(xr, ((lane % 16) * K + k_begin + (lane // 16) * 8) * 2)
        low_words = [fx.Int32(0) for _ in range_constexpr(16)]
        for tile, state in range(fx.Index(0), fx.Index(SPAN // BK - 1), fx.Index(1),
                                 init=[acc, wp0, xp0, *low_words]):
            acc, wp, xp = fx.Vector(state[0]), fx.Vector(state[1]), fx.Vector(state[2])
            next_tile = fx.Int32(tile) + 1
            next_wp = _load128(wr, (w_base + (k_begin // BK + next_tile) * 512 + (lane // 16) * 128) * 2)
            next_xp = _load128(xr, ((lane % 16) * K + k_begin + next_tile * BK + (lane // 16) * 8) * 2)
            stage(wp, xp)
            computed = compute(acc, [fx.Int32(state[3 + i]) for i in range_constexpr(16)])
            result = yield [computed[0], next_wp, next_xp, *computed[1:]]
        stage(fx.Vector(result[1]), fx.Vector(result[2]))
        computed = compute(fx.Vector(result[0]), [fx.Int32(result[3 + i]) for i in range_constexpr(16)])
        acc = fx.Vector(computed[0])
        # Every wave participates, including waves whose M rows are padding.
        for j in range_constexpr(4):
            fx.memref_store(acc[j], sums, (wave, lane, j))
        _wait_lds()
        fx.gpu.barrier()
        if wave == 0:
            if row < rows:
                for j in range_constexpr(4):
                    total = fx.memref_load(sums, (0, lane, j))
                    for part in range_constexpr(1, waves):
                        total = total + fx.memref_load(sums, (part, lane, j))
                    col = jn * BN + lane // 16 + j * 4
                    value = silu_quarter_bf16(bf16_rne_f64(total))
                    fx.memref_store(value, P, (row, col))

    @flyc.jit
    def launch_down(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
        gr_read_down_small_r256_fp64(X, W, P, rows).launch(
            grid=((rows + BM - 1) // BM, R // BN, 1), block=(waves * 64, 1, 1), stream=stream)
    launch_down.compile_hints['llvm_options'] = {'vectorize-slp': False}
    return launch_down

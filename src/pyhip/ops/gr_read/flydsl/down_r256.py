# SPDX-License-Identifier: MIT
"""Qwen4 prefill Down with FP64 accumulation and the model's BF16 boundary.

Each lane loads contiguous K8 packets from the existing N16/K32 BF16
layout. Wave-local LDS staging restores the K4 FP64 MFMA input order.
High-half LDS reads align BF16 bits as FP32 before exact FP64 extension.
One K32 packet is prefetched across iterations; four-step conversion groups
keep independent MFMA operands ready without changing their accumulation order.
Converted operand low words are reused to avoid clearing LDS destinations in
each iteration. Larger batches stage the current packet before issuing loads.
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

# Measured crossover for the current gfx942 / 80-CU configuration.
STAGE_FIRST_MIN_ROWS = 321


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


def _wait_lds():
    # The memory clobber keeps compiler-visible LDS accesses on their side of
    # the wait. All lanes remain active in the K loop; waves use disjoint slots.
    llvm.inline_asm(ir.Type.parse('!llvm.void'), [], 's_waitcnt lgkmcnt(0)',
                    '~{memory}', has_side_effects=True)


def _load_lds_bf16_as_f32(w_address, x_address, low_words):
    """Read eight interleaved W/X BF16 pairs, exactly aligned as FP32 bits.

    The low 16 bits of every incoming word must be zero. Callers initialize them
    once, then reuse low words from exact FP32-to-FP64 operand extensions.
    Matching constraints preserve these bits across the high-half writes;
    early-clobber outputs cannot overwrite either address. The explicit wait
    completes the opaque reads, and the memory clobber orders native LDS stores.
    """
    count = 16
    result_type = ir.Type.parse('!llvm.struct<(' + ', '.join(['i32'] * count) + ')>')
    instructions = []
    for j in range(8):
        instructions.append(f'ds_read_u16_d16_hi ${j * 2}, $16 offset:{j * 8}')
        instructions.append(f'ds_read_u16_d16_hi ${j * 2 + 1}, $17 offset:{j * 8}')
    instructions.append('s_waitcnt lgkmcnt(0)')
    # AMD assembly uses semicolons for comments; instructions need newlines.
    result = llvm.inline_asm(
        result_type, [w_address.ir_value(), x_address.ir_value(),
                      *[word.ir_value() for word in low_words]],
        '\n'.join(instructions),
        ','.join(['=&v'] * count + ['v', 'v'] + [str(i) for i in range(count)] + ['~{memory}']),
        has_side_effects=True)
    return [fx.Int32(llvm.extractvalue(fx.Int32.ir_type, result, [i])).bitcast(fx.Float32)
            for i in range(count)]


def _hold_converted_operands(*values):
    """Extend FP64 operand lifetimes to reduce immediate MFMA-source register reuse."""
    llvm.inline_asm(ir.Type.parse('!llvm.void'), [value.ir_value() for value in values], '',
                    ','.join(['v'] * len(values) + ['~{memory}']), has_side_effects=True)


@cache
def _make_down_r256(stage_first):
    K, R, BM, BN, BK = 8192, 256, 16, 64, 32
    LDS_PITCH = BK + 4
    TILE_WORDS = BM * LDS_PITCH // 2
    TOTAL_WORDS = 8 * TILE_WORDS  # W and X regions for each of four waves: 9 KiB.

    @fx.struct
    class Shared:
        data: fx.Array[fx.Int32, TOTAL_WORDS, 16]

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
        shared = fx.SharedAllocator().allocate(Shared).peek()
        words = shared.data.view(fx.make_layout(TOTAL_WORDS, 1))
        w_slot = wave * TILE_WORDS
        x_slot = (4 + wave) * TILE_WORDS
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
                    # Exact FP32 extension leaves at least 29 low fraction
                    # bits zero in finite FP64 operands. BF16 special values
                    # are covered by the exhaustive, changing-input test too.
                    next_low_words.append(av[j].bitcast(fx.Uint64).to(fx.Int32))
                    next_low_words.append(bv[j].bitcast(fx.Uint64).to(fx.Int32))
            # A compiler scheduling fence, not a workgroup synchronization.
            # Keep the following tile's LDS stores after these MFMAs so they
            # do not consume the prefetched packet (and wait for it) too soon.
            rocdl.sched_barrier(0)
            return [acc, *next_low_words]

        acc = fx.Vector.filled(4, 0., fx.Float64)
        wp0 = _load128(wr, (w_base + (lane // 16) * 128) * 2)
        xp0 = _load128(xr, ((lane % 16) * K + (lane // 16) * 8) * 2)
        low_words = [fx.Int32(0) for _ in range_constexpr(16)]
        # Real loop-carried packets allow loads for tile k+1 to overlap tile k.
        # Peel the final tile so no speculative K256 load crosses a packed row.
        for tile, state in range(fx.Index(0), fx.Index(K // BK - 1), fx.Index(1), init=[acc, wp0, xp0, *low_words]):
            acc, wp, xp = fx.Vector(state[0]), fx.Vector(state[1]), fx.Vector(state[2])
            if fx.const_expr(stage_first):
                # Free the current packet registers before the next load;
                # the compiler can reuse them without loop-carried copies.
                stage(wp, xp)
            next_tile = fx.Int32(tile) + 1
            next_wp = _load128(wr, (w_base + next_tile * 512 + (lane // 16) * 128) * 2)
            next_xp = _load128(xr, ((lane % 16) * K + next_tile * BK + (lane // 16) * 8) * 2)
            if fx.const_expr(not stage_first):
                stage(wp, xp)
            computed = compute(acc, [fx.Int32(state[3 + i]) for i in range_constexpr(16)])
            result = yield [computed[0], next_wp, next_xp, *computed[1:]]
        stage(fx.Vector(result[1]), fx.Vector(result[2]))
        computed = compute(fx.Vector(result[0]), [fx.Int32(result[3 + i]) for i in range_constexpr(16)])
        acc = fx.Vector(computed[0])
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


@cache
def make_down_r256():
    early_load = _make_down_r256(False)
    stage_first = _make_down_r256(True)

    @flyc.jit
    def launch_down(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
        # Host selection only; both paths launch one Down with identical layout.
        if rows >= STAGE_FIRST_MIN_ROWS:
            stage_first(X, W, P, rows, stream)
        else:
            early_load(X, W, P, rows, stream)

    return launch_down

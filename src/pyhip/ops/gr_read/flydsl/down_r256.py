# SPDX-License-Identifier: MIT
"""Qwen4 Down: BF16 MFMA / FP32 compensation and selective rounding repair.

The first kernel sums K16 MFMA segments as FP32 high/low expansions, bounds
its error with an absolute dot, and queues only uncertain BF16 D roundings.
A second kernel repairs queued dots using compensated FP32 arithmetic; it
uses scalar FP64 only when that second interval is still uncertain or operand
exponents are outside the normal-range proof. No FP64 MFMA is used.

P remains BF16 [T,256]. The weight layout remains N16/K32. Each producer
output wave owns a fixed queue bucket; counts are overwritten every call,
so Graph replay needs no queue initialization or global counter reset.
"""
from functools import cache
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from .precision import bf16_rne_f64, silu_quarter_bf16
from .helpers import _load


def _ballot(value):
    return fx.Int64(rocdl.ballot(fx.Int64.ir_type, value.ir_value()))


def _readlane(value, lane):
    return fx.Int32(rocdl.readlane(fx.Int32.ir_type, fx.Int32(value).ir_value(), fx.Int32(lane).ir_value()))


def _wave_sum64(value, lane):
    for shift in range_constexpr(6):
        address = (lane ^ (1 << shift)) * 4
        bits = value.bitcast(fx.Uint64)
        low, high = bits.to(fx.Int32), (bits >> 32).to(fx.Int32)
        low = fx.Int32(rocdl.ds_bpermute(fx.Int32.ir_type, address.ir_value(), low.ir_value()))
        high = fx.Int32(rocdl.ds_bpermute(fx.Int32.ir_type, address.ir_value(), high.ir_value()))
        other = (low.bitcast(fx.Uint32).to(fx.Uint64) | (high.bitcast(fx.Uint32).to(fx.Uint64) << 32)).bitcast(fx.Float64)
        value = value + other
    return value


def _readlane64(value, lane):
    bits = value.bitcast(fx.Uint64)
    lo, hi = _readlane(bits.to(fx.Int32), lane), _readlane((bits >> 32).to(fx.Int32), lane)
    return (lo.bitcast(fx.Uint32).to(fx.Uint64) | (hi.bitcast(fx.Uint32).to(fx.Uint64) << 32)).bitcast(fx.Float64)


def _wave_sum_pair(high, low, lane):
    for shift in range_constexpr(6):
        address = (lane ^ (1 << shift)) * 4
        oh = fx.Int32(rocdl.ds_bpermute(fx.Int32.ir_type, address.ir_value(), high.bitcast(fx.Int32).ir_value())).bitcast(fx.Float32)
        ol = fx.Int32(rocdl.ds_bpermute(fx.Int32.ir_type, address.ir_value(), low.bitcast(fx.Int32).ir_value())).bitcast(fx.Float32)
        total = high + oh
        recovered = total - high
        error = (high - (total - recovered)) + (oh - recovered)
        tail = (low + ol) + error
        combined = total + tail
        recovered = combined - total
        low = (total - (combined - recovered)) + (tail - recovered)
        high = combined
    return high, low


@cache
def make_down_r256(*, waves=4):
    if waves not in (4, 8):
        raise ValueError('Qwen4 Down supports four or eight K waves')
    K, R, BM, BN, BK = 8192, 256, 16, 16, 32
    SPAN = K // waves
    # Native BF16 products are exact in FP32 in the normal finite range.
    # Bound a length-16 MFMA dot plus compensated accumulation of its blocks.
    # abs-dot is itself rounded; inflate by its full-span FP32 summation bound.
    u = 2.0 ** -24
    gamma16 = 16 * u / (1 - 16 * u)
    gamma_blocks = (SPAN // 16 + 2) * u / (1 - (SPAN // 16 + 2) * u)
    gamma_abs = (SPAN + waves + 2) * u / (1 - (SPAN + waves + 2) * u)
    rel_bound = (gamma16 + 8 * gamma_blocks ** 2) / (1 - gamma_abs) * (1 + 16 * u)

    @fx.struct
    class Shared:
        high: fx.Array[fx.Float32, waves * BM * BN, 16]
        low: fx.Array[fx.Float32, waves * BM * BN, 16]
        absolute: fx.Array[fx.Float32, waves * BM * BN, 16]
        tiny: fx.Array[fx.Int32, waves, 16]

    @flyc.kernel(known_block_size=[waves * 64, 1, 1])
    def gr_read_down_bf16_queued(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, Queue: fx.Tensor, rows: fx.Int64):
        tid = fx.thread_idx.x
        lane, wave = tid % 64, tid // 64
        im, jn, _ = fx.block_idx
        row_begin = fx.Int64(im) * BM
        remaining = rows - row_begin
        valid_rows = (remaining < BM).select(remaining, fx.Int64(BM))
        x = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(X) + row_begin * K, fx.make_layout((BM, K), (K, 1))),
            max_size=False, num_records_bytes=valid_rows * K * 2)
        w_layout = fx.make_layout(((16, R // 16), (8, 4, K // 32)), ((8, 16 * K), (1, 128, 512)))
        w = fx.rocdl.make_buffer_tensor(fx.make_view(fx.get_iter(W), w_layout), max_size=False)
        xr, wr = fx.rocdl.get_buffer_rsrc(fx.get_iter(x)), fx.rocdl.get_buffer_rsrc(fx.get_iter(w))
        shared = fx.SharedAllocator().allocate(Shared).peek()
        layout = fx.make_layout((BM, BN, waves), (BN, 1, BM * BN))
        hs, ls, bs = [v.view(layout) for v in (shared.high, shared.low, shared.absolute)]
        tiny = shared.tiny.view(fx.make_layout(waves, 1))
        a_tile = fx.flat_divide(w, fx.make_tile(BN, BK))[None, None, jn, None]
        b_tile = fx.flat_divide(x, fx.make_tile(BM, BK))[None, None, 0, None]
        c_tile = fx.select(hs[None, None, wave], [1, 0])
        atom = fx.make_mma_atom(rocdl.MFMA(16, 16, 16, fx.BFloat16))
        tiled = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (0, 0, 0)),
                                 (None, None, fx.make_layout((4, 4, 2), (1, 8, 4))))
        thr = tiled.thr_slice(lane)
        copy_ab = fx.make_copy_atom(rocdl.BufferCopy128b(), fx.BFloat16)
        copy_c = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        ca, cb = [f(copy_ab, tiled).get_slice(lane) for f in (fx.make_tiled_copy_A, fx.make_tiled_copy_B)]
        cc = fx.make_tiled_copy_C(copy_c, tiled).get_slice(lane)
        fa, fb = thr.make_fragment_A(a_tile[None, None, 0]), thr.make_fragment_B(b_tile[None, None, 0])
        aa, ab = fx.make_fragment_like(fa), fx.make_fragment_like(fb)
        fc, absolute = thr.make_fragment_C(c_tile), thr.make_fragment_C(c_tile)
        fh, fl = fx.make_fragment_like(fc), fx.make_fragment_like(fc)
        ga, gb = ca.partition_S(a_tile), cb.partition_S(b_tile)
        ra, rb = ca.retile(fa), cb.retile(fb)
        fc.fill(0); absolute.fill(0); fh.fill(0); fl.fill(0)
        small = fx.Int32(0)
        def compute_tile(high, low, absolute_value, small):
            absolute.store(absolute_value)
            for source, dest in ((fa, aa), (fb, ab)):
                # The integer literal promotes this vector operation to i32
                # in FlyDSL 0.5.5. Restore u16 before bitcasting to BF16;
                # otherwise every high half-word becomes an extra zero.
                bits = (fx.Vector(source.load()).bitcast(fx.Uint16) & 0x7FFF).to(fx.Uint16)
                dest.store(bits.bitcast(fx.BFloat16))
                # With |BF16| >= 2^-47, exact product quanta are >= 2^-108,
                # so product and compensation intermediates cannot be flushed
                # FP32 subnormals. Smaller operands take the scalar correction.
                flags = (bits != 0) & (bits < 0x2800)
                small = small | flags.to(fx.Uint32).reshape(flags.numel).reduce('max').to(fx.Int32)
            for ki in range_constexpr(BK // 16):
                fc.fill(0)
                fx.mma_atom_call(atom, fc[None, 0, 0], fa[None, 0, ki], fb[None, 0, ki], fc[None, 0, 0])
                fx.mma_atom_call(atom, absolute[None, 0, 0], aa[None, 0, ki], ab[None, 0, ki], absolute[None, 0, 0])
                part = fx.Vector(fc.load())
                # Error-free TwoSum; LLVM reassociation must remain disabled.
                total = high + part
                recovered = total - high
                error = (high - (total - recovered)) + (part - recovered)
                low = low + error
                high = total
            return [high, low, absolute.load(), small]

        next_a = thr.make_fragment_A(a_tile[None, None, 0])
        next_b = thr.make_fragment_B(b_tile[None, None, 0])
        next_ra, next_rb = ca.retile(next_a), cb.retile(next_b)
        first = wave * (SPAN // BK)
        fx.copy(copy_ab, ga[None, None, None, first], ra)
        fx.copy(copy_ab, gb[None, None, None, first], rb)
        for tile, state in range(fx.Index(0), fx.Index(SPAN // BK - 1), fx.Index(1),
                                 init=[fa.load(), fb.load(), fh.load(), fl.load(), absolute.load(), small]):
            fa.store(state[0]); fb.store(state[1])
            kt = first + fx.Int32(tile) + 1
            fx.copy(copy_ab, ga[None, None, None, kt], next_ra)
            fx.copy(copy_ab, gb[None, None, None, kt], next_rb)
            computed = compute_tile(fx.Vector(state[2]), fx.Vector(state[3]), state[4], fx.Int32(state[5]))
            result = yield [next_a.load(), next_b.load(), *computed]
        fa.store(result[0]); fb.store(result[1])
        result = compute_tile(fx.Vector(result[2]), fx.Vector(result[3]), result[4], fx.Int32(result[5]))
        fh.store(result[0]); fl.store(result[1]); absolute.store(result[2])
        for source, target in ((fh, hs), (fl, ls), (absolute, bs)):
            fx.copy(copy_c, cc.retile(source), cc.partition_D(fx.select(target[None, None, wave], [1, 0])))
        small_wave = (_ballot(fx.Int32(result[3]) != 0) != 0).select(fx.Int32(1), fx.Int32(0))
        if lane == 0:
            fx.memref_store(small_wave, tiny, wave)
        fx.gpu.barrier()

        # One output per thread at W4; W8 has one inactive wave half. Every
        # physical lane remains available for cooperative correction below.
        local_row, col = tid // BN, tid % BN
        valid = (local_row < BM) & (row_begin + local_row < rows)
        center, magnitude = fx.Float64(0.), fx.Float64(0.)
        risky = fx.Int32(0)
        if valid:
            for part in range_constexpr(waves):
                center = center + fx.memref_load(hs, (local_row, col, part)).to(fx.Float64)
                center = center + fx.memref_load(ls, (local_row, col, part)).to(fx.Float64)
                magnitude = magnitude + fx.memref_load(bs, (local_row, col, part)).to(fx.Float64)
                risky = risky | fx.memref_load(tiny, part)
        bound = magnitude * rel_bound
        dlo, dhi = bf16_rne_f64(center - bound), bf16_rne_f64(center + bound)
        needs_correction = valid & ((dlo.to(fx.Float32) != dhi.to(fx.Float32)) | (risky != 0)) & (magnitude == magnitude)
        uncertain = needs_correction
        if valid:
            if not uncertain:
                fx.memref_store(silu_quarter_bf16(bf16_rne_f64(center)), P, (row_begin + local_row, jn * BN + col))
        mask = _ballot(uncertain)
        count = fx.Int32(llvm.call_intrinsic(fx.Int64.ir_type, 'llvm.ctpop.i64', [mask.ir_value()], [], []))
        bucket = (im * (R // BN) + jn) * 4 + wave
        base = bucket * 130
        if (wave < 4) & (lane == 0):
            fx.memref_store(count, Queue, base)
        if uncertain:
            preceding = ((fx.Uint64(1) << lane) - 1).bitcast(fx.Int64)
            rank = fx.Int32(llvm.call_intrinsic(fx.Int64.ir_type, 'llvm.ctpop.i64', [(mask & preceding).ir_value()], [], []))
            fx.memref_store(local_row * BN + col + risky * 256, Queue, base + 2 + rank * 2)
            fx.memref_store(magnitude.to(fx.Float32).bitcast(fx.Int32), Queue, base + 3 + rank * 2)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def gr_read_down_rounding_correction(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, Queue: fx.Tensor, rows: fx.Int64):
        tid = fx.thread_idx.x
        lane, wave = tid % 64, tid // 64
        bucket = fx.block_idx.x
        base = bucket * 130
        im = bucket // (4 * (R // BN))
        jn = bucket // 4 % (R // BN)
        row_begin = fx.Int64(im) * BM
        remaining = rows - row_begin
        valid_rows = (remaining < BM).select(remaining, fx.Int64(BM))
        x = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(X) + row_begin * K, fx.make_layout((BM, K), (K, 1))),
            max_size=False, num_records_bytes=valid_rows * K * 2)
        w = fx.rocdl.make_buffer_tensor(W, max_size=False)
        xr, wr = fx.rocdl.get_buffer_rsrc(fx.get_iter(x)), fx.rocdl.get_buffer_rsrc(fx.get_iter(w))
        count = fx.memref_load(Queue, base)
        for index in range(wave, count, fx.Int32(4)):
            encoded = fx.memref_load(Queue, base + 2 + index * 2)
            local_index = encoded & 255
            rr, ccorr = local_index // BN, jn * BN + local_index % BN
            magnitude = fx.memref_load(Queue, base + 3 + index * 2).bitcast(fx.Float32).to(fx.Float64) * (1 + 2 * u)
            unsafe = (encoded >= 256) | (magnitude == fx.Float64(float('inf')))
            exact = fx.Float64(0.)
            need_fp64 = fx.Boolean(True)
            if not unsafe:
                ch, cl = fx.Float32(0.), fx.Float32(0.)
                for packet, state in range(fx.Index(0), fx.Index(K // 512), fx.Index(1), init=[ch, cl]):
                    ch, cl = fx.Float32(state[0]), fx.Float32(state[1])
                    k = fx.Int32(packet) * 512 + lane * 8
                    wa = (ccorr // 16) * (K * 16) + (k // 32) * 512 + (k % 32 // 8) * 128 + (ccorr % 16) * 8
                    wp, xp = _load(wr, wa * 2), _load(xr, (rr * K + k) * 2)
                    for j in range_constexpr(8):
                        wv = ((wp[j // 2].bitcast(fx.Uint32) >> (16 * (j % 2))).to(fx.Uint16).bitcast(fx.BFloat16)).to(fx.Float32)
                        xv = ((xp[j // 2].bitcast(fx.Uint32) >> (16 * (j % 2))).to(fx.Uint16).bitcast(fx.BFloat16)).to(fx.Float32)
                        product = wv * xv
                        total = ch + product
                        recovered = total - ch
                        cl = cl + ((ch - (total - recovered)) + (product - recovered))
                        ch = total
                    pair_result = yield [ch, cl]
                ch, cl = _wave_sum_pair(fx.Float32(pair_result[0]), fx.Float32(pair_result[1]), lane)
                exact = _readlane64(ch.to(fx.Float64) + cl.to(fx.Float64), fx.Int32(0))
                repair_bound = magnitude * (8 * (130 * u / (1 - 130 * u)) ** 2 / (1 - gamma_abs))
                lower, upper = bf16_rne_f64(exact - repair_bound), bf16_rne_f64(exact + repair_bound)
                need_fp64 = lower.to(fx.Float32) != upper.to(fx.Float32)
            if need_fp64:
                for packet, state in range(fx.Index(0), fx.Index(K // 512), fx.Index(1), init=[fx.Float64(0.)]):
                    exact = fx.Float64(state[0])
                    k = fx.Int32(packet) * 512 + lane * 8
                    wa = (ccorr // 16) * (K * 16) + (k // 32) * 512 + (k % 32 // 8) * 128 + (ccorr % 16) * 8
                    wp, xp = _load(wr, wa * 2), _load(xr, (rr * K + k) * 2)
                    for j in range_constexpr(8):
                        wv = ((wp[j // 2].bitcast(fx.Uint32) >> (16 * (j % 2))).to(fx.Uint16).bitcast(fx.BFloat16)).to(fx.Float64)
                        xv = ((xp[j // 2].bitcast(fx.Uint32) >> (16 * (j % 2))).to(fx.Uint16).bitcast(fx.BFloat16)).to(fx.Float64)
                        exact = fx.Float64(llvm.call_intrinsic(fx.Float64.ir_type, 'llvm.fma.f64',
                            [wv.ir_value(), xv.ir_value(), exact.ir_value()], [], []))
                    reduced = yield [exact]
                exact = _wave_sum64(fx.Float64(reduced), lane)
            if lane == 0:
                fx.memref_store(silu_quarter_bf16(bf16_rne_f64(exact)), P, (row_begin + rr, ccorr))

    @flyc.jit
    def launch(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, Queue: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
        gr_read_down_bf16_queued(X,W,P,Queue,rows).launch(grid=((rows+BM-1)//BM,R//BN,1),block=(waves*64,1,1),stream=stream)
        gr_read_down_rounding_correction(X,W,P,Queue,rows).launch(grid=(((rows+BM-1)//BM)*(R//BN)*4,1,1),block=(256,1,1),stream=stream)
    launch.compile_hints['llvm_options'] = {'vectorize-slp': False}
    return launch


def correction_workspace_elements(rows):
    return ((rows + 15) // 16) * 16 * 4 * 130

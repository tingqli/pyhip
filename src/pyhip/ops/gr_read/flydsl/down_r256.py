# SPDX-License-Identifier: MIT
"""Qwen4 prefill Down: pipelined BF16 MFMA, ordered FP32 split-K, BF16 SiLU.

The reduction schedules are calibrated for gfx942 / 80 CU and preserve the
original Torch BF16 reference's accumulation and rounding boundaries. Large
inputs use independent 1024-row groups in one grid; a tail group has its own
schedule. This is arithmetic policy, not runtime autotuning. Packed weights
remain N16/K32. Every call owns its FP32 partial workspace.
"""
from functools import cache
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from .helpers import _weight_view


from .config_r256 import plan


@cache
def _make_partial(configuration, chunk_rows):
    mt, du, atom_size, splits = configuration
    BM = 64 if mt % 64 == 0 else 32 if mt % 32 == 0 else 16
    if atom_size == 32:
        BM = 64
    BM = 64 if chunk_rows >= 129 else BM
    # Keep numerical M80 in one physical tile instead of two masked M64 tiles.
    # Split-K, token-tile rotation and BF16 rounding boundaries stay unchanged.
    if chunk_rows >= 129 and mt == 80:
        BM = 80
    K, R, BN, BK, THREADS = 8192, 256, 128 if chunk_rows >= 129 else 64, du, 256
    n_splits = R // BN
    subtiles = (mt + BM - 1) // BM
    tiles_per_chunk = ((chunk_rows + mt - 1) // mt) * subtiles
    num_waves = 4
    N_WAVES = min(num_waves, BN // atom_size)
    M_WAVES = num_waves // N_WAVES
    pack_k = 32 if atom_size == 16 else 16
    SWIZZLE_SHIFT = BK.bit_length() - 4
    STORE_MFMA = 2
    A_REQUESTS = BM * BK // (THREADS * 8)
    A_LDS_READS = BM // M_WAVES // 8 * (BK // 64)
    VMEM_REQUESTS = A_REQUESTS + BN // N_WAVES // 8 * (BK // 64)
    STAGE_MFMA = (
        BM
        // (atom_size * M_WAVES)
        * (BN // (atom_size * N_WAVES))
        * (BK // (16 if atom_size == 16 else 8))
    )

    @fx.struct
    class Shared:
        a0: fx.Array[fx.BFloat16, BM * BK, 16]
        a1: fx.Array[fx.BFloat16, BM * BK, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gr_read_down(
        X: fx.Tensor,
        W: fx.Tensor,
        P: fx.Tensor,
        offset: fx.Int64,
        scratch_offset: fx.Int64,
        valid_end: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        im, jn, split = fx.block_idx
        chunk = im // tiles_per_chunk
        tile = im % tiles_per_chunk
        local_row = (tile // subtiles) * mt + (tile % subtiles) * BM
        rows = offset + fx.Int64(chunk + 1) * chunk_rows
        s_row = (fx.Int64(chunk) * splits + fx.Int64(split)) * chunk_rows + (
            local_row < chunk_rows
        ).select(fx.Int64(local_row), fx.Int64(chunk_rows))
        # 先以64位把全局指针移到本M tile；buffer内仅保留局部32位偏移。
        row_begin = offset + fx.Int64(chunk) * chunk_rows + fx.Int64(local_row)
        remaining = rows - row_begin
        valid_rows = (remaining > 0).select(remaining, fx.Int64(0))
        valid_rows = (valid_rows < BM).select(valid_rows, fx.Int64(BM))
        tile_remaining = fx.Int64(mt - local_row % mt)
        valid_rows = (valid_rows < tile_remaining).select(valid_rows, tile_remaining)
        store_rows = valid_rows
        input_end = (valid_end < rows).select(valid_end, rows)
        input_remaining = input_end - row_begin
        input_remaining = (input_remaining > 0).select(input_remaining, fx.Int64(0))
        valid_rows = (valid_rows < input_remaining).select(valid_rows, input_remaining)
        # 尾块X只读取有效行；越界buffer读返回0，P的尾行store由descriptor屏蔽。
        x_row_begin = (row_begin < input_end).select(row_begin, input_end)
        x = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(X) + x_row_begin * K, fx.make_layout((BM, K), (K, 1))
            ),
            max_size=False,
            num_records_bytes=valid_rows * K * 2,
        )
        a_tiles = fx.flat_divide(x, fx.make_tile(BM, BK))[None, None, 0, None]
        # preshuffle的每N16块连续；各分片从局部N0开始，避免N64取整。
        n_begin = fx.Int64(jn) * BN
        weights = fx.rocdl.make_buffer_tensor(
            _weight_view(fx.get_iter(W) + n_begin * K, BN, K), max_size=False
        )
        p_bytes = (store_rows > 0).select(((store_rows - 1) * R + BN) * 4, fx.Int64(0))
        output = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(P) + scratch_offset + s_row * R + n_begin,
                fx.make_layout((BN, BM), (1, R)),
            ),
            max_size=False,
            num_records_bytes=p_bytes,
        )
        b_tiles = fx.flat_divide(weights, fx.make_tile(BN, BK))[None, None, 0, None]
        c_tile = fx.flat_divide(output, fx.make_tile(BN, BM))[None, None, 0, 0]
        atom = fx.make_mma_atom(
            rocdl.MFMA(atom_size, atom_size, 16 if atom_size == 16 else 8, fx.BFloat16)
        )
        tiled = fx.make_tiled_mma(
            atom,
            fx.make_layout((N_WAVES, M_WAVES, 1), (1, N_WAVES, 0)),
            (
                None,
                None,
                fx.make_layout((4, 4 if atom_size == 16 else 2, 2), (1, 8, 4)),
            ),
        )
        mma_thread = tiled.thr_slice(tid)
        copy_g = fx.make_copy_atom(rocdl.BufferCopy128b(), fx.BFloat16)
        copy_s = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        threads_k, threads_m = BK // 8, THREADS // (BK // 8)
        tv = fx.make_layout(
            ((threads_k, threads_m), (1, 8)), ((threads_m * 8, 1), (1, threads_m))
        )
        a_gcopy = fx.make_tiled_copy(copy_g, tv, fx.make_tile(threads_m, BK)).get_slice(
            tid
        )
        a_source = a_gcopy.partition_S(a_tiles)
        a_transfer = fx.make_fragment_like(a_source[None, None, None, 0])
        shared = fx.SharedAllocator().allocate(Shared).peek()
        swizzle = fx.make_composed_layout(
            fx.static(fx.SwizzleType.get(3, 3, SWIZZLE_SHIFT)),
            fx.make_ordered_layout((BM, BK), (1, 0)),
        )
        a_lds = [
            fx.make_view(pointer, swizzle) for pointer in (shared.a0.ptr, shared.a1.ptr)
        ]
        a_scopy = fx.make_tiled_copy(copy_s, tv, fx.make_tile(threads_m, BK)).get_slice(
            tid
        )
        a_destinations = [a_scopy.partition_D(a) for a in a_lds]
        a_transfer_s = a_scopy.retile(a_transfer)
        a_mcopy = fx.make_tiled_copy_B(copy_s, tiled).get_slice(tid)
        a_reads = [a_mcopy.partition_S(a) for a in a_lds]
        a_fragment = mma_thread.make_fragment_B(a_lds[0])
        a_registers = a_mcopy.retile(a_fragment)
        b_copy = fx.make_tiled_copy_A(copy_g, tiled).get_slice(tid)
        b_source = b_copy.partition_S(b_tiles)
        b_fragments = [
            mma_thread.make_fragment_A(b_tiles[None, None, 0])
            for _ in range_constexpr(2)
        ]
        b_registers = [b_copy.retile(b) for b in b_fragments]
        c_fragment = mma_thread.make_fragment_C(c_tile)
        c_fragment.fill(0)

        def read_g2r(q, slot):
            fx.copy(copy_g, a_source[None, None, None, q], a_transfer)
            fx.copy(copy_g, b_source[None, None, None, q], b_registers[slot])

        def stage(slot, next_k, *, read_next=True):
            if const_expr(read_next):
                read_g2r(next_k, slot ^ 1)
            for ki in range_constexpr(BK // pack_k):
                fx.copy(
                    copy_s, a_reads[slot][None, None, ki], a_registers[None, None, ki]
                )
                for token_tile in range_constexpr(BM // (atom_size * M_WAVES)):
                    for channel_tile in range_constexpr(BN // (atom_size * N_WAVES)):
                        for k16 in range_constexpr(2):
                            fx.mma_atom_call(
                                atom,
                                c_fragment[None, channel_tile, token_tile],
                                b_fragments[slot][None, channel_tile, (k16, ki)],
                                a_fragment[None, token_tile, (k16, ki)],
                                c_fragment[None, channel_tile, token_tile],
                            )
            if const_expr(read_next):
                fx.copy(copy_s, a_transfer_s, a_destinations[slot ^ 1])
                # M64的N4/N5保持原配额；小M按实际A搬运条数调整，K顺序不变。
                # 按N分片为每条A LDS store留1或2条MFMA，其余按真实VMEM请求数分配。
                for request in range_constexpr(VMEM_REQUESTS):
                    ds_reads = A_LDS_READS // VMEM_REQUESTS + (
                        request < A_LDS_READS % VMEM_REQUESTS
                    )
                    if const_expr(ds_reads):
                        rocdl.sched_dsrd(ds_reads)
                    rocdl.sched_vmem(1)
                    count = (request + 1) * (
                        STAGE_MFMA - STORE_MFMA * A_REQUESTS
                    ) // VMEM_REQUESTS - request * (
                        STAGE_MFMA - STORE_MFMA * A_REQUESTS
                    ) // VMEM_REQUESTS
                    if const_expr(count > 0):
                        rocdl.sched_mfma(count)
                for _ in range_constexpr(A_REQUESTS):
                    rocdl.sched_dswr(1)
                    rocdl.sched_mfma(STORE_MFMA)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.sched_barrier(0)
            fx.gpu.barrier()
            rocdl.sched_barrier(0)

        base = (K // BK) // splits
        remainder = (K // BK) % splits
        length = base + (split < remainder).select(fx.Int32(1), fx.Int32(0))
        begin = split * base + (split < remainder).select(split, fx.Int32(remainder))
        stagger = fx.Int32(16)
        for _ in range_constexpr(4):
            stagger = (stagger > length).select(stagger // 2, stagger)
        rotation = (local_row // mt) & (stagger - 1)

        def index(position):
            pos = position + rotation
            return begin + (pos >= length).select(pos - length, pos)

        read_g2r(index(fx.Int32(0)), 0)
        fx.copy(copy_s, a_transfer_s, a_destinations[0])
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        for group, state in range(
            fx.Index(0),
            fx.Index((length - 1) // 2),
            fx.Index(1),
            init=[c_fragment.load()],
        ):
            c_fragment.store(state[0])
            stage(0, index(fx.Int32(group) * 2 + 1))
            stage(1, index(fx.Int32(group) * 2 + 2))
            result = yield [c_fragment.load()]
        c_fragment.store(result)
        if length % 2 == 0:
            stage(0, index(length - 1))
            stage(1, fx.Int32(0), read_next=False)
        else:
            stage(0, fx.Int32(0), read_next=False)
        copy_c = fx.make_copy_atom(rocdl.BufferCopy32b(), fx.Float32)
        c_copy = fx.make_tiled_copy_C(copy_c, tiled).get_slice(tid)
        fx.copy(copy_c, c_copy.retile(c_fragment), c_copy.partition_D(c_tile))

    @flyc.jit
    def launch(
        X: fx.Tensor,
        W: fx.Tensor,
        S: fx.Tensor,
        offset: fx.Int64,
        scratch_offset: fx.Int64,
        chunks: fx.Int64,
        valid_end: fx.Int64,
        stream: fx.Stream,
    ):
        gr_read_down(X, W, S, offset, scratch_offset, valid_end).launch(
            grid=(chunks * tiles_per_chunk, R // BN, splits),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch


@cache
def _segment(chunk_rows, configuration):
    splits = configuration[3]
    r = 256
    down = _make_partial(configuration, chunk_rows)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def reduce(
        S: fx.Tensor,
        P: fx.Tensor,
        offset: fx.Int64,
        scratch_offset: fx.Int64,
        chunks: fx.Int64,
        valid_end: fx.Int64,
    ):
        index = fx.Int64(fx.block_idx.x) * 256 + fx.Int64(fx.thread_idx.x)
        row, col = index // r, index % r
        if (index < chunks * chunk_rows * r) & (offset + row < valid_end):
            chunk, local_row = row // chunk_rows, row % chunk_rows
            base = (
                scratch_offset + chunk * splits * chunk_rows * r + local_row * r + col
            )
            value = fx.Float32(0.0)
            for split in range_constexpr(splits):
                value = value + fx.memref_load(S, base + split * chunk_rows * r)
            z = value.to(fx.BFloat16).to(fx.Float32) * 0.25
            p = (z / (1.0 + fx.exp(-z))).to(fx.BFloat16)
            fx.memref_store(p, P, (offset + row, col))

    @flyc.jit
    def launch(
        X: fx.Tensor,
        W: fx.Tensor,
        P: fx.Tensor,
        S: fx.Tensor,
        offset: fx.Int64,
        scratch_offset: fx.Int64,
        chunks: fx.Int64,
        valid_end: fx.Int64,
        stream: fx.Stream,
    ):
        down(X, W, S, offset, scratch_offset, chunks, valid_end, stream)
        reduce(S, P, offset, scratch_offset, chunks, valid_end).launch(
            grid=(chunks * chunk_rows, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch


@cache
def make_down_r256(rows_key):
    """Compile one row policy; full chunk counts remain runtime values."""
    rows = rows_key
    full, tail = divmod(rows, 1024)
    full_kernel = _segment(1024, plan(1024)) if full else None
    tail_kernel = _segment(tail, plan(tail)) if tail else None
    small = [_segment(n, plan(n)) for n in (80, 96, 128)] if rows_key == 128 else None

    @flyc.jit
    def launch(
        X: fx.Tensor,
        W: fx.Tensor,
        P: fx.Tensor,
        S: fx.Tensor,
        rows: fx.Int64,
        stream: fx.Stream,
    ):
        if fx.const_expr(rows_key == 128):
            if rows <= 80:
                small[0](
                    X, W, P, S, fx.Int64(0), fx.Int64(0), fx.Int64(1), rows, stream
                )
            elif rows <= 96:
                small[1](
                    X, W, P, S, fx.Int64(0), fx.Int64(0), fx.Int64(1), rows, stream
                )
            else:
                small[2](
                    X, W, P, S, fx.Int64(0), fx.Int64(0), fx.Int64(1), rows, stream
                )
        else:
            if fx.const_expr(full > 0):
                full_kernel(
                    X, W, P, S, fx.Int64(0), fx.Int64(0), rows // 1024, rows, stream
                )
            if fx.const_expr(tail > 0):
                prefix = rows // 1024 * 1024
                tail_kernel(
                    X, W, P, S, prefix, prefix * 3 * 256, fx.Int64(1), rows, stream
                )

    launch.compile_hints["llvm_options"] = {"vectorize-slp": False}
    return launch

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""BM128 pipeline of the gfx942 FP8 block-scale MoE GateUp / Down kernels: a sorted block that is its expert's only one.

The kernels (moe_gateup_a8w8_blockscale_gfx942_lds, moe_down_a8w8_blockscale_gfx942_lds) run one workgroup per
(256-row sorted block, N tile). A block with no route at row 128 that does not continue the previous block's expert
is the only block of an expert with at most 128 routes, usually far fewer (T tokens of a MiMo EP8 rank give T / 32
per expert). Its task is bound by the weights: the N tile's weights are read once whatever the route count, and by
this task only. Sustained, the GPU runs these tasks at its power limit, where the layouts that spend fewer
instructions per weight byte measured faster. This pipeline therefore moves B as little as possible and computes
only the rows that hold routes:

- The rows a block uses are found at run time (ballot of its sorted IDs). The K loop and the epilogue exist for 1 to
  8 sixteen-row slices and the block takes the smallest that covers its routes: MFMAs, A traffic and stores follow
  the routes (to the next 16 rows) instead of 128 rows.
- Up to WIDE_SLICES slices the task runs on 4 waves, the other 4 end at once. Every wave owns 4 x 16 weight rows of
  the N tile (GateUp: 2 x 16 gate rows and the matching up rows; Down: 64 rows), so one LDS read of an A slice
  feeds 4 MFMA chains and half as many waves copy A and meet at the barrier. 7 and 8 slices of 4 groups do not fit
  a wave's VGPRs: they run on 8 waves of 2 x 16 weight rows.
- B is aiter shuffle_weight(16,16), so a 16 B load per lane is MFMA-ready: each wave streams its rows straight from
  global memory into VGPRs, one K block ahead and non-temporal, with no LDS copy and no barrier on the B path.
- A (GateUp: rows gathered by token; Down: the sorted FP8 rows GateUp wrote) and its scales go through LDS, loaded
  two K blocks ahead by the task's waves into two tiles that the K blocks alternate: the next block's tile is
  written under the last MFMAs of the current one, and one barrier per K block separates a tile's reads from its
  rewrite.
- Block scales as in the BM256 pipeline: per K block the 4 chained MFMAs of a (slice, weight group) give a K128
  partial, retired as acc += partial * (scale_a[row] * scale_b) under the next slice's MFMAs. Every element takes
  the BM256 pipeline's operations in its order, so GateUp writes the same bytes and Down adds the same values.

GateUp writes SiLU(gate) * up as FP8 per (row, 128 columns) for the rows of the used slices only (Down, on the same
sort table, reads no other row). Down adds routing weight * row with BF16 atomics, or stores the rows of
single-route tokens (single_store). Measurements and history: docs/record/moe_small_m_gfx942.md.
"""

import functools

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .gemm_a8w8_blockscale_gfx942_common import pack_bf16x2_rne
from .helpers import BufferTensor
from .moe_gateup_a8w8_blockscale_gfx942_lds import (
    FP8_MAX, LOG2E, OOB_OFFSET, SMALL_M_ROWS, SORT_BLOCK_M, TILE_K, TOKEN_MASK, _lds_dwords, _rsrc_of,
)

WAVES = 8
COMPUTE_WAVES = 4
SLICE_ROWS = 16
SLICE_COUNTS = tuple(range(1, SMALL_M_ROWS // SLICE_ROWS + 1))
# Up to this many slices a task runs on 4 waves that own 4 weight groups each; with more, on 8 waves of 2 groups
# (accumulators of 4 groups x 7 slices and the rest of the K loop's state exceed 256 VGPRs).
WIDE_SLICES = 0
# Experiment knobs.
TAIL_AUX = 0
REORDER = False
PRIO = False
A_DIRECT = False
IDLE_ALIVE = False
ROLES = False
TAIL_MIN_SLICES = 1
# Timing-only diagnostics (wrong results).
DIAG_NO_A_COPY = False
DIAG_NO_A_READ = False
ROW_DWORDS = TILE_K // 4
# LDS of a task in dwords: two A tiles (the K blocks alternate; GateUp epilogue: the FP8 tile, then one row maximum per
# row and wave; Down epilogue: the per-wave transposes), then one A scale per row of each tile.
A_TILE_DWORDS = SMALL_M_ROWS * ROW_DWORDS
LDS_DWORDS = 2 * A_TILE_DWORDS + 2 * SMALL_M_ROWS
assert SMALL_M_ROWS * WAVES <= A_TILE_DWORDS
# One K block of a 16-row weight group of shuffle_weight(16,16).
B_GROUP_K_BYTES = 16 * TILE_K
# Cache policy bits of the B loads: non-temporal. No other task reads these weights; with the default policy the
# MiMo-shape GateUp takes 7-9% longer and the Down 3-6%.
B_AUX = 2
# Down epilogue transpose: per wave 16 rows x 16 dwords; an even pitch keeps the 8 B writes aligned.
TRANSPOSE_PITCH = 18


@functools.cache
def compile_moe_bm128(mode, n_dim, k_dim, topk, num_experts, single_store=False):
    """emit(ctx): the BM128 pipeline of the task (ctx.block, ctx.n_tile) of the GateUp ("gateup": n_dim = inter_dim,
    k_dim = hidden_dim) or Down ("down": n_dim = hidden_dim, k_dim = inter_dim) kernel; see the module doc.

    ctx: the kernel's pointers (pA, pB, pOut, pScaleA, pScaleB, pSortedIds, pExpertIds; GateUp: pScaleOut; Down:
    pSortedWeights and, with single_store, pRouteCounts), num_tokens, num_blocks, tid (0..511), block, n_tile and
    lds, an Int32 pointer to LDS_DWORDS dwords of LDS.
    """
    assert mode in ("gateup", "down"), mode
    gateup = mode == "gateup"
    assert not (gateup and single_store)
    KB = k_dim // TILE_K
    if gateup:
        I = n_dim
        tile_n = 128
        # The task's B descriptor starts at its gate rows and ends after its up rows.
        expert_rows, tile_rows = 2 * I, I + tile_n
    else:
        H = n_dim
        tile_n = 256
        expert_rows, tile_rows = H, tile_n
    scale_groups = expert_rows // 128

    def emit(ctx):
        pA, pB, pOut, pScaleA, pScaleB = ctx.pA, ctx.pB, ctx.pOut, ctx.pScaleA, ctx.pScaleB
        num_tokens, num_blocks, block, n_tile = ctx.num_tokens, ctx.num_blocks, ctx.block, ctx.n_tile
        zero = fx.Int32(0).ir_value()

        def opaque(value, tag):
            # A VGPR copy with its own comment: what is computed from it cannot be merged with, or hoisted next to,
            # equal code of another branch.
            return fx.Int32(llvm.inline_asm(T.i32, [fx.Int32(value).ir_value()], f"v_mov_b32 $0, $1 ; {tag}", "=v,v", has_side_effects=True))

        # Indices equal to the BM256 pipeline's would be shared with it (SimplifyCFG / GVN) and live through it.
        tid = opaque(ctx.tid, "bm128 tid")
        lane = tid % 64
        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tid // 64).ir_value()))

        def load_i32(rsrc, voffset):
            return fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, rsrc, fx.Int32(voffset).ir_value(), zero, zero))

        def decode(fused):
            """(token, valid) of a sorted ID."""
            token = fused & TOKEN_MASK
            slot = (fused >> 24) & 255
            return token, (token < num_tokens) & (slot < topk)

        row_base = block * SORT_BLOCK_M
        capacity = num_blocks * SORT_BLOCK_M
        sorted_rsrc = _rsrc_of(ctx.pSortedIds, capacity * 4)
        expert_rsrc = _rsrc_of(ctx.pExpertIds, num_blocks * 4)
        expert = fx.Int32(rocdl.readfirstlane(T.i32, load_i32(expert_rsrc, block * 4).ir_value()))
        if const_expr(TAIL_AUX is not None):
            # An expert's blocks follow each other: a block that continues the previous block's expert shares its
            # weights with that expert's BM256 tasks. Block 0 loads nothing for its predecessor.
            previous_expert = fx.Int32(rocdl.readfirstlane(T.i32, load_i32(expert_rsrc, (block - 1) * 4).ir_value()))
            shared = (block > 0) & (previous_expert == expert)

        # Rows the block uses (its highest route + 1, at most 128), the same in every wave.
        low_valid = decode(load_i32(sorted_rsrc, (row_base + lane) * 4))[1]
        high_valid = decode(load_i32(sorted_rsrc, (row_base + 64 + lane) * 4))[1]
        low_mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, low_valid.ir_value()))
        high_mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, high_valid.ir_value()))
        used_rows = (high_mask != fx.Int64(0)).select(fx.Int64(128) - fx.math.ctlz(high_mask), fx.Int64(64) - fx.math.ctlz(low_mask))

        b_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                pB + (fx.Int64(expert) * (expert_rows * k_dim // 4) + fx.Int64(n_tile) * (tile_n * k_dim // 4)),
                fx.make_layout(1, 1),
            ),
            max_size=False,
            num_records_bytes=tile_rows * k_dim,
        )
        b_packet = BufferTensor(fx.make_view(fx.get_iter(b_tensor), fx.make_layout(4, 1)))
        # Lane l, load j of a group's K block: weight row l % 16, K 64 j + 16 (l // 16) + [0, 16).
        b_voffset = lane * 16
        # The A reads take the same K: row lane % 16 of a slice, 16 B column 4 j + lane // 16.
        a_read = [_lds_dwords(lane % 16, j * 4 + lane // 16) for j in range(2)]

        # GateUp: a [tokens, K] with a_scale_t [K/128, tokens]; Down: GateUp's sorted rows [capacity, K] and scales.
        a_rows_total = num_tokens if const_expr(gateup) else capacity
        a_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(pA, fx.make_layout(1, 1)), max_size=False, num_records_bytes=a_rows_total * k_dim
        )
        a_packet = BufferTensor(fx.make_view(fx.get_iter(a_tensor), fx.make_layout(4, 1)))
        sa_rsrc = _rsrc_of(pScaleA, a_rows_total * (KB * 4))
        sa_base = fx.recast_iter(fx.Float32, ctx.lds + 2 * A_TILE_DWORDS)
        row_max_base = fx.recast_iter(fx.Float32, ctx.lds + A_TILE_DWORDS)
        if const_expr(not gateup):
            # One SSA value for every slice count: per-branch copies would meet in a phi if LLVM sank the stores.
            out_base = fx.Int64(fx.ptrtoint(pOut)).ir_value()

        def lds_view(dwords, count=4):
            return fx.make_view(ctx.lds + dwords, fx.make_layout(count, 1))

        def sa_view(index, count):
            return fx.make_view(sa_base + index, fx.make_layout(count, 1))

        def row_max_view(index, count):
            return fx.make_view(row_max_base + index, fx.make_layout(count, 1))

        def barrier():
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def silu_mul(gate_values, up_values):
            result = []
            for element in range_constexpr(4):
                gate = gate_values[element]
                exponent = fx.Float32(rocdl.exp2(T.f32, (gate * -LOG2E).ir_value()))
                inverse = fx.Float32(rocdl.rcp(T.f32, (exponent + 1.0).ir_value()))
                result.append(gate * inverse * up_values[element])
            return result

        counter = [0]

        def next_id():
            counter[0] += 1
            return counter[0]

        def run(S, aux):
            """K loop and epilogue for S 16-row slices (16 S >= the rows the block uses)."""
            groups = 4 if S <= WIDE_SLICES else 2
            tag = f"{S} slices" if aux == B_AUX else f"{S} slices, aux {aux}"
            if const_expr(TAIL_AUX == B_AUX and TAIL_MIN_SLICES > 1):
                tag = tag + f", id {next_id()}"
            if const_expr(ROLES):
                if wave < COMPUTE_WAVES:
                    compute_waves(S, aux, tag)
                else:
                    feed_waves(S, tag)
            elif const_expr(A_DIRECT):
                run_waves_direct(S, groups, aux, tag)
            elif const_expr(groups == 2):
                run_waves(S, groups, aux, tag)
            else:
                # The other waves end here: a barrier waits for the surviving waves only.
                if wave < 16 // groups:
                    run_waves(S, groups, aux, tag)
                else:
                    if const_expr(IDLE_ALIVE):
                        # Diagnostic: the other waves stay alive through the K loop and only meet its barriers.
                        idle = fx.Int32(
                            llvm.inline_asm(T.i32, [fx.Int32(KB + 1).ir_value()], f"s_mov_b32 $0, $1 ; bm128 idle, {tag}", "=s,s", has_side_effects=True)
                        )
                        for _ in range(0, idle):
                            barrier()
            # Distinct last instructions: SimplifyCFG must not sink the common tail of two branches into one block.
            llvm.inline_asm(None, [], f"; bm128 done, {tag}", "", has_side_effects=True)

        def compute_waves(S, aux, tag):
            """Waves 0..3: B of 4 weight groups each straight into VGPRs, A slices from LDS, MFMAs and dequant."""
            groups = 4
            if const_expr(gateup):
                # Gate groups 2 w, 2 w + 1, then the matching up groups.
                b_group_rows = [wave * 32 + g % 2 * 16 + g // 2 * I for g in range(groups)]
                sides = 2
            else:
                b_group_rows = [wave * 64 + g * 16 for g in range(groups)]
                sides = 1
            b_group_offsets = [b_group_rows[g] * k_dim for g in range(groups)]
            if const_expr(gateup):
                scale_side = lane // KB
                scale_offset = ((expert * scale_groups + n_tile + scale_side * (I // 128)) * KB + lane - scale_side * KB) * 4
                scale_valid = lane < 2 * KB
            else:
                scale_offset = ((expert * scale_groups + n_tile * 2 + wave * 64 // 128) * KB + lane) * 4
                scale_valid = lane < KB
            sb_lanes = fx.Float32(
                rocdl.raw_ptr_buffer_load(
                    T.f32,
                    _rsrc_of(pScaleB, num_experts * scale_groups * (KB * 4)),
                    scale_valid.select(scale_offset, fx.Int32(OOB_OFFSET)).ir_value(),
                    zero,
                    zero,
                )
            )

            def scale_b(side, k_block):
                index = k_block + side * KB if const_expr(gateup) else k_block
                return fx.Float32(rocdl.readlane(T.f32, sb_lanes.ir_value(), fx.Int32(index).ir_value()))

            b_ring = fx.make_rmem_tensor(fx.make_layout((4, 4 * groups), (1, 4)), fx.Int32)
            accum = fx.make_rmem_tensor(fx.make_layout((4, groups * S), (1, 4)), fx.Float32)
            # A pair is two weight groups of a slice (GateUp: the gate pair, then the up pair); its two MFMA chains
            # alternate, and the pair before retires under them.
            partial = fx.make_rmem_tensor(fx.make_layout((4, groups), (1, 4)), fx.Float32)
            partial_scale = fx.make_rmem_tensor(fx.make_layout((1, 2), (1, 1)), fx.Float32)
            head = fx.make_rmem_tensor(fx.make_layout((4, 2), (1, 4)), fx.Int32)
            head_sa = fx.make_rmem_tensor(fx.make_layout((1, 1), (1, 1)), fx.Float32)

            def block_soffset(k_block, stride):
                return (k_block < KB).select(k_block * stride, fx.Int32(OOB_OFFSET))

            def issue_b(k_block, k_local):
                soffset = block_soffset(k_block, B_GROUP_K_BYTES)
                for g in range_constexpr(groups):
                    for j in range_constexpr(2):
                        b_ring[None, (k_local * groups + g) * 2 + j].store(
                            b_packet.load(voffset_bytes=b_voffset + j * 1024, soffset_bytes=b_group_offsets[g] + soffset, aux=aux)
                        )

            def read_a(k_local, s, j):
                return Vec(lds_view(a_read[j] + (k_local * A_TILE_DWORDS + s * SLICE_ROWS * ROW_DWORDS)).load()).bitcast(fx.Int64)

            def read_sa(k_local, s):
                return Vec(sa_view(k_local * SMALL_M_ROWS + s * SLICE_ROWS + lane % 16, 1).load())[0]

            def read_head(k_local):
                for j in range_constexpr(2):
                    head[None, j].store(lds_view(a_read[j] + k_local * A_TILE_DWORDS).load())
                head_sa[None, 0].store(sa_view(k_local * SMALL_M_ROWS + lane % 16, 1).load())

            def retire(s, pair, inner, element):
                target = accum[None, s * groups + pair * 2 + inner]
                target[element] = fx.fma(
                    Vec(partial[None, pair * 2 + inner].load())[element],
                    Vec(partial_scale[None, pair].load())[0],
                    target[element],
                )

            def k_block_body(k_block, k_local):
                # B of the next K block goes first: no wait.
                issue_b(k_block + 1, 1 - k_local)
                sb = [scale_b(side, k_block) for side in range_constexpr(sides)]
                b_words = [
                    [Vec(b_ring[None, (k_local * groups + g) * 2 + j].load()).bitcast(fx.Int64) for j in range_constexpr(2)]
                    for g in range_constexpr(groups)
                ]
                if const_expr(REORDER):
                    a_words = [Vec(head[None, j].load()).bitcast(fx.Int64) for j in range_constexpr(2)]
                    sa = Vec(head_sa[None, 0].load())[0]
                else:
                    a_words = [read_a(k_local, 0, j) for j in range_constexpr(2)]
                    sa = read_sa(k_local, 0)
                for s in range_constexpr(S):
                    a_next, sa_next = None, None
                    if const_expr(s + 1 < S):
                        # Slice s + 1 is read before the MFMAs of slice s, which hide its LDS latency.
                        a_next = [read_a(k_local, s + 1, j) for j in range_constexpr(2)]
                        sa_next = read_sa(k_local, s + 1)
                    if const_expr(REORDER and s == S - 1):
                        # The K block's barrier, before its last slice's MFMAs: the feed waves have written tile
                        # 1 - k_local and every wave has read all it needs of tile k_local. The next K block's first
                        # slice is read under those MFMAs.
                        rocdl.s_waitcnt(lgkmcnt=0)
                        barrier()
                        read_head(1 - k_local)
                        rocdl.sched_barrier(0)
                    for pair in range_constexpr(2):
                        # Retired under this pair: the pair before (the previous slice's, or K block's, last one).
                        old_pair = 1 - pair
                        old_slice = s if pair == 1 else (s - 1 if s > 0 else S - 1)
                        side = pair * sides // 2
                        for step in range_constexpr(4):
                            j, h = divmod(step, 2)
                            for inner in range_constexpr(2):
                                g = pair * 2 + inner
                                index = step * 2 + inner
                                accumulator = Vec.filled(4, 0.0, fx.Float32) if step == 0 else Vec(partial[None, g].load())
                                partial[None, g].store(
                                    Vec(rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [b_words[g][j][h], a_words[j][h], accumulator, 0, 0, 0]))
                                )
                                # Keep MFMA -> FMA order: the retired partial has MFMAs of XDL latency cover.
                                rocdl.sched_barrier(0)
                                retire(old_slice, old_pair, index // 4, index % 4)
                                if const_expr(index == 7):
                                    # The old pair is retired: this pair's scale takes its place for the next pair.
                                    pass
                                rocdl.sched_barrier(0)
                        # After the pair's MFMAs the old pair's scale is free.
                        partial_scale[None, pair].store(Vec.from_elements([sa * sb[side]], fx.Float32))
                    a_words, sa = a_next, sa_next
                if const_expr(not REORDER):
                    rocdl.s_waitcnt(lgkmcnt=0)
                    barrier()

            first_local = KB % 2
            issue_b(fx.Int32(0), first_local)
            rocdl.sched_barrier(0)
            accum.fill(0)
            # The first pair retires these zeros as the "previous" one.
            for index in range_constexpr(groups):
                partial[None, index].store(Vec.filled(4, 0.0, fx.Float32))
            for index in range_constexpr(2):
                partial_scale[None, index].store(Vec.filled(1, 0.0, fx.Float32))
            # The feed waves have written tile first_local.
            barrier()
            if const_expr(REORDER):
                read_head(first_local)
            if const_expr(first_local):
                k_block_body(fx.Int32(0), 1)
            k_loops = fx.Int32(
                llvm.inline_asm(T.i32, [fx.Int32(KB // 2).ir_value()], f"s_mov_b32 $0, $1 ; bm128 k loops, {tag}", "=s,s", has_side_effects=True)
            )
            for k_outer in range(0, k_loops):
                for k_local in range_constexpr(2):
                    k_block_body(fx.Int32(k_outer) * 2 + (k_local + first_local), k_local)
            # The last pair has no later MFMA shadow.
            for index in range_constexpr(8):
                retire(S - 1, 1, index // 4, index % 4)
            if const_expr(gateup):
                gateup_epilogue(S, groups, accum, opaque(tid, f"bm128 epilogue, {tag}"))
            else:
                down_epilogue(S, groups, accum, opaque(tid, f"bm128 epilogue, {tag}"))

        def feed_waves(S, tag):
            """Waves 4..7: the A rows and scales of the used slices into the LDS tiles, two K blocks ahead."""
            ftid = opaque(tid, f"bm128 feed, {tag}") - COMPUTE_WAVES * 64
            # 8 threads (8 x 16 B) per row: 32 rows per load.
            copy_block = 8 * (WAVES - COMPUTE_WAVES)
            copies = -(-S * SLICE_ROWS // copy_block)
            copy_rows = [ftid // 8 + copy_block * c for c in range_constexpr(copies)]
            a_offsets = []
            for c in range_constexpr(copies):
                token, valid = decode(load_i32(sorted_rsrc, (row_base + copy_rows[c]) * 4))
                a_row = token if const_expr(gateup) else row_base + copy_rows[c]
                a_offsets.append(valid.select(a_row * k_dim + ftid % 8 * 16, fx.Int32(OOB_OFFSET)))
            # One A scale per thread and K block: row ftid % 128. Padding rows load zeros.
            sa_row = ftid % SMALL_M_ROWS
            sa_token, sa_valid = decode(load_i32(sorted_rsrc, (row_base + sa_row) * 4))
            sa_offset = sa_valid.select((sa_token if gateup else row_base + sa_row) * 4, fx.Int32(OOB_OFFSET))
            a_write = [_lds_dwords(copy_rows[c], ftid % 8) for c in range_constexpr(copies)]
            a_stage = fx.make_rmem_tensor(fx.make_layout((4, 2 * copies), (1, 4)), fx.Int32)
            sa_stage = fx.make_rmem_tensor(fx.make_layout((1, 2), (1, 1)), fx.Float32)

            def block_soffset(k_block, stride):
                return (k_block < KB).select(k_block * stride, fx.Int32(OOB_OFFSET))

            def issue_a(k_block, k_local):
                soffset = block_soffset(k_block, TILE_K)
                for c in range_constexpr(copies):
                    a_stage[None, k_local * copies + c].store(a_packet.load(voffset_bytes=a_offsets[c], soffset_bytes=soffset))
                soffset = block_soffset(k_block, a_rows_total * 4)
                value = rocdl.raw_ptr_buffer_load(T.f32, sa_rsrc, fx.Int32(sa_offset).ir_value(), fx.Int32(soffset).ir_value(), zero)
                sa_stage[None, k_local].store(Vec.from_elements([fx.Float32(value)], fx.Float32))

            def write_a(k_local):
                for c in range_constexpr(copies):
                    lds_view(a_write[c] + k_local * A_TILE_DWORDS).store(a_stage[None, k_local * copies + c].load())
                sa_view(k_local * SMALL_M_ROWS + sa_row, 1).store(sa_stage[None, k_local].load())

            def feed_block(k_block, k_local):
                # A of k + 2 into the staging slot A of k left; A of k + 1 into the LDS tile no wave reads in block k.
                issue_a(k_block + 2, k_local)
                write_a(1 - k_local)
                rocdl.s_waitcnt(lgkmcnt=0)
                barrier()

            first_local = KB % 2
            issue_a(fx.Int32(0), first_local)
            rocdl.sched_barrier(0)
            issue_a(fx.Int32(1), 1 - first_local)
            rocdl.sched_barrier(0)
            write_a(first_local)
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            if const_expr(first_local):
                feed_block(fx.Int32(0), 1)
            k_loops = fx.Int32(
                llvm.inline_asm(T.i32, [fx.Int32(KB // 2).ir_value()], f"s_mov_b32 $0, $1 ; bm128 feed loops, {tag}", "=s,s", has_side_effects=True)
            )
            for k_outer in range(0, k_loops):
                for k_local in range_constexpr(2):
                    feed_block(fx.Int32(k_outer) * 2 + (k_local + first_local), k_local)

        def run_waves_direct(S, groups, aux, tag):
            """run(S) with A straight into VGPRs too: no LDS and no barrier in the K loop."""
            if const_expr(gateup):
                half = groups // 2
                b_group_rows = [wave * (16 * half) + g % half * 16 + g // half * I for g in range(groups)]
                sides = 2
            else:
                b_group_rows = [wave * (16 * groups) + g * 16 for g in range(groups)]
                sides = 1
            b_group_offsets = [b_group_rows[g] * k_dim for g in range(groups)]
            if const_expr(gateup):
                scale_side = lane // KB
                scale_offset = ((expert * scale_groups + n_tile + scale_side * (I // 128)) * KB + lane - scale_side * KB) * 4
                scale_valid = lane < 2 * KB
            else:
                scale_offset = ((expert * scale_groups + n_tile * 2 + wave * (16 * groups) // 128) * KB + lane) * 4
                scale_valid = lane < KB
            sb_lanes = fx.Float32(
                rocdl.raw_ptr_buffer_load(
                    T.f32,
                    _rsrc_of(pScaleB, num_experts * scale_groups * (KB * 4)),
                    scale_valid.select(scale_offset, fx.Int32(OOB_OFFSET)).ir_value(),
                    zero,
                    zero,
                )
            )

            def scale_b(side, k_block):
                index = k_block + side * KB if const_expr(gateup) else k_block
                return fx.Float32(rocdl.readlane(T.f32, sb_lanes.ir_value(), fx.Int32(index).ir_value()))

            vtid = opaque(tid, f"bm128 {tag}")
            vlane = vtid % 64
            # Lane l of slice s: row 16 s + l % 16, 16 B column l // 16 (+ 4 for the second half of the K block).
            a_offsets, sa_offsets = [], []
            for s in range_constexpr(S):
                row = s * SLICE_ROWS + vlane % 16
                token, valid = decode(load_i32(sorted_rsrc, (row_base + row) * 4))
                a_row = token if const_expr(gateup) else row_base + row
                a_offsets.append(valid.select(a_row * k_dim + vlane // 16 * 16, fx.Int32(OOB_OFFSET)))
                sa_offsets.append(valid.select(a_row * 4, fx.Int32(OOB_OFFSET)))

            b_ring = fx.make_rmem_tensor(fx.make_layout((4, 4 * groups), (1, 4)), fx.Int32)
            a_reg = fx.make_rmem_tensor(fx.make_layout((4, 2 * S), (1, 4)), fx.Int32)
            sa_reg = fx.make_rmem_tensor(fx.make_layout((1, S), (1, 1)), fx.Float32)
            accum = fx.make_rmem_tensor(fx.make_layout((4, groups * S), (1, 4)), fx.Float32)
            partial = fx.make_rmem_tensor(fx.make_layout((4, 2 * groups), (1, 4)), fx.Float32)
            partial_scale = fx.make_rmem_tensor(fx.make_layout((1, 2 * groups), (1, 1)), fx.Float32)

            def block_soffset(k_block, stride):
                return (k_block < KB).select(k_block * stride, fx.Int32(OOB_OFFSET))

            def issue_b(k_block, k_local):
                soffset = block_soffset(k_block, B_GROUP_K_BYTES)
                for g in range_constexpr(groups):
                    for j in range_constexpr(2):
                        b_ring[None, (k_local * groups + g) * 2 + j].store(
                            b_packet.load(voffset_bytes=b_voffset + j * 1024, soffset_bytes=b_group_offsets[g] + soffset, aux=aux)
                        )

            def issue_a(k_block, s):
                soffset = block_soffset(k_block, TILE_K)
                for j in range_constexpr(2):
                    a_reg[None, s * 2 + j].store(a_packet.load(voffset_bytes=a_offsets[s] + j * 64, soffset_bytes=soffset))
                soffset = block_soffset(k_block, a_rows_total * 4)
                value = rocdl.raw_ptr_buffer_load(T.f32, sa_rsrc, fx.Int32(sa_offsets[s]).ir_value(), fx.Int32(soffset).ir_value(), zero)
                sa_reg[None, s].store(Vec.from_elements([fx.Float32(value)], fx.Float32))

            def retire(s, parity, group, element):
                target = accum[None, s * groups + group]
                target[element] = fx.fma(
                    Vec(partial[None, parity * groups + group].load())[element],
                    Vec(partial_scale[None, parity * groups + group].load())[0],
                    target[element],
                )

            def k_block_body(k_block, k_local):
                # B of the next K block goes first: no wait.
                issue_b(k_block + 1, 1 - k_local)
                sb = [scale_b(side, k_block) for side in range_constexpr(sides)]
                b_words = [
                    [Vec(b_ring[None, (k_local * groups + g) * 2 + j].load()).bitcast(fx.Int64) for j in range_constexpr(2)]
                    for g in range_constexpr(groups)
                ]
                for s in range_constexpr(S):
                    parity = (k_local * S + s) % 2
                    previous = s - 1 if s > 0 else S - 1
                    a_words = [Vec(a_reg[None, s * 2 + j].load()).bitcast(fx.Int64) for j in range_constexpr(2)]
                    sa = Vec(sa_reg[None, s].load())[0]
                    for step in range_constexpr(4):
                        j, h = divmod(step, 2)
                        for g in range_constexpr(groups):
                            accumulator = Vec.filled(4, 0.0, fx.Float32) if step == 0 else Vec(partial[None, parity * groups + g].load())
                            partial[None, parity * groups + g].store(
                                Vec(rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [b_words[g][j][h], a_words[j][h], accumulator, 0, 0, 0]))
                            )
                            rocdl.sched_barrier(0)
                            retired = step * groups + g
                            retire(previous, 1 - parity, retired // 4, retired % 4)
                            if const_expr(step == 0):
                                side = g * sides // groups
                                partial_scale[None, parity * groups + g].store(Vec.from_elements([sa * sb[side]], fx.Float32))
                            rocdl.sched_barrier(0)
                    # The slice's A registers are free: its rows of the next K block, one K block ahead.
                    issue_a(k_block + 1, s)
                    rocdl.sched_barrier(0)

            # Prologue in the K loop's VMEM order: B of a block, then its A slices.
            first_local = KB % 2
            issue_b(fx.Int32(0), first_local)
            rocdl.sched_barrier(0)
            for s in range_constexpr(S):
                issue_a(fx.Int32(0), s)
            rocdl.sched_barrier(0)
            accum.fill(0)
            for index in range_constexpr(2 * groups):
                partial[None, index].store(Vec.filled(4, 0.0, fx.Float32))
                partial_scale[None, index].store(Vec.filled(1, 0.0, fx.Float32))
            if const_expr(first_local):
                k_block_body(fx.Int32(0), 1)
            k_loops = fx.Int32(
                llvm.inline_asm(T.i32, [fx.Int32(KB // 2).ir_value()], f"s_mov_b32 $0, $1 ; bm128 k loops, {tag}", "=s,s", has_side_effects=True)
            )
            for k_outer in range(0, k_loops):
                for k_local in range_constexpr(2):
                    k_block_body(fx.Int32(k_outer) * 2 + (k_local + first_local), k_local)
            for retired in range_constexpr(4 * groups):
                retire(S - 1, (1 * S + S - 1) % 2, retired // 4, retired % 4)
            if const_expr(gateup):
                gateup_epilogue(S, groups, accum, opaque(tid, f"bm128 epilogue, {tag}"))
            else:
                down_epilogue(S, groups, accum, opaque(tid, f"bm128 epilogue, {tag}"))

        def run_waves(S, groups, aux, tag):
            """run(S) on the 16 / groups waves that own `groups` 16-row weight groups each."""
            waves = 16 // groups
            # The wave's weight groups as rows of the task's descriptor (GateUp: its gate groups, then the matching
            # up groups); their offset goes into soffset.
            if const_expr(gateup):
                half = groups // 2
                b_group_rows = [wave * (16 * half) + g % half * 16 + g // half * I for g in range(groups)]
                sides = 2
            else:
                b_group_rows = [wave * (16 * groups) + g * 16 for g in range(groups)]
                sides = 1
            b_group_offsets = [b_group_rows[g] * k_dim for g in range(groups)]
            # The B scales of every K block of the wave in one VGPR, read with v_readlane.
            if const_expr(gateup):
                # Lane side * KB + k: side 0 gate, 1 up.
                scale_side = lane // KB
                scale_offset = ((expert * scale_groups + n_tile + scale_side * (I // 128)) * KB + lane - scale_side * KB) * 4
                scale_valid = lane < 2 * KB
            else:
                # A wave's rows lie in one 128-row scale group; the task's 256 rows span two.
                scale_offset = ((expert * scale_groups + n_tile * 2 + wave * (16 * groups) // 128) * KB + lane) * 4
                scale_valid = lane < KB
            sb_lanes = fx.Float32(
                rocdl.raw_ptr_buffer_load(
                    T.f32,
                    _rsrc_of(pScaleB, num_experts * scale_groups * (KB * 4)),
                    scale_valid.select(scale_offset, fx.Int32(OOB_OFFSET)).ir_value(),
                    zero,
                    zero,
                )
            )

            def scale_b(side, k_block):
                index = k_block + side * KB if const_expr(gateup) else k_block
                return fx.Float32(rocdl.readlane(T.f32, sb_lanes.ir_value(), fx.Int32(index).ir_value()))

            # The task's waves copy the A tile with 8 threads (8 x 16 B) per row: 8 * waves rows per load.
            copy_block = 8 * waves
            copies = -(-S * SLICE_ROWS // copy_block)
            # Indices from a per-count copy of tid: LLVM would hoist the prologue loads the counts share above the
            # dispatch, and the structurized branches would keep them alive through every count's K loop.
            vtid = opaque(tid, f"bm128 {tag}")
            copy_rows = [vtid // 8 + copy_block * c for c in range_constexpr(copies)]
            a_offsets = []
            for c in range_constexpr(copies):
                token, valid = decode(load_i32(sorted_rsrc, (row_base + copy_rows[c]) * 4))
                a_row = token if const_expr(gateup) else row_base + copy_rows[c]
                a_offsets.append(valid.select(a_row * k_dim + vtid % 8 * 16, fx.Int32(OOB_OFFSET)))
            # One A scale per thread and K block, shared through LDS: row tid % 128 (several threads load each one,
            # so the K loop needs no branch). Padding rows load zeros.
            sa_row = vtid % SMALL_M_ROWS
            sa_token, sa_valid = decode(load_i32(sorted_rsrc, (row_base + sa_row) * 4))
            sa_offset = sa_valid.select((sa_token if gateup else row_base + sa_row) * 4, fx.Int32(OOB_OFFSET))
            a_write = [_lds_dwords(copy_rows[c], vtid % 8) for c in range_constexpr(copies)]

            # B ring slot (buffer * groups + group) * 2 + j. K block k uses B buffer, A staging slot and LDS A tile
            # k_local, its position in the K loop's body of two blocks.
            b_ring = fx.make_rmem_tensor(fx.make_layout((4, 4 * groups), (1, 4)), fx.Int32)
            a_stage = fx.make_rmem_tensor(fx.make_layout((4, 2 * copies), (1, 4)), fx.Int32)
            sa_stage = fx.make_rmem_tensor(fx.make_layout((1, 2), (1, 1)), fx.Float32)
            accum = fx.make_rmem_tensor(fx.make_layout((4, groups * S), (1, 4)), fx.Float32)
            # Partial parity * groups + group: a K block's MFMA chain of a slice and weight group; the parity
            # alternates from slice to slice.
            partial = fx.make_rmem_tensor(fx.make_layout((4, 2 * groups), (1, 4)), fx.Float32)
            partial_scale = fx.make_rmem_tensor(fx.make_layout((1, 2 * groups), (1, 1)), fx.Float32)
            # Slice 0 of the next K block's A and its scales, read one slice ahead of the block (REORDER).
            head = fx.make_rmem_tensor(fx.make_layout((4, 2), (1, 4)), fx.Int32)
            head_sa = fx.make_rmem_tensor(fx.make_layout((1, 1), (1, 1)), fx.Float32)

            def block_soffset(k_block, stride):
                # Past the last K block the load points out of every descriptor and moves no data.
                return (k_block < KB).select(k_block * stride, fx.Int32(OOB_OFFSET))

            def issue_b(k_block, k_local):
                soffset = block_soffset(k_block, B_GROUP_K_BYTES)
                for g in range_constexpr(groups):
                    for j in range_constexpr(2):
                        b_ring[None, (k_local * groups + g) * 2 + j].store(
                            b_packet.load(voffset_bytes=b_voffset + j * 1024, soffset_bytes=b_group_offsets[g] + soffset, aux=aux)
                        )

            def issue_a(k_block, k_local):
                if const_expr(DIAG_NO_A_COPY):
                    return
                soffset = block_soffset(k_block, TILE_K)
                for c in range_constexpr(copies):
                    a_stage[None, k_local * copies + c].store(a_packet.load(voffset_bytes=a_offsets[c], soffset_bytes=soffset))
                soffset = block_soffset(k_block, a_rows_total * 4)
                value = rocdl.raw_ptr_buffer_load(T.f32, sa_rsrc, fx.Int32(sa_offset).ir_value(), fx.Int32(soffset).ir_value(), zero)
                sa_stage[None, k_local].store(Vec.from_elements([fx.Float32(value)], fx.Float32))

            def write_a(k_local):
                """The A rows and scale staged in slot k_local into LDS tile k_local."""
                if const_expr(DIAG_NO_A_COPY):
                    return
                for c in range_constexpr(copies):
                    lds_view(a_write[c] + k_local * A_TILE_DWORDS).store(a_stage[None, k_local * copies + c].load())
                sa_view(k_local * SMALL_M_ROWS + sa_row, 1).store(sa_stage[None, k_local].load())

            def read_a(k_local, s, j):
                """A words of 64-K half j of slice s."""
                if const_expr(DIAG_NO_A_READ):
                    return Vec.filled(4, 0x3C3C3C3C, fx.Int32).bitcast(fx.Int64)
                return Vec(lds_view(a_read[j] + (k_local * A_TILE_DWORDS + s * SLICE_ROWS * ROW_DWORDS)).load()).bitcast(fx.Int64)

            def read_sa(k_local, s):
                if const_expr(DIAG_NO_A_READ):
                    return fx.Float32(1.0)
                return Vec(sa_view(k_local * SMALL_M_ROWS + s * SLICE_ROWS + lane % 16, 1).load())[0]

            def retire(s, parity, group, element):
                """acc += partial * scale for one element of a finished chain."""
                target = accum[None, s * groups + group]
                target[element] = fx.fma(
                    Vec(partial[None, parity * groups + group].load())[element],
                    Vec(partial_scale[None, parity * groups + group].load())[0],
                    target[element],
                )

            def read_head(k_local):
                """Slice 0 of LDS tile k_local into the registers the K block that uses the tile starts from."""
                for j in range_constexpr(2):
                    head[None, j].store(lds_view(a_read[j] + k_local * A_TILE_DWORDS).load())
                head_sa[None, 0].store(sa_view(k_local * SMALL_M_ROWS + lane % 16, 1).load())

            def k_block_body(k_block, k_local):
                """K block k_block: its MFMAs and dequant on LDS tile k_local, and the memory traffic of the next two."""
                # B of the next K block goes first: no wait.
                issue_b(k_block + 1, 1 - k_local)
                sb = [scale_b(side, k_block) for side in range_constexpr(sides)]
                b_words = [
                    [Vec(b_ring[None, (k_local * groups + g) * 2 + j].load()).bitcast(fx.Int64) for j in range_constexpr(2)]
                    for g in range_constexpr(groups)
                ]
                if const_expr(REORDER):
                    a_words = [Vec(head[None, j].load()).bitcast(fx.Int64) for j in range_constexpr(2)]
                    sa = Vec(head_sa[None, 0].load())[0]
                else:
                    a_words = [read_a(k_local, 0, j) for j in range_constexpr(2)]
                    sa = read_sa(k_local, 0)
                for s in range_constexpr(S):
                    parity = (k_local * S + s) % 2
                    # Retired under this slice: the slice before (the previous K block's last for s == 0).
                    previous = s - 1 if s > 0 else S - 1
                    a_next, sa_next = None, None
                    if const_expr(s + 1 < S):
                        # Slice s + 1 is read before the MFMAs of slice s, which hide its LDS latency.
                        a_next = [read_a(k_local, s + 1, j) for j in range_constexpr(2)]
                        sa_next = read_sa(k_local, s + 1)
                    if const_expr(REORDER):
                        if const_expr(s == max(S - 2, 0)):
                            # A of k + 2 into the staging slot A of k left, and A of k + 1 into the other LDS tile,
                            # which no wave has read since the last barrier.
                            issue_a(k_block + 2, k_local)
                            write_a(1 - k_local)
                        if const_expr(s == S - 1):
                            # The K block's barrier, before its last slice's MFMAs: every wave has written tile
                            # 1 - k_local and has read all it needs of tile k_local. The next K block's first slice is
                            # read under those MFMAs.
                            rocdl.s_waitcnt(lgkmcnt=0)
                            barrier()
                            read_head(1 - k_local)
                            rocdl.sched_barrier(0)
                    elif const_expr(s + 1 == S):
                        # Under the last slice's MFMAs: A of k + 2 into the staging slot A of k left, and A of k + 1
                        # into the other LDS tile, which no wave has read since the last barrier.
                        issue_a(k_block + 2, k_local)
                        write_a(1 - k_local)
                    if const_expr(PRIO):
                        rocdl.s_setprio(3)
                    for step in range_constexpr(4):
                        j, h = divmod(step, 2)
                        for g in range_constexpr(groups):
                            accumulator = Vec.filled(4, 0.0, fx.Float32) if step == 0 else Vec(partial[None, parity * groups + g].load())
                            partial[None, parity * groups + g].store(
                                Vec(rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [b_words[g][j][h], a_words[j][h], accumulator, 0, 0, 0]))
                            )
                            # Keep MFMA -> FMA order: the retired partial has MFMAs of XDL latency cover.
                            rocdl.sched_barrier(0)
                            retired = step * groups + g
                            retire(previous, 1 - parity, retired // 4, retired % 4)
                            if const_expr(step == 0):
                                side = g * sides // groups
                                partial_scale[None, parity * groups + g].store(Vec.from_elements([sa * sb[side]], fx.Float32))
                            rocdl.sched_barrier(0)
                    if const_expr(PRIO):
                        rocdl.s_setprio(0)
                    a_words, sa = a_next, sa_next
                if const_expr(not REORDER):
                    # One barrier per K block: every wave has written tile 1 - k_local and is done with tile k_local,
                    # which the next block overwrites. The LDS reads must have returned by then: instruction selection
                    # may move the MFMAs that consume them past the barrier.
                    rocdl.s_waitcnt(lgkmcnt=0)
                    barrier()

            # The K loop's body is two K blocks (k_local 0, 1); an odd K / 128 runs its first block ahead of the
            # loop as k_local 1. Prologue in the K loop's VMEM order (A of block k + 1 between the B of blocks k and
            # k + 1): a wait in the loop then holds for its first iteration and its back edge alike, and never
            # covers a load issued after the one it waits for.
            first_local = KB % 2
            issue_a(fx.Int32(0), first_local)
            rocdl.sched_barrier(0)
            issue_b(fx.Int32(0), first_local)
            rocdl.sched_barrier(0)
            issue_a(fx.Int32(1), 1 - first_local)
            rocdl.sched_barrier(0)
            accum.fill(0)
            # The first slice retires these zeros as the "previous" one.
            for index in range_constexpr(2 * groups):
                partial[None, index].store(Vec.filled(4, 0.0, fx.Float32))
                partial_scale[None, index].store(Vec.filled(1, 0.0, fx.Float32))
            write_a(first_local)
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            if const_expr(REORDER):
                read_head(first_local)
            if const_expr(first_local):
                k_block_body(fx.Int32(0), 1)
            # An opaque trip count keeps the K loop a loop: with one iteration LLVM flattens it and the straight-line
            # code spills, and these launches have no scratch.
            k_loops = fx.Int32(
                llvm.inline_asm(T.i32, [fx.Int32(KB // 2).ir_value()], f"s_mov_b32 $0, $1 ; bm128 k loops, {tag}", "=s,s", has_side_effects=True)
            )
            for k_outer in range(0, k_loops):
                for k_local in range_constexpr(2):
                    k_block_body(fx.Int32(k_outer) * 2 + (k_local + first_local), k_local)
            # The last slice (of a K block run as k_local 1) has no later MFMA shadow.
            for retired in range_constexpr(4 * groups):
                retire(S - 1, (1 * S + S - 1) % 2, retired // 4, retired % 4)

            # From another copy of tid: indices equal to the K loop's would otherwise live across it.
            if const_expr(gateup):
                gateup_epilogue(S, groups, accum, opaque(tid, f"bm128 epilogue, {tag}"))
            else:
                down_epilogue(S, groups, accum, opaque(tid, f"bm128 epilogue, {tag}"))

        def gateup_epilogue(S, groups, accum, tid):
            """FP8 per (row, 128 columns) of SiLU(gate) * up, through LDS: every dwordx4 store writes 16 B of a row."""
            lane = tid % 64
            half = groups // 2
            waves = 16 // groups
            # values[s][sub]: the wave's 16-column subtile `sub` of slice s.
            values = [
                [
                    silu_mul(Vec(accum[None, s * groups + sub].load()), Vec(accum[None, s * groups + half + sub].load()))
                    for sub in range_constexpr(half)
                ]
                for s in range_constexpr(S)
            ]
            for s in range_constexpr(S):
                peak = fx.Float32(0.0)
                for sub in range_constexpr(half):
                    for value in values[s][sub]:
                        peak = fx.arith.maxnumf(peak, fx.math.absf(value))
                # Lanes l, l ^ 16, l ^ 32, l ^ 48 hold this wave's other columns of row l % 16.
                for shift in (16, 32):
                    other = rocdl.ds_bpermute(T.i32, fx.Int32((lane ^ shift) * 4).ir_value(), peak.bitcast(fx.Int32).ir_value())
                    peak = fx.arith.maxnumf(peak, fx.Int32(other).bitcast(fx.Float32))
                if lane < 16:
                    row_max_view((s * SLICE_ROWS + lane) * WAVES + wave, 1).store(Vec.from_elements([peak], fx.Float32))
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()

            def row_amax(row):
                maxima = [Vec(row_max_view(row * WAVES + part * 4, 4).load()) for part in range_constexpr(waves // 4)]
                peak = maxima[0][0]
                for index in range_constexpr(1, waves):
                    peak = fx.arith.maxnumf(peak, maxima[index // 4][index % 4])
                return peak

            for s in range_constexpr(S):
                row = s * SLICE_ROWS + lane % 16
                amax = row_amax(row)
                # |x| <= amax keeps x * 240 / amax within the FP8 range after rounding.
                inverse = (amax > 0.0).select(fx.Float32(rocdl.rcp(T.f32, amax.ir_value())) * FP8_MAX, fx.Float32(0.0))
                for sub in range_constexpr(half):
                    q = [values[s][sub][element] * inverse for element in range_constexpr(4)]
                    low = rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0), False)
                    word = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], low, True))
                    # The subtile is 16 B chunk wave * half + sub of the 128 B row; lane group g holds 4 g .. 4 g + 3.
                    lds_view(_lds_dwords(row, wave * half + sub) + lane // 16, 1).store(Vec.from_elements([word], fx.Int32))
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            out_rsrc = _rsrc_of(pOut, capacity * I)
            # As the A copies: 8 threads per row, 8 * waves rows per store.
            store_rows = 8 * waves
            for part in range_constexpr(-(-S * SLICE_ROWS // store_rows)):
                out_row = part * store_rows + tid // 8
                offset = (row_base + out_row) * I + n_tile * tile_n + tid % 8 * 16
                if const_expr(S * SLICE_ROWS % store_rows != 0):
                    offset = (out_row < S * SLICE_ROWS).select(offset, fx.Int32(OOB_OFFSET))
                rocdl.raw_ptr_buffer_store(
                    Vec(lds_view(_lds_dwords(out_row, tid % 8)).load()).ir_value(),
                    out_rsrc,
                    offset.ir_value(),
                    zero,
                    aux=ir.IntegerAttr.get(T.i32, 0),
                )
            scale_row = tid % SMALL_M_ROWS
            scale_offset = (n_tile * capacity + row_base + scale_row) * 4
            rocdl.raw_ptr_buffer_store(
                (row_amax(scale_row) * (1.0 / FP8_MAX)).ir_value(),
                _rsrc_of(ctx.pScaleOut, (I // 128) * capacity * 4),
                (tid < S * SLICE_ROWS).select(scale_offset, fx.Int32(OOB_OFFSET)).ir_value(),
                zero,
                aux=ir.IntegerAttr.get(T.i32, 0),
            )

        def down_epilogue(S, groups, accum, tid):
            """routing weight * row in BF16, through a per-wave LDS transpose per pair of weight groups: 4 rows x 64 B
            per store / atomic."""
            lane = tid % 64
            lane_rows = [s * SLICE_ROWS + lane % 16 for s in range_constexpr(S)]
            weight_rsrc = _rsrc_of(ctx.pSortedWeights, capacity * 4)
            weights = [
                fx.Float32(rocdl.raw_ptr_buffer_load(T.f32, weight_rsrc, ((row_base + row) * 4).ir_value(), zero, zero))
                for row in lane_rows
            ]
            token_offsets = []
            for row in lane_rows:
                token, valid = decode(load_i32(sorted_rsrc, (row_base + row) * 4))
                row_offset = token * (H * 2)
                if const_expr(single_store):
                    # Bit 0 marks the token's only local route: a plain store, no other route adds to it.
                    routes = load_i32(_rsrc_of(ctx.pRouteCounts, num_tokens * 4), valid.select(token * 4, fx.Int32(OOB_OFFSET)))
                    row_offset = row_offset | (routes == 1).select(fx.Int32(1), fx.Int32(0))
                token_offsets.append(valid.select(row_offset, fx.Int32(-1)))
            transpose = wave * (16 * TRANSPOSE_PITCH)
            write_base = transpose + lane % 16 * TRANSPOSE_PITCH + lane // 16 * 2
            read_base = transpose + lane // 16 * TRANSPOSE_PITCH + lane % 16
            column = n_tile * (tile_n * 2) + wave * (32 * groups) + lane % 16 * 4
            # LLVM does not count the asm stores: retire every load first so no later vmcnt wait covers them.
            rocdl.s_waitcnt(vmcnt=0)
            for s in range_constexpr(S):
                row_offsets = None
                for pair in range_constexpr(groups // 2):
                    for side in range_constexpr(2):
                        values = Vec(accum[None, s * groups + pair * 2 + side].load())
                        words = pack_bf16x2_rne([values[element] * weights[s] for element in range_constexpr(4)])
                        lds_view(write_base + side * 8, 2).store(Vec.from_elements(words, fx.Int32))
                    if const_expr(pair == 0):
                        # Store i covers rows 4 i .. 4 i + 3 of the slice (lane // 16), 64 B each.
                        row_offsets = [
                            fx.Int32(rocdl.ds_bpermute(T.i32, ((4 * i + lane // 16) * 4).ir_value(), token_offsets[s].ir_value()))
                            for i in range_constexpr(4)
                        ]
                    reads = [Vec(lds_view(read_base + 4 * i * TRANSPOSE_PITCH, 1).load())[0].ir_value() for i in range_constexpr(4)]
                    # One opaque copy of the 4 LDS reads: one wait, and LLVM cannot sink a read into a store branch.
                    copied = llvm.inline_asm(
                        ir.Type.parse("!llvm.struct<(" + ", ".join(["i32"] * 4) + ")>"),
                        reads,
                        "",
                        ",".join(["=v"] * 4 + [str(i) for i in range(4)]),
                        has_side_effects=True,
                    )
                    pair_column = column + pair * 64
                    for i in range_constexpr(4):
                        value = fx.Int32(llvm.extractvalue(T.i32, copied, [i])).ir_value()
                        row_offset = row_offsets[i]
                        if const_expr(single_store):
                            address = ((row_offset & -2) + pair_column).ir_value()
                            if (row_offset >= 0) & ((row_offset & 1) == 1):
                                llvm.inline_asm(None, [address, value, out_base], "global_store_dword $0, $1, $2", "v,v,s", has_side_effects=True)
                            if (row_offset >= 0) & ((row_offset & 1) == 0):
                                llvm.inline_asm(None, [address, value, out_base], "global_atomic_pk_add_bf16 $0, $1, $2", "v,v,s", has_side_effects=True)
                        else:
                            if row_offset >= 0:
                                llvm.inline_asm(
                                    None, [(row_offset + pair_column).ir_value(), value, out_base], "global_atomic_pk_add_bf16 $0, $1, $2",
                                    "v,v,s", has_side_effects=True,
                                )

        def dispatch(index, aux, floor):
            if const_expr(index == len(SLICE_COUNTS) - 1):
                run(SLICE_COUNTS[index], aux)
            elif const_expr(SLICE_COUNTS[index] < floor):
                dispatch(index + 1, aux, floor)
            else:
                if used_rows <= SLICE_COUNTS[index] * SLICE_ROWS:
                    run(SLICE_COUNTS[index], aux)
                else:
                    dispatch(index + 1, aux, floor)

        if const_expr(TAIL_AUX is None or (TAIL_AUX == B_AUX and TAIL_MIN_SLICES == 1)):
            dispatch(0, B_AUX, 1)
        else:
            if shared:
                dispatch(0, TAIL_AUX, TAIL_MIN_SLICES)
            else:
                dispatch(0, B_AUX, 1)

    return ASTRewriter.transform(emit)

# SPDX-License-Identifier: MIT
"""Fixed Qwen4 prefill numerical schedules for the gfx942 / 80-CU baseline.

The original BF16 reference uses 1024-row GEMM groups. These shape-only
schedules preserve its split-K order and BF16 rounding boundaries without
loading or calling the reference implementation during inference.
"""
from functools import cache

# Last row, reference N/M tiles, K block and MFMA width. The K partition and
# token-tile rotation determine rounding at BF16 midpoints, so tuning the
# physical CTA shape must not change this schedule.
_SCHEDULES = (
    (16, 32, 16, 128, 16),
    (32, 32, 32, 256, 16),
    (64, 64, 32, 256, 16),
    (80, 64, 32, 128, 16),
    (96, 64, 48, 128, 16),
    (128, 128, 64, 128, 16),
    (160, 128, 80, 128, 16),
    (192, 64, 96, 128, 16),
    (320, 128, 64, 128, 16),
    (384, 128, 128, 64, 16),
    (448, 128, 96, 64, 16),
    (512, 128, 128, 64, 32),
    (576, 128, 96, 64, 16),
    (640, 128, 80, 128, 16),
    (768, 128, 128, 64, 32),
    (896, 128, 96, 64, 16),
    (1024, 128, 80, 128, 16),
)


@cache
def plan(rows):
    if not 1 <= rows <= 1024:
        raise ValueError("Qwen4 reduction groups contain 1..1024 rows")
    for limit, nt, mt, depth, atom in _SCHEDULES:
        if rows <= limit:
            splits = max(1, 80 // (((rows + mt - 1) // mt) * (256 // nt)))
            return mt, depth, atom, splits
    raise AssertionError("unreachable row schedule")


def specialization_key(rows):
    """Share all full-group code; distinguish the tail's numerical schedule."""
    if 65 <= rows <= 128:
        return 128
    return 1024 + rows % 1024 if rows >= 1024 else rows


def workspace_elements(rows):
    if 65 <= rows <= 128:
        padded = 80 if rows <= 80 else 96 if rows <= 96 else 128
        return padded * plan(padded)[3] * 256
    full, tail = divmod(rows, 1024)
    return (full * 1024 * 3 + (tail * plan(tail)[3] if tail else 0)) * 256


def kernel_launches(rows):
    return 2 * (int(rows >= 1024) + int(rows % 1024 != 0))


def tile_config(rows):
    chunk_rows = min(max(rows, 1), 1024)
    mt, depth, atom, _ = plan(chunk_rows)
    bm = 64 if mt % 64 == 0 else 32 if mt % 32 == 0 else 16
    if atom == 32 or chunk_rows >= 129:
        bm = 64
    if chunk_rows >= 129 and mt == 80:
        bm = 80
    return bm, 4, 2 if chunk_rows >= 129 else 4, depth


def up_config(rows):
    """Fixed choices from original-protocol measurements on gfx942/80CU."""
    if rows <= 128:
        return 32, 32
    if rows <= 256:
        return 64, 32
    splits = 32 if rows <= 512 else 16 if rows <= 1024 else 8 if rows <= 2048 else 4
    return 256, splits

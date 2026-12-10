# SPDX-License-Identifier: MIT
"""Supported GR read dimensions; no tensors or mutable per-model state."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GRReadShape:
    c: int
    h: int
    r: int

    @property
    def k(self):
        return self.c * self.h

    @property
    def packed_elements(self):
        return self.k * self.r


QWEN38 = GRReadShape(4, 2560, 320)
QWEN4 = GRReadShape(4, 2048, 256)
SUPPORTED_SHAPES = (QWEN38, QWEN4)


def decode_split_k(rows, shape=QWEN38):
    """Internal compact FP32 workspace split count; weight layout is unchanged."""
    return 8 if shape == QWEN4 and 1 <= rows <= 8 else 4


def shape_from_width(width):
    for shape in SUPPORTED_SHAPES:
        if width == shape.k:
            return shape
    raise ValueError('GR read input width must be 10240 (Qwen3.8) or 8192 (Qwen4)')


def shape_from_weights(down_shape, up_shape, *, packed=False):
    for shape in SUPPORTED_SHAPES:
        expected_down = (shape.packed_elements,) if packed else (shape.r, shape.k)
        expected_up = (shape.packed_elements,) if packed else (shape.k, shape.r)
        if tuple(down_shape) == expected_down and tuple(up_shape) == expected_up:
            return shape
    if packed:
        raise ValueError('expected matching flat packed GR read weights of length 3276800 or 2097152')
    raise ValueError('expected W_down[320,10240] / W_up[10240,320] or W_down[256,8192] / W_up[8192,256]')

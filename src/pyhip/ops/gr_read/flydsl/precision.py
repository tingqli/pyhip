# SPDX-License-Identifier: MIT
"""Direct FP64 -> BF16 RNE, avoiding the intermediate FP32 rounding boundary."""

import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.jit
def bf16_rne_f64(value: fx.Float64):
    bits = value.bitcast(fx.Uint64)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    sign = ((bits >> 48) & 0x8000).to(fx.Uint16)
    result = fx.Uint16(0)
    if magnitude >= 0x7FF0000000000000:
        # Preserve infinities and quiet NaNs (including inactive graph rows).
        result = (magnitude > 0x7FF0000000000000).select(fx.Uint16(0x7FC0), fx.Uint16(0x7F80))
    elif magnitude < 0x3810000000000000:  # BF16 minimum normal, 2**-126.
        scaled = magnitude.bitcast(fx.Float64) * 1.0889035741470031e40  # 2**133
        integer = scaled.to(fx.Uint32)
        fraction = scaled - integer.to(fx.Float64)
        increment = (fraction > 0.5) | ((fraction == 0.5) & ((integer & 1) != 0))
        result = (integer + increment.to(fx.Uint32)).to(fx.Uint16)
    else:
        # Discard 45 fraction bits with ties-to-even, then adjust exponent bias.
        rounded = (magnitude + 0xFFFFFFFFFFF + ((magnitude >> 45) & 1)) >> 45
        encoded = rounded - 0x1C000
        encoded = (encoded > 0x7F80).select(fx.Uint64(0x7F80), encoded)
        result = encoded.to(fx.Uint16)
    return (result | sign).bitcast(fx.BFloat16)


@flyc.jit
def _silu_quarter_bf16_wide(value: fx.BFloat16):
    """SiLU after the BF16 Down boundary, rounded once from FP64 to BF16.

    The hardware FP32 approximate reciprocal crosses the BF16 midpoint for
    value=23.75. FP64 also retains the small negative SiLU tail near underflow.
    """
    z = value.to(fx.Float64) * 0.25
    return bf16_rne_f64(z / (1.0 + fx.exp(-z)))


@flyc.jit
def silu_quarter_bf16(value: fx.BFloat16):
    """BF16-boundary SiLU, checked against FP64 for all 65,536 input encodings.

    FP32 exp/div fixes the approximate-reciprocal midpoint at D=23.75.
    Scalar FP64 handles tiny inputs and the negative underflow tail, where an
    FP32 exponent or intermediate may overflow/flush before BF16 rounding.
    """
    v = value.to(fx.Float32)
    result = fx.BFloat16(0.)
    if (fx.absf(v) > 0.) & ((fx.absf(v) < 1e-30) | (v < -320.)):
        result = _silu_quarter_bf16_wide(value)
    else:
        z = v * .25
        result = (z / (1. + fx.exp(-z))).to(fx.BFloat16)
    return result

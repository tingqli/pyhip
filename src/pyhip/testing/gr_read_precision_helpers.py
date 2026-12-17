# SPDX-License-Identifier: MIT
"""Legacy LDS conversion regression helpers; no production matrix kernels."""
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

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

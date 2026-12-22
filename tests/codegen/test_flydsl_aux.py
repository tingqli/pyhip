"""Exercise the raw-buffer aux binding without compiling or launching a kernel."""

import pytest

pytest.importorskip("flydsl")

from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl

from pyhip.codegen.flydsl.helpers import rocdl_aux


@pytest.mark.parametrize("policy,bits", [(0, 0), (2, 2), ("sc0 nt", 3)])
def test_raw_buffer_aux_binding_and_policy_bits(policy, bits):
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.load_all_available_dialects()
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            i32 = ir.IntegerType.get_signless(32)
            zero = arith.ConstantOp(i32, ir.IntegerAttr.get(i32, 0)).result
            resource = llvm.UndefOp(ir.Type.parse("!llvm.ptr<8>")).result
            aux = rocdl_aux(policy)
            # Both historical operand and current attribute APIs carry the
            # same policy bits; the actual operation bindings must accept it.
            value = aux if isinstance(aux, ir.Attribute) else aux.owner.attributes["value"]
            assert ir.IntegerAttr(value).value == bits
            loaded = rocdl.RawPtrBufferLoadOp(i32, resource, zero, zero, aux=aux)
            stored = rocdl.RawPtrBufferStoreOp(loaded.result, resource, zero, zero, aux=aux)
            assert loaded.operation.name == "rocdl.raw.ptr.buffer.load"
            assert stored.operation.name == "rocdl.raw.ptr.buffer.store"

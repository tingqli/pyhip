# SPDX-License-Identifier: MIT
"""Original-standard regressions and independent FP64 prefill diagnostics."""
import json
import math
import os
from pathlib import Path

import pytest
import torch

from pyhip.testing.gr_read import (
    DOWN_TOLERANCE, OUTPUT_TOLERANCE, reference_prefill, reference_fp64_prefill, round_fp64_to_bf16,
)


def midpoint_cases():
    # Every positive finite BF16 interval, including subnormals, plus its negative.
    codes = torch.arange(0x7F7F, dtype=torch.int16)
    low = codes.view(torch.bfloat16).double()
    high = (codes + 1).view(torch.bfloat16).double()
    midpoint = (low + high) * 0.5
    below = torch.nextafter(midpoint, torch.full_like(midpoint, -math.inf))
    above = torch.nextafter(midpoint, torch.full_like(midpoint, math.inf))
    even = torch.where((codes & 1) == 0, low, high)
    values = torch.cat((below, midpoint, above))
    expected = torch.cat((low, even, high)).bfloat16()
    return torch.cat((values, -values)), torch.cat((expected, -expected))


def test_fp64_oracle_direct_rounding():
    values, expected = midpoint_cases()
    actual = round_fp64_to_bf16(values)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    # This is the double-rounding defect that an ordinary cast would miss.
    assert not torch.equal(values.bfloat16(), expected)


@pytest.fixture
def gpu():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip('ROCm GPU required')
    with torch.inference_mode():
        yield torch.device('cuda', torch.cuda.current_device())


def test_fp64_kernel_direct_rounding(gpu):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from pyhip.ops.gr_read.flydsl.precision import bf16_rne_f64

    @flyc.kernel
    def convert(X: fx.Tensor, Y: fx.Tensor, count: fx.Int64):
        i = fx.Int64(fx.block_idx.x) * 256 + fx.thread_idx.x
        if i < count:
            fx.memref_store(bf16_rne_f64(fx.memref_load(X, i)), Y, i)

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, count: fx.Int64, stream: fx.Stream):
        convert(X, Y, count).launch(grid=((count + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream)

    values, expected = midpoint_cases()
    special = torch.tensor([0., -0., math.inf, -math.inf, math.nan,
                            math.ldexp(1., 128), -math.ldexp(1., 128)], dtype=torch.float64)
    x = torch.cat((values, special)).to(gpu)
    y = torch.empty(x.shape, dtype=torch.bfloat16, device=gpu)
    launch(x, y, len(x), torch.cuda.current_stream(gpu))
    assert torch.equal(y[:len(expected)].cpu().view(torch.int16), expected.view(torch.int16))
    torch.testing.assert_close(y[len(expected):].cpu(), special.bfloat16(), rtol=0, atol=0, equal_nan=True)
    assert int(y[len(expected)+1].view(torch.int16)) == -32768  # negative zero


def test_silu_all_bf16_inputs(gpu):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from pyhip.ops.gr_read.flydsl.precision import silu_quarter_bf16

    @flyc.kernel
    def activate(X: fx.Tensor, Y: fx.Tensor):
        i = fx.block_idx.x * 256 + fx.thread_idx.x
        fx.memref_store(silu_quarter_bf16(fx.memref_load(X, i)), Y, i)

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
        activate(X, Y).launch(grid=(256, 1, 1), block=(256, 1, 1), stream=stream)

    x = torch.arange(-32768, 32768, dtype=torch.int32, device=gpu).to(torch.int16).view(torch.bfloat16)
    y = torch.empty_like(x)
    launch(x, y, torch.cuda.current_stream(gpu))
    expected = round_fp64_to_bf16(torch.nn.functional.silu(x.double() * 0.25))
    torch.testing.assert_close(y, expected, rtol=0, atol=0, equal_nan=True)
    assert y[x == 23.75].item() == 5.90625  # old approximate reciprocal gave 5.9375


def test_high_half_lds_all_bf16_encodings(gpu):
    """Every BF16 encoding stays exact as converted low words seed later reads."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr
    from pyhip.testing.gr_read_precision_helpers import _load_lds_bf16_as_f32, _wait_lds

    @fx.struct
    class Shared:
        data: fx.Array[fx.BFloat16, 2048, 16]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def convert(X: fx.Tensor, Bits: fx.Tensor, Double: fx.Tensor):
        tid = fx.thread_idx.x
        begin = fx.block_idx.x * 2048 + tid * 32
        shared = fx.SharedAllocator().allocate(Shared).peek()
        elements = shared.data.view(fx.make_layout(2048, 1))
        base = fx.Int32(fx.ptrtoint(shared.data.ptr)) + tid * 64
        low_words = [fx.Int32(0) for _ in range_constexpr(32)]
        for phase, state in range(fx.Index(0), fx.Index(4), fx.Index(1), init=low_words):
            for j in range_constexpr(32):
                source = (begin + j + fx.Int32(phase) * 17321) & 65535
                fx.memref_store(fx.memref_load(X, source), elements, tid * 32 + j)
            _wait_lds()
            next_low_words = []
            for half in range_constexpr(2):
                values = _load_lds_bf16_as_f32(
                    base + half * 4, base + half * 4 + 2,
                    [fx.Int32(state[half * 16 + i]) for i in range_constexpr(16)])
                for j in range_constexpr(8):
                    for k in range_constexpr(2):
                        value = values[j * 2 + k]
                        converted = value.to(fx.Float64)
                        offset = begin + j * 4 + half * 2 + k
                        fx.memref_store(value.bitcast(fx.Int32), Bits, (phase, offset))
                        fx.memref_store(converted, Double, (phase, offset))
                        next_low_words.append(converted.bitcast(fx.Uint64).to(fx.Int32))
            result = yield next_low_words

    @flyc.jit
    def launch(X: fx.Tensor, Bits: fx.Tensor, Double: fx.Tensor, stream: fx.Stream):
        convert(X, Bits, Double).launch(grid=(32, 1, 1), block=(64, 1, 1), stream=stream)

    raw = torch.arange(-32768, 32768, dtype=torch.int32, device=gpu).to(torch.int16)
    x = raw.view(torch.bfloat16)
    bits = torch.empty((4, x.numel()), dtype=torch.int32, device=gpu)
    output = torch.empty((4, x.numel()), dtype=torch.float64, device=gpu)
    launch(x, bits, output, torch.cuda.current_stream(gpu))
    for phase in range(4):
        shifted = raw.roll(-phase * 17321)
        assert torch.equal(bits[phase], shifted.int() << 16)
        expected = shifted.view(torch.bfloat16).double()
        finite = torch.isfinite(expected)
        # Integer views also distinguish positive and negative zero.
        assert torch.equal(output[phase, finite].view(torch.int64), expected[finite].view(torch.int64))
        torch.testing.assert_close(output[phase], expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('rows', (1, 65, 1024))
@pytest.mark.parametrize('k_base', (0, 8096))
@pytest.mark.fp64_prefill_diagnostic
def test_qwen4_down_midpoint_cancellation(gpu, rows, k_base):
    from pyhip.ops.gr_read import prepare_weights
    from pyhip.ops.gr_read.flydsl import GRReadPrefill
    x = torch.zeros((rows, 8192), dtype=torch.bfloat16, device=gpu)
    wd = torch.zeros((256, 8192), dtype=torch.bfloat16, device=gpu)
    wu = torch.zeros((8192, 256), dtype=torch.bfloat16, device=gpu)
    # Exercise both the first three K32 tiles and the final three, including
    # the prefetched pipeline's peeled epilogue and a sub-FP32-ulp term.
    x[:, k_base], x[:, k_base + 32], x[:, k_base + 64] = 1., 0.0625, math.ldexp(1., -24)
    wd[:2, k_base], wd[:2, k_base + 32] = -18.5, -1.
    wd[0, k_base + 64], wd[1, k_base + 64] = -1., 1.
    reader = GRReadPrefill(rows, *prepare_weights(wd, wu))
    reader.run_down(x)
    expected, _ = reference_fp64_prefill(x, wd, wu)
    torch.testing.assert_close(reader.partial, expected, rtol=0, atol=0)
    assert expected[0, 0] != expected[0, 1], 'the sub-FP32-ulp term selects opposite BF16 neighbors'


@pytest.mark.parametrize('rows', (65, 80, 81, 128))
@pytest.mark.fp64_prefill_diagnostic
def test_qwen4_small_down_split_boundaries(gpu, rows):
    """Tiny terms within a K4 and across every K1024/K2048 split must survive."""
    from pyhip.ops.gr_read import prepare_weights
    from pyhip.ops.gr_read.flydsl import GRReadPrefill
    triples = [(0, 1, 2), (8096, 8128, 8160)]
    triples += [(k - 32, k, k + 32) for k in range(1024, 8192, 1024)]
    # Keep probes in separate rows so each dot has exactly these three terms.
    x = torch.zeros((rows, 8192), dtype=torch.bfloat16, device=gpu)
    wd = torch.zeros((256, 8192), dtype=torch.bfloat16, device=gpu)
    wu = torch.zeros((8192, 256), dtype=torch.bfloat16, device=gpu)
    for i, (a, b, c) in enumerate(triples):
        x[i, a], x[i, b], x[i, c] = 1., .0625, math.ldexp(1., -24)
        wd[i * 2:i * 2 + 2, a], wd[i * 2:i * 2 + 2, b] = -18.5, -1.
        wd[i * 2, c], wd[i * 2 + 1, c] = -1., 1.
    reader = GRReadPrefill(rows, *prepare_weights(wd, wu))
    reader.run_down(x)
    expected, _ = reference_fp64_prefill(x, wd, wu)
    torch.testing.assert_close(reader.partial, expected, rtol=0, atol=0)
    for i in range(len(triples)):
        assert expected[i, i * 2] != expected[i, i * 2 + 1]


@pytest.mark.parametrize('rows,prefix,row,col,field', (
    (128, 'layers.27.attn_hyper_connection', 5, 46, 'p'),
    (128, 'layers.31.mlp_hyper_connection', 70, 61, 'p'),
    (16384, 'layers.0.mlp_hyper_connection', 4786, 9, 'y'),
))
def test_checkpoint_rounding_regressions(gpu, rows, prefix, row, col, field):
    from safetensors import safe_open
    from pyhip.ops.gr_read import gr_read, prepare_weights
    from pyhip.ops.gr_read.flydsl import GRReadPrefill
    model = Path(os.environ.get('PYHIP_GR_READ_MODELS', '/models')) / 'Qwen4-35B-A3B'
    if not (model / 'model.safetensors.index.json').exists():
        pytest.skip(f'checkpoint not available: {model}')
    index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    key = 'model.language_model.' + prefix + '.input_mix_weight_down.weight'
    keys = sorted(k for k in index if k.startswith('model.language_model.') and k.endswith('input_mix_weight_down.weight'))
    generator = torch.Generator(device=gpu).manual_seed(7300 + rows)
    for _ in range(keys.index(key) + 1):
        x = torch.randn((rows, 8192), dtype=torch.bfloat16, device=gpu, generator=generator)
    offset = row // 1024 * 1024
    x = x[offset:offset+1024].clone()
    raw = []
    for name in (key, key.replace('_down.', '_up.')):
        with safe_open(model / index[name], framework='pt', device='cpu') as f:
            raw.append(f.get_tensor(name).to(gpu))
    wd, wu = raw
    pd, pu = prepare_weights(wd, wu)
    reader = GRReadPrefill(len(x), pd, pu)
    actual = reader(x)
    p_ref, y_ref = reference_prefill(x, wd, wu)
    torch.testing.assert_close(reader.partial, p_ref, **DOWN_TOLERANCE)
    torch.testing.assert_close(actual, y_ref, **OUTPUT_TOLERANCE)
    torch.testing.assert_close(gr_read(x, pd, pu), actual, rtol=0, atol=0)
    # The original failing coordinate also gets an explicit assertion.
    got, expected = (reader.partial, p_ref) if field == 'p' else (actual, y_ref)
    torch.testing.assert_close(got[row-offset, col], expected[row-offset, col], **(DOWN_TOLERANCE if field == 'p' else OUTPUT_TOLERANCE))


@pytest.mark.parametrize('rows', (65, 129))
def test_qwen4_full_correction_queue_replay(gpu, rows):
    """Fill every queue slot, then replay zero input without clearing scratch."""
    from pyhip.ops.gr_read import prepare_weights
    from pyhip.ops.gr_read.flydsl import GRReadPrefill
    from pyhip.testing.gr_read import capture_decode, guarded
    x = torch.zeros((rows, 8192), dtype=torch.bfloat16, device=gpu)
    x[:, 0], x[:, 32] = 1., .0625
    original = x.clone()
    wd = torch.zeros((256, 8192), dtype=x.dtype, device=gpu)
    wd[:, 0], wd[:, 32] = -18.5, -1.
    wu = torch.zeros((8192, 256), dtype=x.dtype, device=gpu)
    reader = GRReadPrefill(rows, *prepare_weights(wd, wu))
    queue, storage = guarded(reader.correction_workspace.shape, torch.int32, gpu)
    reader.correction_workspace = queue
    graph = capture_decode([lambda: reader(x)])
    for nonzero in (True, False, True):
        x.copy_(original if nonzero else torch.zeros_like(original))
        queue.fill_(97)
        reader.partial.fill_(float('nan'))
        graph.replay()
        p, y = reference_fp64_prefill(x, wd, wu)
        torch.testing.assert_close(reader.partial, p, rtol=0, atol=0)
        torch.testing.assert_close(reader.output, y, **OUTPUT_TOLERANCE)
        counts = queue.reshape(-1, 130)[:, 0]
        assert torch.all((counts >= 0) & (counts <= 64))
        assert counts.max().item() == (64 if nonzero else 0)
        assert torch.all(storage[:16] == 97) and torch.all(storage[-16:] == 97)


@pytest.mark.parametrize('case', ('small_operand', 'bf16_subnormal', 'fp32_overflow_cancel'))
@pytest.mark.fp64_prefill_diagnostic
def test_qwen4_rounding_repair_extreme_exponents(gpu, case):
    """Exponent guards must cover lost subnormals and intermediate FP32 overflow."""
    from pyhip.ops.gr_read import prepare_weights
    from pyhip.ops.gr_read.flydsl import GRReadPrefill
    x = torch.zeros((65, 8192), dtype=torch.bfloat16, device=gpu)
    wd = torch.zeros((256, 8192), dtype=x.dtype, device=gpu)
    wu = torch.zeros((8192, 256), dtype=x.dtype, device=gpu)
    if case == 'small_operand':
        x[:, 7], wd[0, 7] = math.ldexp(1., -100), math.ldexp(1., 100)
    elif case == 'bf16_subnormal':
        x[:, 7], wd[0, 7] = math.ldexp(1., -133), math.ldexp(1., 127)
    else:
        x[:, :2] = math.ldexp(1., 100)
        wd[0, 0], wd[0, 1] = math.ldexp(1., 100), -math.ldexp(1., 100)
    reader = GRReadPrefill(65, *prepare_weights(wd, wu))
    reader(x)
    expected_p, expected_y = reference_fp64_prefill(x, wd, wu)
    torch.testing.assert_close(reader.partial, expected_p, rtol=0, atol=0)
    torch.testing.assert_close(reader.output, expected_y, **OUTPUT_TOLERANCE)


@pytest.mark.parametrize('rows', (65, 129))
def test_qwen4_correction_absolute_dot_bound(gpu, rows):
    """Queue magnitudes must bound the independent raw-weight absolute dot."""
    from pyhip.ops.gr_read import prepare_weights
    from pyhip.ops.gr_read.flydsl import GRReadPrefill
    from pyhip.testing.gr_read import make_decode_inputs
    x, wd, wu = make_decode_inputs(rows, 6167, 'qwen4')
    reader = GRReadPrefill(rows, *prepare_weights(wd, wu))
    reader.run_down(x)
    queue = reader.correction_workspace.reshape(-1, 130)
    counts = queue[:, 0]
    live = torch.arange(64, device=gpu)[None, :] < counts[:, None]
    assert live.any()
    encoded = queue[:, 2::2] & 255
    buckets = torch.arange(len(queue), device=gpu)[:, None]
    rr = (buckets // 64) * 16 + encoded // 16
    cc = (buckets // 4 % 16) * 16 + encoded % 16
    rr, cc = rr.expand_as(encoded)[live], cc.expand_as(encoded)[live]
    assert torch.all((rr >= 0) & (rr < rows) & (cc >= 0) & (cc < 256))
    assert torch.unique(rr * 256 + cc).numel() == int(live.sum())
    recorded = queue[:, 3::2].contiguous().view(torch.float32)[live].double()
    expected = (x.double().abs() @ wd.double().abs().T)[rr, cc]
    waves = reader.down_config[1]
    n = 8192 // waves + waves + 2
    gamma = n * 2.**-24 / (1 - n * 2.**-24)
    torch.testing.assert_close(recorded, expected, rtol=gamma, atol=0)

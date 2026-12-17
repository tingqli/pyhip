# SPDX-License-Identifier: MIT
"""Qwen4 correctness and Qwen3.8/Qwen4 coexistence, without performance sampling."""

import argparse
import json
import os
from pathlib import Path

import pytest
import torch

from pyhip.ops.gr_read import gr_read, prepare_weights
from pyhip.ops.gr_read.flydsl import GRReadDecode, GRReadPrefill, host
from pyhip.ops.gr_read.flydsl.common import preshuffle_weight
from pyhip.ops.gr_read.flydsl.shapes import QWEN38, QWEN4, decode_split_k, shape_from_weights
from pyhip.testing.gr_read import (
    assert_decode_close, capture_decode, check_batch, check_decode_stages,
    decode_reference, guarded, make_decode_inputs, reference_prefill, DOWN_TOLERANCE,
)


@pytest.fixture
def gpu():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip('ROCm GPU required')
    with torch.inference_mode():
        yield torch.device('cuda', torch.cuda.current_device())


@pytest.mark.parametrize('shape', (QWEN38, QWEN4))
def test_packed_layout_bijection(shape):
    """Independent row labels detect the inner H32 and four-branch permutation."""
    c, h, r, k = shape.c, shape.h, shape.r, shape.k
    labels = torch.arange(k, dtype=torch.int32).view(k, 1).expand(k, r)
    interleaved = labels.reshape(c, h // 64, 2, 4, 2, 4, r).permute(1, 0, 2, 4, 3, 5, 6).contiguous().reshape(k, r)
    packed = preshuffle_weight(interleaved)
    restored = packed.reshape(k // 16, r // 32, 4, 16, 8).permute(0, 3, 1, 2, 4).reshape(k, r)
    a = torch.arange(k, dtype=torch.int32)
    local = a % 64
    expected = (a // 64 % c) * h + a // (c * 64) * 64
    expected += local // 32 * 32 + local // 4 % 4 * 8 + local // 16 % 2 * 4 + local % 4
    assert torch.equal(restored[:, 0], expected)
    assert torch.equal(torch.sort(expected).values, a)
    assert torch.equal(restored, interleaved)
    assert shape_from_weights((r, k), (k, r)) == shape
    assert shape_from_weights((k * r,), (k * r,), packed=True) == shape


def test_reject_mixed_weight_shapes():
    with pytest.raises(ValueError):
        prepare_weights(torch.empty(256, 8192, dtype=torch.bfloat16),
                        torch.empty(10240, 320, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        shape_from_weights((QWEN38.packed_elements,), (QWEN4.packed_elements,), packed=True)


@pytest.mark.parametrize('rows', range(1, 65))
def test_qwen4_decode_rows(gpu, rows):
    x, wd, wu = make_decode_inputs(rows, 4100 + rows, QWEN4)
    pd, pu = prepare_weights(wd, wu)
    output, storage = guarded((rows, QWEN4.h), torch.bfloat16, gpu)
    before = x.clone()
    assert gr_read(x, pd, pu, output=output) is output
    assert_decode_close(output, decode_reference(x, wd, wu), f'Qwen4 T{rows}')
    assert torch.equal(x, before)
    assert torch.all(storage[:16] == 97) and torch.all(storage[-16:] == 97)


@pytest.mark.parametrize('rows', (
    65, 127, 128, 129, 160, 161, 255, 256, 257, 511, 512, 513,
    576, 577, 640, 641, 896, 897, 1024, 1153, 2049, 4097, 65537,
))
def test_qwen4_prefill_rows(gpu, rows):
    check_batch(rows, argparse.Namespace(seed=131, shape='qwen4', scope='all'))


@pytest.mark.parametrize('rows', (1, 15, 17, 65, 81, 128, 1025))
@pytest.mark.parametrize('offset', (0, 8))
def test_qwen4_vector_load_coordinates(gpu, rows, offset):
    """Sparse logical weights probe every K4/K8 lane group and non-base pointers."""
    generator = torch.Generator(device=gpu).manual_seed(4261)
    x = torch.randn((rows, 8192), dtype=torch.bfloat16, device=gpu, generator=generator)
    columns = torch.arange(256, device=gpu)
    indices = columns * 31 % 8192
    indices[:32] = torch.arange(32, device=gpu)
    indices[-8:] = torch.arange(8184, 8192, device=gpu)
    signs = torch.where(columns % 2 == 0, 1., -1.).to(torch.bfloat16)
    wd = torch.zeros((256, 8192), dtype=torch.bfloat16, device=gpu)
    wd[columns, indices] = signs
    wu = torch.zeros((8192, 256), dtype=torch.bfloat16, device=gpu)
    pd, pu = prepare_weights(wd, wu)

    def placed(tensor):
        storage = torch.full((tensor.numel() + 32,), 97, dtype=tensor.dtype, device=gpu)
        view = storage[offset:offset+tensor.numel()].view(tensor.shape)
        view.copy_(tensor)
        return view, storage

    x, sx = placed(x)
    pd, sw = placed(pd)
    partial, sp = placed(torch.empty((rows, 256), dtype=x.dtype, device=gpu))
    before_x, before_w = x.clone(), pd.clone()
    reader = GRReadPrefill(rows, pd, pu, partial=partial)
    expected, _ = reference_prefill(x, wd, wu)
    actual = reader.run_down(x)
    torch.testing.assert_close(actual, expected, **DOWN_TOLERANCE)
    assert torch.equal(x, before_x) and torch.equal(pd, before_w)
    for tensor, storage in ((x, sx), (pd, sw), (partial, sp)):
        assert torch.all(storage[:offset] == 97)
        assert torch.all(storage[offset+tensor.numel():] == 97)


@pytest.mark.parametrize('rows', (1, 2, 8, 9, 16, 17, 19, 32, 33, 48, 63, 64))
def test_qwen4_decode_partials(gpu, rows):
    _, wd, wu = make_decode_inputs(rows, 4401, QWEN4)
    assert check_decode_stages(rows, wd, wu, *prepare_weights(wd, wu), seed=77)['passed']


@pytest.mark.parametrize('rows', (24, 65, 513, 1023, 1024, 1025))
def test_shape_cache_and_graph_isolation(gpu, rows, monkeypatch):
    monkeypatch.setattr(host, '_compiled_calls', {})
    cases = []
    graphs = []
    for shape in (QWEN38, QWEN4):
        x, wd, wu = make_decode_inputs(rows, 4700, shape)
        pd, pu = prepare_weights(wd, wu)
        y, storage = guarded((rows, shape.h), torch.bfloat16, gpu)
        original = (x.clone(), pd.clone(), pu.clone())
        gr_read(x, pd, pu, output=y)
        cases.append((shape, x, wd, wu, pd, pu, y, storage, original))
    assert len(host._compiled_calls) == 2
    for shape, x, wd, wu, pd, pu, y, storage, original in cases:
        graphs.append(capture_decode([lambda x=x, pd=pd, pu=pu, y=y: gr_read(x, pd, pu, output=y)]))
    for live in (rows, 17, 0, rows):
        for (shape, x, wd, wu, pd, pu, y, storage, original), graph in zip(cases, graphs):
            x.copy_(original[0]).mul_(0.9)
            x[live:].fill_(float('nan'))
            y.fill_(float('nan'))
            graph.replay()
            expected = (decode_reference(x[:live], wd, wu) if rows <= 64
                        else reference_prefill(x[:live], wd, wu)[1].double())
            assert_decode_close(y[:live], expected, 'shape-isolated graph valid prefix')
            assert torch.equal(pd, original[1]) and torch.equal(pu, original[2])
            assert torch.all(storage[:16] == 97) and torch.all(storage[-16:] == 97)
    assert len(host._compiled_calls) == 2
    # A new weight pair of the same shape must use its own data with shared code.
    x, wd, wu = make_decode_inputs(rows, 4799, QWEN4)
    pd, pu = prepare_weights(wd, wu)
    first = gr_read(x, pd, pu)
    saved = first.clone()
    second = gr_read(x.mul_(0.75), pd, pu)
    assert torch.equal(first, saved) and first.data_ptr() != second.data_ptr()
    assert_decode_close(second, decode_reference(x, wd, wu), 'new weights and changed X')
    assert len(host._compiled_calls) == 2


def test_qwen4_api_empty_and_mismatches(gpu):
    x, wd, wu = make_decode_inputs(2, 4800, QWEN4)
    pd, pu = prepare_weights(wd, wu)
    y = torch.empty((0, QWEN4.h), dtype=x.dtype, device=gpu)
    assert gr_read(x[:0], pd, pu, output=y) is y
    assert gr_read(x[:0], pd, pu).shape == y.shape
    assert GRReadPrefill(0, pd, pu)(x[:0]).shape == y.shape
    with pytest.raises(ValueError):
        gr_read(x, pd, torch.empty(QWEN38.packed_elements, dtype=x.dtype, device=gpu))
    with pytest.raises(ValueError):
        gr_read(x, pd, pu, output=torch.empty((2, QWEN38.h), dtype=x.dtype, device=gpu))
    with pytest.raises(ValueError, match='overlap'):
        gr_read(x, pd, pu, output=x.view(-1)[:2 * QWEN4.h].view(2, QWEN4.h))
    with pytest.raises(ValueError):
        gr_read(x.float(), pd, pu)


def test_unwarmed_shape_cannot_capture(gpu, monkeypatch):
    monkeypatch.setattr(host, '_compiled_calls', {})
    x38, wd38, wu38 = make_decode_inputs(24, 4900, QWEN38)
    gr_read(x38, *prepare_weights(wd38, wu38))
    x, wd, wu = make_decode_inputs(24, 4901, QWEN4)
    pd, pu = prepare_weights(wd, wu)
    # Check the cold-capture guard without leaving a deliberately failed HIP capture active.
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    with pytest.raises(RuntimeError, match='warmed'):
        gr_read(x, pd, pu)


@pytest.mark.parametrize('sizes', ((65, 68, 79, 80), (81, 96, 127, 128)))
def test_qwen4_small_prefill_runtime_rows(gpu, monkeypatch, sizes):
    """Warm one size; other physical rows in the same config capture without JIT."""
    monkeypatch.setattr(host, '_compiled_calls', {})
    x, wd, wu = make_decode_inputs(max(sizes), 4902, QWEN4)
    pd, pu = prepare_weights(wd, wu)
    gr_read(x[:sizes[0]], pd, pu)

    def unexpected_compile(*args, **kwargs):
        pytest.fail('small Qwen4 prefill must share code across runtime rows')

    monkeypatch.setattr(host, '_compile_call', unexpected_compile)
    graphs, outputs = [], []
    for rows in sizes:
        y = torch.empty((rows, QWEN4.h), dtype=x.dtype, device=gpu)
        graphs.append(capture_decode([lambda rows=rows, y=y: gr_read(x[:rows], pd, pu, output=y)]))
        outputs.append(y)
    for _ in range(2):
        x.mul_(.9).add_(.015625)
        for rows, graph, y in zip(sizes, graphs, outputs):
            y.fill_(float('nan'))
            graph.replay()
            expected = reference_prefill(x[:rows], wd, wu)[1]
            assert_decode_close(y, expected.double(), 'small prefill runtime Graph')
    assert len(host._compiled_calls) == 1


@pytest.mark.parametrize('rows', (
    1, 8, 9, 16, 24, 32, 33, 48, 63, 64, 65, 80, 81, 127, 128, 129,
    160, 319, 320, 321, 513, 577, 640, 897, 1023, 1024, 1025, 1153,
))
def test_qwen4_graph_scratch_guards(gpu, rows, monkeypatch):
    x, wd, wu = make_decode_inputs(rows, 4950, QWEN4)
    pd, pu = prepare_weights(wd, wu)
    gr_read(x, pd, pu)
    allocations = []
    native_empty = torch.empty

    def guarded_empty(shape, *args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            tensor, storage = guarded(shape, kwargs['dtype'], kwargs['device'])
            allocations.append((tensor, storage))
            return tensor
        return native_empty(shape, *args, **kwargs)

    graph = torch.cuda.CUDAGraph()
    with monkeypatch.context() as patch:
        patch.setattr(torch, 'empty', guarded_empty)
        with torch.cuda.graph(graph):
            output = gr_read(x, pd, pu)
    assert len(allocations) == (3 if rows >= 65 else 2)
    p_shape = (decode_split_k(rows, QWEN4) * rows * QWEN4.r,) if rows <= 64 else (rows, QWEN4.r)
    partial = next(t for t, _ in allocations if t.shape == p_shape)
    assert partial.dtype == (torch.float32 if rows <= 64 else torch.bfloat16)
    if rows >= 65:
        from pyhip.ops.gr_read.flydsl.config_r256 import workspace_elements
        workspace = next(t for t, _ in allocations if t.dtype == torch.float32)
        assert workspace.shape == (workspace_elements(rows),)
    original = x.clone()
    for live in (rows, 17, 0, rows):
        x.copy_(original).mul_(0.9)
        x[live:].fill_(float('nan'))
        for t, _ in allocations:
            t.fill_(float('nan') if t.is_floating_point() else 97)
        graph.replay()
        if rows <= 64:
            expected = decode_reference(x[:live], wd, wu)
        else:
            expected_p, expected_y = reference_prefill(x[:live], wd, wu)
            torch.testing.assert_close(partial[:live], expected_p, **DOWN_TOLERANCE)
            expected = expected_y.double()
        assert_decode_close(output[:live], expected, 'Qwen4 poisoned scratch replay')
        for _, storage in allocations:
            assert torch.all(storage[:16] == 97) and torch.all(storage[-16:] == 97)


@pytest.mark.parametrize('rows', (8, 9, 24, 65, 81, 128, 1024))
def test_qwen4_prepared_streams_devices(gpu, rows):
    x, wd, wu = make_decode_inputs(rows, 5000, QWEN4)
    pd, pu = prepare_weights(wd, wu)
    reader_type = GRReadDecode if rows <= 64 else GRReadPrefill
    reader = reader_type(rows, pd, pu)
    expected = reader(x).clone()
    stream = torch.cuda.Stream(device=gpu)
    stream.wait_stream(torch.cuda.current_stream(gpu))
    with torch.cuda.stream(stream):
        first = gr_read(x, pd, pu)
        second = gr_read(x, pd, pu)
    torch.cuda.current_stream(gpu).wait_stream(stream)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    if torch.cuda.device_count() < 2:
        return
    other = torch.device('cuda', (gpu.index + 1) % torch.cuda.device_count())
    x2, pd2, pu2 = x.to(other), pd.to(other), pu.to(other)
    reader2 = reader_type(rows, pd2, pu2)
    torch.testing.assert_close(reader2(x2).to(gpu), expected, rtol=0, atol=0)
    torch.testing.assert_close(gr_read(x2, pd2, pu2).to(gpu), expected, rtol=0, atol=0)
    assert torch.cuda.current_device() == gpu.index


@pytest.mark.parametrize('model', ('Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16', 'Qwen4-35B-A3B', 'Qwen4-35B-A3B-FP8'))
def test_checkpoint_weights(gpu, model):
    """Read only selected tensors; run normally when local checkpoints are available."""
    root = Path(os.environ.get('PYHIP_GR_READ_MODELS', '/models')) / model
    index_file = root / 'model.safetensors.index.json'
    if not index_file.is_file():
        pytest.skip(f'checkpoint not available: {root}')
    from safetensors import safe_open
    index = json.loads(index_file.read_text())['weight_map']
    pairs = (
        'model.language_model.layers.0.attn_hyper_connection',
        'model.language_model.layers.1.mlp_hyper_connection',
        'model.language_model.hyper_connection_mixer',
        'mtp.layers.0.attn_hyper_connection',
        'mtp.hyper_connection_mixer',
    )
    for prefix in pairs:
        weights = []
        for suffix in ('input_mix_weight_down.weight', 'input_mix_weight_up.weight'):
            key = prefix + '.' + suffix
            with safe_open(root / index[key], framework='pt', device='cpu') as f:
                weights.append(f.get_tensor(key).to(gpu))
        wd, wu = weights
        pd, pu = prepare_weights(wd, wu)
        shape = shape_from_weights(wd.shape, wu.shape)
        for rows in (1, 24, 65, 129):
            x = make_decode_inputs(rows, 5100 + rows, shape)[0]
            output = gr_read(x, pd, pu)
            expected = (decode_reference(x, wd, wu) if rows <= 64
                        else reference_prefill(x, wd, wu)[1].double())
            assert_decode_close(output, expected, f'{model} {prefix} T{rows}')

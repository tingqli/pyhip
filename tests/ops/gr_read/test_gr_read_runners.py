# SPDX-License-Identifier: MIT
"""CPU checks for complete workload selection and fail-fast script orchestration."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[3]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bench():
    return load_module('gr_read_benchmark_runner_test', 'benchmarks/gr_read/bench_gr_read_compare.py')


def test_full_performance_plan(bench):
    assert bench.parse_args([]).shape == 'qwen38'  # Existing commands stay compatible.
    runs = bench.benchmark_runs(bench.parse_args(['--shape', 'all']))
    assert [run.shape for run in runs] == ['qwen38', 'qwen4']
    for run in runs:
        assert run.phase == 'all'
        assert run.decode_rows == list(range(1, 129))
        assert run.prefill_rows == [65, 96, 128, 256, 512, 1024, 2048, 4096, 8192,
                                   10240, 12288, 16384, 20480, 24576, 28672, 30720,
                                   32768, 36864, 49152, 61440, 65536]
        assert (run.decode_weights, run.decode_rounds, run.decode_samples) == (100, 3, 7)
        assert (run.prefill_buffers, run.prefill_warmup, run.prefill_iters) == (10, 2, 10)
        assert not run.no_baselines


def test_graph_range_does_not_change_production_decode_cutoff(bench):
    from pyhip.testing.gr_read import DECODE_MAX_ROWS
    assert DECODE_MAX_ROWS == 64
    run = bench.parse_args(['--phase', 'decode', '--rows', '64', '65', '128'])
    assert run.decode_rows == [64, 65, 128]
    with pytest.raises(SystemExit):
        bench.parse_args(['--phase', 'decode', '--rows', '129'])
    assert bench.parse_args(['--phase', 'prefill', '--rows', '65', '128']).prefill_rows == [65, 128]


@pytest.mark.parametrize('width,rank', ((10240, 320), (8192, 256)))
def test_prefill_acceptance_keeps_original_reference(monkeypatch, width, rank):
    from types import SimpleNamespace
    from pyhip.testing import gr_read as checks
    inputs = (SimpleNamespace(shape=(65, width)), SimpleNamespace(shape=(rank, width)), object())
    expected = object()

    def original_reference(*args):
        assert args == inputs
        return expected

    monkeypatch.setattr(checks, 'reference_bf16', original_reference)
    monkeypatch.setattr(checks, 'reference_fp64_prefill',
                        lambda *_: pytest.fail('FP64 diagnostics must not replace acceptance'))
    assert checks.reference_prefill(*inputs) is expected
    assert checks.DOWN_TOLERANCE == dict(rtol=0.015625, atol=2e-5)
    assert checks.OUTPUT_TOLERANCE == dict(rtol=0.01, atol=0.005)


@pytest.mark.parametrize('shape', ('qwen38', 'qwen4'))
@pytest.mark.parametrize('rows', (65, 128))
def test_extended_graph_scenario_uses_public_prefill(bench, shape, rows):
    """Graph timing must preserve the real route, numerical oracle and workspace ownership."""
    import torch
    from types import SimpleNamespace
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip('ROCm GPU required')
    with torch.inference_mode():
        dep = bench.dependencies(no_baselines=True)
        cases, template = [], None
        for seed in (921, 922):
            x, wd, wu = bench.make_inputs(rows, seed, shape)
            c = bench.Case(rows, x, wd, wu, SimpleNamespace(phase='decode'), dep,
                           prepared_template=template)
            template = c.reader
            cases.append(c)
            assert not c.native_decode and c.kernel_route == 'prefill'
            assert c.p.dtype == torch.bfloat16 and c.p.shape == (rows, c.shape.r)
            bench.decode_stage_check(c)
        assert cases[0].reader is cases[1].reader
        assert cases[0].p.data_ptr() != cases[1].p.data_ptr()
        assert cases[0].y.data_ptr() != cases[1].y.data_ptr()
        if shape == 'qwen4':
            assert cases[0].workspace.data_ptr() != cases[1].workspace.data_ptr()
        records = []
        calls = [lambda c=c, i=i: bench.capture_total_call(c, i, len(cases), records)
                 for i, c in enumerate(cases)]
        graph = bench.capture(calls + calls)
        assert len(records) == 4
        assert all(r['logical_shape'] == [rows, cases[0].shape.r] for r in records)
        for _ in range(2):
            for c in cases:
                c.x.mul_(.99).add_(.015625)
                c.y.fill_(float('nan'))
            graph.replay()
            for c in cases:
                bench.fp64_check(c, bench.reference)


def _scaling_reports(directory, *, mode='eager', different_gpu=False):
    for shape, value in (('qwen38', 10.), ('qwen4', 8.)):
        records = [dict(type='hardware', phase='setup', shape=shape,
                        gpu=7 if different_gpu and shape=='qwen4' else 6),
                   dict(type='environment', phase='prefill', shape=shape,
                        protocol={'mode':mode}, torch='same', hip='same', gpu='same', arch='same',
                        compute_units=80, sources={'kernel':'same'}),
                   dict(type='result', phase='prefill', shape=shape, rows=128, complete=True,
                        timed_outputs_bitexact=True,
                        timings={s:{'elapsed_us':value} for s in ('down','up','total')}),
                   dict(type='summary', phase='prefill', shape=shape, complete=True, rows=[128])]
        (directory/f'perf.{shape}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))


def test_scaling_reference_and_protocol_guards(tmp_path):
    compare = load_module('gr_read_shape_scaling_test', 'benchmarks/gr_read/compare_shape_scaling.py')
    _scaling_reports(tmp_path)
    result = compare.compare_phase(tmp_path, 'prefill', .64)
    total = result['results'][0]['metrics']['total']
    assert total['reference_us'] == pytest.approx(6.4)
    assert total['ratio_to_reference'] == pytest.approx(1.25)
    assert total['excess_us'] == pytest.approx(1.6)
    _scaling_reports(tmp_path, mode='cuda_graph')
    with pytest.raises(ValueError, match='requires eager'):
        compare.compare_phase(tmp_path, 'prefill', .64)
    _scaling_reports(tmp_path, different_gpu=True)
    with pytest.raises(ValueError, match='same physical GPU'):
        compare.compare_phase(tmp_path, 'prefill', .64)


def test_scaling_band_comparison_discloses_code_changes(tmp_path):
    compare = load_module('gr_read_band_scaling_test', 'benchmarks/gr_read/compare_shape_scaling.py')
    _scaling_reports(tmp_path)
    left, right = [tmp_path/f'perf.{s}.jsonl' for s in ('qwen38', 'qwen4')]
    records = [json.loads(line) for line in right.read_text().splitlines()]
    records[1]['sources']['kernel'] = 'candidate'
    right.write_text(''.join(json.dumps(r)+'\n' for r in records))
    with pytest.raises(ValueError, match='mismatched sources'):
        compare.compare_reports(left,right,'prefill',.64,rows=[128])
    result = compare.compare_reports(left,right,'prefill',.64,rows=[128],allow_source_differences=True)
    assert result['source_differences'] == {'kernel': {'qwen38':'same', 'qwen4':'candidate'}}
    with pytest.raises(ValueError, match='present in both'):
        compare.compare_reports(left,right,'prefill',.64,rows=[65],allow_source_differences=True)
    records[1]['protocol']['mode'] = 'cuda_graph'
    right.write_text(''.join(json.dumps(r)+'\n' for r in records))
    with pytest.raises(ValueError, match='requires eager'):
        compare.compare_reports(left,right,'prefill',.64,rows=[128],allow_source_differences=True)


@pytest.mark.parametrize('fail_first', (False, True))
def test_shape_runs_share_one_startup_gate(bench, tmp_path, monkeypatch, fail_first):
    events = []
    hardware = {'startup': True}
    monkeypatch.setattr(bench.testing(), 'prepare_cli_environment', lambda args: None)
    monkeypatch.setattr(bench.testing(), 'release_buffers', lambda: None)

    def gate(args, emit):
        events.append('gate')
        emit('setup', {'type': 'hardware'})
        return hardware

    def run(args, emit, **kwargs):
        events.append(args.shape)
        assert kwargs == dict(hardware_checked=True, startup_hardware=hardware)
        if fail_first:
            raise RuntimeError('failed first shape')
        emit('decode', {'type': 'result', 'rows': 1})
        args.md.write_text(args.shape)

    monkeypatch.setattr(bench, 'benchmark_entry_gate', gate)
    monkeypatch.setattr(bench, 'run_benchmarks', run)
    options = ['--shape', 'all', '--output', str(tmp_path / 'perf.jsonl'),
               '--md', str(tmp_path / 'perf.md')]
    if fail_first:
        with pytest.raises(RuntimeError, match='failed first shape'):
            bench.main(options)
        assert events == ['gate', 'qwen38']
        assert not (tmp_path / 'perf.qwen4.md').exists()
    else:
        assert bench.main(options) == 0
        assert events == ['gate', 'qwen38', 'qwen4']
        for shape in ('qwen38', 'qwen4'):
            records = [json.loads(line) for line in (tmp_path / f'perf.{shape}.jsonl').read_text().splitlines()]
            assert [r['type'] for r in records] == ['hardware', 'result']
            assert all(r['shape'] == shape for r in records)
            assert (tmp_path / f'perf.{shape}.md').read_text() == shape


def test_all_shape_paths_preflight_before_gpu(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'benchmark_entry_gate', lambda *_: pytest.fail('must fail before GPU work'))
    existing = tmp_path / 'perf.qwen4.jsonl'
    existing.write_text('keep')
    with pytest.raises(SystemExit):
        bench.main(['--shape', 'all', '--output', str(tmp_path / 'perf.jsonl')])
    assert existing.read_text() == 'keep'
    assert not (tmp_path / 'perf.qwen38.jsonl').exists()
    with pytest.raises(SystemExit):
        bench.parse_args(['--shape', 'all', '--output', str(tmp_path / 'same'), '--md', str(tmp_path / 'same')])


@pytest.fixture
def script_env(tmp_path):
    """A recording interpreter exercises shell control flow without GPU work."""
    fake = tmp_path / 'fake python'
    fake.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['RUNNER_CALLS'], 'a') as stream:
    stream.write(json.dumps({'args': sys.argv[1:], 'gpus': os.environ.get('HIP_VISIBLE_DEVICES')}) + '\\n')
if os.environ.get('FAIL_ON') in sys.argv[1:]:
    sys.exit(23)
''')
    fake.chmod(0o755)
    env = {**os.environ, 'PYTHON': str(fake), 'RUNNER_CALLS': str(tmp_path / 'calls.jsonl')}
    models = tmp_path / 'models'
    for name in ('Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16', 'Qwen4-35B-A3B', 'Qwen4-35B-A3B-FP8'):
        path = models / name / 'model.safetensors.index.json'
        path.parent.mkdir(parents=True)
        path.write_text('{}')
    env['PYHIP_GR_READ_MODELS'] = str(models)
    return env


def call_script(kind, tmp_path, env, *options):
    return subprocess.run([str(REPO / f'scripts/test_gr_read_{kind}.sh'),
                           '--output-dir', str(tmp_path / 'reports with spaces'), *options],
                          cwd=tmp_path, env=env, text=True, capture_output=True)


def recorded_calls(env):
    return [json.loads(line) for line in Path(env['RUNNER_CALLS']).read_text().splitlines()]


def test_performance_shell_defaults_and_errors(tmp_path, script_env):
    result = call_script('perf', tmp_path, script_env, '--gpu', '3')
    assert result.returncode == 0, result.stdout + result.stderr
    [call] = recorded_calls(script_env)
    assert call['args'][1:7] == ['--shape', 'all', '--phase', 'all', '--gpu', '3']
    assert '--output' in call['args'] and '--md' in call['args']
    # A repeated run must not overwrite its report directory.
    result = call_script('perf', tmp_path, script_env)
    assert result.returncode != 0
    assert len(recorded_calls(script_env)) == 1


@pytest.mark.parametrize('kind,fail_on,expected_calls', (
    ('perf', '--shape', 1), ('accuracy', '-m', 2), ('accuracy', 'qwen38', 3),
))
def test_shell_failure_survives_tee(kind, fail_on, expected_calls, tmp_path, script_env):
    script_env['FAIL_ON'] = fail_on
    result = call_script(kind, tmp_path, script_env)
    assert result.returncode == 23, result.stdout + result.stderr
    assert len(recorded_calls(script_env)) == expected_calls
    assert 'PASS' not in result.stdout


def test_accuracy_shell_complete_workload(tmp_path, script_env):
    result = call_script('accuracy', tmp_path, script_env)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = recorded_calls(script_env)
    assert len(calls) == 6
    assert calls[1]['args'][:3] == ['-m', 'pytest', '-q']
    assert str(REPO / 'tests/ops/gr_read') in calls[1]['args']
    assert calls[1]['gpus'] == '0,1'
    for call, shape in zip(calls[2:4], ('qwen38', 'qwen4')):
        assert call['args'][1:9] == ['--gpu', '0', '--shape', shape, '--phase', 'all', '--scope', 'all']
        assert '--check-only' in call['args']
        assert '--rows' not in call['args']
    assert '--rows' not in calls[4]['args']
    assert calls[5]['args'][6:9] == ['128', '4096', '16384']


def test_accuracy_missing_models_requires_explicit_skip(tmp_path, script_env):
    script_env['PYHIP_GR_READ_MODELS'] = str(tmp_path / 'missing')
    result = call_script('accuracy', tmp_path, script_env)
    assert result.returncode != 0
    assert not Path(script_env['RUNNER_CALLS']).exists()
    result = call_script('accuracy', tmp_path, script_env, '--skip-model-weights', '--gpu', '2')
    assert result.returncode == 0, result.stdout + result.stderr
    calls = recorded_calls(script_env)
    assert len(calls) == 4
    assert calls[1]['gpus'] == '2'
    assert calls[1]['args'][-2:] == ['-k', 'not test_checkpoint_weights']
    assert 'SKIPPED' in result.stdout


def test_checkpoint_sweep_cannot_succeed_on_empty_index(tmp_path):
    checker = load_module('gr_read_checkpoint_runner_test', 'tests/ops/gr_read/check_model_weights.py')
    args = checker.parse_args(['--output', str(tmp_path / 'weights.json')])
    assert len(args.rows) * checker.EXPECTED_PAIRS == 567
    (tmp_path / 'model.safetensors.index.json').write_text('{"weight_map": {}}')
    with pytest.raises(ValueError, match='found 0'):
        checker.checkpoint_pairs(tmp_path)
    with pytest.raises(SystemExit):
        checker.parse_args(['--output', str(args.output), '--rows', '64'])

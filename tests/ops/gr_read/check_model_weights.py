# SPDX-License-Identifier: MIT
"""Validate all 81 Qwen4 main-model HC pairs with the original Qwen3.8 reference.

Only HC tensors are loaded. The FP8 checkpoint also stores its HC weights in
BF16. Defaults reproduce the seven-row, 567-case acceptance sweep; use
--rows 128 4096 16384 for the additional 243 FP8-checkpoint cases.
"""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'src'))
from pyhip.testing import gr_read as checks

DEFAULT_ROWS = (65, 128, 512, 1024, 4096, 8192, 16384)
EXPECTED_PAIRS = 81


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('/models/Qwen4-35B-A3B'))
    parser.add_argument('--gpu', type=int, default=0, help='physical GPU number')
    parser.add_argument('--rows', type=checks.parse_batch, nargs='+', default=list(DEFAULT_ROWS))
    parser.add_argument('--fp64-diagnostics', action='store_true',
                        help='also record independent FP64 errors; acceptance remains the original BF16 reference')
    parser.add_argument('--output', type=Path, required=True, help='new JSON report; complete stays false on failure')
    args = parser.parse_args(argv)
    if args.gpu < 0 or not __debug__:
        parser.error('nonnegative GPU required; do not use Python -O')
    if min(args.rows) <= checks.DECODE_MAX_ROWS or len(set(args.rows)) != len(args.rows):
        parser.error('rows must be distinct prefill sizes (T >= 65)')
    checks.validate_report_paths(parser, args.output, None)
    return args


def checkpoint_pairs(model):
    index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    down_keys = sorted(key for key in index if key.startswith('model.language_model.')
                       and key.endswith('input_mix_weight_down.weight'))
    if len(down_keys) != EXPECTED_PAIRS:
        raise ValueError(f'Expected {EXPECTED_PAIRS} main-model HC pairs in {model}, found {len(down_keys)}')
    pairs = [(key, key.replace('_down.', '_up.')) for key in down_keys]
    for pair in pairs:
        for key in pair:
            if key not in index:
                raise ValueError(f'Missing HC tensor in checkpoint index: {key}')
            if not (model / index[key]).is_file():
                raise FileNotFoundError(model / index[key])
    return index, pairs


def run(args, index, keys, report, save):
    import torch
    from safetensors import safe_open
    from pyhip.ops.gr_read import gr_read, prepare_weights
    from pyhip.ops.gr_read.flydsl import GRReadPrefill

    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError('ROCm GPU required')
    checks.warn_architecture(torch, 0)
    props = torch.cuda.get_device_properties(0)
    report.update(gpu=props.name, arch=props.gcnArchName, torch=torch.__version__,
                  hip=torch.version.hip, flydsl=metadata.version('flydsl'))
    save()
    with torch.inference_mode():
        pairs = []
        for down_key, up_key in keys:
            raw = []
            for key, shape in ((down_key, (256, 8192)), (up_key, (8192, 256))):
                with safe_open(args.model / index[key], framework='pt', device='cpu') as handle:
                    weight = handle.get_tensor(key)
                if weight.dtype != torch.bfloat16 or tuple(weight.shape) != shape:
                    raise ValueError(f'Expected BF16 {shape}: {key}, got {weight.dtype} {tuple(weight.shape)}')
                raw.append(weight.cuda())
            pairs.append((down_key, *raw, *prepare_weights(*raw)))
        for rows in args.rows:
            generator = torch.Generator(device='cuda').manual_seed(7300 + rows)
            worst_p = worst_y = 0.0
            p_bitexact = True
            for n, (key, wd, wu, pd, pu) in enumerate(pairs, 1):
                report['active_case'] = dict(rows=rows, down_key=key)
                x = torch.randn((rows, 8192), dtype=torch.bfloat16, device='cuda', generator=generator)
                reader = GRReadPrefill(rows, pd, pu)
                reader(x)
                p, y = checks.reference_prefill(x, wd, wu)
                torch.testing.assert_close(reader.partial, p, **checks.DOWN_TOLERANCE, msg=f'T{rows} {key} P')
                torch.testing.assert_close(reader.output, y, **checks.OUTPUT_TOLERANCE, msg=f'T{rows} {key} Y')
                actual = gr_read(x, pd, pu)
                torch.testing.assert_close(actual, reader.output, rtol=0, atol=0, msg=f'T{rows} {key} public/stage')
                p_bitexact = p_bitexact and torch.equal(reader.partial, p)
                worst_p = max(worst_p, float((reader.partial.float() - p.float()).abs().max()))
                worst_y = max(worst_y, float((actual.float() - y.float()).abs().max()))
                if args.fp64_diagnostics:
                    p64, y64 = checks.reference_fp64_prefill(x, wd, wu)
                    diagnostic = dict(rows=rows, down_key=key)
                    for name, got, expected, tolerance in (
                            ('P', reader.partial, p64, checks.DOWN_TOLERANCE),
                            ('Y', actual, y64, checks.OUTPUT_TOLERANCE)):
                        delta = (got.double() - expected.double()).abs()
                        limit = tolerance['atol'] + tolerance['rtol'] * expected.double().abs()
                        diagnostic[name] = dict(bad_elements=int((~torch.isfinite(delta) | (delta > limit)).sum()),
                                                bitexact=torch.equal(got, expected),
                                                max_abs=float(delta.max()))
                    report['fp64_diagnostics'].append(diagnostic)
                report['completed_cases'] += 1
                if n == 1 or n % 20 == 0 or n == len(pairs):
                    print(f'T={rows}: {n}/{len(pairs)} pairs PASS', flush=True)
            result = dict(rows=rows, pairs=len(pairs), p_passed=True, y_passed=True,
                          p_bitexact=p_bitexact, public_stage_bitexact=True,
                          p_max_abs=worst_p, y_max_abs=worst_y)
            report['results'].append(result)
            report.pop('active_case', None)
            save()
            print(json.dumps(result), flush=True)


def main(argv=None):
    args = parse_args(argv)
    index, keys = checkpoint_pairs(args.model)
    checks.prepare_cli_environment(args)
    source_paths = [Path(__file__), Path(checks.__file__),
                    REPO / 'src/pyhip/ops/gr_read/__init__.py',
                    *(REPO / 'src/pyhip/ops/gr_read/flydsl').glob('*.py')]
    report = dict(model=str(args.model.resolve()), physical_gpu=args.gpu,
                  reference='original Qwen3.8 reference_bf16, shared by both shapes',
                  fp64_diagnostics_enabled=args.fp64_diagnostics,
                  fp64_diagnostics=[],
                  p_tolerance=checks.DOWN_TOLERANCE, y_tolerance=checks.OUTPUT_TOLERANCE,
                  rows=args.rows, pairs=len(keys), expected_cases=len(keys) * len(args.rows),
                  completed_cases=0, seed='7300 + rows; sorted down keys',
                  down_keys=[pair[0] for pair in keys],
                  sources={str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in source_paths}, results=[], complete=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        def save():
            stream.seek(0)
            stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
            stream.truncate()
            stream.flush()

        save()
        try:
            run(args, index, keys, report, save)
        except Exception as error:
            report['error'] = f'{type(error).__name__}: {error}'
            save()
            raise
        report['complete'] = True
        save()
    print(f"Original-standard accuracy PASS: {report['completed_cases']} cases; report: {args.output}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

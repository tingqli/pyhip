# SPDX-License-Identifier: MIT
"""Compare delivered Qwen4 timings with 64% of Qwen3.8, keeping timing modes separate."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

SCOPES = ('down', 'up', 'total')
DIMENSIONS = {'qwen38': dict(c=4, h=2560, r=320, k=10240),
              'qwen4': dict(c=4, h=2048, r=256, k=8192)}


def read_report(path, phase, shape):
    environment, hardware, summary = None, None, None
    results = {}
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get('shape') != shape:
                raise ValueError(f'wrong shape in {path}')
            kind = record.get('type')
            if kind == 'hardware': hardware = record
            if record.get('phase') != phase: continue
            if kind == 'environment': environment = record
            elif kind == 'summary': summary = record
            elif kind == 'result':
                rows = record['rows']
                if rows in results: raise ValueError(f'duplicate T{rows} in {path}')
                results[rows] = record
    if environment is None or hardware is None or not summary or not summary.get('complete'):
        raise ValueError(f'incomplete benchmark report: {path}')
    if set(summary['rows']) != set(results): raise ValueError(f'missing results: {path}')
    mode = environment['protocol']['mode']
    required_mode = 'cuda_graph' if phase == 'decode' else 'eager'
    if mode != required_mode:
        raise ValueError(f'{phase} requires {required_mode}, got {mode}: {path}')
    for rows, r in results.items():
        if phase == 'decode':
            if r.get('mode') != mode or not r.get('changed_input_reference_passed'):
                raise ValueError(f'missing changed-input/reference check at T{rows}: {path}')
            values = {s: r['median_us'][s] for s in SCOPES}
        else:
            if not r.get('complete') or not r.get('timed_outputs_bitexact'):
                raise ValueError(f'incomplete eager validation at T{rows}: {path}')
            values = {s: r['timings'][s]['elapsed_us'] for s in SCOPES}
        if any(not math.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError(f'invalid latency at T{rows}: {path}')
        r['scope_us'] = values
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                environment=environment, hardware=hardware, results=results)


def compare_phase(directory, phase, scale):
    return compare_reports(directory/'perf.qwen38.jsonl', directory/'perf.qwen4.jsonl', phase, scale)


def compare_reports(qwen38, qwen4, phase, scale, *, rows=None, allow_source_differences=False):
    left = read_report(qwen38, phase, 'qwen38')
    right = read_report(qwen4, phase, 'qwen4')
    if left['hardware']['gpu'] != right['hardware']['gpu']:
        raise ValueError(f'{phase}: both shapes must use the same physical GPU')
    for key in ('protocol', 'torch', 'hip', 'gpu', 'arch', 'compute_units'):
        if left['environment'][key] != right['environment'][key]:
            raise ValueError(f'{phase}: mismatched {key}')
    source_a, source_b = left['environment']['sources'], right['environment']['sources']
    differences = {name:dict(qwen38=source_a.get(name), qwen4=source_b.get(name))
                   for name in sorted(source_a.keys() | source_b.keys()) if source_a.get(name) != source_b.get(name)}
    if differences and not allow_source_differences:
        raise ValueError(f'{phase}: mismatched sources; use --allow-source-differences to disclose a code comparison')
    if rows is None:
        if set(left['results']) != set(right['results']):
            raise ValueError(f'{phase}: row sets differ; select the comparison band explicitly with --rows')
        selected = sorted(left['results'])
    else:
        selected = sorted(set(rows))
        if not selected or len(selected) != len(rows):
            raise ValueError('comparison rows must be nonempty and distinct')
        if any(t not in left['results'] or t not in right['results'] for t in selected):
            raise ValueError('every selected row must be present in both complete reports')
    compared = []
    for t in selected:
        a, b = left['results'][t], right['results'][t]
        metrics = {}
        for scope in SCOPES:
            ref = scale*a['scope_us'][scope]
            measured = b['scope_us'][scope]
            metrics[scope] = dict(qwen38_us=a['scope_us'][scope], reference_us=ref,
                                  qwen4_us=measured, ratio_to_reference=measured/ref,
                                  excess_us=measured-ref, excess_percent=(measured/ref-1)*100,
                                  ratio_to_qwen38=measured/a['scope_us'][scope])
        compared.append(dict(rows=t, kernel_route=b.get('kernel_route', 'prefill'), metrics=metrics))
    return dict(phase=phase, bound_model='memory_bound' if phase=='decode' else 'compute_bound',
                mode=left['environment']['protocol']['mode'], physical_gpu=left['hardware']['gpu'],
                protocol=left['environment']['protocol'], results=compared,
                source_differences=differences,
                sources={shape:{k:v for k,v in data.items() if k!='results'}
                         for shape,data in (('qwen38',left),('qwen4',right))})


def write_reports(report, directory):
    (directory/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (directory/'comparison.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['phase','mode','gpu','rows','kernel_route','scope','qwen38_us',
                         'reference_64pct_us','qwen4_us','ratio_to_reference','excess_us','excess_percent'])
        for group in report['phases']:
            for row in group['results']:
                for scope, m in row['metrics'].items():
                    writer.writerow([group['phase'],group['mode'],group['physical_gpu'],row['rows'],row['kernel_route'],scope,
                                     m['qwen38_us'],m['reference_us'],m['qwen4_us'],m['ratio_to_reference'],m['excess_us'],m['excess_percent']])
    lines=['# GR read：交付协议与 64% 折算对照','',
           'Decode/verify 使用原 Graph 协议；prefill 使用原 eager cudaPerf，不加 Graph。',
           '本表使用原 benchmark 的合成输入/权重、固定 buffer 数、seed 和采样参数；不混用真实权重全 Graph 实验。','',
           '参考耗时 = Qwen3.8 实测 × 0.64。比例来自 K、R 各为原来的 80%，基础 GEMM FLOPs 和两份 BF16 权重字节数均为 64%。',
           '这是按用户指定 compute/memory-bound 模型的折算参考；固定 launch 开销、X/Y 流量和实现开销不会自动缩放为 64%。','',
           'T65–128 的 Graph 是 decode/verify 测量场景，公共 API 的实际 kernel_route 仍为 prefill；数值路径未改变。',
           '原 prefill 的 21 档保留，因此 T65/96/128 同时有 Graph 和 eager 结果，必须按模式分开读取。','']
    for group in report['phases']:
        lines += [f"## {group['phase']}：{group['mode']}，GPU{group['physical_gpu']}",'',
                  '```json',json.dumps(group['protocol'],indent=2),'```','',
                  '| T | 实际 kernel | 3.8 Total µs | ×64% µs | Qwen4 Total µs | 对参考倍数 | 多出 µs | Down 对参考 | Up 对参考 |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in group['results']:
            m=row['metrics'];t=m['total']
            lines.append(f"| {row['rows']} | {row['kernel_route']} | {t['qwen38_us']:.3f} | {t['reference_us']:.3f} | {t['qwen4_us']:.3f} | {t['ratio_to_reference']:.2f}× | {t['excess_us']:.3f} | {m['down']['ratio_to_reference']:.2f}× | {m['up']['ratio_to_reference']:.2f}× |")
        lines += ['', 'Down/Up 分别计时，不能假设二者之和等于直接测得的 Total。Down 按该实现的实际入口计时。','']
        if group['source_differences']:
            lines += ['代码版本不同，已显式允许比较并保留全部源码哈希差异；这不是同版本交错 A/B。计时协议、设备和所选行数仍严格匹配。', '',
                      '```json', json.dumps(group['source_differences'],indent=2), '```', '']
    lines += ['## 原始证据','']
    for group in report['phases']:
        for shape, source in group['sources'].items():
            lines.append(f"- {group['phase']} / {shape}: `{source['path']}`，SHA256 `{source['sha256']}`")
    (directory/'comparison.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decode-dir',type=Path)
    p.add_argument('--prefill-dir',type=Path)
    p.add_argument('--phase',choices=('decode','prefill'),help='phase for a single-band report comparison')
    p.add_argument('--qwen38-report',type=Path)
    p.add_argument('--qwen4-report',type=Path)
    p.add_argument('--rows',type=int,nargs='+',help='explicit subset required when complete report row sets differ')
    p.add_argument('--allow-source-differences',action='store_true',
                   help='allow different code versions, retaining all source-hash differences in the report')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--scale',type=float,default=.64)
    a=p.parse_args(argv)
    if not 0<a.scale<=1:p.error('scale must be in (0,1]')
    if a.output_dir.exists():p.error('output directory exists')
    if a.qwen38_report or a.qwen4_report or a.phase:
        if not all((a.qwen38_report,a.qwen4_report,a.phase)) or a.decode_dir or a.prefill_dir:
            p.error('single-band comparison needs --phase and both --qwen38-report/--qwen4-report, without directory options')
        phases=[compare_reports(a.qwen38_report,a.qwen4_report,a.phase,a.scale,
                                rows=a.rows,allow_source_differences=a.allow_source_differences)]
    else:
        if not a.decode_dir and not a.prefill_dir:p.error('supply at least one phase directory or a report pair')
        if a.rows or a.allow_source_differences:p.error('--rows/--allow-source-differences require an explicit report pair')
        phases=[compare_phase(directory,phase,a.scale) for phase,directory in
                (('decode',a.decode_dir),('prefill',a.prefill_dir)) if directory is not None]
    report=dict(created_utc=datetime.now(timezone.utc).isoformat(),scale=a.scale,dimensions=DIMENSIONS,
                same_card_within_each_phase=True,interleaved_model_ab=False,phases=phases)
    a.output_dir.mkdir(parents=True)
    write_reports(report,a.output_dir)
    for group in phases:
        worst=sorted(group['results'],key=lambda r:r['metrics']['total']['ratio_to_reference'],reverse=True)[:5]
        print(group['phase'],[(r['rows'],round(r['metrics']['total']['ratio_to_reference'],3)) for r in worst])
    print(a.output_dir/'comparison.md')
    return 0


if __name__=='__main__':raise SystemExit(main())

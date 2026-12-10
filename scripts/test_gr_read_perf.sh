#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python3}
output_dir=
bench_args=()
show_help=false
while (($#)); do
    case "$1" in
        --output-dir|--python)
            if (($# < 2)) || [[ -z $2 ]]; then
                echo "Missing value for $1" >&2; exit 2
            fi
            if [[ $1 == --output-dir ]]; then output_dir=$2; else python_bin=$2; fi
            shift 2 ;;
        --output|--output=*|--md|--md=*)
            echo "Use --output-dir; this script names the JSONL and Markdown reports." >&2
            exit 2 ;;
        -h|--help) show_help=true; shift ;;
        *) bench_args+=("$1"); shift ;;
    esac
done
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
if $show_help; then
    cat <<'EOF'
Usage: scripts/test_gr_read_perf.sh [--output-dir NEW_DIR] [--python PYTHON] [benchmark options]

Default: GPU 0, both qwen38/qwen4, decode/verify T1..128 and all 21 prefill rows,
Down/Up/Total and frozen baselines. Decode uses Graph; prefill uses eager timing.
T65..128 Graph measurements call the public prefill kernel route unchanged.
Reports: console.log, perf.qwen38.{jsonl,md}, perf.qwen4.{jsonl,md}.
The default report directory is a fresh /tmp/pyhip-gr-read-perf.* directory.
Use --gpu N, --shape qwen4, --phase prefill, etc. to override the defaults.
An idle GPU is required at startup. No model checkpoint is needed.

Benchmark options:
EOF
    exec "$python_bin" "$repo/benchmarks/gr_read/bench_gr_read_compare.py" --help
fi
if [[ -z $output_dir ]]; then
    output_dir=$(mktemp -d "${TMPDIR:-/tmp}/pyhip-gr-read-perf.XXXXXX")
else
    mkdir -p -- "$(dirname -- "$output_dir")"
    mkdir -- "$output_dir"
fi
output_dir=$(cd -- "$output_dir" && pwd)
echo "Performance reports: $output_dir"
"$python_bin" "$repo/benchmarks/gr_read/bench_gr_read_compare.py" \
    --shape all --phase all "${bench_args[@]}" \
    --output "$output_dir/perf.jsonl" --md "$output_dir/perf.md" \
    2>&1 | tee "$output_dir/console.log"
echo "Performance PASS. Reports: $output_dir"

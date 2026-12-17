#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python3}
output_dir=
gpus=0,1
models_root=${PYHIP_GR_READ_MODELS:-/models}
skip_models=false
while (($#)); do
    case "$1" in
        --gpu|--gpus|--models-root|--output-dir|--python)
            if (($# < 2)) || [[ -z $2 ]]; then
                echo "Missing value for $1" >&2; exit 2
            fi
            case "$1" in
                --gpu|--gpus) gpus=$2 ;;
                --models-root) models_root=$2 ;;
                --output-dir) output_dir=$2 ;;
                --python) python_bin=$2 ;;
            esac
            shift 2 ;;
        --skip-model-weights) skip_models=true; shift ;;
        -h|--help)
            cat <<'EOF'
Usage: scripts/test_gr_read_accuracy.sh [options]

Default: full GR read pytest + both shapes' complete decode/prefill accuracy
matrices + 810 Qwen4 real-weight prefill cases. No performance sampling.
Both shapes use the original Qwen3.8 BF16 prefill reference and tolerances.
The independent FP64 prefill probes remain available separately as diagnostics.
  --gpus 0,1             Physical GPUs; default 0,1 includes cross-device checks.
  --gpu N                Use one GPU (cross-device checks will not execute).
  --models-root DIR      Checkpoint root; default PYHIP_GR_READ_MODELS or /models.
  --skip-model-weights   Explicitly omit checkpoint tests and the 810-case sweep.
  --output-dir NEW_DIR   New report directory; default /tmp/pyhip-gr-read-accuracy.*.
  --python PYTHON        Python executable; default PYTHON or python3.

Models: Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16, Qwen4-35B-A3B,
        Qwen4-35B-A3B-FP8. Missing models fail unless --skip-model-weights is set.
Reports: console.log, pytest.xml, accuracy.qwen38.jsonl, accuracy.qwen4.jsonl,
         weights.qwen4.json, weights.qwen4-fp8.json (when model checks run).
EOF
            exit 0 ;;
        *) echo "Unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
done
if [[ ! $gpus =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "--gpu/--gpus must be physical GPU numbers, e.g. 0 or 0,1" >&2; exit 2
fi
if [[ -n ${HSA_CU_MASK:-} || -n ${ROC_GLOBAL_CU_MASK:-} ]]; then
    echo "GR read checks require an unmasked GPU; unset HSA_CU_MASK/ROC_GLOBAL_CU_MASK." >&2
    exit 2
fi
if ! $skip_models; then
    for model in Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16 Qwen4-35B-A3B Qwen4-35B-A3B-FP8; do
        if [[ ! -f $models_root/$model/model.safetensors.index.json ]]; then
            echo "Missing checkpoint: $models_root/$model (or explicitly use --skip-model-weights)" >&2
            exit 2
        fi
    done
fi
if [[ -z $output_dir ]]; then
    output_dir=$(mktemp -d "${TMPDIR:-/tmp}/pyhip-gr-read-accuracy.XXXXXX")
else
    mkdir -p -- "$(dirname -- "$output_dir")"
    mkdir -- "$output_dir"
fi
output_dir=$(cd -- "$output_dir" && pwd)
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HIP_VISIBLE_DEVICES=$gpus
export PYHIP_GR_READ_MODELS=$models_root
export FLYDSL_RUNTIME_ENABLE_CACHE=1
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL CUDAPERF COMPILE_ONLY
unset FLYDSL_DUMP_IR FLYDSL_DEBUG_DUMP_ASM FLYDSL_DUMP_DIR FLYDSL_RUNTIME_RUN_ONLY
unset PYTEST_ADDOPTS
first_gpu=${gpus%%,*}
run_accuracy() {
    echo "Accuracy reports: $output_dir"
    "$python_bin" - <<'PY'
import os
import torch
devices = os.environ['HIP_VISIBLE_DEVICES'].split(',')
if not __debug__:
    raise RuntimeError('Do not use Python -O/PYTHONOPTIMIZE for accuracy checks')
if len(devices) != len(set(devices)):
    raise RuntimeError('GPU numbers must be distinct')
if torch.version.hip is None or not torch.cuda.is_available() or torch.cuda.device_count() != len(devices):
    raise RuntimeError(f'All requested ROCm GPUs must be available: {devices}')
print(f'Accuracy GPUs: {devices}; torch={torch.__version__}')
if len(devices) == 1:
    print('Single GPU selected: cross-device branches will not execute.')
PY
    pytest_args=()
    if $skip_models; then
        echo "Model-weight checks explicitly SKIPPED (--skip-model-weights)."
        pytest_args+=(-k 'not test_checkpoint_weights')
    fi
    "$python_bin" -m pytest -q -ra "$repo/tests/ops/gr_read" \
        --junitxml="$output_dir/pytest.xml" "${pytest_args[@]}"
    for shape in qwen38 qwen4; do
        "$python_bin" "$repo/tests/ops/gr_read/test_gr_read.py" \
            --gpu "$first_gpu" --shape "$shape" --phase all --scope all --check-only \
            --output "$output_dir/accuracy.$shape.jsonl"
    done
    if ! $skip_models; then
        "$python_bin" "$repo/tests/ops/gr_read/check_model_weights.py" \
            --gpu "$first_gpu" --model "$models_root/Qwen4-35B-A3B" \
            --output "$output_dir/weights.qwen4.json"
        "$python_bin" "$repo/tests/ops/gr_read/check_model_weights.py" \
            --gpu "$first_gpu" --model "$models_root/Qwen4-35B-A3B-FP8" \
            --rows 128 4096 16384 --output "$output_dir/weights.qwen4-fp8.json"
    fi
    echo "Accuracy PASS (model weights skipped: $skip_models). Reports: $output_dir"
}
run_accuracy 2>&1 | tee "$output_dir/console.log"

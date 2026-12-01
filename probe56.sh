#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode="${1:-plan}"
if [[ $# -gt 0 ]]; then shift; fi
probe_dir=code/math_probe56
probe_python="${RLVR_PYTHON:-python3}"
if [[ -z "${RLVR_PYTHON:-}" && -x code/.venv/bin/python ]]; then probe_python=code/.venv/bin/python; fi
case "$mode" in
    audit) exec "$probe_python" -B "$probe_dir/audit_bank.py" "$@" ;;
    analyze) exec "$probe_python" -B "$probe_dir/analyze.py" "$@" ;;
    methods) exec "$probe_python" -B "$probe_dir/methods.py" "$@" ;;
    plan|run) ;;
    *) echo 'Usage: bash probe56.sh {plan|run|audit|analyze|methods} [--help]' >&2; exit 2 ;;
esac
if [[ "${1:-}" == --help ]]; then exec "$probe_python" -B "$probe_dir/generate.py" --help; fi
probe_output=results/probe56
probe_gpus="${CUDA_VISIBLE_DEVICES:-0}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output) probe_output="${2:?--output requires a directory}"; shift 2 ;;
        --output=*) probe_output="${1#*=}"; shift ;;
        --gpus) probe_gpus="${2:?--gpus requires one or two GPU IDs}"; shift 2 ;;
        --gpus=*) probe_gpus="${1#*=}"; shift ;;
        *) echo "Unknown option for $mode: $1" >&2; exit 2 ;;
    esac
done
"$probe_python" -B "$probe_dir/audit_bank.py"
if [[ "$mode" == plan ]]; then
    exec "$probe_python" -B "$probe_dir/generate.py" --plan --output "$probe_output" --gpus "$probe_gpus"
fi
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export RLVR_CPU_THREADS="${RLVR_CPU_THREADS:-4}"
export OMP_NUM_THREADS="$RLVR_CPU_THREADS"
export MKL_NUM_THREADS="$RLVR_CPU_THREADS"
export OPENBLAS_NUM_THREADS=1
"$probe_python" -B "$probe_dir/generate.py" --output "$probe_output" --gpus "$probe_gpus"
exec "$probe_python" -B "$probe_dir/analyze.py" --output "$probe_output"

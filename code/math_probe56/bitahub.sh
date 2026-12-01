#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
action="${1:-}"
if [[ "$action" != setup && "$action" != run ]]; then
    echo 'Usage: bash code/math_probe56/bitahub.sh setup|run' >&2
    exit 2
fi
env_python="$PWD/code/.venv/bin/python"
if [[ "$action" == setup ]]; then
    [[ "$(uname -sm)" == 'Linux x86_64' ]] || { echo 'Requires Linux x86_64.' >&2; exit 2; }
    nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
    probe_python=''
    for candidate in "${RLVR_SYSTEM_PYTHON:-}" "$PWD/code/.python311/bin/python" python3.11 python3 python; do
        if [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null && "$candidate" -c 'import ensurepip, sys, venv; sys.exit(sys.version_info[:2] != (3,11))' 2>/dev/null; then
            probe_python="$candidate"
            break
        fi
    done
    if [[ -z "$probe_python" ]]; then
        for conda_bin in "${CONDA_EXE:-}" conda /opt/conda/bin/conda /root/miniconda3/bin/conda; do
            if [[ -n "$conda_bin" ]] && command -v "$conda_bin" >/dev/null; then
                "$conda_bin" create -y -p "$PWD/code/.python311" python=3.11 pip
                probe_python="$PWD/code/.python311/bin/python"
                break
            fi
        done
    fi
    [[ -n "$probe_python" ]] || { echo 'Install 64-bit CPython 3.11 with venv/ensurepip, or make conda available, then repeat setup.' >&2; exit 2; }
    "$probe_python" - <<'PY'
import platform, subprocess, sys
if platform.python_implementation() != 'CPython' or sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
    sys.exit('Requires 64-bit CPython 3.11.')
libc, version = platform.libc_ver()
if libc != 'glibc' or tuple(map(int, version.split('.')[:2])) < (2, 28):
    sys.exit('Requires glibc >= 2.28.')
drivers = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True)
if not drivers.strip() or any(tuple(map(int, v.strip().split('.'))) < (570, 26) for v in drivers.splitlines() if v.strip()):
    sys.exit('The locked CUDA runtime requires NVIDIA driver >= 570.26.')
PY
    if [[ ! -x "$env_python" ]]; then "$probe_python" -m venv code/.venv; fi
    "$env_python" -c 'import sys; assert sys.version_info[:2] == (3,11) and sys.prefix != sys.base_prefix, "Expected the project Python 3.11 venv"'
    cmp requirement.txt code/packages/linux-cp311-cu128/requirements-lock.txt
    echo '[1/3] Preparing the downloader and retrieving pinned Qwen3.5-2B-Base'
    tqdm_wheel="$("$env_python" - <<'PYTHON'
import json
from pathlib import Path
packages = json.loads(Path('code/packages/linux-cp311-cu128/manifest.json').read_text())['packages']
tqdm = next(p for p in packages if p['name'] == 'tqdm')
print(tqdm['url'] + '#sha256=' + tqdm['sha256'])
PYTHON
)"
    "$env_python" -m pip install --disable-pip-version-check --no-index --no-deps "$tqdm_wheel"
    "$env_python" -u code/scripts/download_model.py --retries 5 --timeout 120
    echo '[2/3] Installing the locked CUDA environment'
    "$probe_python" -u code/scripts/prepare_packages.py
    "$env_python" -m pip install --no-index --no-cache-dir --require-hashes --find-links code/packages/linux-cp311-cu128/wheels -r requirement.txt
    "$env_python" -m pip check
elif [[ ! -x "$env_python" ]]; then
    echo 'Run setup first.' >&2
    exit 2
fi

# Preserve any scheduler-assigned physical IDs or UUIDs when launching a separate worker per GPU.
probe_gpus="$("$env_python" - <<'PY'
import os, sys, torch
count = torch.cuda.device_count()
if not count:
    sys.exit('No CUDA device visible to PyTorch.')
visible = os.environ.get('CUDA_VISIBLE_DEVICES')
ids = [s.strip() for s in visible.split(',')] if visible is not None else [str(i) for i in range(count)]
selected = ids[:min(count, 2)]
if not selected or any(not s or s == '-1' for s in selected):
    sys.exit('Check the session CUDA_VISIBLE_DEVICES allocation.')
print(','.join(selected))
PY
)"
export RLVR_PYTHON="$env_python"
export PROBE56_BASE_PATH="$PWD/code/models/Qwen3.5-2B-Base"
if [[ "$action" == run ]]; then
    exec bash probe56.sh run --gpus "$probe_gpus"
fi

echo "[3/3] Checking model, tokenizer and GPU(s) $probe_gpus"
IFS=',' read -ra device_ids <<< "$probe_gpus"
for device_id in "${device_ids[@]}"; do
    CUDA_VISIBLE_DEVICES="$device_id" "$env_python" -u code/math_l4_v1/scripts/preflight.py
done
bash probe56.sh plan --gpus "$probe_gpus"
echo '[READY] Setup complete.'

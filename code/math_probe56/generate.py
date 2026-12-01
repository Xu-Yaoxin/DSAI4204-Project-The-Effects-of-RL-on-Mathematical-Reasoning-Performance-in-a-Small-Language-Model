"""Generate 16 paired responses per model/question. A repeated invocation resumes."""

import argparse
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

probe = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=probe.parents[1] / "results/probe56")
parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES") or "0",
                    help="One visible physical GPU ID, or two comma-separated IDs for parallel cohorts.")
parser.add_argument("--plan", action="store_true", help="Verify protocol, questions and selected checkpoint without loading a GPU.")
args = parser.parse_args()
output = args.output.expanduser().resolve()
gpu_ids = [value.strip() for value in args.gpus.split(",")]
if (len(gpu_ids) not in (1, 2) or len(set(gpu_ids)) != len(gpu_ids)
        or any(not re.fullmatch(r"(?:[0-9]+|(?:GPU|MIG)-[a-zA-Z0-9/-]+)", value) for value in gpu_ids)):
    parser.error("--gpus requires one GPU ID or two distinct IDs, for example --gpus 0,1")

groups = ("familiar", "transfer")
models = ("base", "rl")
jobs = [(group, model) for group in groups for model in models]
worker = probe / "worker.py"
print(f"[PROBE 1/2] {len(groups)} cohorts × 28 questions × 2 models × 16 samples = 1792 | GPUs={','.join(gpu_ids)}", flush=True)
if args.plan:
    for group, model in jobs:
        subprocess.run([sys.executable, str(worker), "--group", group, "--model", model, "--output", str(output), "--plan"], check=True)
    print(f"✅ [PLAN COMPLETE] 448 responses per cohort/model | destination={output}", flush=True)
    raise SystemExit(0)

output.mkdir(parents=True, exist_ok=True)
run_lock = (output / ".probe56.lock").open("a")
try:
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit(f"A probe launcher or worker already holds the lock in {output}.")
log_dir = output / "logs"
log_dir.mkdir(exist_ok=True)
queues = {gpu: deque() for gpu in gpu_ids}
for group_index, group in enumerate(groups):
    gpu = gpu_ids[group_index % len(gpu_ids)]
    queues[gpu].extend((group, model) for model in models)
    print(f"[SCHEDULE] {group}: base then RL on CUDA {gpu}", flush=True)
print(f"[PROBE 2/2] GENERATE | detailed token heartbeats and save paths: {log_dir}", flush=True)
children = {}
restarts = {job: 0 for job in jobs}
positions = {job: 0 for job in jobs}
saved = {job: 0 for job in jobs}
started = time.monotonic()
initial = previous_total = None
last_display = 0.0
signal.signal(signal.SIGTERM, signal.default_int_handler)
try:
    while True:
        # Count only newline-committed records. Keep the cursor at the last complete
        # line so replacing a torn tail cannot skip a newly written answer. The
        # worker verifies their content, identity and full grid before success.
        for job in jobs:
            sample_path = output / job[0] / job[1] / "samples.jsonl"
            if sample_path.is_file():
                size = sample_path.stat().st_size
                if size < positions[job]:
                    positions[job] = saved[job] = 0
                if size > positions[job]:
                    with sample_path.open("rb") as samples:
                        samples.seek(positions[job])
                        while chunk := samples.read(1024 * 1024):
                            saved[job] += chunk.count(b"\n")
                            boundary = chunk.rfind(b"\n")
                            if boundary >= 0:
                                positions[job] = samples.tell() - len(chunk) + boundary + 1
        total = sum(saved.values())
        initial = total if initial is None else initial
        elapsed = time.monotonic() - started
        if total != previous_total or time.monotonic() - last_display >= 30:
            filled = min(24, total * 24 // 1792)
            counts = " | ".join(f"{g} {sum(saved[g, m] for m in models)}/896" for g in groups)
            eta = f"{elapsed / (total - initial) * (1792 - total) / 60:.1f}m" if total > initial else "…"
            print(f"[{'█'*filled}{'·'*(24-filled)}] {total/1792:6.2%} | {total}/1792 | {counts} | elapsed={elapsed/60:.1f}m ETA={eta}", flush=True)
            previous_total = total
            last_display = time.monotonic()

        for gpu in gpu_ids:
            if gpu in children:
                child, log, job, before, log_path = children[gpu]
                status = child.poll()
                if status is None:
                    continue
                log.close()
                del children[gpu]
                if status == 75:
                    # Exit 75 is emitted after the guarded attempt is durable.
                    sample_path = output / job[0] / job[1] / "samples.jsonl"
                    last_record = None
                    with sample_path.open("rb") as samples:
                        samples.seek(before)
                        for line in samples:
                            if line.strip():
                                last_record = line
                    if (last_record is None or json.loads(last_record)["termination_reason"] not in
                            {"repetition_guard", "answer_timeout", "no_token_timeout"} or restarts[job] >= 2):
                        raise SystemExit(f"Guarded restart limit reached or no new guarded record for {job}. Inspect {log_path}.")
                    restarts[job] += 1
                    queues[gpu].appendleft(job)
                    print(f"↻ [GUARDED RESUME] {job[0]}/{job[1]} | restart={restarts[job]}/2", flush=True)
                elif status:
                    with log_path.open("rb") as failed_log:
                        failed_log.seek(max(0, os.fstat(failed_log.fileno()).st_size - 12000))
                        tail = failed_log.read().decode(errors="replace").splitlines()
                    print("\n".join(tail[-12:]), file=sys.stderr, flush=True)
                    raise SystemExit(f"Worker {job[0]}/{job[1]} exited {status}. Rerun the same command to resume. Log: {log_path}")
                else:
                    print(f"✅ [SAVED] {job[0]}/{job[1]} | {output/job[0]/job[1]/'manifest.json'}", flush=True)
            if queues[gpu]:
                job = queues[gpu].popleft()
                log_path = log_dir / f"{job[0]}-{job[1]}.log"
                sample_path = output / job[0] / job[1] / "samples.jsonl"
                # Start the restart proof at a complete-record boundary so a torn
                # preexisting final row cannot skew the offset after recovery.
                before = 0
                if sample_path.exists():
                    with sample_path.open("rb") as samples:
                        for line in samples:
                            if line.endswith(b"\n"):
                                before = samples.tell()
                command = [sys.executable, "-u", str(worker), "--group", job[0], "--model", job[1], "--output", str(output)]
                log = log_path.open("a", buffering=1)
                log.write(f"\n[LAUNCH] GPU {gpu} | pid={os.getpid()} | unix={time.time():.0f}\n")
                child = subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"},
                                         stdout=log, stderr=subprocess.STDOUT, pass_fds=(run_lock.fileno(),))
                children[gpu] = child, log, job, before, log_path
                print(f"▶ [WORKER] {job[0]}/{job[1]} | CUDA {gpu} | {log_path}", flush=True)
        if not children and not any(queues.values()):
            break
        time.sleep(0.25)
except KeyboardInterrupt:
    print("\n[INTERRUPTED] Saved answers are retained. Repeat the command to resume.", flush=True)
    raise SystemExit(130)
finally:
    for child, log, *_ in children.values():
        if child.poll() is None:
            child.terminate()
    for child, log, *_ in children.values():
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        log.close()
    run_lock.close()
for group, model in jobs:
    manifest_path = output / group / model / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("complete") is not True or manifest.get("total_samples") != 448:
        raise RuntimeError(f"Incomplete worker: {manifest_path}")
print(f"✅ [GENERATION COMPLETE] 100% | 1792/1792 attempts | {output}", flush=True)

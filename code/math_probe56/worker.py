"""Run one probe cohort through the archived MATH generation and replay code."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--group", choices=("familiar", "transfer"), required=True)
parser.add_argument("--model", choices=("base", "rl"), required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--plan", action="store_true")
options = parser.parse_args()

probe = Path(__file__).resolve().parent
project = probe.parents[1]
root = probe.parent / "math_l4_v1"
frozen_manifest_bytes = (root / "bundle_manifest.json").read_bytes()
if hashlib.sha256(frozen_manifest_bytes).hexdigest() != "deebc68649df15c1280e36dad8a5d98f3a900bf292f0cde60976e067ca84ba32":
    raise ValueError("Unrecognized frozen MATH release.")
archive_hashes = json.loads(frozen_manifest_bytes)["files_sha256"]
for name in ("configs/math_l4.json", "scripts/evaluate.py", "scripts/verify_answers.py", "scripts/load_model.py",
             "scripts/fingerprint_model.py", "scripts/repetition_guard.py", "scripts/validate_guarded_sample.py"):
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != archive_hashes[name]:
        raise ValueError(f"Archived protocol changed: {name}")
cfg = json.loads((root / "configs/math_l4.json").read_text())
if os.environ.get("PROBE56_BASE_PATH"):
    cfg["model"]["path"] = str(Path(os.environ["PROBE56_BASE_PATH"]).expanduser().resolve())

if any(int(os.environ.get(name, str(expected))) != expected for name, expected in
       (("WORLD_SIZE", 1), ("LOCAL_WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0))):
    raise ValueError("Each probe worker requires a single visible GPU and a single process (no torchrun).")

selection_path = probe.parent / "math_l4_rl_split_v1/reference/selection.json"
selection_bytes = selection_path.read_bytes()
if hashlib.sha256(selection_bytes).hexdigest() != "6a47b48ca2a9884c0d45b524168a869f80332592fdecd34a29333789e1f14880":
    raise ValueError("Development checkpoint selection differs from the published selection.")
selection = json.loads(selection_bytes)
expected_model_identity = cfg["model"]["expected_identity"]
if selection["model_identity"] != expected_model_identity or selection["selected_step"] != 384:
    raise ValueError("Selected checkpoint does not match the fixed model.")
adapter_path = adapter_files = adapter_identity = selection_identity = None
if options.model == "rl":
    adapter_path = project / "models/rl_checkpoint384"
    adapter_hash = hashlib.sha256()
    adapter_files = {}
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        content = (adapter_path / filename).read_bytes()
        adapter_files[filename] = hashlib.sha256(content).hexdigest()
        adapter_hash.update(filename.encode())
        adapter_hash.update(content)
    adapter_identity = adapter_hash.hexdigest()
    selection_identity = selection["selection_id"]
    if adapter_files != selection["adapter_files"] or adapter_identity != selection["adapter_identity"]:
        raise ValueError("Exported LoRA weights/config differ from the dev-selected checkpoint.")

cohort_hashes = {}
seen_questions = set()
for group, prefix in (("familiar", "F"), ("transfer", "T")):
    cohort_path = probe / "data" / f"{group}.jsonl"
    content = cohort_path.read_bytes()
    cohort_hashes[group] = hashlib.sha256(content).hexdigest()
    items = [json.loads(line) for line in content.splitlines()]
    if len(items) != 28 or {item["id"] for item in items} != {f"{prefix}{i:02d}" for i in range(1, 29)}:
        raise ValueError(f"Expected 28 distinct {group} question IDs.")
    for item in items:
        normalized = " ".join(item["question"].casefold().split())
        if item["group"] != group or not normalized or normalized in seen_questions:
            raise ValueError(f"Malformed or duplicate question: {item['id']}")
        seen_questions.add(normalized)
    if group == options.group:
        data_path = cohort_path
        rows = [{"id": item["id"], "question": item["question"], "answer": str(item["gold_answer"]),
                 "group_id": group} for item in items]
dataset_sha256 = cohort_hashes[options.group]
dataset_manifest_sha256 = hashlib.sha256(json.dumps(cohort_hashes, sort_keys=True).encode()).hexdigest()
groups = [{"id": options.group, "label": options.group, "count": len(rows)}]
work_rows = rows
args = SimpleNamespace(model=options.model, split=options.group, samples=16, plan=options.plan,
                       resume=True, cache_only=False, num_shards=1, shard_index=0)
output = options.output.resolve() / options.group / options.model

# The frozen module is a top-level CLI. Reuse its code verbatim for settings, cache
# validation and guarded generation, replacing its original split/selection metadata.
# The bundle pin above fixes the source bytes and therefore the following boundaries.
evaluator_path = root / "scripts/evaluate.py"
source = evaluator_path.read_text()
imports = source[:source.index("parser = argparse.ArgumentParser(")]
settings_and_lock = source[source.index("verifier_path = root"):source.index('experiment_type = "math_l4_base_rl"')]
cache_and_generate = source[source.index("existing = {}"):]
metadata = """
code_hashes["probe_worker.py"] = hashlib.sha256(WORKER_PATH.read_bytes()).hexdigest()
experiment_type = "math_probe56"
protocol = {"dataset_sha256": dataset_sha256, "dataset_manifest_sha256": dataset_manifest_sha256,
            "n_samples": n_samples, "settings": settings, "code_hashes": code_hashes, "experiment_type": experiment_type}
protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
expected_metadata = {**protocol, "schema_version": 1, "model_label": args.model, "split": args.split,
                     "question_count": len(rows), "protocol_id": protocol_id, "config": cfg,
                     "dataset_path": str(data_path.relative_to(project)), "cohort_hashes": cohort_hashes,
                     "adapter_identity": adapter_identity, "adapter_files": adapter_files,
                     "adapter_path": str(adapter_path.relative_to(project)) if adapter_path else None,
                     "selection_identity": selection_identity, "path_base": "project_root",
                     "selection_path": str(selection_path.relative_to(project)) if adapter_path else None}
"""
# Before newline+fsync a JSONL record is uncommitted. Preserve the torn tail,
# then replay every committed record using its hash, seed and the legacy validator.
# Completed output stays immutable; only an incomplete matching manifest enters repair.
tail_refusal = 'raise ValueError("Interrupted final JSONL line: preserve the file, remove only its incomplete last line, then resume. No automatic overwrite.")'
tail_repair = '''
        if previous_manifest["complete"]:
            raise ValueError("A sealed sample file lost its final newline.")
        boundary = sample_bytes.rfind(b"\\n") + 1
        tail = sample_bytes[boundary:]
        with (output / f"interrupted-{time.time_ns()}.partial").open("xb") as backup:
            backup.write(tail)
            backup.flush()
            os.fsync(backup.fileno())
        with samples_path.open("r+b") as checkpoint:
            checkpoint.truncate(boundary)
            os.fsync(checkpoint.fileno())
        sample_bytes = sample_bytes[:boundary]
        print(f"[RECOVERY] Preserved {len(tail)} uncommitted bytes; retrying the interrupted sample.", flush=True)
'''
digest_check = '''
        claimed_hash = saved.pop("record_sha256", None)
        calculated_hash = hashlib.sha256(json.dumps(saved, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if claimed_hash != calculated_hash:
            raise ValueError("Committed sample digest mismatch; preserve the existing output.")
'''
digest_save = '''
            sample["record_sha256"] = hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
'''
for needle, replacement in (
    (tail_refusal, tail_repair),
    ("        key = (saved[", digest_check + "        key = (saved["),
    ("            stream.write(json.dumps(sample,", digest_save + "            stream.write(json.dumps(sample,"),
    ('"path_base": "code_root"', '"path_base": "project_root"'),
):
    if cache_and_generate.count(needle) != 1:
        raise RuntimeError("Frozen evaluation extension boundary mismatch.")
    cache_and_generate = cache_and_generate.replace(needle, replacement, 1)
worker_code = compile(imports + settings_and_lock + metadata + cache_and_generate, str(evaluator_path), "exec")

if not options.plan:
    output.parent.mkdir(parents=True, exist_ok=True)
    # Protect the initial model load before the original per-directory lock exists.
    outer_lock = (output.parent / f".{options.model}.worker.lock").open("a")
    fcntl.flock(outer_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if output.exists() and not (output / "manifest.json").exists():
        leftovers = {p.name for p in output.iterdir()}
        if not leftovers <= {".evaluation.lock", "manifest.json.tmp"}:
            raise ValueError(f"Unrecognized partial output with no identity: {output}")
        output.rename(output.with_name(f"{output.name}.incomplete-{time.time_ns()}"))
namespace = {**globals(), "__file__": str(evaluator_path), "__name__": "__main__", "WORKER_PATH": Path(__file__).resolve()}
exec(worker_code, namespace)

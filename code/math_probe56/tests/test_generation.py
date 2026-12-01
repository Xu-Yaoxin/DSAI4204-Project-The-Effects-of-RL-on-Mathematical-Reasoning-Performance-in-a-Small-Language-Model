"""CPU regression test of the production worker, with a real streamed fixture and disk checkpoints."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

probe = Path(__file__).resolve().parents[1]
legacy = probe.parent / "math_l4_v1"
if sys.argv[1:2] == ["--fixture-worker"]:
    _, _, worker_name, group, label, output_name, successes = sys.argv
    # Reuse the original evaluator's threaded CPU producer and token objects.
    fixture = legacy / "tests/test_evaluation.py"
    fixture_namespace = {"__file__": str(fixture)}
    exec(fixture.read_text().split("with tempfile.TemporaryDirectory(", 1)[0], fixture_namespace)
    fixture_state = fixture_namespace["producer_state"]
    fixture_state.update(plans=[{"tokens": [731, 248044]}] * int(successes), fail_call=int(successes) + 1)
    config = json.loads((legacy / "configs/math_l4.json").read_text())
    selection = json.loads((probe.parent / "math_l4_rl_split_v1/reference/selection.json").read_text())
    identity = {"model_identity": config["model"]["expected_identity"], "model_files": {"fixture": "cpu-test-only"}}
    versions = {}
    for package in ("torch", "transformers", "peft", "accelerate", "datasets", "trl", "safetensors",
                    "flash-linear-attention", "fla-core", "causal-conv1d"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    loaded = {**identity, "tokenizer": fixture_namespace["Tokenizer"](), "package_versions": versions,
              "adapter_identity": selection["adapter_identity"] if label == "rl" else None,
              "model": SimpleNamespace(generate=fixture_namespace["produce"], config=SimpleNamespace(max_position_embeddings=262144))}
    torch_stub = MagicMock()
    torch_stub.cuda.get_device_name.return_value = "CPU test fixture"
    torch_stub.cuda.max_memory_allocated.return_value = 0
    transformers_stub = SimpleNamespace(MaxTimeCriteria=fixture_namespace["Criterion"], set_seed=MagicMock())
    original_run = runpy.run_path
    # The worker already hashes the production loader source and real exported adapter.
    paths = {"load_model.py": loaded, "fingerprint_model.py": identity}
    with patch("runpy.run_path", side_effect=lambda path, **kw: paths[Path(path).name]), \
         patch.dict(sys.modules, {"torch": torch_stub, "transformers": transformers_stub}), \
         patch.object(sys, "argv", [worker_name, "--group", group, "--model", label, "--output", output_name]):
        original_run(worker_name, run_name="__main__")
    raise SystemExit(0)

with tempfile.TemporaryDirectory(prefix="probe56-generation-") as temporary:
    project = Path(temporary) / "project"
    package = project / "code/math_probe56"
    (package / "data").mkdir(parents=True)
    for name in ("worker.py", "generate.py"):
        shutil.copyfile(probe / name, package / name)
    (package.parent / "math_l4_v1").symlink_to(legacy, target_is_directory=True)
    (package.parent / "math_l4_rl_split_v1").symlink_to(probe.parent / "math_l4_rl_split_v1", target_is_directory=True)
    (project / "models").symlink_to(probe.parents[1] / "models", target_is_directory=True)
    for group, prefix in (("familiar", "F"), ("transfer", "T")):
        records = [{"id": f"{prefix}{j:02d}", "question": f"Compute the {group} quantity {j}.", "gold_answer": "731",
                    "group": group, "reference_solution": "GOLD_CANARY", "methods": ["GOLD_CANARY"]} for j in range(1, 29)]
        (package / "data" / f"{group}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    output = Path(temporary) / "inference"
    plan = subprocess.run([sys.executable, str(package / "generate.py"), "--plan", "--gpus", "0,1",
                           "--output", str(output)], capture_output=True, text=True)
    assert plan.returncode == 0 and "1792" in plan.stdout and not output.exists(), plan.stderr
    invalid = subprocess.run([sys.executable, str(package / "generate.py"), "--gpus", "1,1"], capture_output=True)
    assert invalid.returncode == 2

    for label in ("base", "rl"):
        worker = [sys.executable, str(Path(__file__).resolve()), "--fixture-worker", str(package / "worker.py"),
                  "familiar", label, str(output)]
        result = subprocess.run(worker + ["2"], capture_output=True, text=True)
        assert result.returncode != 0 and "fixture interruption" in result.stderr, result.stderr
        samples = output / "familiar" / label / "samples.jsonl"
        manifest = json.loads((samples.parent / "manifest.json").read_text())
        assert manifest["path_base"] == "project_root" and manifest["complete"] is False
        assert bool(manifest["adapter_identity"]) == (label == "rl")
        saved = samples.read_bytes()
        first, second = [json.loads(line) for line in saved.splitlines()]
        assert first["correct"] and first["termination_reason"] == "eos" and second["sample_index"] == 1
        assert first["sample_seed"] == int.from_bytes(hashlib.sha256(b"314159:F01:0").digest()[:4], "big")
        assert "GOLD_CANARY" not in str(first) and first["output_token_ids"] == [731, 248044]
        # Simulate process death halfway through a JSON record, then resume.
        with samples.open("ab") as stream:
            stream.write(b'{"id":"F01","sample_in')
        result = subprocess.run(worker + ["1"], capture_output=True, text=True)
        assert result.returncode != 0 and "fixture interruption" in result.stderr and "[RECOVERY]" in result.stdout, result.stderr
        restored = samples.read_bytes()
        assert restored.startswith(saved) and [json.loads(s)["sample_index"] for s in restored.splitlines()] == [0, 1, 2]
        assert next(samples.parent.glob("interrupted-*.partial")).read_bytes() == b'{"id":"F01","sample_in'
        # Raw reasoning text can be altered without affecting the numeric score:
        # the new per-record digest must still reject that corruption.
        samples.write_bytes(restored.replace(b'"raw_text": "<SPECIAL>', b'"raw_text": "Modified', 1))
        result = subprocess.run(worker + ["1"], capture_output=True, text=True)
        assert result.returncode != 0 and "Committed sample digest mismatch" in result.stderr, result.stderr
        samples.write_bytes(restored)
    # Archive/model identities and the entire paired probe grid are bound on resume.
    data = package / "data/transfer.jsonl"
    data.write_bytes(data.read_bytes().replace(b'quantity 1.', b'amount 1.', 1))
    result = subprocess.run(worker + ["1"], capture_output=True, text=True)
    assert result.returncode != 0 and "Cannot resume" in result.stderr, result.stderr
    # Isolate orchestration from generation cost. A substitute child requests a
    # restart after committing one guarded response, just as the frozen worker does.
    (package / "worker.py").write_text("""
import json, os, sys
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
group, model = args["--group"], args["--model"]
out = Path(args["--output"]) / group / model
out.mkdir(parents=True, exist_ok=True)
assert os.environ["CUDA_VISIBLE_DEVICES"] == {"familiar": "0", "transfer": "1"}[group]
samples = out / "samples.jsonl"
if not samples.exists():
    samples.write_text('{"termination_reason":"answer_timeout"}\\n')
    sys.exit(75)
if not (out / "manifest.json").is_file():
    with samples.open("a") as stream:
        stream.write('{"termination_reason":"eos"}\\n' * 447)
    (out / "manifest.json").write_text(json.dumps({"complete": True, "total_samples": 448}))
""")
    scheduled = Path(temporary) / "scheduler"
    command = [sys.executable, str(package / "generate.py"), "--gpus", "0,1", "--output", str(scheduled)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.count("GUARDED RESUME") == 4, result.stderr
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0 and "1792/1792" in result.stdout and "GUARDED RESUME" not in result.stdout, result.stderr
    assert all(len(file.read_bytes().splitlines()) == 448 for file in scheduled.glob("*/*/samples.jsonl"))
print("PASS | real threaded CPU generation, paired seeds, LoRA identity, sample-level resume, torn write and content drift")

"""Regression for paired metrics and blinded strategy labels using temporary synthetic outcomes."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

probe = Path(__file__).resolve().parents[1]
reference = probe.parent / "math_l4_rl_split_v1/reference"
original = json.loads((reference / "base_manifest.json").read_text())
selection = json.loads((reference / "selection.json").read_text())
pairs = [tuple(x["ids"]) for x in json.loads((probe / "data/condition_pairs.json").read_text())]
assert len(pairs) == 4
siblings = {a: b for pair in pairs for a, b in (pair, pair[::-1])}
bank = {q["id"]: q for g in ("familiar", "transfer")
        for q in map(json.loads, (probe / "data" / f"{g}.jsonl").read_text().splitlines())}

with tempfile.TemporaryDirectory(prefix="probe56-analysis-") as temp:
    run = Path(temp)
    analyze = [sys.executable, "-B", str(probe / "analyze.py"), "--output", temp]
    methods = [sys.executable, "-B", str(probe / "methods.py"), "--output", temp, "--labels", str(run / "labels.csv")]
    for group in ("familiar", "transfer"):
        for model, n_correct in (("base", 4), ("rl", 8)):
            records = []
            for qid, q in bank.items():
                if q["group"] != group:
                    continue
                count = 0 if qid.endswith("28") and model == "base" else n_correct
                for i in range(16):
                    answer = q["gold_answer"] if i < count else "999999"
                    if qid in siblings and 8 <= i < 8 + (1 if model == "base" else 2) + int(qid in {p[1] for p in pairs}):
                        answer = bank[siblings[qid]]["gold_answer"]
                    reason = {14: "answer_timeout", 15: "no_token_timeout"}.get(i, "eos")
                    if i >= 14:
                        answer = bank[siblings.get(qid, qid)]["gold_answer"]
                    # This actual v3 extraction failure is recognized by v4 at EOS.
                    response = f"#### Step 2: Simplify the expression\n#### {answer}"
                    score = dict(correct=False, reward=0.0, status="extraction_failed", extracted=None,
                                 truncated=False, format_compliant=False)
                    if reason != "eos":
                        unknown = reason == "no_token_timeout"
                        score.update(correct=None if unknown else False, reward=None if unknown else 0.0,
                                     status="unscored" if unknown else "timeout", format_compliant=None)
                    seed = int.from_bytes(hashlib.sha256(f"314159:{qid}:{i}".encode()).digest()[:4], "big")
                    row = dict(id=qid, group_id=group, answer=q["gold_answer"], question=q["question"], sample_index=i,
                               sample_seed=seed, termination_reason=reason, text=response, raw_text=response,
                               output_tokens=5, seconds=1.0, **score)
                    row["record_sha256"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                    records.append(row)
            shard = run / group / model
            shard.mkdir(parents=True)
            sample_bytes = "".join(json.dumps(r) + "\n" for r in records).encode()
            (shard / "samples.jsonl").write_bytes(sample_bytes)
            manifest = dict(model_label=model, split=group, complete=True, n_samples=16, total_samples=448,
                            question_count=28, protocol_id=f"synthetic-{group}", settings=original["settings"],
                            model_identity=selection["model_identity"], selection_identity=selection["selection_id"] if model == "rl" else None,
                            adapter_identity=selection["adapter_identity"] if model == "rl" else None,
                            samples_sha256=hashlib.sha256(sample_bytes).hexdigest(),
                            dataset_sha256=hashlib.sha256((probe / "data" / f"{group}.jsonl").read_bytes()).hexdigest())
            (shard / "manifest.json").write_text(json.dumps(manifest))
    # Reseal each corrupted grid so the test exercises independent completeness/ID validation.
    shard = run / "familiar/base"
    samples = shard / "samples.jsonl"
    seal = shard / "manifest.json"
    untouched, original_manifest = samples.read_bytes(), seal.read_bytes()
    lines = untouched.splitlines(keepends=True)
    for bad, message in ((lines[:-1], "incomplete 28"), (lines[:-1] + lines[:1], "duplicate or unexpected")):
        samples.write_bytes(b"".join(bad))
        manifest = json.loads(original_manifest)
        manifest["samples_sha256"] = hashlib.sha256(samples.read_bytes()).hexdigest()
        seal.write_text(json.dumps(manifest))
        result = subprocess.run(analyze, capture_output=True, text=True)
        assert result.returncode and message in result.stderr and not (run / "analysis").exists(), result.stderr
    samples.write_bytes(untouched)
    seal.write_bytes(original_manifest)
    subprocess.run(analyze, capture_output=True, check=True)
    analysis = run / "analysis"
    report = json.loads((analysis / "summary.json").read_text())
    assert report["sample_count"] == 1792 and report["scorer_version"] == "4.0.0"
    for group in report["groups"].values():
        assert group["observed_coverage"] == {"both": 27, "rl_only": 1}
        for k in (1, 4, 16):
            metric = group["metrics"][f"pass@{k}"]
            # Closed form for 4 and 8 successes; the 28th base question has none.
            base = 27/28 * (1 - math.comb(12, k) / math.comb(16, k))
            rl = 1 - math.comb(8, k) / math.comb(16, k)
            for key, value in (("base", base), ("rl", rl), ("delta", rl-base)):
                assert math.isclose(metric[key], value)
        assert math.isclose(group["metrics"]["pass@1"]["upper_if_unknown_succeeds"]["rl"], 9/16)
    difficulty = report["difficulty"]
    historical = (probe.parents[1] / difficulty["reference"]["source"]).read_bytes()
    frequencies = Counter(q["base"]["correct_count"] for q in map(json.loads, historical.splitlines()))
    assert hashlib.sha256(historical).hexdigest() == difficulty["reference"]["source_sha256"]
    assert difficulty["reference"]["item_counts_by_correct_attempts_0_to_16"] == [frequencies[i] for i in range(17)]
    assert difficulty["reference"]["correct_quartiles"] == [2, 6, 12]
    assert difficulty["reference"]["above_q3_count"] == 45 and difficulty["reference"]["base_zero_count"] == 29
    for group, prefix in (("familiar", "F"), ("transfer", "T")):
        assert difficulty["groups"][group] == {"median_base_correct": 4, "above_q3_ids": [], "zero_success_ids": [prefix+"28"]}
    for pair in report["condition_pairs"]:
        a, b = pair["ids"]
        assert (a, b) in pairs
        for model, hits, slip in (("base", 4, 1), ("rl", 8, 2)):
            assert pair[model]["correct_counts"] == {a: hits, b: hits}
            assert pair[model]["sibling_gold_counts"] == {a: slip, b: slip + 1}
            assert pair[model]["one_draw_per_item_joint_success_estimate"] == hits**2 / 256
    assert {tuple(p["ids"]) for p in report["condition_pairs"]} == set(pairs)
    scores = {(r["model"], r["id"], r["sample_index"]): r for r in map(json.loads, (analysis / "scores.jsonl").read_text().splitlines())}
    assert scores["base", "F01", 0]["raw_status"] == "extraction_failed" and scores["base", "F01", 0]["correct"] is True
    assert scores["base", "F01", 14]["correct"] is False and scores["base", "F01", 15]["correct"] is None
    packet = list(map(json.loads, (analysis / "review/blind_responses.jsonl").read_text().splitlines()))
    key = json.loads((analysis / "review_key.json").read_text())
    assert len(packet) == len(key) == 896 and set(key) == {r["blind_id"] for r in packet}
    assert all(set(r) == {"blind_id", "id", "question", "response", "routes"} and r["id"].startswith("F") for r in packet)
    assert len({(r["model"], r["id"], r["sample_index"]) for r in key.values()}) == 896

    with (analysis / "review/labels_template.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        fields, labels = reader.fieldnames, list(reader)
    for row in labels:
        joined = key[row["blind_id"]]
        i = joined["sample_index"]
        routes = list(bank[joined["id"]]["methods"])
        route = routes[i % 2] if joined["model"] == "base" else routes[0]
        row.update(primary_route="unclear" if joined["id"] == "F28" else route,
                   reasoning_validity="flawed" if i == 1 else "sound", evidence="Synthetic regression label.")
    for table, expected_error in ((labels[:-1], "All 896"), (labels[:-1] + labels[:1], "Duplicate or foreign"),
                                  ([{**labels[0], "primary_route": "undeclared_label"}] + labels[1:], "unsupported primary route"),
                                  (labels[::-1], None)):
        with (run / "labels.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
        result = subprocess.run(methods, capture_output=True, text=True)
        if expected_error:
            assert result.returncode and expected_error in result.stderr and not list(run.glob("methods-*.json")), result.stderr
        else:
            assert result.returncode == 0, result.stderr
    routes = json.loads(next(run.glob("methods-*.json")).read_text())
    summary = routes["summary"]["identifiable"]
    assert summary["paired_questions_with_two_eligible_responses_per_model"] == 27
    assert math.isclose(summary["mean_within_question_probability_of_different_routes"]["base"], 8/15)
    assert summary["mean_within_question_probability_of_different_routes"]["rl"] == 0
    assert summary["mean_empirical_total_variation"] == 0.5
    q = next(item for item in routes["questions"] if item["id"] == "F01")
    assert q["base"]["correct_sound_identifiable"]["n"] == 3 and q["rl"]["correct_sound_identifiable"]["n"] == 7
    assert math.isclose(q["correct_sound_identifiable"]["rl_minus_base_diversity"], -2/3)
    assert math.isclose(q["correct_sound_identifiable"]["empirical_total_variation"], 1/3)
    # Reuse the valid fixture with two items placed exactly at and just above Q3.
    (run / 'analysis').rename(run / 'first-analysis')
    revised_rows = []
    for line in untouched.splitlines():
        row = json.loads(line)
        threshold_cases = {'F01': 12, 'F02': 13}
        if row['id'] in threshold_cases and row['sample_index'] < threshold_cases[row['id']]:
            row['text'] = row['raw_text'] = '#### ' + row['answer']
            del row['record_sha256']
            row['record_sha256'] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        revised_rows.append(row)
    revised = ''.join(json.dumps(row) + '\n' for row in revised_rows).encode()
    samples.write_bytes(revised)
    manifest = json.loads(original_manifest)
    manifest['samples_sha256'] = hashlib.sha256(revised).hexdigest()
    seal.write_text(json.dumps(manifest))
    subprocess.run(analyze, capture_output=True, check=True)
    second_report = json.loads((run / 'analysis/summary.json').read_text())
    assert second_report['difficulty']['groups']['familiar']['above_q3_ids'] == ['F02']
    assert second_report['groups']['familiar']['questions'] == 28
print("PASS | paired scores, v4 termination semantics, four condition pairs, blinded route join, diversity, TV and invalid inputs")

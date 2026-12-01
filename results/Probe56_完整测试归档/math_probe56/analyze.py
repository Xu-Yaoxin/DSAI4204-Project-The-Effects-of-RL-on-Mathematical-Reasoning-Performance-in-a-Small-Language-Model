"""Score the complete paired 56-question run and export blinded familiar-question responses."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import tempfile

here = Path(__file__).resolve().parent
project = here.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=project / 'results/probe56', help='Completed generation directory.')
args = parser.parse_args()
run = args.output.resolve()
analysis = run / 'analysis'
if not run.is_dir():
    raise SystemExit(f'Missing generation directory: {run}')
lock = (run / '.analysis.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX)
reference = here.parent / 'math_l4_rl_split_v1/reference'
original = json.loads((reference / 'base_manifest.json').read_text())
selection = json.loads((reference / 'selection.json').read_text())
scorer = here.parent / 'math_l4_rescore_v4/scorer.py'
scorer_code = compile(scorer.read_bytes(), str(scorer), 'exec')
identity = {'scorer_sha256': hashlib.sha256(scorer.read_bytes()).hexdigest(),
            'analysis_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'shards': {}}
if identity['scorer_sha256'] != '414d13ede7303e34962be08107d3f7eae74e22279af018489735d6b306b05bcc':
    raise ValueError('Scorer bytes differ from the original v4 final-score manifest.')
pair_path = here / 'data/condition_pairs.json'
condition_pairs = json.loads(pair_path.read_text())
identity['condition_pairs_sha256'] = hashlib.sha256(pair_path.read_bytes()).hexdigest()
difficulty_bytes = (here / 'data/original_l4_difficulty.json').read_bytes()
identity['difficulty_reference_sha256'] = hashlib.sha256(difficulty_bytes).hexdigest()
difficulty_reference = json.loads(difficulty_bytes)
histogram = difficulty_reference['item_counts_by_correct_attempts_0_to_16']
original_counts = [c for c, n in enumerate(histogram) for _ in range(n)]
q1, median, q3 = statistics.quantiles(original_counts, n=4, method='inclusive')
difficulty = {'reference': {**difficulty_reference, 'n_questions': len(original_counts),
              'correct_quartiles': [q1, median, q3], 'base_zero_count': histogram[0],
              'above_q3_count': sum(c > q3 for c in original_counts)}, 'groups': {}}
bank = {}
manifests = {}
models = ['base', 'rl']
groups = ['familiar', 'transfer']
ks = (1, 4, 16)
for group in groups:
    data_path = here / 'data' / f'{group}.jsonl'
    for q in map(json.loads, data_path.read_text().splitlines()):
        bank[q['id']] = q
    for model in models:
        shard = run / group / model
        path = shard / 'manifest.json'
        manifest = json.loads(path.read_bytes())
        expected = {'model_label': model, 'split': group, 'complete': True, 'n_samples': 16,
                    'question_count': 28, 'total_samples': 448,
                    'dataset_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
                    'model_identity': selection['model_identity'],
                    'adapter_identity': selection['adapter_identity'] if model == 'rl' else None,
                    'selection_identity': selection['selection_id'] if model == 'rl' else None}
        for key, value in expected.items():
            if key not in manifest or manifest[key] != value:
                raise ValueError(f'{shard}: incompatible or incomplete {key}')
        actual_settings = {k: v for k, v in manifest['settings'].items() if k != 'package_versions'}
        frozen_settings = {k: v for k, v in original['settings'].items() if k != 'package_versions'}
        if actual_settings != frozen_settings:
            raise ValueError(f'{shard}: generation settings differ from the original 16-sample evaluation')
        with (shard / 'samples.jsonl').open('rb') as stream:
            raw_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if raw_digest != manifest['samples_sha256']:
            raise ValueError(f'{shard}: sample file differs from its completion manifest')
        identity['shards'][f'{group}/{model}'] = {
            'samples_sha256': raw_digest, 'manifest_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        manifests[group, model] = manifest
    if manifests[group, 'base']['protocol_id'] != manifests[group, 'rl']['protocol_id']:
        raise ValueError(f'{group}: Base and RL used different protocols')
if any(m['settings'] != manifests['familiar', 'base']['settings'] for m in manifests.values()):
    raise ValueError('Runtime or sampling settings differ between shards')
if analysis.exists():
    ready = json.loads((analysis / 'ready.json').read_bytes())
    if ready['identity'] != identity:
        raise ValueError('The analysis directory is from a different generation or scoring version. Preserve it under another name before re-analysis.')
    for name, checksum in ready['files'].items():
        with (analysis / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != checksum:
                raise ValueError(f'{name} changed since analysis. Preserve your edits before restoring the original.')
    print(f'✅ [CACHED] {analysis / "report.md"}')
    raise SystemExit(0)

samples = {}
blind_texts = {}
blind_keys = {}
for group in groups:
    for model in models:
        shard = run / group / model
        expected_keys = {(qid, i) for qid, q in bank.items() if q['group'] == group for i in range(16)}
        actual_keys = set()
        with (shard / 'samples.jsonl').open(encoding='utf-8') as source:
            for line in source:
                row = json.loads(line)
                qid, index = row['id'], row['sample_index']
                key = (qid, index)
                if key not in expected_keys or key in actual_keys or type(index) is not int:
                    raise ValueError(f'{shard}: duplicate or unexpected sample {key}')
                actual_keys.add(key)
                question = bank[qid]
                seed = int.from_bytes(hashlib.sha256(f'314159:{qid}:{index}'.encode()).digest()[:4], 'big')
                if (row['sample_seed'] != seed or row['answer'] != question['gold_answer']
                        or row['question'] != question['question'] or row['group_id'] != group):
                    raise ValueError(f'{shard}: paired seed or question/gold mismatch at {key}')
                reason = row['termination_reason']
                if reason == 'eos':
                    state = {'SCORE_INPUT': [row]}
                    exec(scorer_code, state)
                    if state['SCORER_VERSION'] != '4.0.0':
                        raise ValueError('Unexpected scorer version')
                    score = state['SCORE_OUTPUT'][0]
                elif reason in {'context_limit', 'repetition_guard', 'no_token_timeout', 'answer_timeout'}:
                    score = {k: row[k] for k in ('correct', 'reward', 'status', 'extracted', 'format_compliant', 'truncated')}
                    expected_correct = False if reason == 'answer_timeout' else None
                    if score['correct'] is not expected_correct:
                        raise ValueError(f'{shard}: invalid termination score at {key}')
                else:
                    raise ValueError(f'{shard}: invalid termination reason at {key}')
                sample = dict(id=qid, sample_index=index, sample_seed=seed, group=group, model=model,
                              termination_reason=reason, raw_status=row['status'], output_tokens=row['output_tokens'],
                              seconds=row['seconds'], **score)
                samples[model, qid, index] = sample
                if group == 'familiar':
                    seed_text = f'{manifests[group, model]["samples_sha256"]}:{model}:{qid}:{index}'
                    blind_id = hashlib.sha256(seed_text.encode()).hexdigest()[:24]
                    if blind_id in blind_keys:
                        raise ValueError('Blind ID collision')
                    blind_texts[blind_id] = dict(blind_id=blind_id, id=qid, question=question['question'],
                                                 response=row['text'], routes=question['methods'])
                    blind_keys[blind_id] = dict(model=model, id=qid, sample_index=index, correct=score['correct'])
        if actual_keys != expected_keys:
            raise ValueError(f'{shard}: incomplete 28 × 16 grid')
        print(f'[V4] {group}/{model} | 448/448')
per_question = []
for qid, q in bank.items():
    record = {key: q[key] for key in ('id', 'group', 'family', 'variant')}
    for model in models:
        draws = [samples[model, qid, i] for i in range(16)]
        correct = sum(x['correct'] is True for x in draws)
        unknown = sum(x['correct'] is None for x in draws)
        stats = dict(correct=correct, unknown=unknown,
                     terminations=dict(Counter(x['termination_reason'] for x in draws)),
                     statuses=dict(Counter(x['status'] for x in draws)))
        for k in ks:
            stats[f'pass@{k}'] = 1 - math.comb(16 - correct, k) / math.comb(16, k)
            stats[f'upper@{k}'] = 1 - math.comb(16 - correct - unknown, k) / math.comb(16, k)
        record[model] = stats
    per_question.append(record)
summary = {}
report = ['# Probe 56 · Base / checkpoint-384', '',
          '| Group | Metric | Base | RL | RL − Base (pp) | 95% family-bootstrap interval (pp) |',
          '|---|---|---:|---:|---:|---:|']
family_detail = []
for group in groups:
    rows = [r for r in per_question if r['group'] == group]
    family_names = sorted({r['family'] for r in rows})
    family_means = {}
    for family in family_names:
        members = [r for r in rows if r['family'] == family]
        values = {}
        for k in ks:
            metric = f'pass@{k}'
            values[metric] = {m: statistics.mean(r[m][metric] for r in members) for m in models}
            values[metric]['delta'] = values[metric]['rl'] - values[metric]['base']
        family_means[family] = values
        family_detail.append({'group': group, 'family': family, 'questions': len(members), 'metrics': values})
    rng = random.Random(42)
    draws = [rng.choices(family_names, k=len(family_names)) for i in range(2000)]
    metrics = {}
    for k in ks:
        metric = f'pass@{k}'
        estimates = {m: statistics.mean(r[m][metric] for r in rows) for m in models}
        upper = {m: statistics.mean(r[m][f'upper@{k}'] for r in rows) for m in models}
        delta = estimates['rl'] - estimates['base']
        boot = sorted(statistics.mean(family_means[f][metric]['delta'] for f in sample) for sample in draws)
        interval = []
        for p in (.025, .975):
            pos = (len(boot) - 1) * p
            lo = math.floor(pos)
            interval.append(boot[lo] + (pos - lo) * (boot[lo + 1] - boot[lo]))
        metrics[metric] = dict(**estimates, delta=delta, delta_ci95=interval, upper_if_unknown_succeeds=upper,
                               delta_unknown_bounds=[estimates['rl'] - upper['base'], upper['rl'] - estimates['base']])
        report.append(f'| {group} | {metric} | {estimates["base"]:.2%} | {estimates["rl"]:.2%} | {100*delta:+.2f} | [{100*interval[0]:+.2f}, {100*interval[1]:+.2f}] |')
    coverage = Counter()
    for r in rows:
        base_hit, rl_hit = (r[m]['correct'] > 0 for m in models)
        coverage['both' if base_hit and rl_hit else 'base_only' if base_hit else 'rl_only' if rl_hit else 'neither'] += 1
    diagnostics = {}
    for model in models:
        subset = [v for v in samples.values() if v['group'] == group and v['model'] == model]
        diagnostics[model] = dict(attempts=len(subset), confirmed_correct=sum(s['correct'] is True for s in subset),
                                  terminations=dict(Counter(s['termination_reason'] for s in subset)),
                                  statuses=dict(Counter(s['status'] for s in subset)))
    summary[group] = dict(questions=28, metrics=metrics, observed_coverage=dict(coverage), diagnostics=diagnostics)
report += ['', 'Each row compares models on the same 28 questions. The 2,000 paired whole-family resamples use seed 42 and four families per group. Intervals are exploratory. Unknown stops contribute zero confirmed successes and remain in the denominator. See summary.json for sensitivity bounds and termination counts.',
           '', '## Results by family', '', '| Group | Family | Base pass@1 | RL pass@1 | Base pass@16 | RL pass@16 |',
           '|---|---|---:|---:|---:|---:|']
for r in family_detail:
    a, b = r['metrics']['pass@1'], r['metrics']['pass@16']
    report.append(f'| {r["group"]} | {r["family"]} | {a["base"]:.2%} | {a["rl"]:.2%} | {b["base"]:.2%} | {b["rl"]:.2%} |')
report += ['', '## Observed difficulty relative to the historical Level 4 test set', '',
           f'Base correct attempts out of 16 across the {len(original_counts)} historical problems: quartiles {q1:g}, {median:g}, {q3:g}.',
           'All 56 questions contribute to the primary comparison. These flags use Base outcomes only.', '',
           '| Group | Median Base correct /16 | Above historical Q3 | Zero Base successes |',
           '|---|---:|---|---|']
for group in groups:
    rows = [r for r in per_question if r['group'] == group]
    base_median = statistics.median(r['base']['correct'] for r in rows)
    high = [r['id'] for r in rows if r['base']['correct'] > q3]
    zero = [r['id'] for r in rows if r['base']['correct'] == 0]
    difficulty['groups'][group] = {'median_base_correct': base_median, 'above_q3_ids': high, 'zero_success_ids': zero}
    report.append(f'| {group} | {base_median:g} | {", ".join(high) or "none"} | {", ".join(zero) or "none"} |')
report += ['', 'Inspect the termination and scoring counts for a low-scoring item. The historical test set and the new topic mix differ.']
report += ['', '## Controlled condition changes', '',
           '| Pair | Model | Correct on A (/16) | Correct on B (/16) | A gives B’s gold (/16) | B gives A’s gold (/16) |',
           '|---|---|---:|---:|---:|---:|']
pair_results = []
for pair in condition_pairs:
    a, b = pair['ids']
    result = dict(pair)
    for model in models:
        counts = {}
        sibling_answers = {}
        for current, sibling in ((a, b), (b, a)):
            responses = [samples[model, current, i] for i in range(16)]
            counts[current] = sum(r['correct'] is True for r in responses)
            sibling_gold = Fraction(bank[sibling]['gold_answer'])
            sibling_answers[current] = sum(r['termination_reason'] == 'eos' and r['extracted'] is not None
                                           and Fraction(r['extracted']) == sibling_gold for r in responses)
        result[model] = {'correct_counts': counts, 'sibling_gold_counts': sibling_answers,
                         'both_solved_within_16': all(counts.values()),
                         'one_draw_per_item_joint_success_estimate': counts[a]*counts[b]/256}
        report.append(f'| {a}/{b} | {model} | {counts[a]} | {counts[b]} | {sibling_answers[a]} | {sibling_answers[b]} |')
    pair_results.append(result)
report += ['', 'Sibling-gold counts measure a specific wrong numerical answer. Read the work to distinguish a copied procedure from arithmetic error or chance.']
report += ['', '## Solution methods', '',
           'The blinded packet contains all 896 familiar-question responses, including unsuccessful attempts. Label each primary route and the validity of the visible reasoning before estimating route diversity. The question bank specifies observable signals for each route.']
stage = Path(tempfile.mkdtemp(prefix='.analysis-', dir=run))
try:
    (stage / 'review').mkdir()
    (stage / 'summary.json').write_text(json.dumps(dict(scorer_version='4.0.0', sample_count=len(samples),
        groups=summary, families=family_detail, condition_pairs=pair_results, difficulty=difficulty), indent=2) + '\n')
    for filename, records in [('per_question.jsonl', per_question), ('scores.jsonl', samples.values()),
                              ('review/blind_responses.jsonl', [blind_texts[b] for b in sorted(blind_texts)])]:
        with (stage / filename).open('w', encoding='utf-8') as output:
            for record in records:
                print(json.dumps(record, ensure_ascii=False), file=output)
    (stage / 'review_key.json').write_text(json.dumps(blind_keys) + '\n')
    with (stage / 'review/labels_template.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['blind_id', 'primary_route', 'reasoning_validity', 'evidence'])
        for blind_id in sorted(blind_texts):
            writer.writerow([blind_id, '', '', ''])
    (stage / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    files = {p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.rglob('*') if p.is_file()}
    (stage / 'ready.json').write_text(json.dumps({'identity': identity, 'files': files}, indent=2) + '\n')
    stage.rename(analysis)
finally:
    if stage.exists():
        shutil.rmtree(stage)
print(f'✅ [SAVED] {analysis / "report.md"} | 1,792 scored | 896 blinded')

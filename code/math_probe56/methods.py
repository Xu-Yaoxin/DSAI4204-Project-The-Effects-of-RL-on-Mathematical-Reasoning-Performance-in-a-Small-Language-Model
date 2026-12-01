"""Join blinded method labels and compare strategies within each familiar question."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import io
import tempfile

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=here.parents[1] / 'results/probe56')
parser.add_argument('--labels', required=True, type=Path, help='Completed copy of review/labels_template.csv.')
args = parser.parse_args()
run = args.output.resolve()
analysis = run / 'analysis'
ready = json.loads((analysis / 'ready.json').read_bytes())
for name in ('review_key.json', 'review/blind_responses.jsonl'):
    if hashlib.sha256((analysis / name).read_bytes()).hexdigest() != ready['files'][name]:
        raise ValueError(f'Blind packet changed since scoring: {name}')
key = json.loads((analysis / 'review_key.json').read_bytes())
rubrics = {r['id']: r['routes'] for r in map(json.loads, (analysis / 'review/blind_responses.jsonl').read_text().splitlines())}
labels_bytes = args.labels.read_bytes()
with io.StringIO(labels_bytes.decode('utf-8-sig'), newline='') as source:
    reader = csv.DictReader(source)
    if reader.fieldnames != ['blind_id', 'primary_route', 'reasoning_validity', 'evidence']:
        raise ValueError('Use the four columns from labels_template.csv.')
    labels = {}
    for row in reader:
        if None in row or None in row.values():
            raise ValueError('Malformed CSV row. Quote evidence containing commas or line breaks.')
        blind_id = row['blind_id'].strip()
        if blind_id in labels or blind_id not in key:
            raise ValueError(f'Duplicate or foreign blind_id: {blind_id}')
        qid = key[blind_id]['id']
        route, validity, evidence = [row[k].strip() for k in ('primary_route', 'reasoning_validity', 'evidence')]
        if (route not in rubrics[qid] and route not in ('unclear', 'mixed')
                and not re.fullmatch(r'other:[a-z][a-z0-9_]{1,63}', route)):
            raise ValueError(f'{blind_id}: incomplete or unsupported primary route {route!r}')
        if validity not in ('sound', 'flawed', 'insufficient') or not evidence:
            raise ValueError(f'{blind_id}: supply a reasoning-validity label and the step supporting your decision.')
        labels[blind_id] = {**key[blind_id], 'route': route, 'validity': validity}
if set(labels) != set(key) or len(key) != 896:
    raise ValueError(f'All 896 familiar responses must be labeled; received {len(labels)}.')
questions = []
for qid in sorted(rubrics):
    q = {'id': qid}
    for model in ('base', 'rl'):
        subset = [v for v in labels.values() if v['id'] == qid and v['model'] == model]
        if len(subset) != 16:
            raise ValueError(f'{qid}/{model}: expected 16 annotations')
        q[model] = {
            'all_primary_labels': dict(Counter(r['route'] for r in subset)),
            'reasoning_validity': dict(Counter(r['validity'] for r in subset)),
            'numeric_correct_and_sound': sum(r['correct'] is True and r['validity'] == 'sound' for r in subset)}
        for condition in ('identifiable', 'correct_sound_identifiable'):
            eligible = [r for r in subset if r['route'] not in ('unclear', 'mixed')]
            if condition == 'correct_sound_identifiable':
                eligible = [r for r in eligible if r['correct'] is True and r['validity'] == 'sound']
            counts = Counter(r['route'] for r in eligible)
            n = len(eligible)
            # Drawing two different observed responses removes same-sample collisions.
            probability = 1 - sum(c*(c-1) for c in counts.values()) / (n*(n-1)) if n >= 2 else None
            q[model][condition] = {'n': n, 'counts': dict(counts), 'observed_routes': len(counts),
                                   'different_route_probability': probability}
    for condition in ('identifiable', 'correct_sound_identifiable'):
        a, b = q['base'][condition], q['rl'][condition]
        if min(a['n'], b['n']) < 2:
            q[condition] = None
            continue
        methods = a['counts'].keys() | b['counts'].keys()
        tv = sum(abs(a['counts'].get(m, 0)/a['n'] - b['counts'].get(m, 0)/b['n']) for m in methods) / 2
        q[condition] = {'empirical_total_variation': tv, 'rl_minus_base_diversity':
                        b['different_route_probability'] - a['different_route_probability']}
    questions.append(q)
summary = {}
for condition in ('identifiable', 'correct_sound_identifiable'):
    paired = [q for q in questions if q[condition] is not None]
    summary[condition] = {
        'paired_questions_with_two_eligible_responses_per_model': len(paired),
        'eligible_responses_out_of_448': {m: sum(q[m][condition]['n'] for q in questions) for m in ('base', 'rl')},
        'mean_within_question_probability_of_different_routes': {
            m: statistics.mean(q[m][condition]['different_route_probability'] for q in paired) if paired else None
            for m in ('base', 'rl')},
        'mean_rl_minus_base_diversity': statistics.mean(q[condition]['rl_minus_base_diversity'] for q in paired) if paired else None,
        'mean_empirical_total_variation': statistics.mean(q[condition]['empirical_total_variation'] for q in paired) if paired else None}
payload = {'completed_labels': 896, 'unique_questions': 28,
           'label_file_sha256': hashlib.sha256(labels_bytes).hexdigest(),
           'analysis_key_sha256': ready['files']['review_key.json'],
           'numeric_correct_and_sound_out_of_448': {m: sum(q[m]['numeric_correct_and_sound'] for q in questions)
                                                    for m in ('base', 'rl')},
           'summary': summary, 'questions': questions}
content = json.dumps(payload, indent=2) + '\n'
result = run / f'methods-{payload["label_file_sha256"][:12]}.json'
with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=run, delete=False) as out:
    out.write(content)
    staged = Path(out.name)
staged.replace(result)
print(json.dumps(summary, indent=2))
print(f'✅ [SAVED] {result}')

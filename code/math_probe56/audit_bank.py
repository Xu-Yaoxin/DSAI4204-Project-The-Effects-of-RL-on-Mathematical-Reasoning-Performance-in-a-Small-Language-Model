"""Check the probe against the actual training ledger, original splits and v4 scalar scorer."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import runpy

here = Path(__file__).resolve().parent
project = here.parents[1]
original = here.parent / 'math_l4_v1'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--details', action='store_true', help='Print nearest training stem, training anchors and screen hits.')
args = parser.parse_args()
split = original / 'data/processed'
train_file = split / 'train.jsonl'
train_hash = hashlib.sha256(train_file.read_bytes()).hexdigest()
if train_hash != 'ea06789b7016b0a2ec375384b56a03bf09ab72a5299dc1b877048b129cecf2e8':
    raise ValueError('The 512-question training split differs from the checkpoint source.')
train = {r['id']: r for r in map(json.loads, train_file.read_text().splitlines())}
ledger = project / 'models/rl_checkpoint384/resume_audit.rank-0.jsonl'
seal = json.loads((ledger.parent / 'resume_state.json').read_text())
if hashlib.sha256(ledger.read_bytes()).hexdigest() != seal['audits']['0']['sha256'] or seal['step'] != 384:
    raise ValueError('Training ledger differs from the checkpoint seal.')
exposure = Counter()
mixed = Counter()
for line in ledger.open(encoding='utf-8'):
    row = json.loads(line)
    exposure[row['question_id']] += 1
    mixed[row['question_id']] += row['mixed_rewards']
if len(train) != 512 or exposure != Counter(dict.fromkeys(train, 3)):
    raise ValueError('The checkpoint training ledger and the declared 512 training questions disagree.')
seen_hashes = set(json.loads((original / 'provenance/history_exclusions.json').read_text())['excluded_normalized_question_sha256'])
for source in [original / 'provenance/eligible_pool.jsonl', *split.glob('*.jsonl')]:
    for line in source.open(encoding='utf-8'):
        seen_hashes.add(json.loads(line)['normalized_question_sha256'])
training_tokens = {qid: set(re.findall(r'[a-z]+|\d+', row['question'].lower())) for qid, row in train.items()}
questions = []
for group, prefix in [('familiar', 'F'), ('transfer', 'T')]:
    path = here / 'data' / f'{group}.jsonl'
    rows = list(map(json.loads, path.read_text().splitlines()))
    families = Counter(r['family'] for r in rows)
    if (len(rows) != 28 or {r['id'] for r in rows} != {f'{prefix}{i:02}' for i in range(1, 29)}
            or len(families) != 4 or set(families.values()) != {7}):
        raise ValueError(f'{group} must contain exactly 4 × 7 items with the declared IDs')
    for row in rows:
        qid = row['id']
        for field in ('question', 'gold_answer', 'reference_solution', 'family', 'variant', 'difficulty_basis'):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f'{qid} has invalid {field}')
        if row['group'] != group or not re.fullmatch(r'-?\d+(?:/\d+)?', row['gold_answer']):
            raise ValueError(f'{qid} has invalid group or gold answer')
        Fraction(row['gold_answer'])
        routes = row['methods']
        reserved = {'other', 'unclear', 'mixed'}
        if (not isinstance(routes, dict) or len(routes) < (2 if group == 'familiar' else 1) or reserved.intersection(routes)
                or any(not re.fullmatch('[a-z][a-z0-9_]*', k) or not isinstance(v, str) or not v.strip()
                       for k, v in routes.items())):
            raise ValueError(f'{qid} requires distinct identifiable routes')
        anchors = row['train_ids']
        if (not isinstance(anchors, list) or len(set(anchors)) != len(anchors)
                or bool(anchors) != (group == 'familiar') or not set(anchors) <= set(train)):
            raise ValueError(f'{qid} training anchors disagree with the checkpoint ledger')
        if anchors and not any(mixed[identifier] for identifier in anchors):
            raise ValueError(f'{qid} has no anchor with a recorded mixed-reward group')
        normalized = ' '.join(row['question'].casefold().split())
        digest = hashlib.sha256(normalized.encode()).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f'{qid} duplicates a prior or probe question')
        seen_hashes.add(digest)
        if args.details:
            tokens = set(re.findall(r'[a-z]+|\d+', normalized))
            nearest = max((len(tokens & t) / len(tokens | t), identifier) for identifier, t in training_tokens.items())
            print(f'{qid} | {row["variant"]} | nearest train {nearest[1]} (token Jaccard {nearest[0]:.2f})')
            print(f'    Difficulty: {row["difficulty_basis"]}')
            for anchor in anchors:
                print(f'    {anchor} | {exposure[anchor]} exposures, {mixed[anchor]} mixed-reward groups | {train[anchor]["question"]}')
    questions.extend(rows)
    print(f'[BANK] {group} | {dict(families)} | sha256={hashlib.sha256(path.read_bytes()).hexdigest()}')
by_id = {q['id']: q for q in questions}
pairs = json.loads((here / 'data/condition_pairs.json').read_text())
pair_ids = set()
pair_families = set()
for pair in pairs:
    a, b = (by_id[qid] for qid in pair['ids'])
    if (a['group'] != 'familiar' or b['group'] != 'familiar' or a['family'] != b['family']
            or a['family'] in pair_families or Fraction(a['gold_answer']) == Fraction(b['gold_answer'])
            or pair_ids.intersection(pair['ids']) or not pair['change'].strip()):
        raise ValueError(f'Invalid condition pair: {pair}')
    pair_ids.update(pair['ids'])
    pair_families.add(a['family'])
if len(pair_families) != 4:
    raise ValueError('Each familiar family needs one predeclared condition pair.')
examples = [{'answer': q['gold_answer'], 'text': '#### ' + q['gold_answer']} for q in questions]
v4 = runpy.run_path(str(here.parent / 'math_l4_rescore_v4/scorer.py'), init_globals={'SCORE_INPUT': examples})
if v4['SCORER_VERSION'] != '4.0.0' or not all(r['correct'] and r['format_compliant'] for r in v4['SCORE_OUTPUT']):
    raise ValueError('One or more gold answers do not round-trip through v4.')
patterns = json.loads((here / 'data/transfer_screen.json').read_text())
if set(patterns) != {q['family'] for q in questions if q['group'] == 'transfer'}:
    raise ValueError('Transfer family screen is out of sync with the bank.')
for family, spec in patterns.items():
    matches = [qid for qid, row in train.items() if re.search(spec['regex'], row['question'], re.I)]
    if set(matches) != set(spec['reviewed_hits']):
        raise ValueError(f'{family} screening hits changed: {matches}')
    print(f'[SCREEN] {family} | {len(matches)} training stems flagged and reviewed')
    if args.details:
        for qid in matches:
            print(f'    {qid} | {spec["reviewed_hits"][qid]} | {train[qid]["question"]}')
print('✅ [AUDIT] 56/56 | 512 training IDs verified against 1,536 reward groups | scalar keys accepted by v4')

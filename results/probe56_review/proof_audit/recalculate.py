"""Recalculate the proof audit against the archived v4 scores, retaining all 1,792 draws."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path

folder = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run', type=Path, default=Path.home() / 'Downloads/probe56')
parser.add_argument('--reviews', type=Path, default=folder / 'response_reviews.jsonl')
parser.add_argument('--output', type=Path, default=folder)
args = parser.parse_args()
manifest = json.loads((args.run / 'analysis/ready.json').read_bytes())
score_path = args.run / 'analysis/scores.jsonl'
assert hashlib.sha256(score_path.read_bytes()).hexdigest() == manifest['files']['scores.jsonl']
source_rows = {}
for shard, hashes in manifest['identity']['shards'].items():
    path = args.run / shard / 'samples.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes['samples_sha256']
    source_rows[shard + '/samples.jsonl'] = [
        (r['id'], r['sample_index'], r['sample_seed'], r['record_sha256'])
        for r in map(json.loads, path.read_text().splitlines())
    ]
scores = {(r['id'], r['model'], r['sample_index']+1): r for r in map(json.loads, score_path.read_text().splitlines())}
raw_reviews = list(map(json.loads, args.reviews.read_text().splitlines()))
reviews = {(r['id'],r['model'],r['attempt']):r for r in raw_reviews}
grid = {(f'{g}{i:02d}',m,n) for g in ('F','T') for i in range(1,29) for m in ('base','rl') for n in range(1,17)}
assert len(raw_reviews) == len(scores) == 1792 and set(scores) == set(reviews) == grid

by_question = defaultdict(list)
breakdowns = defaultdict(Counter)
changed = []
for key in sorted(grid):
    aid, model, attempt = key
    score, review = scores[key], reviews[key]
    assert score['sample_seed'] == scores[aid,'rl' if model=='base' else 'base',attempt]['sample_seed']
    assert (review['group'], review['v4_correct'], review['v4_extracted']) == (score['group'], score['correct'], score['extracted'])
    assert review['source'] == f"{score['group']}/{model}/samples.jsonl"
    assert review['source_line'] > 0
    assert source_rows[review['source']][review['source_line']-1] == (
        aid, attempt-1, score['sample_seed'], review['source_record_sha256'])
    assert review['sample_index'] == attempt-1 and review['sample_seed'] == score['sample_seed']
    assert review['v4_status'] == score['status'] and review['termination'] == score['termination_reason']
    verdict = review['verdict']
    assert verdict in ('solved','flawed_hit','insufficient_hit','uncertain','no_demonstrated_solution')
    assert isinstance(review['evidence'],str) and review['evidence'].strip()
    credited = score['correct'] is True
    solved = verdict == 'solved'
    weak_gold = review.get('public_gold_without_sound')
    assert weak_gold in (None,'flawed','insufficient')
    assert not (weak_gold and solved)
    if credited:
        assert verdict in ('solved','flawed_hit','insufficient_hit','uncertain')
    else:
        assert verdict not in ('flawed_hit','insufficient_hit')
    if solved and not credited:
        # Keep the recorded scorer event distinct from the mathematical reason the final narrative changed.
        loss = score['termination_reason'] if score['termination_reason'] != 'eos' else score['status']
        assert loss in ('answer_timeout','repetition_guard','no_token_timeout','context_limit',
                        'extraction_failed','ambiguous','incorrect')
    else:
        loss = None
    for group in (score['group'],'all'):
        b = breakdowns[group,model]
        b['requests'] += 1
        b['v4_hits'] += credited
        b['demonstrated_solutions'] += solved
        b['credited_sound'] += credited and solved
        b['credited_flawed'] += verdict == 'flawed_hit'
        b['credited_insufficient'] += verdict == 'insufficient_hit'
        b['unresolved_credited'] += credited and verdict == 'uncertain'
        b['uncertain_all'] += verdict == 'uncertain'
        b['uncertain_uncredited'] += not credited and verdict == 'uncertain'
        b['rescued'] += bool(loss)
        b['noncredited_without_confirmed_proof'] += not credited and not solved
        b['extra_explicit_flawed_gold'] += not credited and weak_gold == 'flawed'
        b['extra_explicit_insufficient_gold'] += not credited and weak_gold == 'insufficient'
        if loss:
            b['rescue_' + loss] += 1
    by_question[aid,model].append((int(credited),int(solved),int(credited and solved),int(verdict=='uncertain')))
    if credited != solved or weak_gold or verdict == 'uncertain':
        changed.append({'id':aid,'model':model,'attempt':attempt,'v4':score['status'],
                        'termination':score['termination_reason'],'review':verdict,
                        'review_evidence':review['evidence'],'extra_gold_claim':weak_gold})

question_rows = []
metrics = defaultdict(list)
for aid in sorted({q for q,m,n in grid}):
    group = scores[aid,'base',1]['group']
    row = {'id':aid,'group':group}
    for model in ('base','rl'):
        draws = by_question[aid,model]
        assert len(draws)==16
        totals = [sum(col) for col in zip(*draws)]
        before, after, keep, unresolved = totals
        for name, total in [('v4',before),('proof',after),('credited_sound',keep),('unresolved',unresolved)]:
            row[model+'_'+name+'_of_16'] = total
        row[model+'_rescued'] = after-keep
        row[model+'_removed'] = before-keep
        for label,c in [('v4',before),('proof',after),('credited_sound',keep),('proof_plus_uncertain',after+unresolved)]:
            for k in (1,4,16):
                estimate = 1-Fraction(comb(16-c,k),comb(16,k))
                for cohort in (group,'all'):
                    metrics[cohort,model,label,k].append(estimate)
    question_rows.append(row)

summary = {'labels_sha256':hashlib.sha256(args.reviews.read_bytes()).hexdigest(),
           'v4_scores_sha256':manifest['files']['scores.jsonl'], 'cohorts':{}}
for group in ('familiar','transfer','all'):
    block = {}
    for model in ('base','rl'):
        b = breakdowns[group,model]
        assert b['v4_hits'] == b['credited_sound']+b['credited_flawed']+b['credited_insufficient']+b['unresolved_credited']
        assert b['demonstrated_solutions'] == b['credited_sound']+b['rescued']
        assert b['noncredited_without_confirmed_proof']+b['rescued']+b['v4_hits']==b['requests']
        measures={}
        for label in ('v4','proof','credited_sound','proof_plus_uncertain'):
            measures[label] = {}
            for k in (1,4,16):
                values = metrics[group,model,label,k]
                measures[label]['pass@'+str(k)] = float(sum(values)/len(values))
            measures[label]['questions_solved_at_least_once'] = sum(v==1 for v in metrics[group,model,label,16])
        block[model] = {'counts':dict(b),'metrics':measures}
    summary['cohorts'][group]=block
args.output.mkdir(parents=True,exist_ok=True)
with (args.output/'per_question.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=question_rows[0])
    writer.writeheader()
    writer.writerows(question_rows)
with (args.output/'changed_and_flagged.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(changed[0]))
    writer.writeheader()
    writer.writerows(changed)
(args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print('Validated 1,792 labels and scores. Recalculated metrics for 56 questions.')

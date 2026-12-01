"""Audit saved Probe56 results. Run with Python 3.11+ and the project's tokenizers package."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import median

from tokenizers import Tokenizer

bundle = Path(__file__).resolve().parents[1]
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('--run', type=Path, default=bundle / 'probe56')
cli.add_argument('--output', required=True, type=Path, help='Directory for audit_stats.json and case_responses.jsonl.')
args = cli.parse_args()
run = args.run
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
ready = json.loads((run / 'analysis/ready.json').read_text())
score_file = run / 'analysis/scores.jsonl'
assert sha256(score_file.read_bytes()).hexdigest() == ready['files']['scores.jsonl']
scores = {(x['model'], x['id'], x['sample_index'] + 1): x for x in map(json.loads, score_file.read_text().splitlines())}
assert len(scores) == 1792
scorer = bundle / 'math_l4_rescore_v4/scorer.py'
assert sha256(scorer.read_bytes()).hexdigest() == ready['identity']['scorer_sha256']
code = compile(scorer.read_bytes(), str(scorer), 'exec')
stats = {'source_scores_sha256': ready['files']['scores.jsonl'], 'scorer_sha256': ready['identity']['scorer_sha256']}
texts = {}
repair = []
markers = {('rl', 'F03', 12): '#### 5230', ('rl', 'F17', 13): r'So, the final answer is $\frac{3895}{17576}$.',
           ('rl', 'F18', 8): r'Answer: \boxed{98}'}
tokenizer = Tokenizer.from_file(str(bundle / 'models/rl_checkpoint384/tokenizer.json'))
timing = {}
for shard, fingerprints in ready['identity']['shards'].items():
    group, model = shard.split('/')
    file = run / shard / 'samples.jsonl'
    assert sha256(file.read_bytes()).hexdigest() == fingerprints['samples_sha256']
    with file.open() as source:
        for x in map(json.loads, source):
            q, n = x['id'], x['sample_index'] + 1
            key = (model, q, n)
            s = scores[key]
            assert x['sample_seed'] == s['sample_seed']
            text = x['text']
            texts[key] = text
            if x['termination_reason'] == 'eos' and re.findall(r'</?think>', text, re.I) == ['</think>']:
                context = {'SCORE_INPUT': [{**x, 'text': '<think>' + text}]}
                exec(code, context)
                replay = context['SCORE_OUTPUT'][0]
                assert s['status'] == 'extraction_failed'
                repair.append(dict(model=model, id=q, attempt=n, original_status=s['status'], prefixed_status=replay['status']))
            if key not in markers:
                continue
            ids = x['output_token_ids']
            marker = markers[key]
            full = tokenizer.decode(ids, skip_special_tokens=False)
            assert full == x['raw_text']
            end = full.index(marker) + len(marker)
            low, high = 0, len(ids)
            while low < high:
                mid = (low + high) // 2
                if len(tokenizer.decode(ids[:mid], skip_special_tokens=False)) >= end:
                    high = mid
                else:
                    low = mid + 1
            assert marker in tokenizer.decode(ids[:low], skip_special_tokens=False)
            assert marker not in tokenizer.decode(ids[:low-1], skip_special_tokens=False)
            candidates = []
            for log in (run / shard / 'live').glob('*.jsonl'):
                with log.open() as f:
                    first = json.loads(next(f))
                    if (first['id'], first['sample_index'] + 1) != (q, n):
                        continue
                    chunks = [first, *map(json.loads, f)]
                if [token for chunk in chunks for token in chunk['token_ids']] == ids:
                    chunk = next(x for x in chunks if x['offset'] < low <= x['offset'] + len(x['token_ids']))
                    candidates.append((log.name, chunk['elapsed_seconds']))
            assert len(candidates) == 1
            filename, elapsed = candidates[0]
            entry = {'matched_marker': marker, 'token_end': low, 'log_elapsed_s': elapsed,
                     'total_s': x['seconds'], 'total_tokens': len(ids), 'token_log_file': filename}
            if x['guard_evidence']:
                entry['guard'] = {k: x['guard_evidence'][k] for k in ('detector','period_tokens','repeat_count','span_tokens')}
            timing[f'{q}/{model}/{n}'] = entry
assert len(texts) == len(scores)
stats['marker_timelines'] = timing
stats['single_tag_replay'] = repair

qids = sorted({q for m, q, n in scores})
paired = []
for q in qids:
    for n in range(1, 17):
        b, r = (scores[m, q, n] for m in ('base','rl'))
        assert b['sample_seed'] == r['sample_seed']
        if b['termination_reason'] == r['termination_reason'] == 'answer_timeout':
            paired.append(dict(id=q, attempt=n, base_tokens=b['output_tokens'], rl_tokens=r['output_tokens']))
stats['paired_timeouts'] = {'n': len(paired), 'base_more': sum(p['base_tokens'] > p['rl_tokens'] for p in paired),
                            'median_base': median(p['base_tokens'] for p in paired),
                            'median_rl': median(p['rl_tokens'] for p in paired),
                            'median_ratio_rl_base': median(p['rl_tokens']/p['base_tokens'] for p in paired), 'pairs':paired}
stats['all_timeout_questions'] = [[m,q] for m in ('base','rl') for q in qids if
                                  all(scores[m,q,n]['termination_reason']=='answer_timeout' for n in range(1,17))]
t25 = [scores['rl','T25',n] for n in range(1,17)]
stats['t25_rl'] = {'minutes': sum(x['seconds'] for x in t25)/60, 'tokens':sum(x['output_tokens'] for x in t25)}
stats['votes'] = {}
for m in ('base','rl'):
    audit = {}
    for q in qids:
        draws = [scores[m,q,n] for n in range(1,17)]
        hits = [s for s in draws if s['correct'] is True]
        if not hits:
            continue
        counts = Counter(s['extracted'] for s in draws if s['extracted'] is not None)
        modes = sorted(v for v, count in counts.items() if count == max(counts.values()))
        gold = hits[0]['extracted']
        audit[q] = {'hits':len(hits), 'parsed':sum(counts.values()), 'frequency':dict(counts),
                    'modes':modes,'verdict': 'tie' if len(modes)>1 else 'correct' if modes[0]==gold else 'wrong'}
    stats['votes'][m] = audit

prob_ids = [f'F{i:02d}' for i in range(8,15)]
bounds = {}
for m in ('base','rl'):
    numeric = {(q,n):Fraction(scores[m,q,n]['extracted']) for q in prob_ids for n in range(1,17)
               if scores[m,q,n]['extracted'] is not None}
    bounds[m] = numeric
stats['familiar_probability'] = {}
for m, data in bounds.items():
    stats['familiar_probability'][m] = {'attempted':112, 'parsed':len(data),
        'out_of_range': [[q,n,str(v)] for (q,n),v in data.items() if not 0<=v<=1]}
common = sorted(bounds['base'].keys() & bounds['rl'].keys())
stats['familiar_probability']['paired'] = {'n':len(common), **{m:sum(not 0<=v[k]<=1 for k in common) for m,v in bounds.items()}}
stats['t23_bounds'] = {}
for m in ('base','rl'):
    values=[Fraction(s['extracted']) for (model,q,n),s in scores.items() if (model,q)==(m,'T23') and s['extracted'] is not None]
    stats['t23_bounds'][m]={'parsed':len(values),'below_two':sum(v<2 for v in values),'at_two':values.count(2)}

compat = []
for word in product((0,1), repeat=7):
    if any(sum(word[i-1] for i in positions)%2 for positions in ((1,3,5,7),(2,3,6,7),(4,5,6,7))):
        continue
    flips = [i for i,obs in enumerate('0?101?1', 1) if obs!='?' and int(obs)!=word[i-1]]
    if len(flips) == 1:
        compat.append({'word': ''.join(map(str,word)), 'erased_pair': [word[1],word[5]], 'flip':flips[0]})
assert Fraction(sum(x['flip'] for x in compat if x['erased_pair'][0]==x['erased_pair'][1]), sum(x['flip'] for x in compat)) == Fraction(3,8)
stats['t15_compatible_words'] = compat
stats['f03_f07_solutions'] = {q:[n for n in range(100,1000) if n%6==rem and n*(n-1)%180==0] for q,rem in [('F03',1),('F07',0)]}
stats['wrong_answer_draws'] = {}
for model,q,value in [('rl','F03','2705'),('rl','F07','2700'),('rl','F16','1170'),('base','T15','1/2'),('rl','T13','0')]:
    numbers = [n for n in range(1,17) if scores[model,q,n]['extracted']==value]
    stats['wrong_answer_draws'][f'{q}/{model}/{value}'] = numbers
f20_headers = Counter(re.findall(r'^Problem:.*', texts['base','F20',10], re.M))
stats['f20_base_10_question_headers'] = dict(f20_headers)
stats['f17_rl_13_exact_fraction_count'] = texts['rl','F17',13].count(r'\frac{3895}{17576}')
assert sum(f20_headers.values())==41 and len(paired)==52

selected = {('rl','F18',8),('rl','F17',13),('base','F20',10),('rl','F03',12),('rl','F07',1),
            ('rl','F16',11),('base','F11',6),('base','F13',8),('rl','T06',1),('rl','T06',4),
            ('rl','T23',2),('rl','T25',12),('rl','T24',14),('rl','F28',1),('rl','F28',8),('rl','F28',9),('rl','F28',12)}
for model,q,value in [('rl','F03','2705'),('rl','F07','2700'),('rl','F16','1170'),('base','T15','1/2'),('rl','T13','0')]:
    selected.update((model,q,n) for n in range(1,17) if scores[model,q,n]['extracted']==value)
selected.update((x['model'],x['id'],x['attempt']) for x in repair if x['prefixed_status']=='correct')
bank={x['id']:x for g in ('familiar','transfer') for x in map(json.loads,(bundle/f'math_probe56/data/{g}.jsonl').read_text().splitlines())}
with (out/'case_responses.jsonl').open('w') as dest:
    for m,q,n in sorted(selected,key=lambda key:(key[1],key[0],key[2])):
        fields = {'id':q, 'model':m, 'attempt':n, 'question':bank[q]['question'], 'gold':bank[q]['gold_answer'],
                  'v4':scores[m,q,n], 'generated_text':texts[m,q,n]}
        dest.write(json.dumps(fields,ensure_ascii=False)+'\n')
(out/'audit_stats.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
print(f'{len(scores)} scored attempts, {len(selected)} indexed examples, {len(repair)} tag replays, {len(timing)} matched token timelines.')

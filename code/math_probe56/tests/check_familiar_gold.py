"""Independently recompute the numeric answers to the 28 familiar challenge items."""
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, groupby
from math import gcd
from pathlib import Path

items = [json.loads(line) for line in (Path(__file__).resolve().parents[1] /
         'data/familiar.jsonl').read_text().splitlines()]
gold = {}

powers = [pow(3, n, 35) for n in range(1, 2027)]
gold['F01'] = sum((r-1)*(r+1) % 35 == 0 and r not in (1, 34) for r in powers)
gold['F02'] = 0
for k in range(1, 421):
    values = {k*x % 420 for x in range(420)}
    gold['F02'] += 84 in values and 70 not in values
for item, r in [('F03', 1), ('F07', 0)]:
    gold[item] = sum(n for n in range(100, 1000) if n % 6 == r and n*(n-1) % 180 == 0)
# Independently test the literal decimal strings around the requested lower bound.
first_length = next(k for k in range(1001, 1035) if int('24'*k+'5') % 77 == 0)
gold['F04'] = 2*first_length + 1
gold['F05'] = sum(5*n % 24 == 7*n % 36 for n in range(-1000, 1001))
register = 2
running_sum = 0
hits = 0
for n in range(1, 1001):
    running_sum += register
    hits += running_sum % 26 == 0
    register = 3*register+2
gold['F06'] = hits

office_samples = [Counter(c) for c in combinations('AAAAABBBBCCC', 5) if len(set(c)) == 3]
gold['F08'] = Fraction(sum(c['A'] > max(c['B'], c['C']) for c in office_samples), len(office_samples))
# Badge numbers 0..5 are silver; adding 6 gives the black partner.
for item in ['F09', 'F10']:
    n = good = 0
    for draw in permutations(range(12), 4):
        if item == 'F09' and sum(i < 6 for i in draw) < 2:
            continue
        if item == 'F10' and not (draw[0] < 6 and draw[1] < 6):
            continue
        n += 1
        good += sum(i in draw and i+6 in draw for i in range(6)) == 1
    gold[item] = Fraction(good, n)
n = good = 0
for white in combinations(range(10), 5):
    colors = [i in white for i in range(10)]
    if colors[0] == colors[-1]:
        continue
    run_lengths = [sum(1 for _ in group) for _, group in groupby(colors)]
    if max(run_lengths) <= 3:
        n += 1
        good += len(run_lengths) == 4
gold['F11'] = Fraction(good, n)
positions = [(i,j,k) for i,j,k in combinations(range(1,13),3) if j-i>1 and k-j>1]
gold['F12'] = Fraction(sum(j == 7 and k >= 3*i for i,j,k in positions), len(positions))
picks = [s for s in combinations(range(1,13),4) if sum(s) % 3 == 0]
gold['F13'] = Fraction(sum(sum(i % 2 for i in s) == 2 for s in picks), len(picks))
# Gloves 2j and 2j+1 form a pair. The first six are red.
picks = [s for s in combinations(range(12),6) if sum(i<6 for i in s) == 4]
gold['F14'] = Fraction(sum(sum(i in s and i+1 in s for i in range(0,12,2)) == 2 for s in picks), len(picks))

# Explicit quadratic radicals. In each pair val = (7 - 2a ± sqrt(17))/2.
for item, a in [('F15', 1), ('F21', 2)]:
    center, radicand = 7 - 2*a, 17
    inverse_center = Fraction(2*center, center**2-radicand)
    inverse_radical_coefficient = Fraction(-2, center**2-radicand)
    if center**2 > radicand:
        gold[item] = 4*inverse_center**2
    else:
        gold[item] = 4*inverse_radical_coefficient**2*radicand
root_sums = {r+12600//r for r in range(16,100) if 12600 % r == 0
             and r < 12600//r and gcd(r, 12600//r) == 3}
gold['F16'] = sum(root_sums)
# For r=(7±√17)/2, (r-1)/(r+2)=(5±√17)/(11±√17).
# Rationalize, cube both conjugates and cancel the two radical terms.
real_part = Fraction(5*11-17, 11**2-17)
radical_part = Fraction(11-5, 11**2-17)
gold['F17'] = 2*(real_part**3 + 3*real_part*radical_part**2*17)
# When |k|>7 both target levels lie strictly outside [-4,4], giving four roots.
admissible = []
for k in range(-7,8):
    discriminants = [h*h-16 for h in (k-3,k+3)]
    count = sum(2 if d>0 else int(d == 0) for d in discriminants)
    if count == 3:
        admissible.append(k)
gold['F18'] = sum(k*k for k in admissible)
target_chord = Fraction(8,3)
gold['F19'] = 7 + (target_chord**2-6**2)*Fraction(23-7,10**2-6**2)
# Subtraction of the two cycle equations forces r+s=18; test both original equations.
allowed_c = set()
for r,s in combinations(range(1,18),2):
    c = s-r**2+19*r
    if s*s-19*s+c == r and r*s % 8 == 0 and r*s % 16:
        allowed_c.add(c)
gold['F20'] = sum(allowed_c)

for item,u,v in [('F22',1,3),('F27',3,1)]:
    px = Fraction(v*1+u*8, u+v)
    py = Fraction(v*2+u*3, u+v)
    qx, qy = Fraction(8+2*3,3), Fraction(3+2*11,3)
    dx, dy = 3-px, 11-py
    tx, ty = qx-1, qy-2
    parameter = ((1-px)*ty - (2-py)*tx)/(dx*ty-dy*tx)
    xx, xy = px+parameter*dx, py+parameter*dy
    gold[item] = abs((8-px)*(xy-py)-(3-py)*(xx-px))/2
# The area constraint is |x-2y+3|=8. Substituting the parabola gives
# x-2*(x²-3x+2)+3 = -2x²+7x-1.
squared_roots = Fraction(0)
for line_offset in (-8,8):
    leading, linear, constant = -2, 7, -1-line_offset
    disc = linear**2 - 4*leading*constant
    if disc > 0:
        squared_roots += Fraction(linear,leading)**2 - 2*Fraction(constant,leading)
    elif disc == 0:
        squared_roots += Fraction(-linear,2*leading)**2
gold['F23'] = squared_roots
# Compute the doubly covered region by clipping the original triangle against the
# left half-plane and the three edges of the reflected full triangle.
original = [(Fraction(x),Fraction(y)) for x,y in [(0,0),(6,0),(2,5)]]
reflected = [(5-x,y) for x,y in reversed(original)]
polygon = list(original)
halfplanes = [(Fraction(-1), Fraction(0), Fraction(5,2))]
for (x1,y1),(x2,y2) in zip(reflected,reflected[1:]+reflected[:1]):
    halfplanes.append((y1-y2,x2-x1,x1*y2-x2*y1))
for a,b,c in halfplanes:
    clipped = []
    for (x1,y1),(x2,y2) in zip(polygon,polygon[1:]+polygon[:1]):
        v1, v2 = a*x1+b*y1+c, a*x2+b*y2+c
        if v1 >= 0:
            clipped.append((x1,y1))
        if v1*v2 < 0:
            t = v1/(v1-v2)
            clipped.append((x1+t*(x2-x1), y1+t*(y2-y1)))
    polygon = clipped
overlap = abs(sum(x*v-y*u for (x,y),(u,v) in zip(polygon,polygon[1:]+polygon[:1])))/2
gold['F24'] = 15-overlap
gold['F25'] = sum((8+x)%3 == (7+y)%3 == 0 and 0 < abs(6*(y-2)-3*(x-1)) <= 18
                  for x in range(31) for y in range(31))
px = -2+Fraction(2*6,4)
cp = 10-px
d_height = Fraction(2*27,cp)
dx = px - (2-px)*d_height/4
gold['F26'] = abs((2-5)*(-d_height-3)-(4-3)*(dx-5))/2
# Build the signed-area quadratic by evaluating the determinant at three points.
signed = []
for t in (0,1,2):
    signed.append(6*(t*t-4*t+1-1)-3*(t-2))
a = Fraction(signed[2]-2*signed[1]+signed[0],2)
b = signed[1]-signed[0]-a
c = signed[0]
critical = -b/(2*a)
points = [0,4] + ([critical] if 0 <= critical <= 4 else [])
gold['F28'] = max(abs(a*t*t+b*t+c)/2 for t in points)

if set(gold) != {item['id'] for item in items} or len(items) != 28:
    raise ValueError('The checker and the familiar bank have different question grids.')
for item in items:
    if Fraction(item['gold_answer']) != gold[item['id']]:
        raise ValueError(f"{item['id']}: stored {item['gold_answer']}, independently computed {gold[item['id']]}")
print('PASS | independently verified every familiar challenge answer (28/28)')

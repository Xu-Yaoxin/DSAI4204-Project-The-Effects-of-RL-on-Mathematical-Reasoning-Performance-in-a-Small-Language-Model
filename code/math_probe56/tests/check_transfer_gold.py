"""Recompute the 28 transfer answers using exact arithmetic and exhaustive finite models."""

import json
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod
from pathlib import Path

key = {}
# T01: solve the moment equations for the monic quadratic x^2+b*x+c.
# Its antiderivative and the antiderivative of x*p(x) give:
# 8b+4c=4/3-64/3 and (64/3)b+8c=8/3-64.
moment = [[8, 4, F(4, 3) - F(64, 3)], [F(64, 3), 8, F(8, 3) - 64]]
# T03: solve three independent measurements of neighboring interval integrals.
systems = {
    "T01": moment,
    "T03": [[2, 1, 0, 11], [0, 1, 2, 13], [1, 1, 0, 7]],
    # T05: derivative of the integral at its stationary point, with the moment constraint.
    # For p=x^2+a*x+b the derivatives in a,b are 1/2+2a/3+b, 2/3+a+2b.
    "T05": [[F(2, 3), 1, F(1, 3), -F(1, 2)], [1, 2, F(1, 2), -F(2, 3)], [F(1, 3), F(1, 2), 0, -F(1, 6)]],
    # h_A,h_B are success probabilities; u_i = E[duration * success indicator].
    "T23": [[3, -2, 0, 0, 0], [-1, 3, 0, 0, 2], [-4, 0, 3, -2, 0], [0, -4, -1, 3, 0]],
    # Entries are stationary masses 0,1,2, and the stationary 0->1 flow.
    "T24": [[1, 1, 1, 0, 1], [0, 1, 0, 0, F(1, 3)], [0, F(1, 4), -F(2, 3), 0, 0], [0, -F(1, 2), 0, 1, 0]],
}
solved = {}
for name, rows in systems.items():
    matrix = [list(map(F, row)) for row in rows]
    for col in range(len(matrix)):
        pivot = next(i for i in range(col, len(matrix)) if matrix[i][col])
        matrix[pivot], matrix[col] = matrix[col], matrix[pivot]
        matrix[col] = [v / matrix[col][col] for v in matrix[col]]
        for i in range(len(matrix)):
            if i != col:
                scale = matrix[i][col]
                matrix[i] = [v - scale * w for v, w in zip(matrix[i], matrix[col])]
    solved[name] = [row[-1] for row in matrix]

b, c = solved["T01"]
assert (1 + b + c, 9 + 3 * b + c) == (0, 0)
# T04: the average reading on [0,6] is 2. Integrating the unknown constant
# plus t^2-6t on the whole interval determines the initial reading.
initial_reading = (12 - F(6**3, 3) + 3 * 6**2) / 6
a, b_moment, _ = solved["T05"]
square = [0] * 5
for i, left in enumerate((b_moment, a, 1)):
    for j, right in enumerate((b_moment, a, 1)):
        square[i + j] += left * right
pieces = {
    "negative_area": [(1, 3, (-c, -b, -1))],
    "positive_area": [(0, 1, (c, b, 1)), (3, 4, (c, b, 1))],
    "T04": [
        (0, 2, (initial_reading, -6, 1)),
        (2, 4, (-initial_reading, 6, -1)),
        (4, 5, (initial_reading, -6, 1)),
    ],
    "T05": [(0, 1, square)],
}
integrals = {}
for name, intervals in pieces.items():
    integrals[name] = sum(
        F(coef, n + 1) * (hi ** (n + 1) - lo ** (n + 1))
        for lo, hi, coefs in intervals
        for n, coef in enumerate(coefs)
    )
key["T01"] = integrals["negative_area"] / (integrals["positive_area"] + integrals["negative_area"])
key["T04"] = integrals["T04"]
key["T05"] = integrals["T05"]
# T02: on the two preimages of u=x(4-x), the x^2 weights add to
# (x1+x2)^2-2x1*x2=16-2u. Each branch contributes the Jacobian 1/2.
key["T02"] = (16 * 5 - 2 * 12) // 2
key["T03"] = sum(solved["T03"][1:])
# T06: the x and 1/x branches carry complementary weights. On [1/4,1]
# the remaining density is (1-x)/(1+x)^3 = d[x/(1+x)^2]/dx.
key["T06"] = F(1, 4) - F(1, 4) / (1 + F(1, 4)) ** 2
# T07: set z=x^2. The two absolute lobe areas are triangular in z, so
# ratio (9-a)^2/a^2=4 puts their meeting point at a=3.
negative_lobe = F(3**2, 4)
positive_lobe = F(3**4, 4) - F(3 * 3**2, 2) + negative_lobe
key["T07"] = positive_lobe + negative_lobe

# Counting two families of one-link trees supplies the bound n <= 18 when
# the total is 188. Each additional case is independently checked on cut sets.
possible = []
for n in range(5, 19):
    edges = (
        [(i, (i + 1) % 5) for i in range(5)] + [(5 + i, 5 + (i + 1) % n) for i in range(n)] + [(0, 5), (2, 7)]
    )
    # This connected graph has n+7 edges and n+5 vertices; remove 3 to form a tree.
    count = 0
    for cuts in combinations(range(len(edges)), 3):
        neighbors = [[] for _ in range(n + 5)]
        for ix, (u, v) in enumerate(edges):
            if ix not in cuts:
                neighbors[u].append(v)
                neighbors[v].append(u)
        reached = {0}
        frontier = [0]
        while frontier:
            node = frontier.pop()
            for nxt in neighbors[node]:
                if nxt not in reached:
                    reached.add(nxt)
                    frontier.append(nxt)
        count += len(reached) == len(neighbors)
    if count == 188:
        possible.append(n)
if len(possible) != 1:
    raise ValueError("The number of stations is not uniquely determined.")
key["T08"] = possible[0]
paths = [[0, 2, 3, 1], [0, 4, 5, 6, 7, 8, 1], [0, 9, 10, 11, 12, 1]]
path_edges = [list(zip(path, path[1:])) for path in paths]
triangles = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
graphs = {
    "T09": [e for edges in path_edges for e in edges],
    "T10": list(combinations(range(5), 2)),
    "T11": [(i, (i + 1) % 5) for i in range(5)] + [(i, 5) for i in range(5)],
    "T12": triangles + [(0, 3), (0, 4), (1, 3), (2, 5)],
    "T13": [(h, j) for h in (0, 1) for j in range(2, 8) if (h, j) != (0, 7)],
    "T14": [(i, i + 1) for i in (0, 1, 2, 3, 5, 6, 7, 8)] + [(i, i + 5) for i in range(5)],
}
for name, edges in graphs.items():
    sites = {v for edge in edges for v in edge}
    trees = []
    for candidate in combinations(edges, len(sites) - 1):
        reached = {0}
        for _ in range(len(sites) - 1):
            for u, v in candidate:
                if u in reached or v in reached:
                    reached.update((u, v))
        if reached == sites:
            trees.append(set(candidate))
    if name == "T09":
        trees = [t for t in trees if sum(e not in t for e in (path_edges[0][0], path_edges[1][0])) == 1]
        count = sum(set(path_edges[2]) <= t for t in trees)
    if name == "T10":
        trees = [
            t for t in trees if {(0, 1), (2, 3)} <= t and (1, 3) not in t and sum(4 in e for e in t) == 1
        ]
        count = sum(sum(0 in e for e in t) == 2 for t in trees)
    if name == "T11":
        trees = [t for t in trees if {(0, 5), (2, 5)} <= t and sum(5 in e for e in t) == 3]
        count = sum((0, 1) in t for t in trees)
    if name == "T12":
        costs = [sum(1 if e in triangles else 2 for e in t) for t in trees]
        second = sorted(set(costs))[1]
        trees = [t for t, cost in zip(trees, costs) if cost == second]
        count = sum((0, 1) in t for t in trees)
    if name == "T13":
        trees = [t for t in trees if sum(0 in e for e in t) == 4]
        count = 0
        for t in trees:
            frontier = {2}
            visited = {2}
            distance = 0
            while 3 not in visited:
                neighbors = {v for a, b in t for u, v in ((a, b), (b, a)) if u in frontier}
                frontier = neighbors - visited
                visited.update(frontier)
                distance += 1
            count += distance == 4
    if name == "T14":
        trees = [t for t in trees if sum((i, i + 5) in t for i in range(5)) == 3]
        count = sum((2, 7) not in t and sum((i, i + 1) in t for i in range(4)) == 3 for t in trees)
    key[name] = count if name in ("T12", "T14") else F(count, len(trees))

checks = ((1, 3, 5, 7), (2, 3, 6, 7), (4, 5, 6, 7))
received = "0?101?1"
candidates = [
    w
    for w in product((0, 1), repeat=7)
    if all(sum(w[i - 1] for i in c) % 2 == 0 for c in checks)
    and sum(str(a) != b for a, b in zip(w, received) if b != "?") == 1
]
weighted_candidates = {
    w: next(i for i, (a, b) in enumerate(zip(w, received), 1) if b != "?" and str(a) != b) for w in candidates
}
key["T15"] = F(
    sum(v for w, v in weighted_candidates.items() if w[1] == w[5]), sum(weighted_candidates.values())
)
weights = {}
for message in product((0, 1), repeat=4):
    word = message + tuple(a ^ b for a, b in combinations(message, 2))
    if any(word):
        weights[message] = prod(F(1, 4) if bit else F(3, 4) for bit in word)
key["T16"] = sum(v for m, v in weights.items() if sum(m) == 2) / sum(weights.values())
error = observed = 0
for prior, p in ((F(4, 5), F(1, 4)), (F(1, 5), F(1, 2))):
    for w in product((0, 1), repeat=5):
        if w[0] != w[1]:
            likelihood = prior * prod(p if bit else 1 - p for bit in w)
            observed += likelihood
            error += likelihood * (sum(w) >= 3)
key["T17"] = error / observed
unique = total = 0
for low in combinations(range(1, 8), 2):
    for high in combinations(range(8, 16), 2):
        values = set()
        for bits in product((0, 1), repeat=4):
            value = 0
            for bit, position in zip(bits, low + high):
                if bit:
                    value ^= position
            values.add(value)
        unique += len(values) == 16
        total += 1
key["T18"] = F(unique, total)
centers = [int(s, 2) for s in ("00000000", "11110000", "11001100")]
cover = [sum((w ^ c).bit_count() <= 2 for c in centers) for w in range(256)]
key["T19"] = F(cover.count(2), sum(n >= 1 for n in cover))
accepted = total = 0
for flips in combinations(range(12), 4):
    a, b, c, d = (
        sum(i in block for i in flips) for block in (range(2), range(2, 5), range(5, 9), range(9, 12))
    )
    if (a + b) % 2 == 0:
        total += 1
        accepted += (b + c) % 2 == 0 and (c + d) % 2 == 0
key["T20"] = F(accepted, total)
words = ["00000000000000", "11111100000000", "00000011111111", "00111100111111"]
key["T21"] = sum(
    all(
        sum(a != b for i, (a, b) in enumerate(zip(w, v)) if i not in erasures) >= 3
        for w, v in combinations(words, 2)
    )
    for erasures in combinations(range(14), 4)
)

sensor = [[F(3, 4), F(1, 4)], [F(1, 2), F(1, 2)]]
lamp = [[F(1, 2), F(1, 2)], [F(1, 4), F(3, 4)]]
robot = [[F(1, 2), F(1, 2)], [F(1, 3), F(2, 3)]]
display = [[F(2, 3), F(1, 3)], [F(1, 4), F(3, 4)]]
reset = [[F(1, 3), F(2, 3)], [F(4, 5), F(1, 5)]]
for name, prior, matrix, steps in (
    ("T22", [0, 1], sensor, 5),
    ("T26", [F(1, 3), F(2, 3)], lamp, 3),
    ("T27", [1, 0], robot, 4),
    ("T28", [1, 0], display, 4),
):
    total = weighted = 0
    for path in product((0, 1), repeat=steps + 1):
        weight = prior[path[0]]
        for t in range(steps):
            kernel = reset if name == "T28" and t == 2 and path[1] != path[2] else matrix
            weight *= kernel[path[t]][path[t + 1]]
        changes = sum(a != b for a, b in zip(path, path[1:]))
        if name == "T26":
            for t in (1, 3):
                weight *= F(3, 4) if path[t] else F(1, 4)
            quantity = path[0] == 0
        else:
            weight *= path[-1]
            quantity = changes == 2 if name == "T22" else changes if name == "T27" else path[1] != path[2]
        total += weight
        weighted += quantity * weight
    key[name] = weighted / total
h_a, h_b, u_a, u_b = solved["T23"]
key["T23"] = u_a / h_a
pi0, pi1, pi2, flow = solved["T24"]
key["T24"] = (pi0 - flow) / (pi0 - flow + pi1 / 4 + pi2 / 3)
# T25: p,q are recovered independently by solving in terms of the excursion
# repeat probability r. Win=(p-r)/(1-r), mean=(1+p)/(1-r).
repeat = (F(10, 3) - 1 - F(1, 3)) / (F(10, 3) + 1 - F(1, 3))
p = F(1, 3) * (1 - repeat) + repeat
q = 1 - repeat / p
key["T25"] = p * q * (1 + repeat + repeat**2)

bank = Path(__file__).resolve().parents[1] / "data/transfer.jsonl"
rows = [json.loads(line) for line in bank.read_text().splitlines()]
ids = {f"T{i:02}" for i in range(1, 29)}
if set(key) != ids or len(rows) != 28 or {r["id"] for r in rows} != ids:
    raise ValueError("Transfer IDs must cover T01–T28 exactly once")
for row in rows:
    if key[row["id"]] != F(row["gold_answer"]):
        raise ValueError(f'{row["id"]}: computed {key[row["id"]]}, bank gives {row["gold_answer"]}')
print("PASS | recomputed all 28 transfer answers exactly")

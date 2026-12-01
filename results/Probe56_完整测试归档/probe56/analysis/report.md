# Probe 56 · Base / checkpoint-384

| Group | Metric | Base | RL | RL − Base (pp) | 95% family-bootstrap interval (pp) |
|---|---|---:|---:|---:|---:|
| familiar | pass@1 | 3.79% | 10.49% | +6.70 | [-0.45, +13.84] |
| familiar | pass@4 | 12.65% | 24.86% | +12.21 | [-1.12, +25.55] |
| familiar | pass@16 | 25.00% | 46.43% | +21.43 | [+0.00, +42.86] |
| transfer | pass@1 | 0.89% | 3.57% | +2.68 | [-0.67, +8.71] |
| transfer | pass@4 | 3.57% | 10.16% | +6.59 | [-2.68, +22.45] |
| transfer | pass@16 | 14.29% | 17.86% | +3.57 | [-10.71, +21.43] |

Each row compares models on the same 28 questions. The 2,000 paired whole-family resamples use seed 42 and four families per group. Intervals are exploratory. Unknown stops contribute zero confirmed successes and remain in the denominator. See summary.json for sensitivity bounds and termination counts.

## Results by family

| Group | Family | Base pass@1 | RL pass@1 | Base pass@16 | RL pass@16 |
|---|---|---:|---:|---:|---:|
| familiar | coordinate_triangle_area | 1.79% | 13.39% | 14.29% | 57.14% |
| familiar | modular_arithmetic | 2.68% | 2.68% | 28.57% | 28.57% |
| familiar | quadratic_roots | 8.04% | 24.11% | 42.86% | 85.71% |
| familiar | sampling_without_replacement | 2.68% | 1.79% | 14.29% | 14.29% |
| transfer | binary_error_control | 0.00% | 0.00% | 0.00% | 0.00% |
| transfer | definite_integrals | 2.68% | 14.29% | 42.86% | 71.43% |
| transfer | spanning_trees | 0.89% | 0.00% | 14.29% | 0.00% |
| transfer | state_dependent_chains | 0.00% | 0.00% | 0.00% | 0.00% |

## Observed difficulty relative to the historical Level 4 test set

Base correct attempts out of 16 across the 200 historical problems: quartiles 2, 6, 12.
All 56 questions contribute to the primary comparison. These flags use Base outcomes only.

| Group | Median Base correct /16 | Above historical Q3 | Zero Base successes |
|---|---:|---|---|
| familiar | 0 | none | F02, F03, F04, F05, F07, F08, F09, F10, F11, F12, F14, F16, F17, F18, F20, F22, F23, F24, F26, F27, F28 |
| transfer | 0 | none | T03, T05, T06, T07, T08, T09, T10, T11, T12, T13, T15, T16, T17, T18, T19, T20, T21, T22, T23, T24, T25, T26, T27, T28 |

Inspect the termination and scoring counts for a low-scoring item. The historical test set and the new topic mix differ.

## Controlled condition changes

| Pair | Model | Correct on A (/16) | Correct on B (/16) | A gives B’s gold (/16) | B gives A’s gold (/16) |
|---|---|---:|---:|---:|---:|
| F03/F07 | base | 0 | 0 | 0 | 0 |
| F03/F07 | rl | 0 | 1 | 0 | 0 |
| F09/F10 | base | 0 | 0 | 0 | 0 |
| F09/F10 | rl | 0 | 0 | 0 | 0 |
| F15/F21 | base | 4 | 3 | 0 | 0 |
| F15/F21 | rl | 14 | 5 | 0 | 0 |
| F22/F27 | base | 0 | 0 | 0 | 0 |
| F22/F27 | rl | 0 | 0 | 0 | 0 |

Sibling-gold counts measure a specific wrong numerical answer. Read the work to distinguish a copied procedure from arithmetic error or chance.

## Solution methods

The blinded packet contains all 896 familiar-question responses, including unsuccessful attempts. Label each primary route and the validity of the visible reasoning before estimating route diversity. The question bank specifies observable signals for each route.

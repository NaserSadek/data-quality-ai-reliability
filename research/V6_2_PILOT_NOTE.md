# V6.2 — Quick pilot acceptance note

Date: 27 December 2026. Protocol: V6_2_BASELINES.md (written beforehand).
Status: assistant-side exploratory run; researcher reproduction pending.
Source: reconstructed previously tested V6.1 snapshot with published
development-v6 commit 7ce3b9825b13748f94a8cc547251e3f15a4f2b57 verified;
source hashes identify the actually executed files. Not a Git clone.

All 66 automated tests passed (53 previous and 13 new). Quick profile:
3 synthetic populations, each with 3,400 test households and 340 slots;
200 Monte Carlo draws, 10 random permutations per population, 6 checkpoints,
252 recorded evaluations (not 252 independent populations).

## Results

Mean final recovery before any paid verification: 92.45098%.
At the predeclared budget 500:

| Policy | Mean initial membership mismatches flagged | Mean net additional correct slots | Mean final recovery (%) | Gain (pp) |
|---|---:|---:|---:|---:|
| No review (zero spend) | 0.00 | 0.00 | 92.4510 | 0.0000 |
| Random | 7.47 | 2.80 | 93.2745 | 0.8235 |
| Threshold distance | 51.00 | 25.33 | 99.9020 | 7.4510 |
| Entropy | 50.33 | 25.00 | 99.8039 | 7.3529 |
| Reversal | 50.33 | 25.00 | 99.8039 | 7.3529 |

The strongest mean heuristic at this pilot checkpoint was threshold
distance, only 0.09804 percentage points above entropy/reversal
(one additional correct slot across all three populations).
Entropy and reversal have identical aggregate gain curves for the six
checkpoints; this does not imply identical queues in general.
No-review has a zero budget expenditure, unlike the other rows.

Five of 150 positive-budget random checkpoint evaluations had negative
recovery gains (all in population 101); the worst was -0.88235 pp.
These are correlated nested checkpoint observations, not 150 independent
trials or a probability estimate of harm. Retain them in baseline_runs.csv.

Interpretation: proximity to the allocation boundary can be a strong
heuristic given this scoring rule and corruption model. It must remain
a serious comparator. Large gains saturate quickly in this small test
population. At budget 500, 14.71% of the quick test population is
verified; in the full profile 500 would be just 0.588% of test households.
Do not claim superiority, statistical significance or transferability
from this small exploratory run. We have not run the full profile here.

An initially flagged membership mismatch is a household-level
false exclusion or false inclusion, whereas a recovered slot is the
net improvement in overlap. In a fixed-size allocation, swapping one
incorrect slot changes two membership labels. They are distinct units;
a difference in their counts alone does not establish a causal effect.
The separate unit-test counterexample verifies that finding a mismatch
can yield no net recovery under Rule P.

Figures V6_F02 and V6_F03 are generated from baseline_summary.csv.
Retain all raw runs, per-world means, pairs, and manifest. Tests and
the quick pilot were run in the assistant's environment. The researcher's
own Windows run and full profile remain to be completed.

## Next step

Reproduce quick and full exploratory profiles without changing the
protocol. Then implement V6.3 expected decision-gain acquisition,
keeping point-reranking terminal rule P and these comparator orders
fixed. A strong threshold baseline is not a failure: if the candidate
does not beat it, report that result and investigate under later
pre-specified shifts, dependence, noisy verification and costs.

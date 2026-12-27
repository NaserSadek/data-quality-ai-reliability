# V6.1 — Verification simulator and acceptance record

Status: implementation and exploratory integration checks only.
Base source: GitHub development-v6 at 35720649a1dbd89cc57ceb0051931e85a8e79bc8
(as observed on 27 December 2026). No existing file is replaced.

## Purpose

Before comparing acquisition strategies, establish an auditable experimental
environment. The important change from V5 is to measure the effect of actually
correcting data and recomputing the decision, not just flagging errors.

## Experimental protocol

- The unit of verification is one household, revealing the two reference
  fields income and housing_cost. Other features are held fixed.
- Default cost is 1 per household; the API allows strictly positive integer
  costs, but heterogeneous-cost experiments are deferred.
- Capacity k is fixed and identical before and after each intervention.
  The terminal rule is Rule P: apply the existing rank_data function,
  with descending scores and ascending household IDs for ties.
- The controller owns the perfect simulated oracle. Acquisition receives a
  copied, whitelisted observed state and budget context. It does not receive
  the oracle, evaluator, or reference ranking. Later policy-specific observable
  features must be supplied separately, without test-target labels.
- Requested IDs must be valid, unique, not previously verified, and affordable.
  Request validation precedes oracle access. Successful verification updates
  only the paid rows' two target fields. Independent sessions isolate treatments.
- The offline evaluator computes overlap only after decisions are produced.
  This is a code-level separation, not a security sandbox or a proof that a
  future controller cannot misuse truth.
- Recovery R = |A intersect T*| / k; loss L = 1 - R.
  A and T* have exactly k unique household IDs. Gain in percentage points
  is 100 times the change in R; net slots recovered is the difference
  between final and initial correct slots. Negative gain is permitted.

## Acceptance checks (written as executable assertions)

1. Zero budget leaves the decision unchanged and never queries the oracle.
2. Full verification restores the reference top-k when all other ranking inputs
   agree. When those inputs differ this guarantee does not hold.
3. A two-record example proves perfect partial repair can reduce recovery under
   Rule P. This is a counterexample, not a frequency estimate or novelty claim.
4. Unique IDs, deterministic ties, fixed capacity, positive costs, no duplicate
   charges, budget rejection, independent sessions, defensive data copies.
5. No unqueried target appears through the declared policy view. Altering only
   unqueried reference truth leaves that view and its point decision unchanged.
6. The real V5 data preparation pipeline runs end-to-end with 4,000 synthetic
   households, separate 200 training / 400 calibration / 3,400 test records,
   k=340, and budgets 0, 100, and 3,400. The middle budget uses ascending ID
   order to check plumbing; it is not an optimised or random method.

## Exploratory acceptance evidence (assistant execution, 27 December 2026)

All 53 unittest tests passed, including 17 new V6.1 tests and the existing 36.
The integration run returned the following values:

| Budget (unit cost) | Correct slots before | Correct slots after | Recovery after (%) | Net slots recovered |
|---:|---:|---:|---:|---:|
| 0 | 319 | 319 | 93.823529 | 0 |
| 100 | 319 | 320 | 94.117647 | 1 |
| 3,400 | 319 | 340 | 100.000000 | 21 |

Toy counterexample: one slot, initial A is correct; verify A => B is selected
and recovery becomes 0%; verify B => A is selected and recovery returns to
100%. Source data and plot script are available in the generated report.

The assistant tested a reconstructed source snapshot locally, not the user's
Windows clone; the run manifest has a null Git HEAD and hashes the files
actually executed. Regenerate evidence in the user's Git clone before release.
The single synthetic population uses exploratory seed 42, not fresh held-out
confirmatory seeds. Full verification assumes a perfect oracle and matching
non-verified covariates. No comparative superiority, real humanitarian
eligibility, generalisation or publication-readiness claim is supported.

## Reproduce

From the root (with the project's Python environment):

    python -m unittest discover -s tests -v
    python -m research.run_v6_1_checks --output results/v6_1/pilot_001

Use a new output directory on each repeat. The runner exports aggregate CSVs,
a toy figure in PNG/PDF/SVG, and a manifest containing source and output
SHA-256 fingerprints, explicit configuration, dependencies and Git status.
The test log, if captured separately, is not part of that manifest.

## Next stage: V6.2

Freeze the same Rule P, oracle and metrics; implement no-verification,
repeated random, threshold distance, entropy, reversal-probability baselines.
Run paired budgets under identical synthetic worlds. Compare realised
post-correction recovery, not analytical expected numbers of flags.
Do not treat the full-verification row as a feasible limited-budget baseline.
The decision-aware acquisition objective is reserved for V6.3.

## AI assistance record

ChatGPT drafted the new simulator, unit tests, integration runner, figure,
and this research note, and ran the tests in a separate environment. The
researcher should inspect and rerun the work, keep raw outcomes, and approve
all manuscript claims. This entry augments rather than replaces prior records.

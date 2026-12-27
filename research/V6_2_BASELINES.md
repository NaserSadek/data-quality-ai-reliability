# V6.2 — Static baseline comparison protocol

Status: exploratory engineering / pilot, not a confirmatory study.
Predecessor: development-v6 commit 7ce3b9825b13748f94a8cc547251e3f15a4f2b57
(V6.1, published). This note records the protocol before the pilot is run.

## Question and comparators

How do standard heuristic review orders compare on realised reference
top-k recovery after paid correction, rather than merely detecting initial
membership mismatches? No new proposed acquisition rule is tested in V6.2.

| Policy | Static order |
|---|---|
| no_review | No queries; common initial decision at all budget ceilings |
| random | Independent uniformly random permutations, without replacement |
| threshold_distance | Ascending absolute distance to kth point score |
| entropy | Descending binary entropy of model membership probability |
| reversal | Descending probability that membership differs from point decision |

Use household ID ascending for deterministic ties. Entropy is symmetric;
complementary probability calculations are rounded at 15 decimal places to
avoid numerical tie artifacts. All queues are frozen before oracle access.
Random repeats use SeedSequence([world_random_seed, repeat_index]). Each
queue uses nested prefixes for the budget checkpoints; no adaptation.

## Fixed experimental conditions

- Primary terminal rule P: original deterministic ranking from V6.1,
  capacity floor(0.10 * test size), perfect oracle returning income and housing.
- Unit cost per household; budgets 0, 100, 250, 500, 1000, 2000.
- Three previously explored synthetic population seeds 42, 101, 202.
  Each population uses moderate distortion only: drift 0.40, shared
  error rate 0.10, MNAR 0.25. Source and corruption seeds are varied by
  population seed; no severity comparisons at this stage.
- 5% verified training, 10% independent calibration, 85% test.
  Learn source reliability on training, build paired residual pools on
  calibration, compute point estimates and Monte Carlo membership on test
  **without test truth**. All strategies share these inputs in each world.
- Quick profile: 4,000 generated households, 200 MC draws, 10 random
  replicates per world. Full profile: 100,000 generated households,
  500 MC draws, 20 random replicates per world.
  Both profiles are exploratory; do not combine them. The absolute
  budget fractions and Monte Carlo fidelity differ across profiles.
- No-review is a zero-spend comparator, not an equal-spending policy.
  Other strategies spend the whole checkpoint budget. Nested prefix
  equivalence is tested against independent sessions.

## Outcomes and analysis

Primary outcome: R(B) - R(0) in percentage points, where R = overlap with
the synthetic reference top-k / k. Also retain final recovery, net correct
slots recovered, final wrong slots, selection swaps, expenditure and
initial membership mismatches among paid records (flags, not corrections).

Average random replicates within each population before equally averaging
population-level estimates. Save all raw outcomes, world means, between-world
sample SD/range (descriptive), within-world random SD, and paired differences
against random and threshold-distance. Three exploratory worlds cannot
support confirmatory inference; report no p-values or confidence claims.
A negative gain is a valid result, not a software failure.

## Acceptance criteria

- Queues are permutation-based, reproducible, independent of evaluations,
  valid across shuffled rows, and deterministic in ties.
- Fixed capacity, no duplicate reviews, budget exactness for paid methods,
  no-review unaltered, zero-budget gain zero.
- Nested prefix results equal independent sessions with same IDs.
- The outcome called "net slots recovered" is not the count of flagged
  initial membership errors. Test an explicit counterexample.
- Runner writes aggregate CSVs (no household-level records), source/config
  and output hashes, environment, Git state, and PNG/PDF/SVG figures.
- Do not overwrite prior runs or tune settings using these pilot results
  and then call them confirmatory.

## Reproduction

    python -m unittest discover -s tests -v
    python -m research.run_v6_2_baselines --quick --output results/v6_2/quick_001
    python -m research.run_v6_2_baselines --full --output results/v6_2/full_001

Run quick first. Full may be substantially slower. If an output directory
exists, use a fresh name. Note that prior synthetic seeds are exploratory,
including any full run. Real-world eligibility, actual verification quality,
adaptive acquisition, heterogeneous costs and comparable published methods
remain unestablished and deferred.

## AI assistance

ChatGPT drafted the simulator extension, tests, protocol, runner, plots,
and private manuscript insert. The author must inspect, reproduce, and
approve the results and claims. This note is additive to the research log.

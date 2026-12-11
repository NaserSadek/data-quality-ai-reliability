# Experiment and evidence register

## V5-EXP-001 (exploratory; observed before formal protocol)
Source: repository branch development-v5, results/v5/monte_carlo_summary.csv and review_budget_comparison.csv. Exact commit/tag and file hashes to be recorded locally; do not infer them.
- Population 100,000; train 5,000; calibration 10,000; test 85,000; k=8,500; 500 Monte Carlo draws.
- Point recovery 92.4941176471%; probability-based recovery 92.5058823529%; Brier 0.01104981675.
- Stable selection 6,815; stable exclusion 74,761; uncertain 3,424; high uncertainty 499 (thresholds as implemented).
- At 500 reviews: random expectation 7.5059; threshold 237; entropy 239; reversal 240 decision errors flagged, not corrected. The reversal method's precision was 48%. Point mismatches total 1,276 (638 each false exclusion and inclusion).
- Interpretation: large difference vs expected random; only 3 more flagged errors vs distance. No claim of statistically established superiority or benefit after correction.

## V5-EXP-002 (exploratory robustness)
Source: results/v5/uncertainty_robustness_summary.csv and paired_review_comparison.csv (exact hashes pending). Three scenarios x three population seeds; 500 draws per run, separate matched calibration.
| Scenario | Income coverage % | Housing coverage % | Mean point recovery % | Mean Brier | Mean ECE | Mean stable-case errors |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 90.1247 | 90.0149 | 94.5922 | .00791245 | .00192180 | 197.6667 |
| Moderate | 89.6957 | 90.0180 | 92.5608 | .01103167 | .00259485 | 311.0000 |
| Severe | 89.7541 | 90.2588 | 88.9725 | .01609947 | .00344780 | 415.3333 |
- Reversal vs threshold at 500 reviews: 7 wins / 0 ties / 2 losses, mean +4.67 flagged errors (reported robustness output; verify paired CSV locally).
- Interpretation: matched calibration preserved near-target coverage while decision recovery deteriorated. Stable-case errors are mismatches of the point decision in simulation-defined stable groups; do not equate all with overconfidence without checking alignment.

## Template for a new run
- Run ID / date / status (planned, exploratory, confirmatory, failed):
- RQ / hypothesis / primary metric:
- Commit / dirty state / exact command / environment lock:
- Dataset version / partitions / generator and random seeds / config hash:
- Acquisition method / costs / budget / capacity / oracle error model:
- Result file(s) / SHA-256 / figure script and output(s):
- Test log / runtime / warnings / deviations:
- Results / uncertainty / unexpected findings / limitations:
- Manuscript section(s) / claim ID(s):

# Data Quality, AI-Assisted Imputation and Decision Reliability

The notebook generates 100,000 fictional households and 499,891 individual records, validates a relational data pipeline, compares statistical and machine-learning imputation, and evaluates synthetic reference ranking recovery under four error scenarios and three random seeds.

## Run
Open `data_quality_ai_reliability_v2.ipynb` in Google Colab or Jupyter and run all cells. For local use, install Python 3 and the packages in `requirements.txt`. No external dataset is needed. The input records are generated in memory and aggregate CSV outputs are written to `results/`.

## Results from the supplied run
- Raw reference top-10,000 recovery: 60.66%.
- Validation and deduplication: 79.76%.
- Median imputation: 97.09%.
- Gradient-boosting imputation: 98.13%.
- Missing-income MAE: 199.10 (median), 118.51 (ML), fictional units.
- Review rule: 4,169 of 10,000 selections flagged; all 187 selected reference mismatches flagged in this one synthetic run. This does not mean mistakes are corrected or that unflagged records are safe.

## Files
- Notebook: complete source, explanations, executed outputs and figures.
- `results/main_results.csv`: comparison of pipeline stages.
- `results/stress_tests.csv`: per-scenario, per-seed metrics.
- `results/stress_summary.csv`: mean and standard deviation of reference recovery.
- `results/region_audit.csv`: synthetic regional recovery.
- `results/review_summary.csv`: review heuristic counts.

## Limitations
All records, scores and assumptions are synthetic. The reference is an illustrative ranking, not a validated humanitarian policy. The member table and certain features are assumed reliable. Imputation and conflict resolution are imperfect. Review flags are heuristic. Regional error comparisons do not establish real-world fairness. There is no deployed API or autonomous agent. Rerun, adapt and explain the project yourself before presenting it as your work; 

## Acknowledgements
OpenAI's ChatGPT was used to assist with project design, code development, debugging, and documentation.


# Trustworthy AI Decision Support under Imperfect Data

**Version 5.0 | Data Engineering, Machine Learning and Responsible AI***

An experimental decision-support system investigating how incomplete,
duplicate and inconsistent data affect the reliability of AI-assisted
prioritisation under limited resources.

## Research Motivation

Real-world decision-support systems often depend on incomplete,
inconsistent and unreliable data.

This project is inspired by practical experience in managing
large-scale humanitarian household databases.

It investigates whether data validation, statistical imputation
and machine learning can improve decision reliability, and how
potentially unreliable decisions can be identified for human review.

All datasets used in this project are synthetic.

## Key Features

- Generation of 100,000 synthetic households.
- Approximately 500,000 individual records.
- Relational data integration using SQL.
- Controlled data corruption and quality auditing.
- Missing data and duplicate record handling.
- Statistical and machine learning imputation.
- Fixed-capacity household prioritisation.
- Decision reliability evaluation.
- Human-in-the-loop review prioritisation.
- Regional performance auditing.
- Stress testing under multiple missingness scenarios.
- 14 automated software tests.
- Unified command-line execution.

## System Architecture

```mermaid
flowchart TD
    A[Data Generation] --> B[SQL Integration]
    B --> C[Data Corruption]
    C --> D[Data Validation]
    D --> E[Statistical Imputation]
    D --> F[Machine Learning Imputation]
    E --> G[Ranking Engine]
    F --> G
    G --> H[Decision Evaluation]
    G --> I[Human Review Queue]
    H --> J[Experimental Reports]
    I --> J
```

## Experimental Results

### Missing Income Estimation

| Method | Mean Absolute Error |
|---|---:|
| Median Imputation | 199.10 |
| Machine Learning | 118.48 |

Machine learning reduced the mean absolute error by 40.49%
in the reported synthetic experiment.

### Decision Reliability

| Metric | Result |
|---|---:|
| Synthetic households | 100,000 |
| Individual records | 499,891 |
| Reference selection capacity | 10,000 |
| Median reference recovery | 97.09% |
| ML reference recovery | 98.07% |
| ML ranking correlation | 0.9980 |
| Automated tests passed | 14/14 |

![Decision Reliability](results/v3/recovery_comparison.png)

### Stress Testing

Mean reference recovery across three corruption seeds:

| Scenario | Raw | Median | ML |
|---|---:|---:|---:|
| MCAR 5% | 65.55% | 98.39% | 98.91% |
| MCAR 15% | 60.68% | 97.15% | 98.11% |
| MCAR 30% | 58.72% | 95.34% | 97.10% |
| MNAR 15% | 65.10% | 96.75% | 98.12% |

![Stress Testing](results/v3/stress_comparison.png)



## Version 4: Multi-source Data Quality and Provenance

Version 4 extends the original decision-support pipeline
to investigate reliability under conflicting, outdated,
incomplete and correlated multi-source observations.

### New Capabilities

- Three heterogeneous synthetic data sources.
- 400,000 field-level provenance observations.
- Multi-source conflict detection and severity analysis.
- Temporal drift simulation.
- Correlated source errors.
- Missing Not At Random (MNAR) simulation.
- Seven conflict resolution strategies.
- Data-driven, field-specific source reliability weights.
- Independent calibration and test households.
- Decision-level impact evaluation.
- 105 experimental evaluations.
- 24 automated software tests.

### Experimental Design

The system generates 100,000 synthetic households
and separates them into:

- 5,000 calibration households.
- 95,000 independent test households.
- A fixed selection capacity of 9,500 test households.

Source reliability is learned exclusively from the
calibration sample.

### Conflict Resolution Results

Mean absolute error for multi-source cases under
advanced corruption:

| Method | Income MAE | Housing MAE |
|---|---:|---:|
| Latest | 92.71 | 55.31 |
| Mean | 96.39 | 57.52 |
| Median | 95.26 | 56.83 |
| Source Weighted | 81.75 | 48.70 |
| Source + Recency | 78.56 | 46.81 |
| Learned Source | 80.03 | 47.79 |
| Learned + Recency | 77.76 | 46.38 |

### Decision Impact

The learned recency-weighted strategy achieved
the lowest income estimation error.

However, the fixed source-and-recency strategy
achieved the highest reference recovery of 92.39%
in the main decision evaluation.

![Decision Impact](results/v4/decision_impact.png)

### Robustness Evaluation

Seven strategies were evaluated across five
corruption scenarios and three population seeds.

| Scenario | Best Method | Mean Recovery |
|---|---|---:|
| Baseline | Source Weighted | 94.628% |
| Moderate | Learned + Recency | 92.537% |
| High Drift | Learned + Recency | 91.039% |
| Shared Errors | Source + Recency | 90.284% |
| Severe | Learned + Recency | 88.993% |

![Robustness Evaluation](results/v4/robustness_comparison.png)

### Key Research Findings

1. Better data estimation does not necessarily
   produce better downstream decisions.

2. Agreement between sources does not guarantee
   correctness when errors are correlated.

3. Learned source weights do not consistently
   outperform fixed weights in decision recovery.

4. Across 15 paired experimental runs, learned
   recency weights achieved seven wins,
   three ties and five losses.

5. Increasing corruption severity reduced
   decision reliability across the tested methods.

### Version 4 Limitations

- All populations and observations are synthetic.
- Calibration verification is assumed to be accurate.
- Source reliability weights are not calibrated
  probabilities of correctness.
- Source correlations are simulated but not explicitly
  modelled by the weighting algorithm.
- Only three population seeds are evaluated.
- Reliability weights are recalibrated for each scenario.
- The results do not establish statistical superiority
  or real-world humanitarian effectiveness.

### Future Research

The next version will investigate uncertainty
quantification and decision stability through
probabilistic modelling and Monte Carlo simulation.

Subsequent work will explore intelligent verification
under limited human review resources.


## Version 5: Uncertainty Quantification

### New Capabilities

- Split conformal prediction intervals.
- Monte Carlo simulation.
- Selection probability estimation.
- Decision entropy and reversal probability.
- Probability calibration assessment.
- Budget-constrained human review.
- Robustness testing across multiple populations.
- 36 automated software tests.

### Experimental Results

| Metric | Result |
|---|---:|
| Training households | 5,000 |
| Calibration households | 10,000 |
| Test households | 85,000 |
| Monte Carlo simulations per experiment | 500 |
| Point-estimate recovery | 92.4941% |
| Probability-based recovery | 92.5059% |
| Brier score | 0.0110 |
| Uncertain decisions | 3,424 |
| Highly uncertain decisions | 499 |

### Human Review Performance

Results with a budget of 500 household reviews:

| Method | Errors Detected | Precision |
|---|---:|---:|
| Random (expected) | 7.51 | 1.50% |
| Threshold Distance | 237 | 47.40% |
| Entropy | 239 | 47.80% |
| Reversal Probability | 240 | 48.00% |

![Review Budget Comparison](results/v5/review_budget_comparison.png)

### Uncertainty Calibration

![Calibration Diagram](results/v5/calibration_diagram.png)

![Coverage Robustness](results/v5/coverage_robustness.png)

### Robustness Testing

| Scenario | Entropy | Threshold | Reversal |
|---|---:|---:|---:|
| Baseline | 225.67 | 220.33 | 225.00 |
| Moderate | 232.00 | 231.33 | 234.33 |
| Severe | 246.00 | 251.00 | 257.33 |

![Review Robustness](results/v5/review_robustness.png)

### Key Research Findings

- Stable decisions are not necessarily reliable decisions.
- Uncertainty-based review substantially outperformed random review.
- Reversal probability outperformed threshold distance in seven of nine experimental runs.
- Prediction interval coverage remained close to the 90% target in the reported moderate and severe scenarios.
- Mean errors within stable cases increased from 197.67 to 415.33 under severe corruption.

### Limitations

- All datasets and reference decisions are synthetic.
- Statistical superiority has not been established.
- Simulation probabilities depend on modelling assumptions.
- Calibration is repeated for each scenario.
- Review prioritisation detects potential errors but does not correct them.

### Future Research

V6 will investigate impact-aware intelligent verification
under data uncertainty and limited human review resources.

## Technology Stack

- Python
- NumPy
- Pandas
- SQLite
- Scikit-learn
- Matplotlib
- Unittest
- Jupyter Notebook
- Git and GitHub

## Project Structure

```text
data-quality-ai-reliability/
├── src/
│   ├── data_generator.py
│   ├── database.py
│   ├── corruption.py
│   ├── validation.py
│   ├── imputation.py
│   ├── ranking.py
│   ├── evaluation.py
│   ├── experiments.py
│   └── review.py
├── tests/
│   └── test_pipeline.py
├── results/
│   └── v3/
├── main.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

The original V2 research notebook is retained for reference.

## Installation

```bash
git clone https://github.com/NaserSadek/data-quality-ai-reliability.git
cd data-quality-ai-reliability
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The requirements-lock.txt file records the development
environment's package versions.

## Running the System

## Running the System

### Version 5

```bash
python main.py --quick
python main.py
```

### Version 4

```bash
python main.py --version 4 --quick
python main.py --version 4
```

### Version 3

```bash
python main.py --version 3 --quick
python main.py --version 3
```

### Automated Tests

```bash
python -m unittest discover -s tests -v
```


## Development Roadmap

- [x] V1 - Initial data quality experiment
- [x] V2 - Machine learning and experimental evaluation
- [x] V3 - Modular architecture and automated testing
- [x] V4 - Advanced data corruption and provenance
- [x] V5 - Uncertainty quantification
- [ ] V6 - Intelligent verification under limited resources
- [ ] V7 - Explainable AI
- [ ] V8 - Interactive dashboard
- [ ] V9 - REST API and PostgreSQL integration
- [ ] V10 - Deployment and research documentation

## Research Limitations

- All datasets and scoring rules are synthetic.
- Reference recovery does not measure actual humanitarian need.
- Some data sources are assumed to be reliable.
- Imputed values are estimates, not verified facts.
- Human review priorities are heuristic.
- Review flags do not automatically correct decisions.
- Regional comparisons do not establish real-world fairness.
- Stress tests use one synthetic population and multiple
  corruption seeds.
- Further external validation is required.

This project is a research and learning prototype, not a
production humanitarian eligibility system.

## Author

Naser S A Abusualiman

Research interests: Trustworthy AI, Data Engineering,
Machine Learning and Intelligent Decision Support Systems.

## Acknowledgements

OpenAI's ChatGPT was used to assist with project design,
code development, debugging and documentation.

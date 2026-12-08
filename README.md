
# Trustworthy AI Decision Support under Imperfect Data

**Version 3.0 | Data Engineering, Machine Learning and Responsible AI**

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

Quick execution:

```bash
python main.py --quick
```

Full execution, including stress testing:

```bash
python main.py
```

Run automated tests:

```bash
python -m unittest discover -s tests -v
```

## Development Roadmap

- [x] V1 - Initial data quality experiment
- [x] V2 - Machine learning and experimental evaluation
- [x] V3 - Modular architecture and automated testing
- [ ] V4 - Advanced data corruption and provenance
- [ ] V5 - Uncertainty quantification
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

Naser Sadek

Research interests: Trustworthy AI, Data Engineering,
Machine Learning and Intelligent Decision Support Systems.

## Acknowledgements

OpenAI's ChatGPT was used to assist with project design,
code development, debugging and documentation.

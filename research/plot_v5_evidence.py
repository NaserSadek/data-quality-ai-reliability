"""Recreate manuscript-ready exploratory V5 figures from repository CSVs.
Run from repo: python research/plot_v5_evidence.py --output ../paper/figures
"""
from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT / 'results/v5')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [args.input / 'uncertainty_robustness_summary.csv', args.input / 'review_budget_comparison.csv']
    s = pd.read_csv(paths[0]).set_index('scenario').loc[['Baseline', 'Moderate', 'Severe']]
    r = pd.read_csv(paths[1])
    r = r[r.budget.eq(500)].set_index('method').loc[['random_expected','threshold_distance','entropy','reversal_probability']]
    def save(fig, name):
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(args.output / f'{name}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(s.index, s.income_coverage, 'o-', label='Income')
    ax.plot(s.index, s.housing_coverage, 's-', label='Housing cost')
    ax.axhline(90, color='0.4', linestyle='--', label='Target (90%)')
    ax.set_ylim(88,92); ax.set_ylabel('Mean coverage (%)'); ax.set_xlabel('Corruption scenario')
    ax.legend(frameon=False); ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); save(fig, 'V5_F01_coverage')
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    labels = ['Random (expected)', 'Threshold distance', 'Entropy', 'Reversal probability']
    bars = ax.barh(labels, r.errors_found)
    ax.bar_label(bars, labels=[f'{v:.2f}' if i==0 else f'{v:.0f}' for i,v in enumerate(r.errors_found)], padding=4)
    ax.set_xlim(0, 280); ax.invert_yaxis(); ax.set_xlabel('Reference decision mismatches flagged')
    ax.grid(axis='x', alpha=.2); fig.tight_layout(); save(fig, 'V5_F02_review')
    manifest = {'status':'exploratory', 'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, 'matplotlib':matplotlib.__version__, 'pandas':pd.__version__, 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'V5_figure_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('V5 exploratory figures saved:', args.output)
if __name__ == '__main__':
    main()

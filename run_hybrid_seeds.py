"""Run the hybrid DenseCRF comparison for several seeds and collect the results in one CSV.

Each seed is a full run of compare_hybrid_crf.py (about 15 minutes) and keeps its own folder:

    mia-result/hybrid-crf-seeds/seed-1/<timestamp>/   results.csv, results_summary.csv, hybrid_vs_cc25.csv
    mia-result/hybrid-crf-seeds/seed-2/<timestamp>/   ...

At the end, all paired comparisons are written to one file:

    mia-result/hybrid-crf-seeds/hybrid_vs_cc25_all_seeds.csv

The seed changes which training voxels are sampled; the forest itself keeps random_state=42.
This script does not change any existing file; it only calls compare_hybrid_crf.main.
"""
import argparse
import csv
import glob
import os

import compare_hybrid_crf as hybrid
from pipeline import _default_data_dir


DEFAULT_SEEDS = (1, 2)
COMBINED_FILE = 'hybrid_vs_cc25_all_seeds.csv'


def latest_run_dir(seed_dir: str) -> str:
    """Return the newest timestamped run folder inside a seed folder."""
    run_dirs = sorted(path for path in glob.glob(os.path.join(seed_dir, '*')) if os.path.isdir(path))
    if not run_dirs:
        raise FileNotFoundError('No run folder found in {}'.format(seed_dir))
    return run_dirs[-1]


def collect_runs(run_dirs: dict, output_path: str):
    """Combine each run's hybrid_vs_cc25.csv into one CSV with a seed column.

    run_dirs maps seed -> run folder. Returns the combined rows.
    """
    rows, columns = [], None
    for seed, run_dir in run_dirs.items():
        with open(os.path.join(run_dir, 'hybrid_vs_cc25.csv'), encoding='utf-8') as source:
            reader = csv.DictReader(source, delimiter=';')
            if columns is None:
                columns = ['seed'] + reader.fieldnames + ['run_dir']
            for row in reader:
                row['seed'] = seed
                row['run_dir'] = run_dir
                rows.append(row)

    with open(output_path, 'w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns, delimiter=';')
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_consistency(rows):
    """For each comparison, show the mean change per seed and whether it went the same way every time."""
    grouped = {}
    for row in rows:
        key = (row['candidate'], row['label'], row['metric'])
        grouped.setdefault(key, []).append(row)

    print('\nConsistency across seeds (change vs. baseline + 25 mm3 cutoff)')
    for (candidate, label, metric), seed_rows in grouped.items():
        changes = [float(row['mean_difference']) for row in seed_rows]
        # Dice: higher is better; HD95: lower is better
        improved = [change > 1e-12 if metric == 'DICE' else change < -1e-12 for change in changes]
        worsened = [change < -1e-12 if metric == 'DICE' else change > 1e-12 for change in changes]
        verdict = ('better in every seed' if all(improved)
                   else 'worse in every seed' if all(worsened) else 'mixed / no change')
        print('  {:22s} {:12s} {:5s} {}  -> {}'.format(
            candidate, label, 'Dice' if metric == 'DICE' else 'HD95',
            '  '.join('seed {}: {:+.4f}'.format(row['seed'], change)
                      for row, change in zip(seed_rows, changes)),
            verdict))


def main(seeds, result_dir, data_atlas_dir, data_train_dir, data_test_dir, compat, save_images):
    run_dirs = {}
    for seed in seeds:
        print('\n' + '=' * 25, 'Seed {}'.format(seed), '=' * 25)
        seed_dir = os.path.join(result_dir, 'seed-{}'.format(seed))
        hybrid.main(seed_dir, data_atlas_dir, data_train_dir, data_test_dir, compat, seed, save_images)
        run_dirs[seed] = latest_run_dir(seed_dir)

    combined_path = os.path.join(result_dir, COMBINED_FILE)
    rows = collect_runs(run_dirs, combined_path)
    print_consistency(rows)
    print('\nCombined CSV saved to {}'.format(combined_path))
    for seed, run_dir in run_dirs.items():
        print('Seed {} results: {}'.format(seed, run_dir))


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = _default_data_dir(script_dir)
    parser = argparse.ArgumentParser(description='Run the hybrid DenseCRF comparison for several seeds')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS),
                        help='Seeds to run (default: 1 2).')
    parser.add_argument('--result_dir', type=str,
                        default=os.path.join(script_dir, 'mia-result', 'hybrid-crf-seeds'),
                        help='Base directory for the seed runs.')
    parser.add_argument('--data_atlas_dir', type=str, default=os.path.join(data_dir, 'atlas'))
    parser.add_argument('--data_train_dir', type=str, default=os.path.join(data_dir, 'train'))
    parser.add_argument('--data_test_dir', type=str, default=os.path.join(data_dir, 'test'))
    parser.add_argument('--compat', type=float, default=hybrid.DEFAULT_DENSE_CRF_COMPAT,
                        help='DenseCRF smoothing strength (default 10, same as before).')
    parser.add_argument('--save_images', action='store_true',
                        help='Also save every segmentation as .mha.')
    args = parser.parse_args()
    main(args.seeds, args.result_dir, args.data_atlas_dir, args.data_train_dir, args.data_test_dir,
         args.compat, args.save_images)
